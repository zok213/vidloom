//! Zero-dependency RIFF/WAVE 16-bit PCM reader, RMS silence detector, and FFmpeg jump-cut filtergraph builder.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Decoded mono 16-bit PCM audio normalized to `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct WavPcm {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Original channel count stored in the WAV container.
    pub channels: u16,
    /// Mono downmixed samples in `[-1.0, 1.0]`.
    pub mono: Vec<f32>,
}

/// Configuration for sliding-window RMS silence detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SilenceConfig {
    /// Frames with RMS level strictly below this threshold (dBFS) count as silence.
    pub threshold_db: f32,
    /// Minimum contiguous silent duration (seconds) required to cut a pause.
    pub min_silence_sec: f64,
    /// Padding (seconds) retained around each kept speech segment to avoid clipped consonants.
    pub pad_sec: f64,
    /// Analysis window duration in milliseconds.
    pub window_ms: f64,
}

impl Default for SilenceConfig {
    fn default() -> Self {
        Self {
            threshold_db: -35.0,
            min_silence_sec: 0.40,
            pad_sec: 0.08,
            window_ms: 20.0,
        }
    }
}

/// Contiguous silent interval detected in an audio stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SilenceSpan {
    /// Start timestamp in seconds.
    pub start_sec: f64,
    /// End timestamp in seconds.
    pub end_sec: f64,
}

/// Non-silent speech interval kept after jump-cut removal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeepSegment {
    /// Start timestamp in seconds.
    pub start_sec: f64,
    /// End timestamp in seconds.
    pub end_sec: f64,
}

/// Summary metrics and timestamp spans produced by [`detect_silence`].
#[derive(Debug, Clone, PartialEq)]
pub struct SilenceReport {
    /// Total analyzed duration in seconds.
    pub total_duration_sec: f64,
    /// Total retained duration after jump-cuts in seconds.
    pub kept_duration_sec: f64,
    /// Total removed silence duration in seconds.
    pub removed_duration_sec: f64,
    /// Fraction of audio retained (`kept_duration_sec / total_duration_sec`).
    pub retention_ratio: f64,
    /// Detected silent intervals meeting `min_silence_sec`.
    pub silence_spans: Vec<SilenceSpan>,
    /// Merged speech intervals to keep.
    pub keep_segments: Vec<KeepSegment>,
}

/// Parse an uncompressed 16-bit PCM RIFF/WAVE file into normalized mono samples.
///
/// Walks RIFF subchunks cleanly, skipping unknown chunks (such as `LIST` or `INFO`).
pub fn read_wav_pcm_mono(path: &Path) -> io::Result<WavPcm> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;

    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a valid RIFF/WAVE file",
        ));
    }

    let mut offset = 12_usize;
    let mut sample_rate = 0_u32;
    let mut channels = 0_u16;
    let mut audio_format = 0_u16;
    let mut bits_per_sample = 0_u16;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;

        let end = offset.saturating_add(size).min(bytes.len());
        let payload = &bytes[offset..end];

        if id == b"fmt " {
            if payload.len() < 16 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated WAV fmt chunk",
                ));
            }
            audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
        } else if id == b"data" {
            data_slice = Some(payload);
        }

        // RIFF chunks are word-aligned (pad byte when odd length).
        offset = end + (size & 1);
    }

    if audio_format != 1 || bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unsupported WAV format: fmt={audio_format}, bits={bits_per_sample}, ch={channels}, sr={sample_rate}"
            ),
        ));
    }

    let data = data_slice
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing WAV data chunk"))?;

    let ch = channels as usize;
    let frame_bytes = ch * 2;
    let frame_count = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(frame_count);
    let inv = 1.0 / (i16::MAX as f32 * ch as f32);

    for f in 0..frame_count {
        let base = f * frame_bytes;
        let mut sum = 0_i32;
        for c in 0..ch {
            let s = i16::from_le_bytes([data[base + c * 2], data[base + c * 2 + 1]]);
            sum += s as i32;
        }
        mono.push((sum as f32 * inv).clamp(-1.0, 1.0));
    }

    Ok(WavPcm {
        sample_rate,
        channels,
        mono,
    })
}

fn rms_dbfs(window: &[f32]) -> f32 {
    if window.is_empty() {
        return -120.0;
    }
    let sq_sum: f64 = window.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sq_sum / window.len() as f64).sqrt() as f32;
    if rms <= 1e-9 {
        -120.0
    } else {
        20.0 * rms.log10()
    }
}

/// Detect contiguous silent spans and compute padded speech [`KeepSegment`] intervals.
pub fn detect_silence(mono: &[f32], sample_rate: u32, cfg: &SilenceConfig) -> SilenceReport {
    let sr = sample_rate.max(1) as f64;
    let total_duration_sec = mono.len() as f64 / sr;
    if mono.is_empty() {
        return SilenceReport {
            total_duration_sec: 0.0,
            kept_duration_sec: 0.0,
            removed_duration_sec: 0.0,
            retention_ratio: 1.0,
            silence_spans: Vec::new(),
            keep_segments: Vec::new(),
        };
    }

    let win_len = ((cfg.window_ms.max(1.0) / 1000.0) * sr).round() as usize;
    let win_len = win_len.max(1);
    let min_sil = cfg.min_silence_sec.max(0.0);
    let pad = cfg.pad_sec.max(0.0);

    let mut raw_spans = Vec::new();
    let mut in_silence = false;
    let mut sil_start = 0.0_f64;

    let mut idx = 0_usize;
    while idx < mono.len() {
        let end_idx = (idx + win_len).min(mono.len());
        let db = rms_dbfs(&mono[idx..end_idx]);
        let t_start = idx as f64 / sr;
        let silent = db < cfg.threshold_db;

        if silent && !in_silence {
            in_silence = true;
            sil_start = t_start;
        } else if !silent && in_silence {
            in_silence = false;
            if t_start - sil_start >= min_sil {
                raw_spans.push(SilenceSpan {
                    start_sec: sil_start,
                    end_sec: t_start,
                });
            }
        }
        idx = end_idx;
    }

    if in_silence && total_duration_sec - sil_start >= min_sil {
        raw_spans.push(SilenceSpan {
            start_sec: sil_start,
            end_sec: total_duration_sec,
        });
    }

    // Build complementary speech segments from detected silence spans.
    let mut raw_keep = Vec::new();
    let mut cursor = 0.0_f64;
    for span in &raw_spans {
        if span.start_sec > cursor {
            raw_keep.push(KeepSegment {
                start_sec: (cursor - pad).max(0.0),
                end_sec: (span.start_sec + pad).min(total_duration_sec),
            });
        }
        cursor = span.end_sec;
    }
    if cursor < total_duration_sec {
        raw_keep.push(KeepSegment {
            start_sec: (cursor - pad).max(0.0),
            end_sec: total_duration_sec,
        });
    }

    // Merge overlapping padded keep segments.
    let mut keep_segments: Vec<KeepSegment> = Vec::new();
    for seg in raw_keep {
        if seg.end_sec <= seg.start_sec {
            continue;
        }
        if let Some(last) = keep_segments.last_mut()
            && seg.start_sec <= last.end_sec
        {
            if seg.end_sec > last.end_sec {
                last.end_sec = seg.end_sec;
            }
            continue;
        }
        keep_segments.push(seg);
    }

    let kept_duration_sec: f64 = keep_segments
        .iter()
        .map(|s| (s.end_sec - s.start_sec).max(0.0))
        .sum();
    let removed_duration_sec = (total_duration_sec - kept_duration_sec).max(0.0);
    let retention_ratio = if total_duration_sec > 0.0 {
        (kept_duration_sec / total_duration_sec).clamp(0.0, 1.0)
    } else {
        1.0
    };

    SilenceReport {
        total_duration_sec,
        kept_duration_sec,
        removed_duration_sec,
        retention_ratio,
        silence_spans: raw_spans,
        keep_segments,
    }
}

/// Build a single-pass FFmpeg `select`/`aselect` jump-cut filtergraph for [`KeepSegment`] intervals.
pub fn build_jumpcut_filtergraph(segments: &[KeepSegment]) -> String {
    if segments.is_empty() {
        return "[0:v]null[vout];[0:a]anull[aout]".to_string();
    }
    let expr = segments
        .iter()
        .map(|s| format!("between(t,{:.3},{:.3})", s.start_sec, s.end_sec))
        .collect::<Vec<_>>()
        .join("+");
    format!(
        "[0:v]select='{expr}',setpts=N/FRAME_RATE/TB[vout];\
         [0:a]aselect='{expr}',asetpts=N/SR/TB[aout]"
    )
}

/// Serialize a [`SilenceReport`] into deterministic, human-readable JSON without external crates.
pub fn format_silence_report_json(report: &SilenceReport) -> String {
    let sil_json = report
        .silence_spans
        .iter()
        .map(|s| {
            format!(
                "    {{\"start_sec\": {:.3}, \"end_sec\": {:.3}}}",
                s.start_sec, s.end_sec
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");
    let keep_json = report
        .keep_segments
        .iter()
        .map(|s| {
            format!(
                "    {{\"start_sec\": {:.3}, \"end_sec\": {:.3}}}",
                s.start_sec, s.end_sec
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");

    format!(
        "{{\n\
         \"total_duration_sec\": {:.3},\n\
         \"kept_duration_sec\": {:.3},\n\
         \"removed_duration_sec\": {:.3},\n\
         \"retention_ratio\": {:.4},\n\
         \"silence_count\": {},\n\
         \"keep_count\": {},\n\
         \"silence_spans\": [\n{sil_json}\n  ],\n\
         \"keep_segments\": [\n{keep_json}\n  ]\n}}\n",
        report.total_duration_sec,
        report.kept_duration_sec,
        report.removed_duration_sec,
        report.retention_ratio,
        report.silence_spans.len(),
        report.keep_segments.len(),
    )
}
