//! Native stereo PCM WAV audio ducking DSP and EBU R128 filtergraph builder.

use std::f32::consts::TAU;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

/// Spoken dialogue interval used to duck background music.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechSegment {
    /// Segment start time in seconds.
    pub start_sec: f64,
    /// Segment end time in seconds.
    pub end_sec: f64,
}

/// Acoustic parameters for envelope ducking and broadcast peak limiting.
#[derive(Debug, Clone, Copy)]
pub struct DuckingConfig {
    /// Linear gain applied to the voiceover track.
    pub voice_gain: f32,
    /// Linear gain applied to background music when no speech is active.
    pub bgm_rest_volume: f32,
    /// Ducking reduction ratio during active speech (e.g., `6.5` ~ `-16 dB`).
    pub ducking_ratio: f32,
    /// Envelope ramp-down duration before speech begins, in milliseconds.
    pub attack_ms: f64,
    /// Envelope ramp-up duration after speech ends, in milliseconds.
    pub release_ms: f64,
    /// True-peak ceiling in dBFS (e.g., `-1.5`).
    pub target_true_peak_db: f32,
    /// Center frequency (Hz) carved slightly from BGM for vocal intelligibility.
    pub bgm_dip_freq_hz: u32,
    /// Gain (dB) of the BGM presence dip (negative value).
    pub bgm_dip_db: f32,
    /// High-pass cutoff (Hz) applied to narration to remove rumble.
    pub voice_highpass_hz: u32,
    /// Vocal presence shelf/peak boost (dB) around 3.5 kHz.
    pub voice_boost_db: f32,
}

impl Default for DuckingConfig {
    fn default() -> Self {
        Self {
            voice_gain: 1.40,
            bgm_rest_volume: 0.82,
            ducking_ratio: 6.5,
            attack_ms: 50.0,
            release_ms: 320.0,
            target_true_peak_db: -1.5,
            bgm_dip_freq_hz: 2500,
            bgm_dip_db: -2.5,
            voice_highpass_hz: 80,
            voice_boost_db: 1.8,
        }
    }
}

/// Summary loudness and peak metrics computed after mixing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioMetrics {
    /// Maximum absolute sample value after limiting (`0.0..=1.0`).
    pub peak_linear: f32,
    /// Peak level in dBFS.
    pub peak_dbfs: f32,
    /// Integrated RMS level in dBFS.
    pub rms_dbfs: f32,
    /// Number of samples clamped by the peak limiter.
    pub limited_samples: usize,
}

impl DuckingConfig {
    /// Linear amplitude ceiling matching `target_true_peak_db`.
    pub fn limiter_ceiling(&self) -> f32 {
        10.0_f32.powf(self.target_true_peak_db / 20.0)
    }

    /// Linear gain applied to BGM during sustained speech.
    pub fn ducked_bgm_volume(&self) -> f32 {
        self.bgm_rest_volume / self.ducking_ratio.max(1.0)
    }
}

/// Compute smooth piecewise linear BGM gain at timestamp `t` (seconds).
pub fn gain_at_time(t: f64, segments: &[SpeechSegment], cfg: &DuckingConfig) -> f32 {
    let rest = cfg.bgm_rest_volume;
    let duck = cfg.ducked_bgm_volume();
    let attack = (cfg.attack_ms / 1000.0).max(0.001);
    let release = (cfg.release_ms / 1000.0).max(0.001);

    let mut min_gain = rest;
    for seg in segments {
        if !seg.start_sec.is_finite() || !seg.end_sec.is_finite() || seg.end_sec <= seg.start_sec {
            continue;
        }
        let raw_a_start = seg.start_sec - attack;
        let r_end = seg.end_sec + release;
        let g = if t >= seg.start_sec && t <= seg.end_sec {
            duck
        } else if t >= raw_a_start && t < seg.start_sec {
            let frac = ((t - raw_a_start) / attack) as f32;
            rest - (rest - duck) * frac.clamp(0.0, 1.0)
        } else if t > seg.end_sec && t <= r_end {
            let frac = ((t - seg.end_sec) / release) as f32;
            duck + (rest - duck) * frac.clamp(0.0, 1.0)
        } else {
            rest
        };
        if g < min_gain {
            min_gain = g;
        }
    }
    min_gain
}

fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

fn linear_to_dbfs(value: f32) -> f32 {
    if value <= 1e-9 {
        -120.0
    } else {
        20.0 * value.log10()
    }
}

/// Mix stereo BGM and voiceover tracks with envelope ducking and peak limiting.
pub fn mix_ducked_stereo(
    bgm: &[[f32; 2]],
    voice: &[[f32; 2]],
    sample_rate: u32,
    segments: &[SpeechSegment],
    cfg: &DuckingConfig,
) -> (Vec<[f32; 2]>, AudioMetrics) {
    let len = bgm.len().max(voice.len());
    let sr = sample_rate.max(1) as f64;
    let ceiling = cfg.limiter_ceiling();

    let mut out = Vec::with_capacity(len);
    let mut peak = 0.0_f32;
    let mut sq_sum = 0.0_f64;
    let mut limited = 0usize;

    for i in 0..len {
        let t = i as f64 / sr;
        let g_bgm = gain_at_time(t, segments, cfg);
        let b = bgm.get(i).copied().unwrap_or([0.0, 0.0]);
        let v = voice.get(i).copied().unwrap_or([0.0, 0.0]);

        let mut left = finite_or_zero(b[0]) * g_bgm + finite_or_zero(v[0]) * cfg.voice_gain;
        let mut right = finite_or_zero(b[1]) * g_bgm + finite_or_zero(v[1]) * cfg.voice_gain;
        left = finite_or_zero(left);
        right = finite_or_zero(right);

        if left.abs() > ceiling {
            left = left.signum() * ceiling;
            limited += 1;
        }
        if right.abs() > ceiling {
            right = right.signum() * ceiling;
            limited += 1;
        }

        peak = peak.max(left.abs()).max(right.abs());
        sq_sum += (left as f64) * (left as f64) + (right as f64) * (right as f64);
        out.push([left, right]);
    }

    let rms = if len > 0 {
        (sq_sum / (len * 2) as f64).sqrt() as f32
    } else {
        0.0
    };

    (
        out,
        AudioMetrics {
            peak_linear: peak,
            peak_dbfs: linear_to_dbfs(peak),
            rms_dbfs: linear_to_dbfs(rms),
            limited_samples: limited,
        },
    )
}

/// Synthesize pleasant stereo chord BGM and voice-cadence tones for zero-asset demos.
pub fn synthesize_demo_tracks(
    duration_sec: f64,
    sample_rate: u32,
    segments: &[SpeechSegment],
) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let total = (duration_sec * sample_rate as f64).round().max(1.0) as usize;
    let sr = sample_rate as f32;
    let mut bgm = Vec::with_capacity(total);
    let mut voice = Vec::with_capacity(total);

    for i in 0..total {
        let t = i as f32 / sr;
        let t_f64 = t as f64;
        // Soft ambient A-minor triad bed.
        let pad = 0.14 * (TAU * 220.0 * t).sin()
            + 0.10 * (TAU * 261.63 * t).sin()
            + 0.08 * (TAU * 329.63 * t).sin();
        let stereo_drift = 0.5 + 0.15 * (TAU * 0.25 * t).sin();
        bgm.push([pad * stereo_drift, pad * (1.0 - stereo_drift * 0.4)]);

        let active = segments
            .iter()
            .any(|s| t_f64 >= s.start_sec && t_f64 <= s.end_sec);
        let v_sample = if active {
            let env = (TAU * 4.5 * t).sin().abs().powf(0.5);
            0.22 * env * (TAU * 440.0 * t).sin() + 0.09 * env * (TAU * 660.0 * t).sin()
        } else {
            0.0
        };
        voice.push([v_sample, v_sample]);
    }

    (bgm, voice)
}

/// Write interleaved 16-bit PCM stereo RIFF/WAVE file using only `std`.
pub fn write_wav_stereo_i16(path: &Path, samples: &[[f32; 2]], sample_rate: u32) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let data_bytes = u32::try_from(samples.len().saturating_mul(4)).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "WAV payload exceeds 4 GiB RIFF limit",
        )
    })?;
    let riff_size = 36_u32.checked_add(data_bytes).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "WAV payload exceeds 4 GiB RIFF limit",
        )
    })?;
    let byte_rate = sample_rate.saturating_mul(4);

    let mut file = File::create(path)?;
    file.write_all(b"RIFF")?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVE")?;
    file.write_all(b"fmt ")?;
    file.write_all(&16_u32.to_le_bytes())?; // PCM chunk size
    file.write_all(&1_u16.to_le_bytes())?; // PCM format
    file.write_all(&2_u16.to_le_bytes())?; // Stereo
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&4_u16.to_le_bytes())?; // Block align (2 ch * 2 bytes)
    file.write_all(&16_u16.to_le_bytes())?; // Bits per sample
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;

    let mut pcm = Vec::with_capacity(samples.len() * 4);
    for frame in samples {
        for ch in frame {
            let clamped = finite_or_zero(*ch).clamp(-1.0, 1.0);
            let s = (clamped * i16::MAX as f32).round() as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
        }
    }
    file.write_all(&pcm)?;
    Ok(())
}

/// Build an FFmpeg single-pass EBU R128 sidechain-ducking complex filtergraph.
pub fn build_ebu_r128_filtergraph(segments: &[SpeechSegment], cfg: &DuckingConfig) -> String {
    let limiter = cfg.limiter_ceiling();
    let rest = cfg.bgm_rest_volume;
    let duck = cfg.ducked_bgm_volume();
    let attack_sec = (cfg.attack_ms / 1000.0).max(0.001);
    let release_sec = (cfg.release_ms / 1000.0).max(0.001);

    let mut expr = format!("{rest:.3}");
    for seg in segments.iter().rev() {
        let s = seg.start_sec;
        let e = seg.end_sec;
        if !s.is_finite() || !e.is_finite() || e <= s {
            continue;
        }
        let a_start = (s - attack_sec).max(0.0);
        let r_end = e + release_sec;
        let attack_term =
            format!("({rest:.3}-({rest:.3}-{duck:.3})*(t-{a_start:.3})/{attack_sec:.3})");
        let release_term = format!("({duck:.3}+({rest:.3}-{duck:.3})*(t-{e:.3})/{release_sec:.3})");
        expr = format!(
            "if(lt(t,{a_start:.3}),{expr},if(lt(t,{s:.3}),{attack_term},if(lt(t,{e:.3}),{duck:.3},if(lt(t,{r_end:.3}),{release_term},{expr}))))"
        );
    }

    format!(
        "[0:a]equalizer=f={}:width_type=q:w=1.2:g={:.1},volume=eval=frame:volume='{expr}'[ducked];\
         [1:a]apad,highpass=f={},equalizer=f=3500:width_type=q:w=1.0:g={:.1},volume={:.2}[vox];\
         [ducked][vox]amix=inputs=2:duration=first:dropout_transition=0:normalize=0:weights=1 1[mix];\
         [mix]alimiter=limit={limiter:.4}:attack=5:release=50:level=false[out]",
        cfg.bgm_dip_freq_hz,
        cfg.bgm_dip_db,
        cfg.voice_highpass_hz,
        cfg.voice_boost_db,
        cfg.voice_gain
    )
}
