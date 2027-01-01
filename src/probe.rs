//! `ffprobe` media inspector for probing resolution, FPS, duration, and streams.

use std::io;
use std::path::Path;
use std::process::Command;

/// Structured metadata extracted from a source video via `ffprobe`.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaInfo {
    /// Video width in pixels.
    pub width: usize,
    /// Video height in pixels.
    pub height: usize,
    /// Frame rate in frames per second.
    pub fps: f64,
    /// Container or video stream duration in seconds.
    pub duration_sec: f64,
    /// Video codec short name (e.g., `h264`, `hevc`).
    pub video_codec: String,
    /// Whether at least one audio stream is present.
    pub has_audio: bool,
}

fn parse_rate(raw: &str) -> f64 {
    let cleaned = raw.trim();
    if let Some((num, den)) = cleaned.split_once('/') {
        let n = num.parse::<f64>().unwrap_or(0.0);
        let d = den.parse::<f64>().unwrap_or(0.0);
        if n.is_finite() && d.is_finite() && n > 0.0 && d > 0.0 {
            return n / d;
        }
        return 0.0;
    }
    match cleaned.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => v,
        _ => 0.0,
    }
}

/// Parse `ffprobe -of default=noprint_wrappers=1` key-value output into [`MediaInfo`].
pub fn parse_ffprobe_kv(video_out: &str, audio_out: &str) -> Result<MediaInfo, String> {
    let mut width = 0usize;
    let mut height = 0usize;
    let mut fps = 0.0_f64;
    let mut duration_sec = 0.0_f64;
    let mut video_codec = String::new();

    for line in video_out.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "width" => width = val.parse::<usize>().unwrap_or(0),
            "height" => height = val.parse::<usize>().unwrap_or(0),
            "r_frame_rate" | "avg_frame_rate" if fps <= 0.0 => fps = parse_rate(val),
            "duration" => {
                if let Ok(d) = val.parse::<f64>()
                    && d.is_finite()
                    && d > 0.0
                {
                    duration_sec = d;
                }
            }
            "codec_name" => video_codec = val.to_string(),
            _ => {}
        }
    }

    if width == 0 || height == 0 {
        return Err("ffprobe output missing valid video width/height".to_string());
    }

    let has_audio = audio_out
        .lines()
        .any(|l| l.trim().starts_with("codec_name=") && !l.trim().ends_with('='));

    Ok(MediaInfo {
        width,
        height,
        fps: if fps > 0.0 { fps } else { 30.0 },
        duration_sec,
        video_codec,
        has_audio,
    })
}

/// Run `ffprobe` on `input` and return parsed [`MediaInfo`].
pub fn probe_media(ffprobe_bin: &str, input: &Path) -> io::Result<MediaInfo> {
    let path_str = input.to_string_lossy().to_string();
    let v_out = Command::new(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,duration:format=duration",
            "-of",
            "default=noprint_wrappers=1",
            &path_str,
        ])
        .output()?;
    if !v_out.status.success() {
        return Err(io::Error::other(format!(
            "ffprobe failed on {}",
            input.display()
        )));
    }

    let a_out = Command::new(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1",
            &path_str,
        ])
        .output()?;

    let v_str = String::from_utf8_lossy(&v_out.stdout);
    let a_str = String::from_utf8_lossy(&a_out.stdout);
    parse_ffprobe_kv(&v_str, &a_str).map_err(io::Error::other)
}
