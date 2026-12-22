//! Direct rawvideo RGB24 stdin pipe encoder into FFmpeg (`libx264` / `h264_nvenc`).

use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::compositor::FrameBuffer;

/// Video encoder backend passed to FFmpeg.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecBackend {
    /// Portable software H.264 encoder.
    Libx264,
    /// Hardware-accelerated NVIDIA NVENC H.264 encoder.
    H264Nvenc,
}

impl CodecBackend {
    /// FFmpeg `-c:v` encoder name.
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Libx264 => "libx264",
            Self::H264Nvenc => "h264_nvenc",
        }
    }
}

/// Configuration for streaming raw RGB24 frames into FFmpeg via stdin.
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Output frame rate.
    pub fps: u32,
    /// Codec backend selection.
    pub codec: CodecBackend,
    /// Quality target (CRF / CQ).
    pub crf: u8,
    /// FFmpeg binary name or path.
    pub ffmpeg_bin: String,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            width: 1080,
            height: 1920,
            fps: 30,
            codec: CodecBackend::Libx264,
            crf: 22,
            ffmpeg_bin: "ffmpeg".to_string(),
        }
    }
}

/// Timing and throughput report returned after pipe encoding completes.
#[derive(Debug, Clone, PartialEq)]
pub struct PipeRenderReport {
    /// Total frames streamed to FFmpeg.
    pub frames_encoded: usize,
    /// Elapsed wall-clock time in milliseconds.
    pub elapsed_ms: f64,
    /// End-to-end throughput in frames per second.
    pub fps_achieved: f64,
    /// Total raw RGB24 bytes streamed across stdin.
    pub bytes_streamed: usize,
}

/// Build the FFmpeg argv list for raw RGB24 stdin piping with optional audio & ASS.
pub fn build_pipe_args(
    cfg: &EncodeConfig,
    audio_wav: Option<&Path>,
    ass_path: Option<&Path>,
    output_mp4: &Path,
) -> Vec<String> {
    let mut args = vec![
        "-y".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "-s".to_string(),
        format!("{}x{}", cfg.width, cfg.height),
        "-r".to_string(),
        cfg.fps.to_string(),
        "-i".to_string(),
        "pipe:0".to_string(),
    ];

    if let Some(wav) = audio_wav {
        args.push("-i".to_string());
        args.push(wav.to_string_lossy().to_string());
    }

    if let Some(ass) = ass_path {
        let escaped = ass.to_string_lossy().replace('\\', "/").replace(':', "\\:");
        args.push("-vf".to_string());
        args.push(format!("ass='{escaped}'"));
    }

    args.push("-c:v".to_string());
    args.push(cfg.codec.ffmpeg_name().to_string());
    match cfg.codec {
        CodecBackend::Libx264 => {
            args.push("-preset".to_string());
            args.push("veryfast".to_string());
            args.push("-crf".to_string());
            args.push(cfg.crf.to_string());
        }
        CodecBackend::H264Nvenc => {
            args.push("-preset".to_string());
            args.push("p4".to_string());
            args.push("-cq".to_string());
            args.push(cfg.crf.to_string());
        }
    }
    args.push("-pix_fmt".to_string());
    args.push("yuv420p".to_string());

    if audio_wav.is_some() {
        args.push("-c:a".to_string());
        args.push("aac".to_string());
        args.push("-b:a".to_string());
        args.push("128k".to_string());
        args.push("-shortest".to_string());
    }

    args.push("-movflags".to_string());
    args.push("+faststart".to_string());
    args.push(output_mp4.to_string_lossy().to_string());
    args
}

/// Convert a PPM (`P6`) cover frame to PNG using FFmpeg.
pub fn convert_ppm_to_png(ffmpeg_bin: &str, ppm_path: &Path, png_path: &Path) -> io::Result<()> {
    let status = Command::new(ffmpeg_bin)
        .args([
            "-y",
            "-i",
            &ppm_path.to_string_lossy(),
            &png_path.to_string_lossy(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "FFmpeg cover conversion failed with {status}"
        )));
    }
    Ok(())
}

/// Stream frames generated in-place inside a single reused `FrameBuffer` across a
/// 1 MiB buffered pipe into FFmpeg stdin (`stderr=null` prevents pipe deadlocks).
pub fn render_frames_into_pipe<F>(
    cfg: &EncodeConfig,
    frame_count: usize,
    audio_wav: Option<&Path>,
    ass_path: Option<&Path>,
    output_mp4: &Path,
    mut frame_fn: F,
) -> io::Result<PipeRenderReport>
where
    F: FnMut(usize, &mut FrameBuffer),
{
    let args = build_pipe_args(cfg, audio_wav, ass_path, output_mp4);
    let mut child = Command::new(&cfg.ffmpeg_bin)
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;

    let start = Instant::now();
    let mut bytes_streamed = 0usize;
    let mut fb = FrameBuffer::new(cfg.width, cfg.height);
    {
        let raw_stdin = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "FFmpeg stdin unavailable"))?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, raw_stdin);
        for idx in 0..frame_count {
            frame_fn(idx, &mut fb);
            writer.write_all(&fb.rgb)?;
            bytes_streamed += fb.rgb.len();
        }
        writer.flush()?;
    }

    let status = child.wait()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "FFmpeg exited with status {status}"
        )));
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let fps_achieved = if elapsed_ms > 0.0 {
        frame_count as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    };

    Ok(PipeRenderReport {
        frames_encoded: frame_count,
        elapsed_ms,
        fps_achieved,
        bytes_streamed,
    })
}
