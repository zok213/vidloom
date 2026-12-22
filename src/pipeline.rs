//! Unified 6-stage `vidloom` pipeline tying together all five video-automation workflows
//! and the browser-free multi-threaded Rust compositor.

use std::fs;
use std::io;
use std::path::Path;
use std::thread;
use std::time::Instant;

use crate::audio_dsp::{
    AudioMetrics, DuckingConfig, SpeechSegment, build_ebu_r128_filtergraph, mix_ducked_stereo,
    synthesize_demo_tracks, write_wav_stereo_i16,
};
use crate::clipper::{ClipConfig, extract_highlights, format_chapters, parse_srt};
use crate::compositor::FrameBuffer;
use crate::draft::compile_capcut_draft;
use crate::localize::{render_karaoke_ass, render_srt};
use crate::motion::{InpaintDecision, MotionConfig, route_segment};
use crate::pipe_encoder::{
    CodecBackend, EncodeConfig, PipeRenderReport, convert_ppm_to_png, render_frames_into_pipe,
};
use crate::storyboard::build_demo_storyboard;
use crate::vram_tuner::{AsrPlan, GpuSnapshot, VramTuner};

/// Report line for a single pipeline stage.
#[derive(Debug, Clone)]
pub struct StageReport {
    /// Stage identifier.
    pub name: &'static str,
    /// Status label (`ok`, `dry-run`).
    pub status: &'static str,
    /// Summary line.
    pub detail: String,
}

/// Summary returned by [`run_demo_pipeline`].
#[derive(Debug, Clone)]
pub struct PipelineSummary {
    /// Ordered stage reports.
    pub stages: Vec<StageReport>,
    /// Motion router verdict.
    pub motion_decision: InpaintDecision,
    /// Adaptive VRAM tuner plan.
    pub asr_plan: AsrPlan,
    /// Audio DSP loudness and peak metrics.
    pub audio_metrics: AudioMetrics,
    /// Optional FFmpeg pipe encoding report (`None` in dry-run mode).
    pub encode_report: Option<PipeRenderReport>,
}

/// Benchmark metrics comparing single-thread vs. multi-thread Rust compositing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenchmarkReport {
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Frames rendered per pass.
    pub frames: usize,
    /// Thread count used for the pass.
    pub threads: usize,
    /// Total elapsed wall time (ms).
    pub elapsed_ms: f64,
    /// Pure-Rust compositor FPS.
    pub fps: f64,
    /// Luminance standard deviation of the final frame (non-blank check).
    pub sample_luma_std: f32,
    /// Single reused RGB24 buffer size in bytes.
    pub buffer_bytes: usize,
}

/// Return the default worker thread count for parallel row-band compositing.
pub fn default_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, 16)
}

/// Benchmark browser-free pure-Rust storyboard rendering using a single reused buffer.
pub fn run_benchmark(
    width: usize,
    height: usize,
    frames: usize,
    threads: usize,
) -> BenchmarkReport {
    let fps_target = 30;
    let board = build_demo_storyboard(fps_target, (frames / 3).max(1));
    let mut fb = FrameBuffer::new(width, height);
    let buffer_bytes = fb.rgb.len();
    let start = Instant::now();
    let mut last_std = 0.0_f32;
    for idx in 0..frames {
        let rms = 0.35 + 0.60 * (idx as f32 * 0.25).sin().abs();
        fb.render_storyboard_frame_into(&board, idx, rms, threads);
        if idx + 1 == frames {
            last_std = fb.luma_std();
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let fps = if elapsed_ms > 0.0 {
        frames as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    BenchmarkReport {
        width,
        height,
        frames,
        threads: threads.max(1),
        elapsed_ms,
        fps,
        sample_luma_std: last_std,
        buffer_bytes,
    }
}

/// Execute the full 6-stage `vidloom` demo pipeline into `out_dir`.
pub fn run_demo_pipeline(
    out_dir: &Path,
    frames_per_scene: usize,
    fps: u32,
    threads: usize,
    dry_run: bool,
) -> io::Result<PipelineSummary> {
    fs::create_dir_all(out_dir)?;
    let board = build_demo_storyboard(fps, frames_per_scene);
    let (width, height) = board.ratio.resolution();
    let total_frames = frames_per_scene.max(1) * board.scenes.len();
    let duration_sec = board.total_duration_sec();
    let sample_rate = 48_000_u32;

    // Stage 1: AutoClip SRT highlight slicer & chapters.
    let sample_srt = "\
1\n00:00:00,000 --> 00:00:06,000\nWhy spin up headless Chrome when pure Rust renders 1080x1920 frames?\n\
2\n00:00:06,400 --> 00:00:13,500\nIn this benchmark demo, vidloom unifies auto-clipping and karaoke captions.\n\
3\n00:00:14,200 --> 00:00:22,000\nEvery scene routes motion inpainting and ducks audio to -1.5 dBFS cleanly.\n";
    let cues = parse_srt(sample_srt).unwrap_or_default();
    let clips = extract_highlights(&cues, &ClipConfig::default());
    let chapters_path = out_dir.join("chapters.txt");
    fs::write(&chapters_path, format_chapters(&clips) + "\n")?;

    // Stage 2: Storyboard localization -> karaoke ASS + SRT.
    let global_caps = board.global_captions();
    let ass_path = out_dir.join("vidloom_demo_9x16.ass");
    let srt_path = out_dir.join("vidloom_demo_9x16.srt");
    fs::write(
        &ass_path,
        render_karaoke_ass(&board.title, board.ratio, [185, 28, 28], &global_caps),
    )?;
    fs::write(&srt_path, render_srt(&global_caps))?;

    // Stage 3: Motion-aware inpainting router + VRAM tuner.
    let mut probe_a = FrameBuffer::new(160, 90);
    let mut probe_b = FrameBuffer::new(160, 90);
    probe_a.render_storyboard_frame_into(&board, 0, 0.4, 1);
    probe_b.render_storyboard_frame_into(&board, 1, 0.6, 1);
    let motion_decision = route_segment(
        &[probe_a.rgb.as_slice(), probe_b.rgb.as_slice()],
        160,
        90,
        true,
        None,
        &MotionConfig::default(),
    );
    let asr_plan = VramTuner::default().resolve_initial_plan(
        &GpuSnapshot {
            cuda_available: true,
            device_name: "RTX 4060 Laptop".to_string(),
            total_vram_gb: 8.0,
            free_vram_gb: 6.4,
        },
        "vi",
    );

    // Stage 4: Native Rust stereo PCM WAV ducking + EBU R128 filtergraph.
    let segments = [
        SpeechSegment {
            start_sec: 0.20,
            end_sec: (duration_sec * 0.45).max(0.4),
        },
        SpeechSegment {
            start_sec: (duration_sec * 0.55).min(duration_sec),
            end_sec: (duration_sec * 0.92).min(duration_sec),
        },
    ];
    let (bgm, voice) = synthesize_demo_tracks(duration_sec, sample_rate, &segments);
    let duck_cfg = DuckingConfig::default();
    let (mixed, audio_metrics) = mix_ducked_stereo(&bgm, &voice, sample_rate, &segments, &duck_cfg);
    let wav_path = out_dir.join("vidloom_demo_9x16.wav");
    write_wav_stereo_i16(&wav_path, &mixed, sample_rate)?;
    let fg_path = out_dir.join("ebu_r128_filtergraph.txt");
    fs::write(&fg_path, build_ebu_r128_filtergraph(&segments, &duck_cfg))?;

    // Stage 5: Multi-track keyframed CapCut/JianYing draft bundle.
    let draft = compile_capcut_draft(&board, "vidloom_demo_9x16.mp4", "vidloom_demo_9x16.wav");
    let draft_content = out_dir.join("draft_content.json");
    let draft_meta = out_dir.join("draft_meta_info.json");
    fs::write(&draft_content, draft.draft_content_json)?;
    fs::write(&draft_meta, draft.draft_meta_json)?;

    // Stage 6: Cover thumbnail + multi-threaded RGB24 pipe render into FFmpeg.
    let cover_ppm = out_dir.join("cover_9x16.ppm");
    let cover_png = out_dir.join("cover_9x16.png");
    let mut cover_fb = FrameBuffer::new(width, height);
    cover_fb.render_storyboard_frame_into(&board, total_frames / 6, 0.85, threads);
    cover_fb.write_ppm(&cover_ppm)?;

    let mp4_path = out_dir.join("vidloom_demo_9x16.mp4");
    let encode_cfg = EncodeConfig {
        width,
        height,
        fps: board.fps,
        codec: CodecBackend::Libx264,
        crf: 22,
        ffmpeg_bin: "ffmpeg".to_string(),
    };
    let encode_report = if dry_run {
        None
    } else {
        convert_ppm_to_png(&encode_cfg.ffmpeg_bin, &cover_ppm, &cover_png)?;
        let report = render_frames_into_pipe(
            &encode_cfg,
            total_frames,
            Some(&wav_path),
            None,
            &mp4_path,
            |idx, fb| {
                let t = idx as f64 / board.fps as f64;
                let rms = if segments.iter().any(|s| t >= s.start_sec && t <= s.end_sec) {
                    0.88
                } else {
                    0.30
                };
                fb.render_storyboard_frame_into(&board, idx, rms, threads);
            },
        )?;
        Some(report)
    };

    let stages = vec![
        StageReport {
            name: "autoclip_slicer",
            status: "ok",
            detail: format!(
                "{} highlight(s) -> {}",
                clips.len(),
                chapters_path.display()
            ),
        },
        StageReport {
            name: "storyboard_localize",
            status: "ok",
            detail: format!(
                "{} scenes, {} karaoke cues -> {} & {}",
                board.scenes.len(),
                global_caps.len(),
                ass_path.display(),
                srt_path.display()
            ),
        },
        StageReport {
            name: "motion_and_vram",
            status: "ok",
            detail: format!(
                "{:?} | vram batch={} {:?}",
                motion_decision.algorithm, asr_plan.batch_size, asr_plan.compute_type
            ),
        },
        StageReport {
            name: "audio_dsp",
            status: "ok",
            detail: format!(
                "peak={:.2} dBFS rms={:.2} dBFS -> {}",
                audio_metrics.peak_dbfs,
                audio_metrics.rms_dbfs,
                wav_path.display()
            ),
        },
        StageReport {
            name: "capcut_draft",
            status: "ok",
            detail: format!(
                "wrote {} & {}",
                draft_content.display(),
                draft_meta.display()
            ),
        },
        StageReport {
            name: "compositor_pipe",
            status: if dry_run { "dry-run" } else { "ok" },
            detail: match &encode_report {
                Some(r) => format!(
                    "{} frames ({} threads) in {:.1} ms ({:.2} FPS) -> {}",
                    r.frames_encoded,
                    threads,
                    r.elapsed_ms,
                    r.fps_achieved,
                    mp4_path.display()
                ),
                None => format!(
                    "skipped encoding (dry-run); cover={} target={}",
                    cover_ppm.display(),
                    mp4_path.display()
                ),
            },
        },
    ];

    Ok(PipelineSummary {
        stages,
        motion_decision,
        asr_plan,
        audio_metrics,
        encode_report,
    })
}
