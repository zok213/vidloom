//! `vidloom` — browser-free multi-threaded Rust video editing & localization engine.
//!
//! Unifies five core automated video-editing workflows in a single zero-dependency,
//! `#![forbid(unsafe_code)]` Rust crate:
//! 1. **Highlight Slicer (`clipper`)** — SRT parsing, salience scoring, pause-snapped clips.
//! 2. **Script-to-Storyboard (`storyboard`)** — multi-scene reels with transitions & aspect ratios.
//! 3. **Subtitle Localization (`localize`)** — glossary replacement, pacing checks & karaoke ASS.
//! 4. **Vision & VRAM Tuning (`motion`, `vram_tuner`)** — STTN/LaMa/ProPainter routing & OOM recovery.
//! 5. **CapCut/JianYing Draft & Agent Schema (`draft`)** — multi-track keyframed JSON + skill schema.
//! 6. **Multi-Threaded Compositor & Audio DSP (`compositor`, `audio_dsp`, `pipe_encoder`)** —
//!    keyframed motion graphics, karaoke word highlighting, EBU R128 ducking, and buffered FFmpeg piping.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod audio_dsp;
pub mod clipper;
pub mod compositor;
pub mod draft;
pub mod font;
pub mod localize;
pub mod motion;
pub mod pipe_encoder;
pub mod pipeline;
pub mod probe;
pub mod silence;
pub mod storyboard;
pub mod video_ops;
pub mod vram_tuner;

pub use audio_dsp::{
    AudioMetrics, DuckingConfig, SpeechSegment, build_ebu_r128_filtergraph, gain_at_time,
    mix_ducked_stereo, synthesize_demo_tracks, write_wav_stereo_i16,
};
pub use clipper::{
    ClipConfig, ClipProposal, TranscriptCue, extract_highlights, format_chapters, parse_srt,
};
pub use compositor::{Easing, FrameBuffer, Rect};
pub use draft::{DraftBundle, Keyframe, compile_capcut_draft, export_agent_skill_schema};
pub use localize::{
    GlossaryEntry, PacingConfig, TimedCaption, WordTiming, apply_glossary, render_karaoke_ass,
    render_srt, segment_and_align,
};
pub use motion::{InpaintAlgorithm, InpaintDecision, MotionConfig, MotionMetrics, route_segment};
pub use pipe_encoder::{
    CodecBackend, EncodeConfig, PipeRenderReport, build_pipe_args, convert_ppm_to_png,
    render_frames_into_pipe,
};
pub use pipeline::{
    BenchmarkReport, PipelineSummary, StageReport, run_benchmark, run_demo_pipeline,
};
pub use probe::{MediaInfo, parse_ffprobe_kv, probe_media};
pub use silence::{
    KeepSegment, SilenceConfig, SilenceReport, SilenceSpan, WavPcm, build_jumpcut_filtergraph,
    detect_silence, format_silence_report_json, read_wav_pcm_mono,
};
pub use storyboard::{
    AspectRatio, SceneSpec, Storyboard, TransitionKind, build_demo_storyboard, load_storyboard_csv,
    parse_hex_rgb, parse_timestamp,
};
pub use video_ops::{
    AutoClipOptions, BatchRenderSummary, FitMode, TranscodeJob, build_transcode_args,
    build_video_filter, escape_ass_path, run_auto_clip_pipeline, run_csv_render_pipeline,
};
pub use vram_tuner::{AsrPlan, ComputeType, Device, GpuSnapshot, VramTuner};
