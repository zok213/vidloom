//! Real video-to-video FFmpeg transcoding, blur-pad framing, auto-clipping, and CSV batch rendering.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::clipper::{ClipConfig, extract_highlights, format_chapters, parse_srt};
use crate::draft::compile_capcut_draft;
use crate::localize::{PacingConfig, render_karaoke_ass, segment_and_align};
use crate::pipe_encoder::CodecBackend;
use crate::storyboard::{AspectRatio, SceneSpec, Storyboard, TransitionKind, load_storyboard_csv};

/// Aspect-ratio reframing mode applied to source footage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    /// Fill target canvas by scaling up and center-cropping overflow.
    CenterCrop,
    /// Preserve full source frame over a blurred background matching target dimensions.
    BlurPad,
}

/// Specification for a single real FFmpeg transcode/slice job.
#[derive(Debug, Clone)]
pub struct TranscodeJob {
    /// Source video path.
    pub input: PathBuf,
    /// Output MP4 path.
    pub output: PathBuf,
    /// Trim start timestamp in seconds.
    pub start_sec: f64,
    /// Trim end timestamp in seconds.
    pub end_sec: f64,
    /// Target output aspect ratio.
    pub ratio: AspectRatio,
    /// Reframing strategy (`CenterCrop` or `BlurPad`).
    pub fit: FitMode,
    /// Optional ASS subtitle file to burn in via `libass`.
    pub ass_path: Option<PathBuf>,
    /// Video encoder backend.
    pub codec: CodecBackend,
    /// Constant rate factor / quality target.
    pub crf: u8,
    /// Apply `-14 LUFS` loudness normalization when audio exists.
    pub loudnorm: bool,
}

/// Options controlling end-to-end SRT-driven [`run_auto_clip_pipeline`].
#[derive(Debug, Clone)]
pub struct AutoClipOptions {
    /// Target output aspect ratio.
    pub ratio: AspectRatio,
    /// Framing strategy (`CenterCrop` or `BlurPad`).
    pub fit: FitMode,
    /// Maximum highlight clips to slice.
    pub max_clips: usize,
    /// Encoder backend (`Libx264` or `H264Nvenc`).
    pub codec: CodecBackend,
    /// Video quality target (CRF / CQ).
    pub crf: u8,
    /// FFmpeg executable name or path.
    pub ffmpeg_bin: String,
    /// Number of parallel FFmpeg worker threads (`1..=16`).
    pub jobs: usize,
    /// Emit manifests/ASS and print commands without running FFmpeg.
    pub dry_run: bool,
}

impl Default for AutoClipOptions {
    fn default() -> Self {
        Self {
            ratio: AspectRatio::Vertical9x16,
            fit: FitMode::BlurPad,
            max_clips: 3,
            codec: CodecBackend::Libx264,
            crf: 22,
            ffmpeg_bin: "ffmpeg".to_string(),
            jobs: 1,
            dry_run: false,
        }
    }
}

/// Summary of an auto-clip or batch render execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchRenderSummary {
    /// Total clips planned or rendered.
    pub clip_count: usize,
    /// Paths to generated MP4 targets.
    pub outputs: Vec<PathBuf>,
    /// Path to compiled CapCut draft JSON.
    pub draft_path: PathBuf,
    /// Path to structured `manifest.json` report.
    pub manifest_path: PathBuf,
    /// Whether FFmpeg execution was skipped (`--dry-run`).
    pub dry_run: bool,
}

struct ManifestEntry {
    id: String,
    start_sec: f64,
    end_sec: f64,
    output_mp4: PathBuf,
    ass_path: PathBuf,
}

fn json_escape_str(input: &str) -> String {
    input
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn write_batch_manifest(
    out_dir: &Path,
    draft_path: &Path,
    dry_run: bool,
    jobs: usize,
    entries: &[ManifestEntry],
) -> io::Result<PathBuf> {
    let items = entries
        .iter()
        .map(|e| {
            let dur = (e.end_sec - e.start_sec).max(0.0);
            format!(
                "    {{\n\
                 \"id\": \"{}\",\n\
                 \"start_sec\": {:.3},\n\
                 \"end_sec\": {:.3},\n\
                 \"duration_sec\": {:.3},\n\
                 \"output_mp4\": \"{}\",\n\
                 \"ass_path\": \"{}\"\n\
                 }}",
                json_escape_str(&e.id),
                e.start_sec,
                e.end_sec,
                dur,
                json_escape_str(&e.output_mp4.to_string_lossy()),
                json_escape_str(&e.ass_path.to_string_lossy()),
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");
    let json = format!(
        "{{\n\
         \"generator\": \"vidloom\",\n\
         \"version\": \"0.4.0\",\n\
         \"dry_run\": {dry_run},\n\
         \"jobs\": {jobs},\n\
         \"clip_count\": {},\n\
         \"draft_path\": \"{}\",\n\
         \"clips\": [\n{items}\n  ]\n}}\n",
        entries.len(),
        json_escape_str(&draft_path.to_string_lossy()),
    );
    let path = out_dir.join("manifest.json");
    fs::write(&path, json)?;
    Ok(path)
}

fn execute_jobs_parallel(
    ffmpeg_bin: &str,
    jobs: &[TranscodeJob],
    workers: usize,
) -> io::Result<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    let w = workers.clamp(1, 16).min(jobs.len());
    if w == 1 {
        for job in jobs {
            let args = build_transcode_args(job);
            run_ffmpeg_args(ffmpeg_bin, &args)?;
        }
        return Ok(());
    }

    let chunk_size = jobs.len().div_ceil(w);
    let results: Vec<io::Result<()>> = std::thread::scope(|s| {
        let handles: Vec<_> = jobs
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    for job in chunk {
                        let args = build_transcode_args(job);
                        run_ffmpeg_args(ffmpeg_bin, &args)?;
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(io::Error::other("FFmpeg worker thread panicked")))
            })
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}

/// Escape filesystem path characters for FFmpeg's `libass` `ass=` filter argument.
pub fn escape_ass_path(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "/")
        .replace(':', r"\:")
        .replace('\'', r"\'")
        .replace(',', r"\,")
        .replace('[', r"\[")
        .replace(']', r"\]")
}

/// Build the video filter string (or complex filtergraph for `BlurPad`).
pub fn build_video_filter(ratio: AspectRatio, fit: FitMode, ass_path: Option<&Path>) -> String {
    let (w, h) = ratio.resolution();
    let core = match fit {
        FitMode::CenterCrop => {
            format!("scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1")
        }
        FitMode::BlurPad => format!(
            "split[bg][fg];\
             [bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=20:5[b];\
             [fg]scale={w}:{h}:force_original_aspect_ratio=decrease[f];\
             [b][f]overlay=(W-w)/2:(H-h)/2,setsar=1"
        ),
    };
    match ass_path {
        Some(p) => format!("{core},ass='{}'", escape_ass_path(p)),
        None => core,
    }
}

/// Build the complete FFmpeg argv list for a [`TranscodeJob`].
pub fn build_transcode_args(job: &TranscodeJob) -> Vec<String> {
    let vf = build_video_filter(job.ratio, job.fit, job.ass_path.as_deref());
    let mut args = vec![
        "-y".to_string(),
        "-ss".to_string(),
        format!("{:.3}", job.start_sec.max(0.0)),
        "-to".to_string(),
        format!("{:.3}", job.end_sec.max(job.start_sec + 0.1)),
        "-i".to_string(),
        job.input.to_string_lossy().to_string(),
        "-vf".to_string(),
        vf,
    ];
    if job.loudnorm {
        args.push("-af".to_string());
        args.push("loudnorm=I=-14:TP=-1.5:LRA=11".to_string());
    }
    args.push("-c:v".to_string());
    args.push(job.codec.ffmpeg_name().to_string());
    match job.codec {
        CodecBackend::Libx264 => {
            args.push("-preset".to_string());
            args.push("veryfast".to_string());
            args.push("-crf".to_string());
            args.push(job.crf.to_string());
        }
        CodecBackend::H264Nvenc => {
            args.push("-preset".to_string());
            args.push("p4".to_string());
            args.push("-cq".to_string());
            args.push(job.crf.to_string());
        }
    }
    args.extend([
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
        "-c:a".to_string(),
        "aac".to_string(),
        "-b:a".to_string(),
        "128k".to_string(),
        "-movflags".to_string(),
        "+faststart".to_string(),
        job.output.to_string_lossy().to_string(),
    ]);
    args
}

/// Execute FFmpeg with explicit argv list (no shell interpolation).
pub fn run_ffmpeg_args(ffmpeg_bin: &str, args: &[String]) -> io::Result<()> {
    let status = Command::new(ffmpeg_bin)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "FFmpeg exited with status {status}"
        )));
    }
    Ok(())
}

/// Slice ranked highlight clips from `input_video` using `srt_path`, burn karaoke ASS, and export CapCut draft.
pub fn run_auto_clip_pipeline(
    input_video: &Path,
    srt_path: &Path,
    out_dir: &Path,
    opts: &AutoClipOptions,
) -> io::Result<BatchRenderSummary> {
    fs::create_dir_all(out_dir)?;
    let srt_text = fs::read_to_string(srt_path)?;
    let cues = parse_srt(&srt_text).map_err(io::Error::other)?;
    let clip_cfg = ClipConfig {
        max_clips: opts.max_clips.max(1),
        ..ClipConfig::default()
    };
    let clips = extract_highlights(&cues, &clip_cfg);
    if clips.is_empty() {
        return Err(io::Error::other("No highlight clips extracted from SRT"));
    }

    fs::write(out_dir.join("chapters.txt"), format_chapters(&clips) + "\n")?;
    let pacing = PacingConfig::default();
    let mut scenes = Vec::with_capacity(clips.len());
    let mut outputs = Vec::with_capacity(clips.len());
    let mut pending_jobs = Vec::with_capacity(clips.len());
    let mut manifest_entries = Vec::with_capacity(clips.len());

    for clip in &clips {
        let mut caps = Vec::new();
        for cue in &clip.cues {
            let rel_s = (cue.start_sec - clip.start_sec).max(0.0);
            let rel_e = (cue.end_sec - clip.start_sec).max(rel_s + 0.1);
            caps.extend(segment_and_align(&cue.text, rel_s, rel_e, &pacing));
        }

        let ass_path = out_dir.join(format!("{}.ass", clip.id));
        let mp4_path = out_dir.join(format!("{}.mp4", clip.id));
        fs::write(
            &ass_path,
            render_karaoke_ass(&clip.hook_title, opts.ratio, [185, 28, 28], &caps),
        )?;

        let job = TranscodeJob {
            input: input_video.to_path_buf(),
            output: mp4_path.clone(),
            start_sec: clip.start_sec,
            end_sec: clip.end_sec,
            ratio: opts.ratio,
            fit: opts.fit,
            ass_path: Some(ass_path.clone()),
            codec: opts.codec,
            crf: opts.crf,
            loudnorm: true,
        };
        if !opts.dry_run {
            pending_jobs.push(job);
        }
        manifest_entries.push(ManifestEntry {
            id: clip.id.clone(),
            start_sec: clip.start_sec,
            end_sec: clip.end_sec,
            output_mp4: mp4_path.clone(),
            ass_path,
        });

        scenes.push(SceneSpec {
            id: clip.id.clone(),
            title: clip.hook_title.clone(),
            badge: "AUTO-CLIP".to_string(),
            narration: clip.hook_title.clone(),
            duration_sec: clip.duration_sec(),
            accent_rgb: [185, 28, 28],
            accent_hex: "#B91C1C".to_string(),
            bg_top: [12, 16, 22],
            bg_bottom: [30, 40, 56],
            transition: TransitionKind::Cut,
            captions: caps,
        });
        outputs.push(mp4_path);
    }

    let workers = opts.jobs.clamp(1, 16);
    if !opts.dry_run {
        execute_jobs_parallel(&opts.ffmpeg_bin, &pending_jobs, workers)?;
    }

    let board = Storyboard {
        title: "vidloom auto-clip".to_string(),
        ratio: opts.ratio,
        fps: 30,
        scenes,
    };
    let draft = compile_capcut_draft(&board, "clip_01.mp4", "source_audio.wav");
    let draft_path = out_dir.join("draft_content.json");
    fs::write(&draft_path, draft.draft_content_json)?;
    fs::write(out_dir.join("draft_meta_info.json"), draft.draft_meta_json)?;
    let manifest_path = write_batch_manifest(
        out_dir,
        &draft_path,
        opts.dry_run,
        workers,
        &manifest_entries,
    )?;

    Ok(BatchRenderSummary {
        clip_count: clips.len(),
        outputs,
        draft_path,
        manifest_path,
        dry_run: opts.dry_run,
    })
}

/// Batch-render a storyboard CSV referencing real `input_video` paths (or dry-run manifests).
pub fn run_csv_render_pipeline(
    csv_path: &Path,
    out_dir: &Path,
    fit: FitMode,
    codec: CodecBackend,
    ffmpeg_bin: &str,
    jobs: usize,
    dry_run: bool,
) -> io::Result<BatchRenderSummary> {
    fs::create_dir_all(out_dir)?;
    let board = load_storyboard_csv(csv_path, &[]).map_err(io::Error::other)?;
    let mut outputs = Vec::with_capacity(board.scenes.len());
    let mut pending_jobs = Vec::with_capacity(board.scenes.len());
    let mut manifest_entries = Vec::with_capacity(board.scenes.len());

    // Optional per-row source videos are resolved relative to CSV dir when present.
    let raw_csv = fs::read_to_string(csv_path)?;
    let mut lines = raw_csv.lines().filter(|l| !l.trim().is_empty());
    let headers: Vec<String> = lines
        .next()
        .unwrap_or("")
        .trim_start_matches('\u{feff}')
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let input_col = headers.iter().position(|h| h == "input_video");
    let row_inputs: Vec<String> = lines
        .map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            input_col
                .and_then(|i| cols.get(i))
                .map(|s| s.trim().to_string())
                .unwrap_or_default()
        })
        .collect();
    let csv_dir = csv_path.parent().unwrap_or_else(|| Path::new("."));

    let mut cursor = 0.0_f64;
    for (idx, scene) in board.scenes.iter().enumerate() {
        let ass_path = out_dir.join(format!("{}.ass", scene.id));
        let mp4_path = out_dir.join(format!("{}.mp4", scene.id));
        fs::write(
            &ass_path,
            render_karaoke_ass(&scene.title, board.ratio, scene.accent_rgb, &scene.captions),
        )?;

        let src_name = row_inputs.get(idx).map(String::as_str).unwrap_or("");
        let src_path = if src_name.is_empty() {
            csv_dir.join("input.mp4")
        } else {
            let p = PathBuf::from(src_name);
            if p.is_absolute() { p } else { csv_dir.join(p) }
        };

        let start_sec = cursor;
        let end_sec = cursor + scene.duration_sec;
        if !dry_run {
            pending_jobs.push(TranscodeJob {
                input: src_path,
                output: mp4_path.clone(),
                start_sec,
                end_sec,
                ratio: board.ratio,
                fit,
                ass_path: Some(ass_path.clone()),
                codec,
                crf: 22,
                loudnorm: true,
            });
        }
        manifest_entries.push(ManifestEntry {
            id: scene.id.clone(),
            start_sec,
            end_sec,
            output_mp4: mp4_path.clone(),
            ass_path,
        });
        cursor = end_sec;
        outputs.push(mp4_path);
    }

    let workers = jobs.clamp(1, 16);
    if !dry_run {
        execute_jobs_parallel(ffmpeg_bin, &pending_jobs, workers)?;
    }

    let draft = compile_capcut_draft(&board, "scene_01.mp4", "audio.wav");
    let draft_path = out_dir.join("draft_content.json");
    fs::write(&draft_path, draft.draft_content_json)?;
    fs::write(out_dir.join("draft_meta_info.json"), draft.draft_meta_json)?;
    let manifest_path =
        write_batch_manifest(out_dir, &draft_path, dry_run, workers, &manifest_entries)?;

    Ok(BatchRenderSummary {
        clip_count: board.scenes.len(),
        outputs,
        draft_path,
        manifest_path,
        dry_run,
    })
}
