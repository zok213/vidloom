//! CLI entrypoint for `vidloom`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

static STAGE_COUNTER: AtomicU64 = AtomicU64::new(0);

use vidloom::pipeline::default_threads;
use vidloom::{
    AspectRatio, AutoClipOptions, ClipConfig, CodecBackend, DuckingConfig, FitMode, GpuSnapshot,
    MotionConfig, SilenceConfig, SpeechSegment, VramTuner, build_ebu_r128_filtergraph,
    build_jumpcut_filtergraph, compile_capcut_draft, detect_silence, export_agent_skill_schema,
    extract_highlights, format_chapters, format_silence_report_json, load_storyboard_csv,
    parse_srt, probe_media, read_wav_pcm_mono, render_karaoke_ass, render_srt, route_segment,
    run_auto_clip_pipeline, run_benchmark, run_csv_render_pipeline, run_demo_pipeline,
};

fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Escape control characters in a user-supplied value so it cannot manipulate
/// terminal output when embedded in an error message. Printable characters are
/// kept verbatim (including quotes), while control chars use `escape_default`.
fn sanitize_for_stderr(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_control() {
                c.escape_default().to_string()
            } else {
                c.to_string()
            }
        })
        .collect()
}

/// Parse an optional `--flag value` (or `--flag=value`) argument.
///
/// Returns `Ok(None)` when the flag is absent, `Ok(Some(value))` when present
/// with a value, and `Err` when the flag is present but has no following value
/// (e.g. it is the last argument, or immediately followed by another flag).
fn parse_optional_flag_value(args: &[String], flag: &str) -> Result<Option<String>, String> {
    if let Some(idx) = args.iter().position(|a| a == flag) {
        if idx + 1 >= args.len() {
            return Err(format!("missing value for {}", flag));
        }
        let next = &args[idx + 1];
        if next.starts_with("--") {
            return Err(format!("missing value for {}", flag));
        }
        return Ok(Some(next.clone()));
    }
    for a in args {
        if let Some(rest) = a.strip_prefix(&format!("{flag}=")) {
            return Ok(Some(rest.to_string()));
        }
    }
    Ok(None)
}

/// Write both payloads to unique temporary staging files in `out_dir`, then
/// rename them to their final names only after both writes succeed. Cleans up
/// any temp files on error.
fn stage_and_publish_trim_outputs(
    out_dir: &std::path::Path,
    report_json: &str,
    filtergraph: &str,
) -> Result<(), String> {
    let pid = std::process::id();
    let counter = STAGE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let report_tmp = out_dir.join(format!("silence_report.json.tmp.{pid}.{counter}"));
    let fg_tmp = out_dir.join(format!("jumpcut_filtergraph.txt.tmp.{pid}.{counter}"));
    let report_final = out_dir.join("silence_report.json");
    let fg_final = out_dir.join("jumpcut_filtergraph.txt");

    if let Err(err) = fs::write(&report_tmp, report_json) {
        let _ = fs::remove_file(&report_tmp);
        return Err(format!("cannot write {}: {err}", report_tmp.display()));
    }
    if let Err(err) = fs::write(&fg_tmp, filtergraph) {
        let _ = fs::remove_file(&report_tmp);
        let _ = fs::remove_file(&fg_tmp);
        return Err(format!("cannot write {}: {err}", fg_tmp.display()));
    }
    if let Err(err) = fs::rename(&report_tmp, &report_final) {
        let _ = fs::remove_file(&report_tmp);
        let _ = fs::remove_file(&fg_tmp);
        return Err(format!("cannot rename {}: {err}", report_final.display()));
    }
    if let Err(err) = fs::rename(&fg_tmp, &fg_final) {
        let _ = fs::remove_file(&fg_tmp);
        return Err(format!("cannot rename {}: {err}", fg_final.display()));
    }
    Ok(())
}

fn print_usage() {
    println!(
        "vidloom v0.4.0 — Browser-free multi-threaded Rust video automation engine\n\
         Usage:\n\
           vidloom probe --input <video.mp4>\n\
           vidloom trim-silence --input <audio.wav> --out <dir> [--threshold-db -35] [--min-silence 0.4] [--pad 0.08]\n\
           vidloom auto-clip --input <video.mp4> --srt <path> --out <dir> [--ratio 9:16] [--blur-pad] [--max-clips 3] [--jobs N] [--nvenc] [--dry-run]\n\
           vidloom render --csv <path> --out <dir> [--blur-pad] [--jobs N] [--nvenc] [--dry-run]\n\
           vidloom demo --out <dir> [--frames-per-scene 30] [--fps 30] [--threads N] [--dry-run]\n\
           vidloom bench [--frames 60] [--width 1080] [--height 1920] [--threads N]\n\
           vidloom clip --srt <path> [--out <dir>]\n\
           vidloom plan --csv <path> --out <dir>\n\
           vidloom route-demo\n\
           vidloom schema"
    );
}

fn cmd_demo(args: &[String]) -> ExitCode {
    let out_dir = PathBuf::from(parse_flag_value(args, "--out").unwrap_or_else(|| "out".into()));
    let frames_per_scene = parse_flag_value(args, "--frames-per-scene")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(30);
    let fps = parse_flag_value(args, "--fps")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(30);
    let threads = parse_flag_value(args, "--threads")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(default_threads);
    let dry_run = has_flag(args, "--dry-run");

    match run_demo_pipeline(&out_dir, frames_per_scene, fps, threads, dry_run) {
        Ok(summary) => {
            for stage in summary.stages {
                println!("[{}] ({}) {}", stage.name, stage.status, stage.detail);
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: demo pipeline failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let frames = parse_flag_value(args, "--frames")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(60);
    let width = parse_flag_value(args, "--width")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1080);
    let height = parse_flag_value(args, "--height")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1920);
    let threads = parse_flag_value(args, "--threads")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(default_threads);

    let single = run_benchmark(width, height, frames, 1);
    let multi = run_benchmark(width, height, frames, threads);
    let buf_mib = multi.buffer_bytes as f64 / (1024.0 * 1024.0);
    let speedup = if single.fps > 0.0 {
        multi.fps / single.fps
    } else {
        1.0
    };
    println!(
        "[bench] 1t: {}x{} | {} frames in {:.1} ms | {:.2} FPS | buf={:.2} MiB zero-alloc",
        single.width, single.height, single.frames, single.elapsed_ms, single.fps, buf_mib
    );
    println!(
        "[bench] {}t: {}x{} | {} frames in {:.1} ms | {:.2} FPS ({:.2}x) | luma_std={:.2}",
        multi.threads,
        multi.width,
        multi.height,
        multi.frames,
        multi.elapsed_ms,
        multi.fps,
        speedup,
        multi.sample_luma_std
    );
    ExitCode::SUCCESS
}

fn parse_positive_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    match parse_optional_flag_value(args, flag)? {
        None => Ok(default),
        Some(raw) => {
            let v = raw.parse::<usize>().map_err(|_| {
                format!(
                    "invalid {flag} '{}': expected positive integer",
                    sanitize_for_stderr(&raw)
                )
            })?;
            if v == 0 {
                return Err(format!(
                    "invalid {flag} '{}': must be >= 1",
                    sanitize_for_stderr(&raw)
                ));
            }
            Ok(v)
        }
    }
}

fn cmd_clip(args: &[String]) -> ExitCode {
    let Some(srt_raw) = parse_flag_value(args, "--srt") else {
        eprintln!("error: --srt <path> is required");
        return ExitCode::FAILURE;
    };
    let content = match fs::read_to_string(&srt_raw) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: cannot read SRT: {err}");
            return ExitCode::FAILURE;
        }
    };
    let cues = match parse_srt(&content) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let clips = extract_highlights(&cues, &ClipConfig::default());
    let chapters = format_chapters(&clips);
    println!("{chapters}");
    if let Some(out) = parse_flag_value(args, "--out") {
        let out_dir = PathBuf::from(out);
        if let Err(err) = fs::create_dir_all(&out_dir) {
            eprintln!("error: cannot create output dir: {err}");
            return ExitCode::FAILURE;
        }
        let chapters_path = out_dir.join("chapters.txt");
        if let Err(err) = fs::write(&chapters_path, format!("{chapters}\n")) {
            eprintln!("error: cannot write {}: {err}", chapters_path.display());
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

fn cmd_plan(args: &[String]) -> ExitCode {
    let Some(csv_raw) = parse_flag_value(args, "--csv") else {
        eprintln!("error: --csv <path> is required");
        return ExitCode::FAILURE;
    };
    let out_dir = PathBuf::from(parse_flag_value(args, "--out").unwrap_or_else(|| "out".into()));
    let board = match load_storyboard_csv(&PathBuf::from(&csv_raw), &[]) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("error: cannot create output dir: {err}");
        return ExitCode::FAILURE;
    }

    let caps = board.global_captions();
    let ass_path = out_dir.join("karaoke.ass");
    let srt_path = out_dir.join("captions.srt");
    let draft = compile_capcut_draft(&board, "output.mp4", "audio.wav");
    let fg = build_ebu_r128_filtergraph(
        &[SpeechSegment {
            start_sec: 1.0,
            end_sec: 4.0,
        }],
        &DuckingConfig::default(),
    );

    let files = [
        (
            ass_path.clone(),
            render_karaoke_ass(&board.title, board.ratio, [185, 28, 28], &caps),
        ),
        (srt_path.clone(), render_srt(&caps)),
        (out_dir.join("draft_content.json"), draft.draft_content_json),
        (out_dir.join("draft_meta_info.json"), draft.draft_meta_json),
        (out_dir.join("ebu_r128_filtergraph.txt"), fg),
    ];
    for (path, content) in files {
        if let Err(err) = fs::write(&path, content) {
            eprintln!("error: cannot write {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    }
    println!(
        "[plan] {} scenes -> {} | {} | draft_content.json",
        board.scenes.len(),
        ass_path.display(),
        srt_path.display()
    );
    ExitCode::SUCCESS
}

fn cmd_route_demo() -> ExitCode {
    let w = 32;
    let h = 32;
    let n = w * h * 3;
    let cfg = MotionConfig::default();

    let static_a = vec![100_u8; n];
    let static_b = vec![102_u8; n];
    let jitter_a = vec![20_u8; n];
    let jitter_b = vec![220_u8; n];
    let anime: Vec<u8> = (0..n)
        .map(|i| match i % 3 {
            0 => 240,
            1 => 40,
            _ => 40,
        })
        .collect();

    println!(
        "[route] live_static -> {:?}",
        route_segment(&[&static_a, &static_b], w, h, true, None, &cfg).algorithm
    );
    println!(
        "[route] high_jitter -> {:?}",
        route_segment(&[&jitter_a, &jitter_b], w, h, true, None, &cfg).algorithm
    );
    println!(
        "[route] flat_anime  -> {:?}",
        route_segment(&[&anime, &anime], w, h, true, None, &cfg).algorithm
    );

    let tuner = VramTuner::default();
    let mut plan = tuner.resolve_initial_plan(
        &GpuSnapshot {
            cuda_available: true,
            device_name: "RTX 4060".into(),
            total_vram_gb: 8.0,
            free_vram_gb: 6.5,
        },
        "vi",
    );
    println!(
        "[vram] initial: batch={} {:?} {:?}",
        plan.batch_size, plan.compute_type, plan.device
    );
    for step in 1..=6 {
        plan = tuner.adapt_on_oom(&plan);
        println!(
            "[vram] oom #{step}: batch={} {:?} {:?} ({})",
            plan.batch_size, plan.compute_type, plan.device, plan.reason
        );
    }
    ExitCode::SUCCESS
}

fn cmd_probe(args: &[String]) -> ExitCode {
    let Some(input) = parse_flag_value(args, "--input") else {
        eprintln!("error: --input <video.mp4> is required");
        return ExitCode::FAILURE;
    };
    match probe_media("ffprobe", &PathBuf::from(&input)) {
        Ok(info) => {
            println!(
                "[probe] {}x{} | {:.2} fps | {:.2}s | codec={} | audio={}",
                info.width,
                info.height,
                info.fps,
                info.duration_sec,
                info.video_codec,
                info.has_audio
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn parse_ratio_flag(args: &[String]) -> Result<AspectRatio, String> {
    match parse_optional_flag_value(args, "--ratio")? {
        None => Ok(AspectRatio::Vertical9x16),
        Some(raw) => AspectRatio::parse(&raw)
            .map_err(|err| format!("invalid --ratio '{}': {err}", sanitize_for_stderr(&raw))),
    }
}

fn parse_silence_config(args: &[String]) -> Result<SilenceConfig, String> {
    let mut cfg = SilenceConfig::default();
    if let Some(raw) = parse_optional_flag_value(args, "--threshold-db")? {
        let v = raw.parse::<f32>().map_err(|_| {
            format!(
                "invalid --threshold-db '{}': expected finite number",
                sanitize_for_stderr(&raw)
            )
        })?;
        if !v.is_finite() {
            return Err(format!(
                "invalid --threshold-db '{}': must be finite",
                sanitize_for_stderr(&raw)
            ));
        }
        cfg.threshold_db = v;
    }
    if let Some(raw) = parse_optional_flag_value(args, "--min-silence")? {
        let v = raw.parse::<f64>().map_err(|_| {
            format!(
                "invalid --min-silence '{}': expected finite number >= 0",
                sanitize_for_stderr(&raw)
            )
        })?;
        if !v.is_finite() || v < 0.0 {
            return Err(format!(
                "invalid --min-silence '{}': must be finite and >= 0",
                sanitize_for_stderr(&raw)
            ));
        }
        cfg.min_silence_sec = v;
    }
    if let Some(raw) = parse_optional_flag_value(args, "--pad")? {
        let v = raw.parse::<f64>().map_err(|_| {
            format!(
                "invalid --pad '{}': expected finite number >= 0",
                sanitize_for_stderr(&raw)
            )
        })?;
        if !v.is_finite() || v < 0.0 {
            return Err(format!(
                "invalid --pad '{}': must be finite and >= 0",
                sanitize_for_stderr(&raw)
            ));
        }
        cfg.pad_sec = v;
    }
    Ok(cfg)
}

fn cmd_auto_clip(args: &[String]) -> ExitCode {
    let Some(input) = parse_flag_value(args, "--input") else {
        eprintln!("error: --input <video.mp4> is required");
        return ExitCode::FAILURE;
    };
    let Some(srt) = parse_flag_value(args, "--srt") else {
        eprintln!("error: --srt <path> is required");
        return ExitCode::FAILURE;
    };
    let out_dir = PathBuf::from(parse_flag_value(args, "--out").unwrap_or_else(|| "out".into()));
    let ratio = match parse_ratio_flag(args) {
        Ok(r) => r,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let fit = if has_flag(args, "--blur-pad") {
        FitMode::BlurPad
    } else {
        FitMode::CenterCrop
    };
    let max_clips = match parse_positive_usize_flag(args, "--max-clips", 3) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let codec = if has_flag(args, "--nvenc") {
        CodecBackend::H264Nvenc
    } else {
        CodecBackend::Libx264
    };
    let jobs = match parse_positive_usize_flag(args, "--jobs", 1) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let dry_run = has_flag(args, "--dry-run");
    let opts = AutoClipOptions {
        ratio,
        fit,
        max_clips,
        codec,
        jobs,
        dry_run,
        ..AutoClipOptions::default()
    };

    match run_auto_clip_pipeline(&PathBuf::from(input), &PathBuf::from(srt), &out_dir, &opts) {
        Ok(summary) => {
            println!(
                "[auto-clip] {} clip(s) (jobs={}, dry_run={}) | manifest={} | draft={}",
                summary.clip_count,
                jobs.clamp(1, 16),
                summary.dry_run,
                summary.manifest_path.display(),
                summary.draft_path.display(),
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: auto-clip failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_render(args: &[String]) -> ExitCode {
    let Some(csv_raw) = parse_flag_value(args, "--csv") else {
        eprintln!("error: --csv <path> is required");
        return ExitCode::FAILURE;
    };
    let out_dir = PathBuf::from(parse_flag_value(args, "--out").unwrap_or_else(|| "out".into()));
    let fit = if has_flag(args, "--blur-pad") {
        FitMode::BlurPad
    } else {
        FitMode::CenterCrop
    };
    let codec = if has_flag(args, "--nvenc") {
        CodecBackend::H264Nvenc
    } else {
        CodecBackend::Libx264
    };
    let jobs = match parse_positive_usize_flag(args, "--jobs", 1) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let dry_run = has_flag(args, "--dry-run");
    match run_csv_render_pipeline(
        &PathBuf::from(csv_raw),
        &out_dir,
        fit,
        codec,
        "ffmpeg",
        jobs,
        dry_run,
    ) {
        Ok(summary) => {
            println!(
                "[render] {} clip(s) (jobs={}, dry_run={}) | manifest={} | draft={}",
                summary.clip_count,
                jobs.clamp(1, 16),
                summary.dry_run,
                summary.manifest_path.display(),
                summary.draft_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: render failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_trim_silence(args: &[String]) -> ExitCode {
    let Some(input) = parse_flag_value(args, "--input") else {
        eprintln!("error: --input <audio.wav> is required");
        return ExitCode::FAILURE;
    };
    let out_dir = PathBuf::from(parse_flag_value(args, "--out").unwrap_or_else(|| "out".into()));
    let cfg = match parse_silence_config(args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    let wav = match read_wav_pcm_mono(&PathBuf::from(&input)) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("error: cannot read WAV: {err}");
            return ExitCode::FAILURE;
        }
    };
    let report = detect_silence(&wav.mono, wav.sample_rate, &cfg);
    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("error: cannot create output dir: {err}");
        return ExitCode::FAILURE;
    }
    let report_path = out_dir.join("silence_report.json");
    let report_json = format_silence_report_json(&report);
    let filtergraph = build_jumpcut_filtergraph(&report.keep_segments);
    if let Err(err) = stage_and_publish_trim_outputs(&out_dir, &report_json, &filtergraph) {
        eprintln!("error: cannot write outputs: {err}");
        return ExitCode::FAILURE;
    }
    println!(
        "[trim-silence] total={:.2}s kept={:.2}s removed={:.2}s ({} spans -> {} keep) | {}",
        report.total_duration_sec,
        report.kept_duration_sec,
        report.removed_duration_sec,
        report.silence_spans.len(),
        report.keep_segments.len(),
        report_path.display()
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("probe") => cmd_probe(&args[1..]),
        Some("trim-silence") => cmd_trim_silence(&args[1..]),
        Some("auto-clip") => cmd_auto_clip(&args[1..]),
        Some("render") => cmd_render(&args[1..]),
        Some("demo") => cmd_demo(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("clip") => cmd_clip(&args[1..]),
        Some("plan") => cmd_plan(&args[1..]),
        Some("route-demo") => cmd_route_demo(),
        Some("schema") => {
            print!("{}", export_agent_skill_schema());
            ExitCode::SUCCESS
        }
        _ => {
            print_usage();
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parse_ratio_flag_accepts_default_and_valid() {
        assert_eq!(parse_ratio_flag(&[]), Ok(AspectRatio::Vertical9x16));
        assert_eq!(
            parse_ratio_flag(&s(&["--ratio", "16:9"])),
            Ok(AspectRatio::Landscape16x9)
        );
    }

    #[test]
    fn parse_ratio_flag_rejects_invalid() {
        let err = parse_ratio_flag(&s(&["--ratio", "21:9"])).unwrap_err();
        assert!(err.contains("21:9"));
    }

    #[test]
    fn parse_ratio_flag_trailing_returns_err() {
        assert_eq!(
            parse_ratio_flag(&s(&["--ratio"])),
            Err("missing value for --ratio".to_string())
        );
    }

    #[test]
    fn parse_silence_config_accepts_valid_values() {
        let cfg = parse_silence_config(&s(&[
            "--threshold-db",
            "-42.5",
            "--min-silence",
            "0.25",
            "--pad",
            "0",
        ]))
        .unwrap();
        assert!((cfg.threshold_db + 42.5).abs() < 1e-6);
        assert!((cfg.min_silence_sec - 0.25).abs() < 1e-9);
        assert_eq!(cfg.pad_sec, 0.0);
    }

    #[test]
    fn parse_silence_config_rejects_bad_values() {
        assert!(parse_silence_config(&s(&["--threshold-db", "abc"])).is_err());
        assert!(parse_silence_config(&s(&["--threshold-db", "NaN"])).is_err());
        assert!(parse_silence_config(&s(&["--threshold-db", "inf"])).is_err());
        assert!(parse_silence_config(&s(&["--min-silence", "-0.1"])).is_err());
        assert!(parse_silence_config(&s(&["--min-silence", "NaN"])).is_err());
        assert!(parse_silence_config(&s(&["--pad", "-1"])).is_err());
        assert!(parse_silence_config(&s(&["--pad", "inf"])).is_err());
    }

    #[test]
    fn parse_optional_flag_trailing_all_flags() {
        for flag in ["--ratio", "--threshold-db", "--min-silence", "--pad"] {
            let args = s(&[flag]);
            let is_err = match flag {
                "--ratio" => parse_ratio_flag(&args).is_err(),
                _ => parse_silence_config(&args).is_err(),
            };
            assert!(is_err, "{flag} should error when trailing");
        }
    }

    #[test]
    fn sanitize_escapes_control_chars() {
        let raw = "\x1b[31mbad\n";
        let msg = format!("invalid --ratio '{}': x", sanitize_for_stderr(raw));
        assert!(!msg.contains('\x1b'));
        assert!(!msg.contains('\n'));
        assert!(msg.contains("\\u{1b}"));
        assert!(msg.contains("\\n"));
        // ensure normal chars readable
        let clean = sanitize_for_stderr("abc123");
        assert_eq!(clean, "abc123");
    }

    #[test]
    fn stage_and_publish_writes_both_files() {
        let dir = std::env::temp_dir().join(format!(
            "vidloom_stage_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        stage_and_publish_trim_outputs(&dir, "report", "graph").unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join("silence_report.json")).unwrap(),
            "report"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("jumpcut_filtergraph.txt")).unwrap(),
            "graph"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_and_publish_cleans_up_on_failure() {
        // make out_dir a file to force write failure
        let path = std::env::temp_dir().join(format!(
            "vidloom_bad_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, "x").unwrap();
        let res = stage_and_publish_trim_outputs(&path, "report", "graph");
        assert!(res.is_err());
        // no temp leftovers
        let leftovers: Vec<_> = std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("silence_report.json.tmp.")
            })
            .collect();
        assert!(leftovers.is_empty());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_positive_usize_flag_validates_strictly() {
        assert_eq!(parse_positive_usize_flag(&[], "--jobs", 2), Ok(2));
        assert_eq!(
            parse_positive_usize_flag(&s(&["--jobs", "4"]), "--jobs", 1),
            Ok(4)
        );
        assert_eq!(
            parse_positive_usize_flag(&s(&["--jobs=3"]), "--jobs", 1),
            Ok(3)
        );
        assert!(parse_positive_usize_flag(&s(&["--jobs", "0"]), "--jobs", 1).is_err());
        assert!(parse_positive_usize_flag(&s(&["--jobs", "abc"]), "--jobs", 1).is_err());
        assert!(parse_positive_usize_flag(&s(&["--max-clips", "0"]), "--max-clips", 3).is_err());
    }
}
