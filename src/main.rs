//! CLI entrypoint for `vidloom`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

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
        let _ = fs::create_dir_all(&out_dir);
        let _ = fs::write(out_dir.join("chapters.txt"), format!("{chapters}\n"));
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
    let _ = fs::write(
        &ass_path,
        render_karaoke_ass(&board.title, board.ratio, [185, 28, 28], &caps),
    );
    let _ = fs::write(&srt_path, render_srt(&caps));

    let draft = compile_capcut_draft(&board, "output.mp4", "audio.wav");
    let _ = fs::write(out_dir.join("draft_content.json"), draft.draft_content_json);
    let _ = fs::write(out_dir.join("draft_meta_info.json"), draft.draft_meta_json);

    let fg = build_ebu_r128_filtergraph(
        &[SpeechSegment {
            start_sec: 1.0,
            end_sec: 4.0,
        }],
        &DuckingConfig::default(),
    );
    let _ = fs::write(out_dir.join("ebu_r128_filtergraph.txt"), fg);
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
    match parse_flag_value(args, "--ratio") {
        None => Ok(AspectRatio::Vertical9x16),
        Some(raw) => {
            AspectRatio::parse(&raw).map_err(|err| format!("invalid --ratio '{raw}': {err}"))
        }
    }
}

fn parse_silence_config(args: &[String]) -> Result<SilenceConfig, String> {
    let mut cfg = SilenceConfig::default();
    if let Some(raw) = parse_flag_value(args, "--threshold-db") {
        let v = raw
            .parse::<f32>()
            .map_err(|_| format!("invalid --threshold-db '{raw}': expected finite number"))?;
        if !v.is_finite() {
            return Err(format!("invalid --threshold-db '{raw}': must be finite"));
        }
        cfg.threshold_db = v;
    }
    if let Some(raw) = parse_flag_value(args, "--min-silence") {
        let v = raw
            .parse::<f64>()
            .map_err(|_| format!("invalid --min-silence '{raw}': expected finite number >= 0"))?;
        if !v.is_finite() || v < 0.0 {
            return Err(format!(
                "invalid --min-silence '{raw}': must be finite and >= 0"
            ));
        }
        cfg.min_silence_sec = v;
    }
    if let Some(raw) = parse_flag_value(args, "--pad") {
        let v = raw
            .parse::<f64>()
            .map_err(|_| format!("invalid --pad '{raw}': expected finite number >= 0"))?;
        if !v.is_finite() || v < 0.0 {
            return Err(format!("invalid --pad '{raw}': must be finite and >= 0"));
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
    let max_clips = parse_flag_value(args, "--max-clips")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3);
    let codec = if has_flag(args, "--nvenc") {
        CodecBackend::H264Nvenc
    } else {
        CodecBackend::Libx264
    };
    let jobs = parse_flag_value(args, "--jobs")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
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
    let jobs = parse_flag_value(args, "--jobs")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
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
    let fg_path = out_dir.join("jumpcut_filtergraph.txt");
    if let Err(err) = fs::write(&report_path, format_silence_report_json(&report)) {
        eprintln!("error: cannot write {}: {err}", report_path.display());
        return ExitCode::FAILURE;
    }
    if let Err(err) = fs::write(&fg_path, build_jumpcut_filtergraph(&report.keep_segments)) {
        eprintln!("error: cannot write {}: {err}", fg_path.display());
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
}
