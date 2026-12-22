//! CLI entrypoint for `vidloom`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use vidloom::pipeline::default_threads;
use vidloom::{
    ClipConfig, DuckingConfig, GpuSnapshot, MotionConfig, SpeechSegment, VramTuner,
    build_ebu_r128_filtergraph, compile_capcut_draft, export_agent_skill_schema,
    extract_highlights, format_chapters, load_storyboard_csv, parse_srt, render_karaoke_ass,
    render_srt, route_segment, run_benchmark, run_demo_pipeline,
};

fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn print_usage() {
    println!(
        "vidloom v0.2.0 — Browser-free multi-threaded Rust video automation engine\n\
         Usage:\n\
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

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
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
