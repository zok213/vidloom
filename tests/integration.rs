use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use vidloom::{
    AspectRatio, AutoClipOptions, ClipConfig, CodecBackend, ComputeType, Device, DuckingConfig,
    Easing, EncodeConfig, FitMode, FrameBuffer, GlossaryEntry, GpuSnapshot, InpaintAlgorithm,
    MotionConfig, PacingConfig, SilenceConfig, SpeechSegment, TranscodeJob, VramTuner,
    apply_glossary, build_demo_storyboard, build_ebu_r128_filtergraph, build_jumpcut_filtergraph,
    build_pipe_args, build_transcode_args, build_video_filter, compile_capcut_draft,
    detect_silence, export_agent_skill_schema, extract_highlights, format_chapters,
    format_silence_report_json, gain_at_time, load_storyboard_csv, mix_ducked_stereo,
    parse_ffprobe_kv, parse_hex_rgb, parse_srt, parse_timestamp, read_wav_pcm_mono,
    render_karaoke_ass, render_srt, route_segment, run_auto_clip_pipeline, run_benchmark,
    run_csv_render_pipeline, run_demo_pipeline, segment_and_align, synthesize_demo_tracks,
    write_wav_stereo_i16,
};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("vidloom_{tag}_{nanos}"))
}

#[test]
fn clipper_parses_srt_and_ranks_highlights() {
    let srt_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("sample_transcript.srt");
    let raw = std::fs::read_to_string(srt_path).unwrap();
    let cues = parse_srt(&raw).unwrap();
    assert_eq!(cues.len(), 5);

    let cfg = ClipConfig {
        min_sec: 12.0,
        max_sec: 24.0,
        max_clips: 2,
        ..ClipConfig::default()
    };
    let clips = extract_highlights(&cues, &cfg);
    assert!(!clips.is_empty());
    assert!(clips[0].duration_sec() >= 12.0 && clips[0].duration_sec() <= 24.0);
    let chapters = format_chapters(&clips);
    assert!(chapters.contains("00:"));
}

#[test]
fn localize_applies_glossary_checks_pacing_and_emits_karaoke_ass() {
    let glossary = [GlossaryEntry {
        source: "CapCut".into(),
        target: "CapCut Desktop".into(),
    }];
    let text = apply_glossary("Export CapCut drafts fast", &glossary);
    assert!(text.contains("CapCut Desktop"));

    let caps = segment_and_align(&text, 0.0, 4.0, &PacingConfig::default());
    assert_eq!(caps.len(), 1);
    assert!(caps[0].pacing_ok);
    assert!(!caps[0].words.is_empty());

    let ass = render_karaoke_ass("Test", AspectRatio::Vertical9x16, [185, 28, 28], &caps);
    assert!(ass.contains(r"{\k"));
    assert!(ass.contains("PlayResX: 1080"));
    assert!(ass.contains("PlayResY: 1920"));

    let srt = render_srt(&caps);
    assert!(srt.contains("00:00:00,000 -->"));
}

#[test]
fn storyboard_csv_and_capcut_draft_compile() {
    assert_eq!(parse_timestamp("01:02:03.5").unwrap(), 3723.5);
    assert!(parse_timestamp("-2").is_err());
    let (rgb, hex) = parse_hex_rgb("#d4af37").unwrap();
    assert_eq!(rgb, [0xD4, 0xAF, 0x37]);
    assert_eq!(hex, "#D4AF37");

    let csv_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("sample_scenes.csv");
    let board = load_storyboard_csv(&csv_path, &[]).unwrap();
    assert_eq!(board.scenes.len(), 3);
    assert_eq!(board.ratio, AspectRatio::Vertical9x16);

    let draft = compile_capcut_draft(&board, "out.mp4", "out.wav");
    assert!(
        draft
            .draft_content_json
            .contains("\"generator\": \"vidloom\"")
    );
    assert!(draft.draft_content_json.contains("track-effect"));
    assert!(draft.draft_content_json.contains("ease_out_cubic"));
    assert!(draft.draft_meta_json.contains("\"scene_count\": 3"));

    let schema = export_agent_skill_schema();
    assert!(schema.contains("\"tool\": \"vidloom\""));
}

#[test]
fn compositor_easing_parallel_render_and_ppm_export() {
    assert!((Easing::EaseOutCubic.sample(0.0) - 0.0).abs() < 1e-6);
    assert!((Easing::EaseOutCubic.sample(1.0) - 1.0).abs() < 1e-6);
    assert!(Easing::OvershootSpring.sample(0.7) > 0.9);

    let board = build_demo_storyboard(30, 30);
    let mut fb = FrameBuffer::new(360, 640);
    fb.render_storyboard_frame_into(&board, 40, 0.8, 2);
    assert!(fb.luma_std() > 15.0);

    let ppm_path = temp_dir("ppm").join("cover.ppm");
    fb.write_ppm(&ppm_path).unwrap();
    assert!(std::fs::metadata(&ppm_path).unwrap().len() > 360 * 640 * 3);
    let _ = std::fs::remove_dir_all(ppm_path.parent().unwrap());

    let bench = run_benchmark(360, 640, 6, 2);
    assert!(bench.fps > 0.0);
    assert_eq!(bench.buffer_bytes, 360 * 640 * 3);
}

#[test]
fn motion_router_and_vram_tuner_work() {
    let w = 32;
    let h = 32;
    let n = w * h * 3;
    let cfg = MotionConfig::default();

    let static_a = vec![100_u8; n];
    let static_b = vec![102_u8; n];
    assert_eq!(
        route_segment(&[&static_a, &static_b], w, h, true, None, &cfg).algorithm,
        InpaintAlgorithm::Sttn {
            skip_detection: true
        }
    );

    let jit_a = vec![15_u8; n];
    let jit_b = vec![235_u8; n];
    assert_eq!(
        route_segment(&[&jit_a, &jit_b], w, h, true, None, &cfg).algorithm,
        InpaintAlgorithm::ProPainter
    );

    let anime: Vec<u8> = (0..n)
        .map(|i| match i % 3 {
            0 => 245,
            1 => 30,
            _ => 30,
        })
        .collect();
    assert_eq!(
        route_segment(&[&anime, &anime], w, h, true, None, &cfg).algorithm,
        InpaintAlgorithm::LaMa
    );

    let tuner = VramTuner::default();
    let mut plan = tuner.resolve_initial_plan(
        &GpuSnapshot {
            cuda_available: true,
            device_name: "RTX 4060".into(),
            total_vram_gb: 8.0,
            free_vram_gb: 6.0,
        },
        "vi",
    );
    assert_eq!(plan.batch_size, 16);
    for _ in 0..4 {
        plan = tuner.adapt_on_oom(&plan);
    }
    assert_eq!(plan.batch_size, 1);
    plan = tuner.adapt_on_oom(&plan);
    assert_eq!(plan.compute_type, ComputeType::Int8);
    plan = tuner.adapt_on_oom(&plan);
    assert_eq!(plan.device, Device::Cpu);
}

#[test]
fn audio_dsp_ducks_limits_and_writes_wav() {
    let cfg = DuckingConfig::default();
    let segs = [SpeechSegment {
        start_sec: 0.5,
        end_sec: 1.5,
    }];
    assert!(gain_at_time(1.0, &segs, &cfg) < cfg.bgm_rest_volume * 0.25);

    let (bgm, voice) = synthesize_demo_tracks(2.0, 16_000, &segs);
    let (mixed, metrics) = mix_ducked_stereo(&bgm, &voice, 16_000, &segs, &cfg);
    assert!(metrics.peak_dbfs <= cfg.target_true_peak_db + 0.05);

    let wav_path = temp_dir("wav").join("out.wav");
    write_wav_stereo_i16(&wav_path, &mixed, 16_000).unwrap();
    assert_eq!(
        std::fs::metadata(&wav_path).unwrap().len() as usize,
        44 + mixed.len() * 4
    );
    let _ = std::fs::remove_dir_all(wav_path.parent().unwrap());

    let fg = build_ebu_r128_filtergraph(&segs, &cfg);
    assert!(fg.contains("amix=inputs=2"));
}

#[test]
fn pipe_args_and_six_stage_demo_dry_run_work() {
    let args = build_pipe_args(
        &EncodeConfig {
            width: 1080,
            height: 1920,
            fps: 30,
            codec: CodecBackend::H264Nvenc,
            crf: 22,
            ffmpeg_bin: "ffmpeg".into(),
        },
        Some(PathBuf::from("a.wav").as_path()),
        None,
        PathBuf::from("o.mp4").as_path(),
    );
    assert!(args.contains(&"rawvideo".to_string()));
    assert!(args.contains(&"h264_nvenc".to_string()));

    let dir = temp_dir("dry");
    let summary = run_demo_pipeline(&dir, 10, 30, 2, true).unwrap();
    assert_eq!(summary.stages.len(), 6);
    assert!(dir.join("chapters.txt").is_file());
    assert!(dir.join("vidloom_demo_9x16.ass").is_file());
    assert!(dir.join("vidloom_demo_9x16.srt").is_file());
    assert!(dir.join("vidloom_demo_9x16.wav").is_file());
    assert!(dir.join("draft_content.json").is_file());
    assert!(dir.join("draft_meta_info.json").is_file());
    assert!(dir.join("cover_9x16.ppm").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn probe_kv_parser_and_blur_pad_filter_work() {
    let v_out =
        "codec_name=h264\nwidth=1280\nheight=720\nr_frame_rate=30000/1001\nduration=42.50\n";
    let a_out = "codec_name=aac\n";
    let info = parse_ffprobe_kv(v_out, a_out).unwrap();
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);
    assert!((info.fps - 29.97002997).abs() < 1e-4);
    assert!((info.duration_sec - 42.5).abs() < 1e-4);
    assert_eq!(info.video_codec, "h264");
    assert!(info.has_audio);

    let crop = build_video_filter(AspectRatio::Vertical9x16, FitMode::CenterCrop, None);
    assert!(crop.contains("crop=1080:1920"));
    let blur = build_video_filter(
        AspectRatio::Vertical9x16,
        FitMode::BlurPad,
        Some(PathBuf::from(r"D:\out\sub.ass").as_path()),
    );
    assert!(blur.contains("boxblur=20:5"));
    assert!(blur.contains("overlay=(W-w)/2:(H-h)/2"));
    assert!(blur.contains("ass="));

    let args = build_transcode_args(&TranscodeJob {
        input: PathBuf::from("in.mp4"),
        output: PathBuf::from("out.mp4"),
        start_sec: 1.5,
        end_sec: 15.0,
        ratio: AspectRatio::Vertical9x16,
        fit: FitMode::BlurPad,
        ass_path: None,
        codec: CodecBackend::Libx264,
        crf: 22,
        loudnorm: true,
    });
    assert!(args.contains(&"loudnorm=I=-14:TP=-1.5:LRA=11".to_string()));
    assert!(args.contains(&"+faststart".to_string()));
}

#[test]
fn auto_clip_and_csv_render_dry_run_work() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples");
    let srt_path = manifest.join("sample_transcript.srt");
    let csv_path = manifest.join("sample_scenes.csv");

    let ac_dir = temp_dir("autoclip");
    let ac_summary = run_auto_clip_pipeline(
        PathBuf::from("source.mp4").as_path(),
        &srt_path,
        &ac_dir,
        &AutoClipOptions {
            max_clips: 2,
            jobs: 2,
            dry_run: true,
            ..AutoClipOptions::default()
        },
    )
    .unwrap();
    assert!(ac_summary.clip_count >= 1);
    assert!(ac_dir.join("clip_01.ass").is_file());
    assert!(ac_dir.join("chapters.txt").is_file());
    assert!(ac_dir.join("draft_content.json").is_file());
    assert!(ac_summary.manifest_path.is_file());
    let ac_manifest = std::fs::read_to_string(&ac_summary.manifest_path).unwrap();
    assert!(ac_manifest.contains("\"version\": \"0.4.0\""));
    assert!(ac_manifest.contains("\"jobs\": 2"));
    let _ = std::fs::remove_dir_all(&ac_dir);

    let r_dir = temp_dir("render");
    let r_summary = run_csv_render_pipeline(
        &csv_path,
        &r_dir,
        FitMode::BlurPad,
        CodecBackend::Libx264,
        "ffmpeg",
        2,
        true,
    )
    .unwrap();
    assert_eq!(r_summary.clip_count, 3);
    assert!(r_dir.join("vu_reel_01.ass").is_file());
    assert!(r_dir.join("draft_content.json").is_file());
    assert!(r_summary.manifest_path.is_file());
    let r_manifest = std::fs::read_to_string(&r_summary.manifest_path).unwrap();
    assert!(r_manifest.contains("\"clip_count\": 3"));
    let _ = std::fs::remove_dir_all(&r_dir);
}

#[test]
fn silence_wav_roundtrip_and_jumpcut_filtergraph_work() {
    let dir = temp_dir("silence");
    let wav_path = dir.join("speech_gap_speech.wav");
    let sr = 16_000_u32;
    let total = sr as usize * 3; // 3.0s: 1s tone, 1s silence, 1s tone
    let mut samples = Vec::with_capacity(total);
    for i in 0..total {
        let s = if (sr as usize..sr as usize * 2).contains(&i) {
            0.0_f32
        } else {
            let t = i as f32 / sr as f32;
            0.35 * (std::f32::consts::TAU * 440.0 * t).sin()
        };
        samples.push([s, s]);
    }
    write_wav_stereo_i16(&wav_path, &samples, sr).unwrap();

    let wav = read_wav_pcm_mono(&wav_path).unwrap();
    assert_eq!(wav.sample_rate, sr);
    assert_eq!(wav.channels, 2);
    assert_eq!(wav.mono.len(), total);

    let report = detect_silence(&wav.mono, wav.sample_rate, &SilenceConfig::default());
    assert_eq!(report.silence_spans.len(), 1);
    assert_eq!(report.keep_segments.len(), 2);
    assert!(report.removed_duration_sec > 0.7);
    assert!(report.retention_ratio < 0.8);

    let fg = build_jumpcut_filtergraph(&report.keep_segments);
    assert!(fg.contains("select='between(t,"));
    assert!(fg.contains("aselect='between(t,"));

    let json = format_silence_report_json(&report);
    assert!(json.contains("\"silence_count\": 1"));
    assert!(json.contains("\"keep_count\": 2"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn csv_render_preserves_explicit_timestamps_with_quoted_commas() {
    let dir = temp_dir("csv_quoted");
    std::fs::create_dir_all(&dir).unwrap();
    let csv_path = dir.join("scenes.csv");
    let csv = concat!(
        "id,start,end,ratio,title,badge,subtitle_text,accent_hex,transition,input_video\n",
        "s1,00:10,00:18,9:16,\"Part 1, Hook\",01,\"Hello, world\",#B91C1C,cut,clip_a.mp4\n",
        "s2,01:05,01:15,9:16,\"Part 2, End\",02,\"Goodbye, world\",#D4AF37,crossfade,clip_b.mp4\n",
    );
    std::fs::write(&csv_path, csv).unwrap();

    let out_dir = dir.join("out");
    let summary = run_csv_render_pipeline(
        &csv_path,
        &out_dir,
        FitMode::BlurPad,
        CodecBackend::Libx264,
        "ffmpeg",
        1,
        true,
    )
    .unwrap();
    assert_eq!(summary.clip_count, 2);
    let manifest = std::fs::read_to_string(&summary.manifest_path).unwrap();
    assert!(manifest.contains("\"start_sec\": 10.000"));
    assert!(manifest.contains("\"end_sec\": 18.000"));
    assert!(manifest.contains("\"start_sec\": 65.000"));
    assert!(manifest.contains("\"end_sec\": 75.000"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bare_filename_writes_succeed_for_wav_and_ppm() {
    struct RemoveOnDrop(PathBuf);
    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let wav_name = format!("vidloom_bare_{nanos}.wav");
    let ppm_name = format!("vidloom_bare_{nanos}.ppm");
    let _wav_guard = RemoveOnDrop(PathBuf::from(&wav_name));
    let _ppm_guard = RemoveOnDrop(PathBuf::from(&ppm_name));

    write_wav_stereo_i16(std::path::Path::new(&wav_name), &[[0.1, -0.1]], 16_000).unwrap();
    assert!(std::fs::metadata(&wav_name).unwrap().len() == 48);

    let fb = FrameBuffer::new(4, 4);
    fb.write_ppm(std::path::Path::new(&ppm_name)).unwrap();
    assert!(std::fs::metadata(&ppm_name).unwrap().len() > 48);
}

#[test]
fn dsp_gain_continuity_nan_sanitization_and_invalid_segments() {
    let cfg = DuckingConfig::default();
    let segs = [SpeechSegment {
        start_sec: 0.01,
        end_sec: 0.50,
    }];
    let duck = cfg.ducked_bgm_volume();
    let g_before = gain_at_time(0.0099, &segs, &cfg);
    assert!((g_before - duck).abs() < 0.01);

    let bgm = [[f32::NAN, 0.2], [0.2, f32::INFINITY]];
    let voice = [[0.1, 0.1], [0.1, 0.1]];
    let (mixed, metrics) = mix_ducked_stereo(&bgm, &voice, 16_000, &segs, &cfg);
    assert_eq!(mixed.len(), 2);
    assert!(metrics.rms_dbfs.is_finite());
    assert!(metrics.peak_dbfs.is_finite());

    let invalid = [
        SpeechSegment {
            start_sec: 3.0,
            end_sec: 2.0,
        },
        SpeechSegment {
            start_sec: f64::NAN,
            end_sec: 4.0,
        },
    ];
    let fg = build_ebu_r128_filtergraph(&invalid, &cfg);
    assert!(!fg.contains("if(lt("));
}

#[test]
fn srt_parser_and_keyword_matching_handle_edge_cases() {
    let with_coords = "1\r\n00:00:00,000 --> 00:00:03,000 X1:40 X2:600\r\nWe said main train.\r\n   \r\n2\r\n00:00:03,500 --> 00:00:06,000\r\nRust AI demo works.\r\n";
    let cues = parse_srt(with_coords).unwrap();
    assert_eq!(cues.len(), 2);

    assert!(parse_srt("1\n-00:00:01,000 --> 00:00:02,000\nhi\n").is_err());
    assert!(parse_srt("1\n00:65:00,000 --> 00:66:00,000\nhi\n").is_err());
    assert!(parse_srt("1\n00:00:00,000 --> 00:00:NaN\nhi\n").is_err());

    let cfg = ClipConfig {
        min_sec: 2.0,
        max_sec: 3.2,
        max_clips: 1,
        keywords: vec!["ai".into()],
    };
    let clips = extract_highlights(&cues, &cfg);
    assert_eq!(clips.len(), 1);
    assert!(clips[0].hook_title.contains("AI"));
}

#[test]
fn localize_checks_max_lines_preserves_breaks_and_escapes_ass() {
    let cfg = PacingConfig {
        max_chars_per_line: 10,
        max_lines: 2,
        max_chars_per_sec: 100.0,
        max_syllables_per_sec: 50.0,
    };
    let caps = segment_and_align("one two three four five six seven", 0.0, 5.0, &cfg);
    assert_eq!(caps.len(), 1);
    assert!(!caps[0].pacing_ok);

    let ass = render_karaoke_ass(
        "Title {raw}\\test",
        AspectRatio::Vertical9x16,
        [185, 28, 28],
        &caps,
    );
    assert!(ass.contains(r"Title \{raw\}\\test"));
    assert!(ass.contains(r"\N"));

    let args = build_pipe_args(
        &EncodeConfig::default(),
        None,
        Some(PathBuf::from(r"D:\it's [a,b]\sub.ass").as_path()),
        PathBuf::from("out.mp4").as_path(),
    );
    let vf = args.windows(2).find(|w| w[0] == "-vf").unwrap()[1].clone();
    assert!(vf.contains(r"\'"));
    assert!(vf.contains(r"\,"));
    assert!(vf.contains(r"\["));
    assert!(vf.contains(r"\]"));
}

#[test]
fn probe_rejects_bad_framerates_and_defaults_to_30() {
    for bad in ["0/0", "-30/1", "NaN", "inf"] {
        let v_out = format!("codec_name=h264\nwidth=640\nheight=480\nr_frame_rate={bad}\n");
        let info = parse_ffprobe_kv(&v_out, "").unwrap();
        assert!((info.fps - 30.0).abs() < 1e-6, "expected 30.0 for {bad}");
    }
}
