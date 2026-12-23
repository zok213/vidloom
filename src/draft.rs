//! Multi-track keyframed CapCut / JianYing draft compiler and agent skill schema exporter.

use crate::storyboard::Storyboard;

/// Single keyframe point emitted on a timeline property curve.
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframe {
    /// Timestamp relative to segment start in microseconds.
    pub time_us: u64,
    /// Property scalar value.
    pub value: f32,
    /// Easing curve label (`linear`, `ease_out_cubic`, `ease_in_out_quad`).
    pub easing: &'static str,
}

/// Compiled CapCut/JianYing draft manifest pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftBundle {
    /// Multi-track timeline JSON (`draft_content.json`).
    pub draft_content_json: String,
    /// Project metadata JSON (`draft_meta_info.json`).
    pub draft_meta_json: String,
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn to_us(seconds: f64) -> u64 {
    (seconds.max(0.0) * 1_000_000.0).round() as u64
}

fn format_keyframes(kfs: &[Keyframe]) -> String {
    kfs.iter()
        .map(|k| {
            format!(
                "{{\"time_us\": {}, \"value\": {:.3}, \"easing\": \"{}\"}}",
                k.time_us, k.value, k.easing
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Compile a multi-track keyframed CapCut/JianYing draft bundle from a [`Storyboard`].
pub fn compile_capcut_draft(
    board: &Storyboard,
    output_mp4_name: &str,
    audio_wav_name: &str,
) -> DraftBundle {
    let (cw, ch) = board.ratio.resolution();
    let total_us = to_us(board.total_duration_sec());

    let mut video_segs = Vec::new();
    let mut text_segs = Vec::new();
    let mut effect_segs = Vec::new();
    let mut cursor_us = 0_u64;

    for (idx, scene) in board.scenes.iter().enumerate() {
        let dur_us = to_us(scene.duration_sec);
        let alpha_kfs = [
            Keyframe {
                time_us: 0,
                value: 0.0,
                easing: "ease_out_cubic",
            },
            Keyframe {
                time_us: dur_us.min(350_000),
                value: 1.0,
                easing: "ease_out_cubic",
            },
        ];
        let y_kfs = [
            Keyframe {
                time_us: 0,
                value: 0.08,
                easing: "ease_out_cubic",
            },
            Keyframe {
                time_us: dur_us.min(400_000),
                value: 0.0,
                easing: "ease_out_cubic",
            },
        ];

        video_segs.push(format!(
            "        {{\"id\": \"vid-{}\", \"material\": \"{}\", \"transition\": \"{}\", \"target_timerange\": {{\"start\": {cursor_us}, \"duration\": {dur_us}}}, \"keyframes\": {{\"alpha\": [{}], \"position_y\": [{}]}}}}",
            json_escape(&scene.id),
            json_escape(output_mp4_name),
            scene.transition.label(),
            format_keyframes(&alpha_kfs),
            format_keyframes(&y_kfs),
        ));

        for (ci, cap) in scene.captions.iter().enumerate() {
            let cs = cursor_us + to_us(cap.start_sec);
            let cd = to_us(cap.end_sec - cap.start_sec);
            text_segs.push(format!(
                "        {{\"id\": \"txt-{}-{}\", \"content\": \"{}\", \"accent_hex\": \"{}\", \"target_timerange\": {{\"start\": {cs}, \"duration\": {cd}}}}}",
                json_escape(&scene.id),
                ci + 1,
                json_escape(&cap.text),
                scene.accent_hex,
            ));
        }

        if idx > 0 {
            let fx_dur = dur_us.min(350_000);
            effect_segs.push(format!(
                "        {{\"id\": \"fx-{}\", \"kind\": \"transition:{}\", \"target_timerange\": {{\"start\": {cursor_us}, \"duration\": {fx_dur}}}}}",
                json_escape(&scene.id),
                scene.transition.label(),
            ));
        }
        cursor_us += dur_us;
    }

    let draft_content_json = format!(
        "{{\n\
         \"schema_version\": \"2.0\",\n\
         \"generator\": \"vidloom\",\n\
         \"fps\": {},\n\
         \"duration_us\": {total_us},\n\
         \"canvas_config\": {{\"width\": {cw}, \"height\": {ch}, \"ratio\": \"{}\"}},\n\
         \"tracks\": [\n\
         {{\"id\": \"track-video\", \"type\": \"video\", \"segments\": [\n{}\n      ]}},\n\
         {{\"id\": \"track-audio\", \"type\": \"audio\", \"segments\": [\n        {{\"id\": \"aud-master\", \"material\": \"{}\", \"ducking\": \"ebu_r128\", \"target_timerange\": {{\"start\": 0, \"duration\": {total_us}}}}}\n      ]}},\n\
         {{\"id\": \"track-text\", \"type\": \"text\", \"segments\": [\n{}\n      ]}},\n\
         {{\"id\": \"track-effect\", \"type\": \"effect\", \"segments\": [\n{}\n      ]}}\n\
         ]\n}}\n",
        board.fps,
        board.ratio.label(),
        video_segs.join(",\n"),
        json_escape(audio_wav_name),
        text_segs.join(",\n"),
        effect_segs.join(",\n"),
    );

    let draft_meta_json = format!(
        "{{\n\
         \"draft_name\": \"{}\",\n\
         \"generator\": \"vidloom\",\n\
         \"scene_count\": {},\n\
         \"duration_us\": {total_us},\n\
         \"resolution\": \"{}x{}\",\n\
         \"fps\": {}\n}}\n",
        json_escape(&board.title),
        board.scenes.len(),
        cw,
        ch,
        board.fps
    );

    DraftBundle {
        draft_content_json,
        draft_meta_json,
    }
}

/// Export a machine-readable JSON tool/skill schema for n8n or AI-agent orchestration.
pub fn export_agent_skill_schema() -> String {
    r#"{
  "tool": "vidloom",
  "version": "0.4.0",
  "description": "Browser-free multi-threaded Rust video editing & localization engine.",
  "commands": [
    {"name": "probe", "args": ["--input <video.mp4>"], "outputs": ["stdout_media_info"]},
    {"name": "trim-silence", "args": ["--input <audio.wav>", "--out <dir>", "--threshold-db <db>", "--min-silence <s>", "--pad <s>"], "outputs": ["silence_report.json", "jumpcut_filtergraph.txt"]},
    {"name": "auto-clip", "args": ["--input <video.mp4>", "--srt <path>", "--out <dir>", "--ratio <9:16|4:5|16:9>", "--blur-pad", "--max-clips <n>", "--jobs <n>"], "outputs": ["clip_01.mp4", "clip_01.ass", "chapters.txt", "draft_content.json", "manifest.json"]},
    {"name": "render", "args": ["--csv <path>", "--out <dir>", "--blur-pad", "--jobs <n>", "--nvenc"], "outputs": ["scene_01.mp4", "scene_01.ass", "draft_content.json", "manifest.json"]},
    {"name": "clip", "args": ["--srt <path>", "--out <dir>"], "outputs": ["chapters.txt"]},
    {"name": "plan", "args": ["--csv <path>", "--out <dir>"], "outputs": ["karaoke.ass", "captions.srt", "draft_content.json", "draft_meta_info.json", "ebu_r128_filtergraph.txt"]},
    {"name": "demo", "args": ["--out <dir>", "--frames-per-scene <n>", "--fps <n>", "--threads <n>"], "outputs": ["vidloom_demo_9x16.mp4", "vidloom_demo_9x16.wav", "cover_9x16.png", "draft_content.json"]},
    {"name": "bench", "args": ["--frames <n>", "--width <w>", "--height <h>", "--threads <n>"], "outputs": ["stdout_fps_metrics"]},
    {"name": "route-demo", "args": [], "outputs": ["stdout_inpaint_and_vram_decisions"]}
  ]
}
"#
    .to_string()
}
