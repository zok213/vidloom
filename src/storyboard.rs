//! Script-to-storyboard multi-scene reel assembler with transitions and CSV ingestion.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::localize::{
    GlossaryEntry, PacingConfig, TimedCaption, apply_glossary, segment_and_align,
};

/// Supported output aspect ratios.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AspectRatio {
    /// Vertical 9:16 (`1080x1920`) for TikTok, Reels, Shorts.
    Vertical9x16,
    /// Portrait 4:5 (`1080x1350`) for social feed posts.
    Portrait4x5,
    /// Landscape 16:9 (`1920x1080`) for YouTube.
    Landscape16x9,
}

impl AspectRatio {
    /// Parse `"9:16"`, `"4:5"`, or `"16:9"`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "9:16" => Ok(Self::Vertical9x16),
            "4:5" => Ok(Self::Portrait4x5),
            "16:9" => Ok(Self::Landscape16x9),
            other => Err(format!(
                "Unsupported ratio '{other}' (expected 9:16, 4:5, or 16:9)"
            )),
        }
    }

    /// Return target `(width, height)` in pixels.
    pub fn resolution(self) -> (usize, usize) {
        match self {
            Self::Vertical9x16 => (1080, 1920),
            Self::Portrait4x5 => (1080, 1350),
            Self::Landscape16x9 => (1920, 1080),
        }
    }

    /// Canonical ratio string.
    pub fn label(self) -> &'static str {
        match self {
            Self::Vertical9x16 => "9:16",
            Self::Portrait4x5 => "4:5",
            Self::Landscape16x9 => "16:9",
        }
    }

    /// Return `(title_margin_v, caption_margin_v, title_font_size, caption_font_size)`.
    pub fn safe_margins(self) -> (usize, usize, usize, usize) {
        match self {
            Self::Vertical9x16 => (180, 340, 56, 48),
            Self::Portrait4x5 => (90, 150, 48, 42),
            Self::Landscape16x9 => (70, 95, 44, 38),
        }
    }
}

/// Visual transition applied entering a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionKind {
    /// Hard cut.
    Cut,
    /// Smooth alpha dip/crossfade.
    Crossfade,
    /// Animated vertical wipe bar.
    WipeUp,
}

impl TransitionKind {
    /// Parse a transition label (`cut`, `crossfade`, `wipe_up`).
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "crossfade" | "fade" => Self::Crossfade,
            "wipe_up" | "wipe" => Self::WipeUp,
            _ => Self::Cut,
        }
    }

    /// Canonical transition identifier.
    pub fn label(self) -> &'static str {
        match self {
            Self::Cut => "cut",
            Self::Crossfade => "crossfade",
            Self::WipeUp => "wipe_up",
        }
    }
}

/// Single animated scene inside a [`Storyboard`].
#[derive(Debug, Clone, PartialEq)]
pub struct SceneSpec {
    /// Unique scene identifier.
    pub id: String,
    /// Scene headline.
    pub title: String,
    /// Short top-bar badge label.
    pub badge: String,
    /// Raw scene narration script.
    pub narration: String,
    /// Duration of the scene in seconds.
    pub duration_sec: f64,
    /// Accent RGB color.
    pub accent_rgb: [u8; 3],
    /// Accent hex string (`#RRGGBB`).
    pub accent_hex: String,
    /// Gradient top RGB color.
    pub bg_top: [u8; 3],
    /// Gradient bottom RGB color.
    pub bg_bottom: [u8; 3],
    /// Entry transition animation.
    pub transition: TransitionKind,
    /// Aligned karaoke captions relative to scene start (`0.0..duration_sec`).
    pub captions: Vec<TimedCaption>,
}

/// Complete multi-scene video reel storyboard.
#[derive(Debug, Clone, PartialEq)]
pub struct Storyboard {
    /// Overall reel title.
    pub title: String,
    /// Output aspect ratio.
    pub ratio: AspectRatio,
    /// Target frame rate.
    pub fps: u32,
    /// Ordered scenes.
    pub scenes: Vec<SceneSpec>,
}

impl Storyboard {
    /// Total duration of all scenes combined (seconds).
    pub fn total_duration_sec(&self) -> f64 {
        self.scenes.iter().map(|s| s.duration_sec).sum()
    }

    /// Flatten all scene captions into global timeline timestamps.
    pub fn global_captions(&self) -> Vec<TimedCaption> {
        let mut out = Vec::new();
        let mut offset = 0.0_f64;
        for scene in &self.scenes {
            for cap in &scene.captions {
                let mut shifted = cap.clone();
                shifted.start_sec += offset;
                shifted.end_sec += offset;
                for w in &mut shifted.words {
                    w.start_sec += offset;
                    w.end_sec += offset;
                }
                out.push(shifted);
            }
            offset += scene.duration_sec;
        }
        out
    }

    /// Resolve `(scene_index, local_time_sec, local_progress)` for a frame index.
    pub fn locate_frame(&self, frame_idx: usize) -> Option<(usize, f64, f32)> {
        if self.scenes.is_empty() {
            return None;
        }
        let t = frame_idx as f64 / self.fps.max(1) as f64;
        let mut cursor = 0.0_f64;
        for (idx, scene) in self.scenes.iter().enumerate() {
            if t < cursor + scene.duration_sec || idx + 1 == self.scenes.len() {
                let local_t = (t - cursor).clamp(0.0, scene.duration_sec);
                let progress = (local_t / scene.duration_sec.max(0.001)) as f32;
                return Some((idx, local_t, progress.clamp(0.0, 1.0)));
            }
            cursor += scene.duration_sec;
        }
        None
    }
}

/// Parse `SS(.ms)`, `MM:SS(.ms)`, or `HH:MM:SS(.ms)` into seconds.
pub fn parse_timestamp(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Timestamp cannot be empty".to_string());
    }
    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.len() > 3 {
        return Err(format!("Invalid timestamp '{raw}'"));
    }
    let vals: Vec<f64> = parts
        .iter()
        .map(|p| p.parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("Invalid numeric timestamp '{raw}'"))?;
    if vals.iter().any(|v| *v < 0.0 || !v.is_finite()) {
        return Err(format!("Timestamp must be non-negative: '{raw}'"));
    }
    match vals.as_slice() {
        [s] => Ok(*s),
        [m, s] if *s < 60.0 => Ok(*m * 60.0 + *s),
        [h, m, s] if *m < 60.0 && *s < 60.0 => Ok(*h * 3600.0 + *m * 60.0 + *s),
        _ => Err(format!("Timestamp components out of range: '{raw}'")),
    }
}

/// Parse `#RRGGBB` into `([r, g, b], "#RRGGBB")`, defaulting to `#B91C1C`.
pub fn parse_hex_rgb(raw: &str) -> Result<([u8; 3], String), String> {
    let cleaned = raw.trim();
    if cleaned.is_empty() {
        return Ok(([0xB9, 0x1C, 0x1C], "#B91C1C".to_string()));
    }
    let hex = cleaned
        .strip_prefix('#')
        .ok_or_else(|| format!("Invalid hex color '{raw}'; expected #RRGGBB"))?;
    if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("Invalid hex color '{raw}'; expected #RRGGBB"));
    }
    let r = u8::from_str_radix(&hex[0..2], 16).map_err(|e| e.to_string())?;
    let g = u8::from_str_radix(&hex[2..4], 16).map_err(|e| e.to_string())?;
    let b = u8::from_str_radix(&hex[4..6], 16).map_err(|e| e.to_string())?;
    Ok(([r, g, b], format!("#{}", hex.to_ascii_uppercase())))
}

pub(crate) fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => fields.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    fields.push(cur);
    fields
}

/// Build the default 3-scene animated demo storyboard (`Hook -> DSP/Router -> Output`).
pub fn build_demo_storyboard(fps: u32, frames_per_scene: usize) -> Storyboard {
    let scene_dur = (frames_per_scene.max(1) as f64) / fps.max(1) as f64;
    let pacing = PacingConfig::default();

    let s1_text = "Auto-clip highlights and align karaoke captions in pure Rust";
    let s2_text = "Route STTN LaMa or ProPainter and duck audio to -1.5 dBFS";
    let s3_text = "Export CapCut drafts and stream 1080x1920 MP4 with zero Chrome";

    Storyboard {
        title: "vidloom Showcase".to_string(),
        ratio: AspectRatio::Vertical9x16,
        fps: fps.max(1),
        scenes: vec![
            SceneSpec {
                id: "scene_01_hook".to_string(),
                title: "VIDLOOM ENGINE".to_string(),
                badge: "01 / AUTOCLIP + KARAOKE".to_string(),
                narration: s1_text.to_string(),
                duration_sec: scene_dur,
                accent_rgb: [185, 28, 28],
                accent_hex: "#B91C1C".to_string(),
                bg_top: [14, 18, 26],
                bg_bottom: [34, 42, 60],
                transition: TransitionKind::Cut,
                captions: segment_and_align(s1_text, 0.0, scene_dur, &pacing),
            },
            SceneSpec {
                id: "scene_02_dsp".to_string(),
                title: "MOTION + AUDIO DSP".to_string(),
                badge: "02 / ROUTER + DUCKING".to_string(),
                narration: s2_text.to_string(),
                duration_sec: scene_dur,
                accent_rgb: [212, 175, 55],
                accent_hex: "#D4AF37".to_string(),
                bg_top: [12, 22, 28],
                bg_bottom: [24, 48, 56],
                transition: TransitionKind::Crossfade,
                captions: segment_and_align(s2_text, 0.0, scene_dur, &pacing),
            },
            SceneSpec {
                id: "scene_03_export".to_string(),
                title: "CAPCUT + FFMPEG".to_string(),
                badge: "03 / NO CHROME PIPE".to_string(),
                narration: s3_text.to_string(),
                duration_sec: scene_dur,
                accent_rgb: [56, 132, 224],
                accent_hex: "#3884E0".to_string(),
                bg_top: [15, 16, 30],
                bg_bottom: [36, 34, 68],
                transition: TransitionKind::WipeUp,
                captions: segment_and_align(s3_text, 0.0, scene_dur, &pacing),
            },
        ],
    }
}

/// Per-row source metadata extracted alongside a [`Storyboard`] from CSV.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CsvSceneSource {
    pub start_sec: f64,
    pub end_sec: f64,
    pub input_video: String,
}

/// Load a CSV scene manifest into a [`Storyboard`] with glossary + karaoke alignment.
pub fn load_storyboard_csv(path: &Path, glossary: &[GlossaryEntry]) -> Result<Storyboard, String> {
    load_storyboard_csv_with_sources(path, glossary).map(|(board, _)| board)
}

/// Load a CSV scene manifest together with each row's explicit timestamps and optional `input_video`.
pub(crate) fn load_storyboard_csv_with_sources(
    path: &Path,
    glossary: &[GlossaryEntry],
) -> Result<(Storyboard, Vec<CsvSceneSource>), String> {
    let content = fs::read_to_string(path).map_err(|e| format!("Failed reading CSV: {e}"))?;
    let mut lines = content.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines
        .next()
        .ok_or_else(|| "CSV file is empty".to_string())?
        .trim_start_matches('\u{feff}');
    let headers: Vec<String> = split_csv_line(header_line)
        .into_iter()
        .map(|h| h.trim().to_string())
        .collect();

    let required = [
        "id",
        "start",
        "end",
        "ratio",
        "title",
        "subtitle_text",
        "accent_hex",
    ];
    for req in required {
        if !headers.iter().any(|h| h == req) {
            return Err(format!("CSV missing required column '{req}'"));
        }
    }
    let col_idx = |name: &str| headers.iter().position(|h| h == name);

    let pacing = PacingConfig::default();
    let mut scenes = Vec::new();
    let mut sources = Vec::new();
    let mut seen = HashSet::new();
    let mut board_ratio = AspectRatio::Vertical9x16;

    for (idx, line) in lines.enumerate() {
        let row_num = idx + 2;
        let row = split_csv_line(line);
        let get = |name: &str| {
            col_idx(name)
                .and_then(|i| row.get(i))
                .map(|s| s.trim())
                .unwrap_or("")
        };

        let id = get("id").to_string();
        if id.is_empty() || !seen.insert(id.clone()) {
            return Err(format!("Row {row_num}: invalid or duplicate id '{id}'"));
        }
        let start = parse_timestamp(get("start"))?;
        let end = parse_timestamp(get("end"))?;
        if end <= start {
            return Err(format!(
                "Row {row_num}: end ({end}) must exceed start ({start})"
            ));
        }
        let ratio = AspectRatio::parse(get("ratio"))?;
        if idx == 0 {
            board_ratio = ratio;
        }
        let (accent_rgb, accent_hex) = parse_hex_rgb(get("accent_hex"))?;
        let raw_text = get("subtitle_text");
        let localized = apply_glossary(raw_text, glossary);
        let duration_sec = end - start;
        let transition = TransitionKind::parse(get("transition"));
        let badge = if get("badge").is_empty() {
            format!("SCENE {:02}", idx + 1)
        } else {
            get("badge").to_string()
        };

        sources.push(CsvSceneSource {
            start_sec: start,
            end_sec: end,
            input_video: get("input_video").to_string(),
        });
        scenes.push(SceneSpec {
            id,
            title: get("title").to_string(),
            badge,
            narration: localized.clone(),
            duration_sec,
            accent_rgb,
            accent_hex,
            bg_top: [12, 16, 22],
            bg_bottom: [30, 40, 56],
            transition,
            captions: segment_and_align(&localized, 0.0, duration_sec, &pacing),
        });
    }

    if scenes.is_empty() {
        return Err("CSV contains no scene rows".to_string());
    }

    Ok((
        Storyboard {
            title: scenes[0].title.clone(),
            ratio: board_ratio,
            fps: 30,
            scenes,
        },
        sources,
    ))
}
