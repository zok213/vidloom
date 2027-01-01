//! SRT parser and salience-based highlight slicer for short-form clip extraction.

/// Single timed transcript cue parsed from an SRT file.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptCue {
    /// 1-based cue index.
    pub index: usize,
    /// Cue start timestamp in seconds.
    pub start_sec: f64,
    /// Cue end timestamp in seconds.
    pub end_sec: f64,
    /// Spoken text content.
    pub text: String,
}

impl TranscriptCue {
    /// Duration of this cue in seconds.
    pub fn duration_sec(&self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

/// Configuration controlling highlight window duration and scoring.
#[derive(Debug, Clone)]
pub struct ClipConfig {
    /// Minimum duration of a proposed highlight clip (seconds).
    pub min_sec: f64,
    /// Maximum duration of a proposed highlight clip (seconds).
    pub max_sec: f64,
    /// Maximum number of non-overlapping clips to return.
    pub max_clips: usize,
    /// Domain keywords boosting a window's hook score.
    pub keywords: Vec<String>,
}

impl Default for ClipConfig {
    fn default() -> Self {
        Self {
            min_sec: 12.0,
            max_sec: 45.0,
            max_clips: 3,
            keywords: vec![
                "why".into(),
                "how".into(),
                "secret".into(),
                "fast".into(),
                "rust".into(),
                "ai".into(),
                "benchmark".into(),
                "important".into(),
                "mistake".into(),
                "demo".into(),
            ],
        }
    }
}

/// Ranked short-form clip proposal snapped to cue/sentence boundaries.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipProposal {
    /// Proposal identifier (e.g. `clip_01`).
    pub id: String,
    /// Clip start timestamp in seconds.
    pub start_sec: f64,
    /// Clip end timestamp in seconds.
    pub end_sec: f64,
    /// Normalized salience score.
    pub score: f32,
    /// Short hook title derived from the strongest opening cue.
    pub hook_title: String,
    /// Suggested cover thumbnail timestamp in seconds.
    pub cover_time_sec: f64,
    /// Transcript cues contained within this clip.
    pub cues: Vec<TranscriptCue>,
}

impl ClipProposal {
    /// Total duration of the clip in seconds.
    pub fn duration_sec(&self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

fn parse_srt_ts(raw: &str) -> Result<f64, String> {
    let token = raw.split_whitespace().next().unwrap_or("");
    let normalized = token.replace(',', ".");
    let parts: Vec<&str> = normalized.split(':').collect();
    if parts.len() != 3 {
        return Err(format!("Invalid SRT timestamp '{raw}'"));
    }
    if parts
        .iter()
        .any(|p| p.starts_with('-') || p.starts_with('+'))
    {
        return Err(format!("SRT timestamp out of range: '{raw}'"));
    }
    let h: f64 = parts[0]
        .parse()
        .map_err(|_| format!("Invalid hours in '{raw}'"))?;
    let m: f64 = parts[1]
        .parse()
        .map_err(|_| format!("Invalid minutes in '{raw}'"))?;
    let s: f64 = parts[2]
        .parse()
        .map_err(|_| format!("Invalid seconds in '{raw}'"))?;
    if !h.is_finite()
        || !m.is_finite()
        || !s.is_finite()
        || h < 0.0
        || m < 0.0
        || s < 0.0
        || m >= 60.0
        || s >= 60.0
    {
        return Err(format!("SRT timestamp out of range: '{raw}'"));
    }
    Ok(h * 3600.0 + m * 60.0 + s)
}

/// Parse standard UTF-8 SubRip (`.srt`) transcript text into timed cues.
pub fn parse_srt(input: &str) -> Result<Vec<TranscriptCue>, String> {
    let cleaned = input
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let mut cues = Vec::new();
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                blocks.push(std::mem::take(&mut current));
            }
        } else {
            current.push(trimmed);
        }
    }
    if !current.is_empty() {
        blocks.push(current);
    }

    for lines in blocks {
        if lines.len() < 2 {
            continue;
        }
        let (ts_idx, cue_idx) = if lines[0].contains("-->") {
            (0usize, cues.len() + 1)
        } else if lines.len() >= 3 && lines[1].contains("-->") {
            let parsed = lines[0].parse::<usize>().unwrap_or(cues.len() + 1);
            (1usize, parsed)
        } else {
            continue;
        };

        let mut split = lines[ts_idx].split("-->");
        let start_raw = split.next().unwrap_or("");
        let end_raw = split.next().unwrap_or("");
        let start_sec = parse_srt_ts(start_raw)?;
        let end_sec = parse_srt_ts(end_raw)?;
        if end_sec <= start_sec {
            return Err(format!(
                "SRT cue {cue_idx}: end ({end_sec}) must exceed start ({start_sec})"
            ));
        }

        let text = lines[ts_idx + 1..].join(" ");
        if !text.is_empty() {
            cues.push(TranscriptCue {
                index: cue_idx,
                start_sec,
                end_sec,
                text,
            });
        }
    }

    if cues.is_empty() {
        return Err("SRT input contained no valid cues".to_string());
    }
    Ok(cues)
}

fn score_window(cues: &[TranscriptCue], keywords: &[String]) -> (f32, usize) {
    let mut total_words = 0usize;
    let mut score = 0.0_f32;
    let mut best_cue_idx = 0usize;
    let mut best_cue_score = -1.0_f32;
    let dur = (cues.last().map(|c| c.end_sec).unwrap_or(0.0)
        - cues.first().map(|c| c.start_sec).unwrap_or(0.0))
    .max(0.5);

    for (idx, cue) in cues.iter().enumerate() {
        let lower = cue.text.to_ascii_lowercase();
        let words = lower.split_whitespace().count();
        total_words += words;

        let mut local = 0.0_f32;
        if cue.text.contains('?') || cue.text.contains('!') {
            local += 1.8;
        }
        if cue.text.chars().any(|c| c.is_ascii_digit()) {
            local += 0.9;
        }
        for kw in keywords {
            let kw_lower = kw.trim().to_ascii_lowercase();
            if kw_lower.is_empty() {
                continue;
            }
            let matched = if kw_lower.chars().any(char::is_whitespace) {
                lower.contains(&kw_lower)
            } else {
                lower
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|tok| tok == kw_lower)
            };
            if matched {
                local += 1.5;
            }
        }
        if cue.text.ends_with(['.', '!', '?']) {
            local += 0.4;
        }
        if idx == 0 {
            local *= 1.2;
        }
        if local > best_cue_score {
            best_cue_score = local;
            best_cue_idx = idx;
        }
        score += local;
    }

    // Slight bonus for brisk, engaging speech pacing (2.0..=3.6 words/sec).
    let wps = total_words as f64 / dur;
    if (2.0..=3.6).contains(&wps) {
        score += 1.5;
    }
    (score, best_cue_idx)
}

fn truncate_title(text: &str, max_chars: usize) -> String {
    let cleaned = text.trim();
    if cleaned.chars().count() <= max_chars {
        return cleaned.to_string();
    }
    let mut out: String = cleaned.chars().take(max_chars.saturating_sub(3)).collect();
    if let Some(pos) = out.rfind(' ') {
        out.truncate(pos);
    }
    out.push_str("...");
    out
}

/// Extract top non-overlapping highlight clips snapped to sentence/cue boundaries.
pub fn extract_highlights(cues: &[TranscriptCue], cfg: &ClipConfig) -> Vec<ClipProposal> {
    if cues.is_empty() || cfg.max_clips == 0 {
        return Vec::new();
    }

    let mut candidates: Vec<(f32, usize, usize, usize)> = Vec::new();
    for start_i in 0..cues.len() {
        let start_t = cues[start_i].start_sec;
        for end_i in start_i..cues.len() {
            let dur = cues[end_i].end_sec - start_t;
            if dur < cfg.min_sec {
                continue;
            }
            if dur > cfg.max_sec {
                break;
            }
            let (mut score, hook_rel) = score_window(&cues[start_i..=end_i], &cfg.keywords);
            // Prefer clean punctuation boundaries.
            if cues[end_i].text.trim_end().ends_with(['.', '!', '?']) {
                score += 1.2;
            }
            if end_i + 1 < cues.len() && cues[end_i + 1].start_sec - cues[end_i].end_sec >= 0.35 {
                score += 0.8;
            }
            candidates.push((score, start_i, end_i, start_i + hook_rel));
        }
    }

    // Fallback: if transcript is shorter than min_sec, emit the entire sequence.
    if candidates.is_empty() {
        let (score, hook_rel) = score_window(cues, &cfg.keywords);
        let mid = cues[0].start_sec + (cues.last().unwrap().end_sec - cues[0].start_sec) * 0.35;
        return vec![ClipProposal {
            id: "clip_01".to_string(),
            start_sec: cues[0].start_sec,
            end_sec: cues.last().unwrap().end_sec,
            score,
            hook_title: truncate_title(&cues[hook_rel].text, 48),
            cover_time_sec: mid,
            cues: cues.to_vec(),
        }];
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut selected: Vec<ClipProposal> = Vec::new();
    let mut used_ranges: Vec<(f64, f64)> = Vec::new();

    for (score, s_i, e_i, hook_i) in candidates {
        if selected.len() >= cfg.max_clips {
            break;
        }
        let s_t = cues[s_i].start_sec;
        let e_t = cues[e_i].end_sec;
        let overlaps = used_ranges.iter().any(|(us, ue)| s_t < *ue && e_t > *us);
        if overlaps {
            continue;
        }
        used_ranges.push((s_t, e_t));
        selected.push(ClipProposal {
            id: format!("clip_{:02}", selected.len() + 1),
            start_sec: s_t,
            end_sec: e_t,
            score,
            hook_title: truncate_title(&cues[hook_i].text, 48),
            cover_time_sec: s_t + (e_t - s_t) * 0.30,
            cues: cues[s_i..=e_i].to_vec(),
        });
    }

    selected
}

/// Format highlight proposals as YouTube/social chapter timestamps.
pub fn format_chapters(clips: &[ClipProposal]) -> String {
    let mut lines = Vec::with_capacity(clips.len());
    for clip in clips {
        let secs = clip.start_sec.floor() as u64;
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        let s = secs % 60;
        let ts = if h > 0 {
            format!("{h}:{m:02}:{s:02}")
        } else {
            format!("{m:02}:{s:02}")
        };
        lines.push(format!("{ts} {}", clip.hook_title));
    }
    lines.join("\n")
}
