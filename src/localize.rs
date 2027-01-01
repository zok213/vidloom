//! Subtitle localization, terminology glossary, pacing enforcement, and karaoke ASS/SRT export.

use crate::storyboard::AspectRatio;

/// Domain terminology substitution entry applied before segmentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlossaryEntry {
    /// Source phrase to match (case-sensitive or exact token).
    pub source: String,
    /// Preferred target replacement phrase.
    pub target: String,
}

/// Readability and dubbing pacing limits for subtitles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PacingConfig {
    /// Maximum characters per rendered line.
    pub max_chars_per_line: usize,
    /// Maximum lines per displayed subtitle event.
    pub max_lines: usize,
    /// Maximum reading speed in characters per second (CPS).
    pub max_chars_per_sec: f64,
    /// Maximum dubbing cadence in estimated syllables/words per second.
    pub max_syllables_per_sec: f64,
}

impl Default for PacingConfig {
    fn default() -> Self {
        Self {
            max_chars_per_line: 30,
            max_lines: 2,
            max_chars_per_sec: 18.0,
            max_syllables_per_sec: 3.8,
        }
    }
}

/// Word-level timing interval used for active karaoke highlighting.
#[derive(Debug, Clone, PartialEq)]
pub struct WordTiming {
    /// Token text.
    pub word: String,
    /// Start timestamp in seconds.
    pub start_sec: f64,
    /// End timestamp in seconds.
    pub end_sec: f64,
}

/// Timed subtitle event with word-level alignment and pacing diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedCaption {
    /// Event start time in seconds.
    pub start_sec: f64,
    /// Event end time in seconds.
    pub end_sec: f64,
    /// Event text (may include `\n` line break).
    pub text: String,
    /// Aligned word timings spanning `[start_sec, end_sec]`.
    pub words: Vec<WordTiming>,
    /// Measured reading speed in characters per second.
    pub cps: f64,
    /// Whether this event obeys both CPS and syllable pacing ceilings.
    pub pacing_ok: bool,
}

/// Apply terminology glossary replacements sequentially across `text`.
pub fn apply_glossary(text: &str, glossary: &[GlossaryEntry]) -> String {
    let mut out = text.to_string();
    for entry in glossary {
        if !entry.source.is_empty() {
            out = out.replace(&entry.source, &entry.target);
        }
    }
    out
}

fn split_balanced_lines(text: &str, max_chars: usize, _max_lines: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut current = String::new();

    for word in words {
        let needed = if current.is_empty() {
            word.chars().count()
        } else {
            current.chars().count() + 1 + word.chars().count()
        };
        if needed <= max_chars || current.is_empty() {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        } else {
            lines.push(std::mem::take(&mut current));
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }

    lines
}

/// Segment text into pacing-checked subtitle chunks with proportional word timings.
pub fn segment_and_align(
    text: &str,
    start_sec: f64,
    end_sec: f64,
    cfg: &PacingConfig,
) -> Vec<TimedCaption> {
    let dur = (end_sec - start_sec).max(0.1);
    let raw_chunks: Vec<&str> = if text.contains('|') {
        text.split('|')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        vec![trimmed]
    };

    let mut events = Vec::new();
    let total_chars: usize = raw_chunks.iter().map(|c| c.chars().count().max(1)).sum();
    let mut cursor = start_sec;

    for (idx, chunk) in raw_chunks.iter().enumerate() {
        let share = if idx + 1 == raw_chunks.len() {
            (end_sec - cursor).max(0.1)
        } else {
            dur * (chunk.chars().count().max(1) as f64 / total_chars.max(1) as f64)
        };
        let ev_end = cursor + share;
        let wrapped_lines = split_balanced_lines(chunk, cfg.max_chars_per_line, cfg.max_lines);
        let display = wrapped_lines.join("\n");

        let word_strs: Vec<&str> = chunk.split_whitespace().collect();
        let weight_sum: usize = word_strs.iter().map(|w| w.chars().count().max(1)).sum();
        let mut w_cursor = cursor;
        let mut words = Vec::with_capacity(word_strs.len());

        for (wi, w) in word_strs.iter().enumerate() {
            let w_dur = if wi + 1 == word_strs.len() {
                (ev_end - w_cursor).max(0.02)
            } else {
                share * (w.chars().count().max(1) as f64 / weight_sum.max(1) as f64)
            };
            words.push(WordTiming {
                word: (*w).to_string(),
                start_sec: w_cursor,
                end_sec: w_cursor + w_dur,
            });
            w_cursor += w_dur;
        }

        let char_count = chunk.chars().count() as f64;
        let cps = char_count / share.max(0.05);
        let sps = word_strs.len() as f64 / share.max(0.05);
        let lines_ok = cfg.max_lines == 0 || wrapped_lines.len() <= cfg.max_lines;
        let pacing_ok =
            cps <= cfg.max_chars_per_sec && sps <= cfg.max_syllables_per_sec && lines_ok;

        events.push(TimedCaption {
            start_sec: cursor,
            end_sec: ev_end,
            text: display,
            words,
            cps,
            pacing_ok,
        });
        cursor = ev_end;
    }

    events
}

fn format_ass_ts(seconds: f64) -> String {
    let cs_total = (seconds.max(0.0) * 100.0).round() as u64;
    let h = cs_total / 360_000;
    let m = (cs_total % 360_000) / 6_000;
    let s = (cs_total % 6_000) / 100;
    let cs = cs_total % 100;
    format!("{h}:{m:02}:{s:02}.{cs:02}")
}

fn format_srt_ts(seconds: f64) -> String {
    let ms_total = (seconds.max(0.0) * 1000.0).round() as u64;
    let h = ms_total / 3_600_000;
    let m = (ms_total % 3_600_000) / 60_000;
    let s = (ms_total % 60_000) / 1000;
    let ms = ms_total % 1000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn escape_ass_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            '\n' => out.push_str("\\N"),
            '\r' => {}
            c => out.push(c),
        }
    }
    out
}

/// Export timed captions as UTF-8 SubStation Alpha (`.ass`) with `{\k}` karaoke tags.
pub fn render_karaoke_ass(
    title: &str,
    ratio: AspectRatio,
    accent_rgb: [u8; 3],
    captions: &[TimedCaption],
) -> String {
    let (w, h) = ratio.resolution();
    let (title_mv, cap_mv, title_fs, cap_fs) = ratio.safe_margins();
    let [r, g, b] = accent_rgb;
    let accent_bgr = format!("&H00{b:02X}{g:02X}{r:02X}");
    let total_end = captions.last().map(|c| c.end_sec).unwrap_or(5.0);
    let escaped_title = escape_ass_text(title);

    let mut out = format!(
        "[Script Info]\n\
         Title: vidloom - {escaped_title}\n\
         ScriptType: v4.00+\n\
         WrapStyle: 0\n\
         ScaledBorderAndShadow: yes\n\
         PlayResX: {w}\n\
         PlayResY: {h}\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: TitleBanner,Roboto,{title_fs},&H00FFFFFF,{accent_bgr},{accent_bgr},&H80000000,-1,0,0,0,100,100,0,0,3,18,0,8,60,60,{title_mv},1\n\
         Style: Karaoke,Roboto,{cap_fs},{accent_bgr},&H00FFFFFF,&H00141414,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{cap_mv},1\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    );

    if !title.is_empty() {
        out.push_str(&format!(
            "Dialogue: 1,0:00:00.00,{},TitleBanner,,0,0,0,,{escaped_title}\n",
            format_ass_ts(total_end)
        ));
    }

    for cap in captions {
        let karaoke_text = if cap.words.is_empty() {
            escape_ass_text(&cap.text)
        } else {
            let line_counts: Vec<usize> = cap
                .text
                .split('\n')
                .map(|line| line.split_whitespace().count())
                .filter(|&c| c > 0)
                .collect();
            let total_line_words: usize = line_counts.iter().sum();
            if line_counts.len() > 1 && total_line_words == cap.words.len() {
                let mut offset = 0usize;
                let mut rendered_lines = Vec::with_capacity(line_counts.len());
                for count in line_counts {
                    let line = cap.words[offset..offset + count]
                        .iter()
                        .map(|wt| {
                            let cs = ((wt.end_sec - wt.start_sec).max(0.01) * 100.0).round() as u32;
                            format!("{{\\k{cs}}}{}", escape_ass_text(&wt.word))
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    rendered_lines.push(line);
                    offset += count;
                }
                rendered_lines.join(r"\N")
            } else {
                cap.words
                    .iter()
                    .map(|wt| {
                        let cs = ((wt.end_sec - wt.start_sec).max(0.01) * 100.0).round() as u32;
                        format!("{{\\k{cs}}}{}", escape_ass_text(&wt.word))
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        };
        out.push_str(&format!(
            "Dialogue: 0,{},{},Karaoke,,0,0,0,,{karaoke_text}\n",
            format_ass_ts(cap.start_sec),
            format_ass_ts(cap.end_sec)
        ));
    }
    out
}

/// Export timed captions as standard UTF-8 SubRip (`.srt`).
pub fn render_srt(captions: &[TimedCaption]) -> String {
    let mut blocks = Vec::with_capacity(captions.len());
    for (idx, cap) in captions.iter().enumerate() {
        blocks.push(format!(
            "{}\n{} --> {}\n{}",
            idx + 1,
            format_srt_ts(cap.start_sec),
            format_srt_ts(cap.end_sec),
            cap.text
        ));
    }
    blocks.join("\n\n") + "\n"
}
