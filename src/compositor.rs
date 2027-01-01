//! Browser-free multi-threaded keyframe motion compositor (RGB24, zero-alloc reuse).

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::thread;

use crate::font::{GLYPH_HEIGHT, GLYPH_WIDTH, glyph_bitmap, normalize_vietnamese_ascii};
use crate::localize::TimedCaption;
use crate::storyboard::{SceneSpec, Storyboard, TransitionKind};

/// Axis-aligned pixel rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left coordinate in pixels.
    pub x: usize,
    /// Top coordinate in pixels.
    pub y: usize,
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
}

/// Keyframe interpolation curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Easing {
    /// Constant speed interpolation.
    Linear,
    /// Fast launch, smooth deceleration.
    EaseOutCubic,
    /// Symmetric accelerate-then-decelerate curve.
    EaseInOutQuad,
    /// Slight spring overshoot before settling at `1.0`.
    OvershootSpring,
}

impl Easing {
    /// Evaluate easing curve for normalized progress `t` in `[0.0, 1.0]`.
    pub fn sample(self, t: f32) -> f32 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::EaseOutCubic => 1.0 - (1.0 - u).powi(3),
            Self::EaseInOutQuad => {
                if u < 0.5 {
                    2.0 * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(2) / 2.0
                }
            }
            Self::OvershootSpring => {
                let c1 = 1.70158_f32;
                let c3 = c1 + 1.0;
                1.0 + c3 * (u - 1.0).powi(3) + c1 * (u - 1.0).powi(2)
            }
        }
    }
}

/// Raw packed RGB24 framebuffer reused across frames with zero per-frame heap allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameBuffer {
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Packed `R, G, B` pixel buffer of length `width * height * 3`.
    pub rgb: Vec<u8>,
}

impl FrameBuffer {
    /// Allocate a zeroed RGB24 framebuffer.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            rgb: vec![0; width * height * 3],
        }
    }

    /// Fill vertical gradient + subtle animated diagonal grid across row bands in parallel.
    pub fn fill_backdrop_parallel(
        &mut self,
        top: [u8; 3],
        bottom: [u8; 3],
        shift_px: usize,
        threads: usize,
    ) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let width = self.width;
        let height = self.height;
        let row_bytes = width * 3;
        let denom = height.saturating_sub(1).max(1) as f32;
        let worker_count = threads.max(1).min(height);
        let rows_per_band = height.div_ceil(worker_count);

        let paint_band = |band_idx: usize, band: &mut [u8]| {
            let y_start = band_idx * rows_per_band;
            for (local_y, row) in band.chunks_mut(row_bytes).enumerate() {
                let y = y_start + local_y;
                let t = y as f32 / denom;
                let r = (top[0] as f32 * (1.0 - t) + bottom[0] as f32 * t) as u8;
                let g = (top[1] as f32 * (1.0 - t) + bottom[1] as f32 * t) as u8;
                let b = (top[2] as f32 * (1.0 - t) + bottom[2] as f32 * t) as u8;
                for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let grid = (x + y + shift_px).is_multiple_of(96);
                    if grid {
                        *px = [
                            r.saturating_add(12),
                            g.saturating_add(14),
                            b.saturating_add(18),
                        ];
                    } else {
                        *px = [r, g, b];
                    }
                }
            }
        };

        if worker_count <= 1 {
            paint_band(0, &mut self.rgb);
        } else {
            let band_bytes = rows_per_band * row_bytes;
            thread::scope(|scope| {
                for (band_idx, band) in self.rgb.chunks_mut(band_bytes).enumerate() {
                    scope.spawn(move || paint_band(band_idx, band));
                }
            });
        }
    }

    /// Fast integer fixed-point Porter-Duff source-over rectangle fill (`>> 8`).
    pub fn fill_rect_alpha(&mut self, rect: Rect, color: [u8; 3], alpha: f32) {
        let a = (alpha.clamp(0.0, 1.0) * 256.0).round() as u32;
        if a == 0 {
            return;
        }
        let x_start = rect.x.min(self.width);
        let x_end = (rect.x + rect.w).min(self.width);
        let y_start = rect.y.min(self.height);
        let y_end = (rect.y + rect.h).min(self.height);
        if x_start >= x_end || y_start >= y_end {
            return;
        }
        let row_bytes = self.width * 3;
        let col_start = x_start * 3;
        let col_end = x_end * 3;

        if a >= 256 {
            for py in y_start..y_end {
                let row = &mut self.rgb[py * row_bytes + col_start..py * row_bytes + col_end];
                for px in row.as_chunks_mut::<3>().0 {
                    *px = color;
                }
            }
            return;
        }

        let inv = 256 - a;
        let sr = color[0] as u32 * a;
        let sg = color[1] as u32 * a;
        let sb = color[2] as u32 * a;
        for py in y_start..y_end {
            let row = &mut self.rgb[py * row_bytes + col_start..py * row_bytes + col_end];
            for px in row.as_chunks_mut::<3>().0 {
                px[0] = ((sr + px[0] as u32 * inv) >> 8) as u8;
                px[1] = ((sg + px[1] as u32 * inv) >> 8) as u8;
                px[2] = ((sb + px[2] as u32 * inv) >> 8) as u8;
            }
        }
    }

    /// Draw a rectangular border outline with pixel thickness `thickness`.
    pub fn draw_border_rect(&mut self, rect: Rect, thickness: usize, color: [u8; 3]) {
        if rect.w == 0 || rect.h == 0 || thickness == 0 {
            return;
        }
        let t = thickness.min(rect.w / 2).min(rect.h / 2).max(1);
        self.fill_rect_alpha(
            Rect {
                x: rect.x,
                y: rect.y,
                w: rect.w,
                h: t,
            },
            color,
            1.0,
        );
        self.fill_rect_alpha(
            Rect {
                x: rect.x,
                y: rect.y + rect.h - t,
                w: rect.w,
                h: t,
            },
            color,
            1.0,
        );
        self.fill_rect_alpha(
            Rect {
                x: rect.x,
                y: rect.y,
                w: t,
                h: rect.h,
            },
            color,
            1.0,
        );
        self.fill_rect_alpha(
            Rect {
                x: rect.x + rect.w - t,
                y: rect.y,
                w: t,
                h: rect.h,
            },
            color,
            1.0,
        );
    }

    /// Draw a horizontal progress bar inside `rect`.
    pub fn draw_progress_bar(&mut self, rect: Rect, progress: f32, bg: [u8; 3], fg: [u8; 3]) {
        self.fill_rect_alpha(rect, bg, 0.85);
        let fill_w = (rect.w as f32 * progress.clamp(0.0, 1.0)).round() as usize;
        if fill_w > 0 {
            self.fill_rect_alpha(Rect { w: fill_w, ..rect }, fg, 1.0);
        }
    }

    /// Draw centered vertical waveform visualizer bars inside `rect`.
    pub fn draw_waveform_bars(&mut self, rect: Rect, levels: &[f32], color: [u8; 3]) {
        if levels.is_empty() || rect.w == 0 || rect.h == 0 {
            return;
        }
        let slot_w = (rect.w / levels.len()).max(2);
        let bar_w = (slot_w * 3 / 5).max(1);
        let mid_y = rect.y + rect.h / 2;

        for (idx, level) in levels.iter().enumerate() {
            let amp = level.clamp(0.06, 1.0);
            let bar_h = ((rect.h as f32 * amp).round() as usize).max(4);
            let bx = rect.x + idx * slot_w;
            if bx >= rect.x + rect.w {
                break;
            }
            let by = mid_y.saturating_sub(bar_h / 2);
            self.fill_rect_alpha(
                Rect {
                    x: bx,
                    y: by,
                    w: bar_w.min(rect.x + rect.w - bx),
                    h: bar_h.min(rect.h),
                },
                color,
                0.92,
            );
        }
    }

    /// Draw scaled bitmap text with optional drop shadow.
    pub fn draw_text_scaled(
        &mut self,
        x: usize,
        y: usize,
        text: &str,
        scale: usize,
        color: [u8; 3],
        shadow: Option<[u8; 3]>,
    ) {
        let s = scale.max(1);
        let ascii = normalize_vietnamese_ascii(text);
        let advance = (GLYPH_WIDTH + 1) * s;
        for (i, ch) in ascii.chars().enumerate() {
            let gx = x + i * advance;
            if gx >= self.width {
                break;
            }
            let bitmap = glyph_bitmap(ch);
            for (row_idx, row_bits) in bitmap.iter().enumerate() {
                for col_idx in 0..GLYPH_WIDTH {
                    if (row_bits >> (GLYPH_WIDTH - 1 - col_idx)) & 1 == 1 {
                        let px = gx + col_idx * s;
                        let py = y + row_idx * s;
                        if let Some(sh) = shadow {
                            self.fill_rect_alpha(
                                Rect {
                                    x: px + s / 2 + 1,
                                    y: py + s / 2 + 1,
                                    w: s,
                                    h: s,
                                },
                                sh,
                                0.72,
                            );
                        }
                        self.fill_rect_alpha(
                            Rect {
                                x: px,
                                y: py,
                                w: s,
                                h: s,
                            },
                            color,
                            1.0,
                        );
                    }
                }
            }
        }
    }

    /// Render word-by-word karaoke caption highlighting the active spoken word in an accent pill.
    pub fn draw_karaoke_caption(
        &mut self,
        box_rect: Rect,
        caption: &TimedCaption,
        local_time_sec: f64,
        accent: [u8; 3],
    ) {
        self.fill_rect_alpha(box_rect, [10, 12, 16], 0.80);
        let scale = (self.width / 255).clamp(2, 4);
        let advance = (GLYPH_WIDTH + 1) * scale;
        let line_h = (GLYPH_HEIGHT + 5) * scale;
        let inner_w = box_rect.w.saturating_sub(48);

        let mut cursor_x = box_rect.x + 24;
        let mut cursor_y = box_rect.y + 24;
        let max_x = box_rect.x + 24 + inner_w;
        let max_y = box_rect.y + box_rect.h.saturating_sub(line_h);

        for wt in &caption.words {
            let word_ascii = normalize_vietnamese_ascii(&wt.word);
            let word_w = word_ascii.chars().count() * advance;
            if cursor_x > box_rect.x + 24 && cursor_x + word_w > max_x {
                cursor_x = box_rect.x + 24;
                cursor_y += line_h;
                if cursor_y > max_y {
                    break;
                }
            }

            let is_active = local_time_sec >= wt.start_sec && local_time_sec <= wt.end_sec;
            if is_active {
                self.fill_rect_alpha(
                    Rect {
                        x: cursor_x.saturating_sub(6),
                        y: cursor_y.saturating_sub(4),
                        w: word_w + 10,
                        h: GLYPH_HEIGHT * scale + 8,
                    },
                    accent,
                    0.95,
                );
            }
            let text_color = if is_active {
                [255, 255, 255]
            } else {
                [225, 228, 234]
            };
            self.draw_text_scaled(
                cursor_x,
                cursor_y,
                &word_ascii,
                scale,
                text_color,
                Some([0, 0, 0]),
            );
            cursor_x += word_w + advance;
        }
    }

    fn apply_scene_transition(&mut self, scene: &SceneSpec, local_t: f64) {
        let trans_dur = 0.28_f64;
        if local_t >= trans_dur {
            return;
        }
        let u = (local_t / trans_dur) as f32;
        match scene.transition {
            TransitionKind::Cut => {}
            TransitionKind::Crossfade => {
                let fade_alpha = 1.0 - Easing::EaseOutCubic.sample(u);
                self.fill_rect_alpha(
                    Rect {
                        x: 0,
                        y: 0,
                        w: self.width,
                        h: self.height,
                    },
                    [6, 8, 12],
                    fade_alpha * 0.72,
                );
            }
            TransitionKind::WipeUp => {
                let eased = Easing::EaseInOutQuad.sample(u);
                let cover_h = ((1.0 - eased) * self.height as f32).round() as usize;
                if cover_h > 0 {
                    self.fill_rect_alpha(
                        Rect {
                            x: 0,
                            y: 0,
                            w: self.width,
                            h: cover_h,
                        },
                        scene.accent_rgb,
                        0.28,
                    );
                }
            }
        }
    }

    /// Render the active storyboard scene with keyframe easing, karaoke, waveform, and transitions.
    pub fn render_storyboard_frame_into(
        &mut self,
        board: &Storyboard,
        frame_idx: usize,
        audio_rms: f32,
        threads: usize,
    ) {
        let Some((scene_idx, local_t, scene_prog)) = board.locate_frame(frame_idx) else {
            return;
        };
        let scene = &board.scenes[scene_idx];
        let w = self.width;
        let h = self.height;

        self.fill_backdrop_parallel(scene.bg_top, scene.bg_bottom, frame_idx * 2, threads);

        let margin = (w / 18).max(16);
        let card_w = w.saturating_sub(margin * 2);
        let card_h = h.saturating_sub(margin * 2);
        let gold = [212, 175, 55];

        self.draw_border_rect(
            Rect {
                x: margin,
                y: margin,
                w: card_w,
                h: card_h,
            },
            4,
            gold,
        );
        self.draw_border_rect(
            Rect {
                x: margin + 12,
                y: margin + 12,
                w: card_w.saturating_sub(24),
                h: card_h.saturating_sub(24),
            },
            2,
            scene.accent_rgb,
        );

        // Keyframed slide-in header block.
        let enter_t = (local_t / 0.38).min(1.0) as f32;
        let slide = ((1.0 - Easing::EaseOutCubic.sample(enter_t)) * 42.0).round() as usize;
        let top_y = (h / 10).max(margin + 28) + slide;
        let badge_h = (h / 14).max(76);
        self.fill_rect_alpha(
            Rect {
                x: margin + 32,
                y: top_y,
                w: card_w.saturating_sub(64),
                h: badge_h,
            },
            scene.accent_rgb,
            0.92,
        );
        let title_scale = (w / 190).clamp(2, 6);
        self.draw_text_scaled(
            margin + 56,
            top_y + 22,
            &scene.badge,
            (title_scale / 2).max(2),
            [245, 245, 247],
            Some([10, 10, 10]),
        );
        self.draw_text_scaled(
            margin + 56,
            top_y + badge_h + 28,
            &scene.title,
            title_scale,
            [245, 245, 247],
            Some([8, 8, 8]),
        );

        // Center audio-reactive spectrum bars.
        let phase = frame_idx as f32 * 0.24;
        let mut levels = [0.0_f32; 24];
        for (idx, level) in levels.iter_mut().enumerate() {
            let wave = ((phase + idx as f32 * 0.52).sin() * 0.5 + 0.5).powf(1.15);
            *level = (0.14 + wave * 0.86) * (0.40 + 0.60 * audio_rms.clamp(0.0, 1.0));
        }
        let wf_h = (h / 6).max(80);
        self.draw_waveform_bars(
            Rect {
                x: margin + 48,
                y: h / 2 - wf_h / 2,
                w: card_w.saturating_sub(96),
                h: wf_h,
            },
            &levels,
            gold,
        );

        // Bottom karaoke caption panel inside mobile safe zone.
        let cap_box = Rect {
            x: margin + 32,
            y: h.saturating_sub(margin + (h / 7).max(120) + h / 9),
            w: card_w.saturating_sub(64),
            h: (h / 7).max(120),
        };
        if let Some(cap) = scene
            .captions
            .iter()
            .find(|c| local_t >= c.start_sec && local_t <= c.end_sec)
            .or_else(|| scene.captions.last())
        {
            self.draw_karaoke_caption(cap_box, cap, local_t, scene.accent_rgb);
        }

        // Bottom progress bar spanning the full reel duration.
        let total_frames = (board.total_duration_sec() * board.fps as f64)
            .round()
            .max(1.0) as f32;
        let global_prog = ((frame_idx as f32 + scene_prog * 0.01) / total_frames).clamp(0.0, 1.0);
        self.draw_progress_bar(
            Rect {
                x: margin + 48,
                y: h.saturating_sub(margin + 48),
                w: card_w.saturating_sub(96),
                h: 12,
            },
            global_prog,
            [48, 56, 70],
            scene.accent_rgb,
        );

        self.apply_scene_transition(scene, local_t);
    }

    /// Compute the standard deviation of luma values (non-blank frame sanity check).
    pub fn luma_std(&self) -> f32 {
        let count = self.width * self.height;
        if count == 0 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for px in self.rgb.as_chunks::<3>().0 {
            let y = 0.299 * px[0] as f64 + 0.587 * px[1] as f64 + 0.114 * px[2] as f64;
            sum += y;
            sum_sq += y * y;
        }
        let mean = sum / count as f64;
        (sum_sq / count as f64 - mean * mean).max(0.0).sqrt() as f32
    }

    /// Write the current RGB24 buffer to a binary PPM (`P6`) image file.
    pub fn write_ppm(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(path)?;
        write!(file, "P6\n{} {}\n255\n", self.width, self.height)?;
        file.write_all(&self.rgb)?;
        Ok(())
    }
}
