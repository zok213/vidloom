//! Motion-aware inpainting algorithm router (STTN vs. LaMa vs. ProPainter).

/// Target inpainting backend chosen for a video segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InpaintAlgorithm {
    /// Fast spatio-temporal transformer; best default for low/medium motion live-action.
    Sttn {
        /// Skip repeated OCR detection when a fixed subtitle bounding box is known.
        skip_detection: bool,
    },
    /// Edge-preserving single-image inpainting optimal for flat 2D animation.
    LaMa,
    /// Flow-guided heavy inpainting reserved for high camera jitter or whip pans.
    ProPainter,
}

/// Threshold configuration controlling algorithm routing decisions.
#[derive(Debug, Clone, Copy)]
pub struct MotionConfig {
    /// Effective motion score above which ProPainter is selected.
    pub motion_threshold: f32,
    /// Motion variance/jitter above which ProPainter is selected.
    pub variance_threshold: f32,
    /// Mean HSV saturation (0..=255) indicating stylized 2D animation.
    pub animation_sat_threshold: f32,
    /// Edge gradient variance ceiling indicating flat cel-shaded animation.
    pub animation_edge_var_ceiling: f32,
    /// Whether fixed bounding boxes may bypass per-frame detection.
    pub allow_skip_detection: bool,
}

impl Default for MotionConfig {
    fn default() -> Self {
        Self {
            motion_threshold: 12.0,
            variance_threshold: 8.5,
            animation_sat_threshold: 110.0,
            animation_edge_var_ceiling: 250.0,
            allow_skip_detection: true,
        }
    }
}

/// Quantitative motion and texture metrics extracted from consecutive RGB24 frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionMetrics {
    /// Mean absolute luma difference scaled into optical-flow-equivalent units.
    pub effective_motion: f32,
    /// Standard deviation of temporal luma delta (jitter indicator).
    pub motion_variance: f32,
    /// Mean HSV saturation (`0.0..=255.0`).
    pub mean_saturation: f32,
    /// Variance of Sobel/Laplacian-like edge magnitude.
    pub edge_variance: f32,
}

/// Final routing verdict for a frame segment.
#[derive(Debug, Clone, PartialEq)]
pub struct InpaintDecision {
    /// Selected inpainting backend.
    pub algorithm: InpaintAlgorithm,
    /// Aggregated motion/texture metrics across sampled pairs.
    pub metrics: MotionMetrics,
    /// Whether the segment exceeded the high-motion threshold.
    pub is_high_motion: bool,
    /// Whether the segment matched flat 2D animation heuristics.
    pub is_animation: bool,
    /// Human-readable explanation of the decision.
    pub reason: String,
}

#[inline]
fn luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32
}

/// Compute temporal motion and flat-animation texture metrics between two RGB24 frames.
pub fn compute_frame_motion(
    prev_rgb: &[u8],
    curr_rgb: &[u8],
    width: usize,
    height: usize,
) -> MotionMetrics {
    let pixel_count = width * height;
    if pixel_count == 0 || prev_rgb.len() < pixel_count * 3 || curr_rgb.len() < pixel_count * 3 {
        return MotionMetrics {
            effective_motion: 0.0,
            motion_variance: 0.0,
            mean_saturation: 0.0,
            edge_variance: 0.0,
        };
    }

    let mut diff_sum = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    let mut sat_sum = 0.0_f64;
    let mut gray = Vec::with_capacity(pixel_count);

    for (p, c) in prev_rgb[..pixel_count * 3]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(curr_rgb[..pixel_count * 3].as_chunks::<3>().0.iter())
    {
        let lp = luma(p[0], p[1], p[2]);
        let lc = luma(c[0], c[1], c[2]);
        let d = (lc - lp).abs() as f64;
        diff_sum += d;
        diff_sq += d * d;
        gray.push(lc);

        let max_c = c[0].max(c[1]).max(c[2]) as f64;
        let min_c = c[0].min(c[1]).min(c[2]) as f64;
        let sat = if max_c > 0.0 {
            (max_c - min_c) / max_c * 255.0
        } else {
            0.0
        };
        sat_sum += sat;
    }

    let mean_diff = diff_sum / pixel_count as f64;
    let var_diff = (diff_sq / pixel_count as f64 - mean_diff * mean_diff).max(0.0);
    let std_diff = var_diff.sqrt();

    let mut edge_sum = 0.0_f64;
    let mut edge_sq = 0.0_f64;
    let mut edge_count = 0usize;
    if width >= 3 && height >= 3 {
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let idx = y * width + x;
                let lap = (gray[idx - 1] + gray[idx + 1] + gray[idx - width] + gray[idx + width]
                    - 4.0 * gray[idx]) as f64;
                edge_sum += lap;
                edge_sq += lap * lap;
                edge_count += 1;
            }
        }
    }
    let edge_var = if edge_count > 0 {
        let m = edge_sum / edge_count as f64;
        (edge_sq / edge_count as f64 - m * m).max(0.0)
    } else {
        0.0
    };

    MotionMetrics {
        effective_motion: (mean_diff * 0.25) as f32,
        motion_variance: (std_diff * 0.25) as f32,
        mean_saturation: (sat_sum / pixel_count as f64) as f32,
        edge_variance: edge_var as f32,
    }
}

/// Evaluate a slice of RGB24 frames and pick the optimal inpainting backend.
pub fn route_segment(
    frames: &[&[u8]],
    width: usize,
    height: usize,
    has_fixed_box: bool,
    known_animation: Option<bool>,
    cfg: &MotionConfig,
) -> InpaintDecision {
    if frames.len() < 2 {
        let skip = has_fixed_box && cfg.allow_skip_detection;
        return InpaintDecision {
            algorithm: InpaintAlgorithm::Sttn {
                skip_detection: skip,
            },
            metrics: MotionMetrics {
                effective_motion: 0.0,
                motion_variance: 0.0,
                mean_saturation: 0.0,
                edge_variance: 0.0,
            },
            is_high_motion: false,
            is_animation: known_animation.unwrap_or(false),
            reason: "Insufficient frame pairs; defaulting to STTN".to_string(),
        };
    }

    let step = (frames.len() / 6).max(1);
    let mut motion_acc = 0.0_f32;
    let mut var_acc = 0.0_f32;
    let mut sat_acc = 0.0_f32;
    let mut edge_acc = 0.0_f32;
    let mut pairs = 0usize;

    let mut i = 0;
    while i + 1 < frames.len() {
        let m = compute_frame_motion(frames[i], frames[i + 1], width, height);
        motion_acc += m.effective_motion;
        var_acc += m.motion_variance;
        sat_acc += m.mean_saturation;
        edge_acc += m.edge_variance;
        pairs += 1;
        i += step;
    }

    let n = pairs.max(1) as f32;
    let metrics = MotionMetrics {
        effective_motion: motion_acc / n,
        motion_variance: var_acc / n,
        mean_saturation: sat_acc / n,
        edge_variance: edge_acc / n,
    };

    let is_high_motion = metrics.effective_motion > cfg.motion_threshold
        || metrics.motion_variance > cfg.variance_threshold;
    let is_animation = known_animation.unwrap_or(
        metrics.mean_saturation > cfg.animation_sat_threshold
            && metrics.edge_variance < cfg.animation_edge_var_ceiling,
    );

    let (algorithm, reason) = if is_high_motion {
        (
            InpaintAlgorithm::ProPainter,
            "High temporal motion/jitter detected; escalating to flow-guided ProPainter"
                .to_string(),
        )
    } else if is_animation {
        (
            InpaintAlgorithm::LaMa,
            "Flat high-saturation animation detected; routing to edge-preserving LaMa".to_string(),
        )
    } else {
        let skip = has_fixed_box && cfg.allow_skip_detection;
        (
            InpaintAlgorithm::Sttn {
                skip_detection: skip,
            },
            if skip {
                "Low-motion live scene with fixed subtitle box; STTN skip-detection enabled"
                    .to_string()
            } else {
                "Low-motion live scene; routing to default STTN".to_string()
            },
        )
    };

    InpaintDecision {
        algorithm,
        metrics,
        is_high_motion,
        is_animation,
        reason,
    }
}
