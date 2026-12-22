//! Adaptive hardware/VRAM batch tuner and OOM recovery state machine for ASR.

/// Target compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// NVIDIA CUDA GPU acceleration.
    Cuda,
    /// CPU fallback execution.
    Cpu,
}

/// Numeric precision used during inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeType {
    /// Half-precision floating point.
    Float16,
    /// 8-bit quantized integer inference.
    Int8,
}

/// Snapshot of probed GPU/VRAM availability.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuSnapshot {
    /// Whether CUDA acceleration is available.
    pub cuda_available: bool,
    /// Reported device name.
    pub device_name: String,
    /// Total VRAM in GiB.
    pub total_vram_gb: f32,
    /// Currently free VRAM in GiB.
    pub free_vram_gb: f32,
}

/// Resolved execution parameters for batched speech transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrPlan {
    /// Number of audio chunks decoded concurrently.
    pub batch_size: usize,
    /// Inference precision.
    pub compute_type: ComputeType,
    /// Execution device.
    pub device: Device,
    /// Beam search width.
    pub beam_size: usize,
    /// Chunk window duration in seconds.
    pub chunk_size_sec: usize,
    /// Target ISO language code.
    pub language: String,
    /// Diagnostic rationale for this configuration.
    pub reason: String,
}

/// Stateful heuristic controller that balances VRAM safety and throughput.
#[derive(Debug, Clone, Copy)]
pub struct VramTuner {
    /// Minimum allowed batch size before precision/device downgrade.
    pub min_batch_size: usize,
    /// Maximum allowed batch size when scaling upward.
    pub max_batch_size: usize,
    /// Real-time factor threshold below which batch size can grow.
    pub fast_rtf_threshold: f32,
    /// Minimum free VRAM (GiB) required before scaling batch size up.
    pub min_headroom_gb: f32,
}

impl Default for VramTuner {
    fn default() -> Self {
        Self {
            min_batch_size: 1,
            max_batch_size: 64,
            fast_rtf_threshold: 0.15,
            min_headroom_gb: 3.0,
        }
    }
}

impl VramTuner {
    /// Derive a safe initial execution plan from hardware specs.
    pub fn resolve_initial_plan(&self, gpu: &GpuSnapshot, language: &str) -> AsrPlan {
        if !gpu.cuda_available {
            return AsrPlan {
                batch_size: 4,
                compute_type: ComputeType::Int8,
                device: Device::Cpu,
                beam_size: 1,
                chunk_size_sec: 20,
                language: language.to_string(),
                reason: "No CUDA device detected; using constrained CPU int8 mode".to_string(),
            };
        }

        let (batch_size, compute_type) = if gpu.total_vram_gb >= 16.0 {
            (32, ComputeType::Float16)
        } else if gpu.total_vram_gb >= 8.0 {
            (16, ComputeType::Float16)
        } else if gpu.total_vram_gb >= 4.0 {
            (8, ComputeType::Int8)
        } else {
            (2, ComputeType::Int8)
        };

        AsrPlan {
            batch_size,
            compute_type,
            device: Device::Cuda,
            beam_size: 5,
            chunk_size_sec: 30,
            language: language.to_string(),
            reason: format!(
                "Tiered for {} ({:.1} GiB VRAM)",
                gpu.device_name, gpu.total_vram_gb
            ),
        }
    }

    /// Deterministically step down parameters after a CUDA out-of-memory error.
    pub fn adapt_on_oom(&self, current: &AsrPlan) -> AsrPlan {
        let mut next = current.clone();
        if current.device == Device::Cpu {
            next.batch_size = (current.batch_size / 2).max(self.min_batch_size);
            next.reason = "Already on CPU; halved batch size".to_string();
            return next;
        }

        if current.batch_size > self.min_batch_size {
            next.batch_size = (current.batch_size / 2).max(self.min_batch_size);
            next.reason = format!(
                "OOM recovery: halved batch {} -> {}",
                current.batch_size, next.batch_size
            );
        } else if current.compute_type == ComputeType::Float16 {
            next.compute_type = ComputeType::Int8;
            next.reason = "OOM recovery: switched float16 -> int8".to_string();
        } else {
            next.device = Device::Cpu;
            next.beam_size = 1;
            next.reason = "OOM recovery: exhausted GPU headroom; fell back to CPU int8".to_string();
        }
        next
    }

    /// Scale batch size up when measured RTF is well below real-time and VRAM allows.
    pub fn adapt_on_throughput(&self, current: &AsrPlan, rtf: f32, free_vram_gb: f32) -> AsrPlan {
        let mut next = current.clone();
        if current.device == Device::Cuda
            && rtf < self.fast_rtf_threshold
            && free_vram_gb > self.min_headroom_gb
            && current.batch_size < self.max_batch_size
        {
            next.batch_size = (current.batch_size * 2).min(self.max_batch_size);
            next.reason = format!(
                "High headroom (RTF={rtf:.2}, free={free_vram_gb:.1} GiB); scaled batch {} -> {}",
                current.batch_size, next.batch_size
            );
        }
        next
    }
}
