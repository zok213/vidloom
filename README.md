# vidloom

[![CI](https://github.com/zok213/vidloom/actions/workflows/ci.yml/badge.svg)](https://github.com/zok213/vidloom/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/vidloom.svg)](https://crates.io/crates/vidloom)
[![docs.rs](https://docs.rs/vidloom/badge.svg)](https://docs.rs/vidloom)
![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)
![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

**Browser-free, multi-threaded pure-Rust video editing & localization engine (`v0.4.0`)** unifying automated short-form video workflows — silence jump-cuts, parallel FFmpeg batch clipping, karaoke localization, motion inpaint routing, and CapCut draft compilation — without Headless Chromium, Node.js, or Python runtime dependencies.

```bash
cargo install vidloom
```

## Verified CI Benchmarks (`ubuntu-latest`, `--release`, `1080×1920`)

Measured automatically in [GitHub Actions CI #2](https://github.com/zok213/vidloom/actions/runs/50963281462):

| Workload | Config | Elapsed | Throughput | Memory |
| :--- | :--- | :---: | :---: | :---: |
| Pure-Rust Compositor (`bench`) | `1 thread`, `60 frames` | `155.2 ms` | **`386.55 FPS`** | `5.93 MiB` reused (zero per-frame alloc) |
| Pure-Rust Compositor (`bench`) | `4 threads`, `60 frames` | `119.7 ms` | **`501.12 FPS`** (`1.30×`) | `5.93 MiB` reused (zero per-frame alloc) |
| End-to-End 3-Scene MP4 Pipe (`demo`) | `4 threads`, `90 frames` + WAV + H.264/AAC | `1115.4 ms` | **`80.69 FPS`** | `1 MiB` buffered `pipe:0` |

## Five Unified Workflows + Native Rust Compositor

```text
  SRT / Transcript ──▶ clipper.rs      (1. Highlight slicer & chapters)
  CSV / Script     ──▶ storyboard.rs   (2. Multi-scene reel + transitions)
                   ──▶ localize.rs     (3. Glossary, pacing checks & karaoke {\k} ASS/SRT)
  Frames / GPU     ──▶ motion.rs       (4. STTN / LaMa / ProPainter router)
                   ──▶ vram_tuner.rs   (   VRAM tiering & OOM recovery state machine)
  Timeline         ──▶ draft.rs        (5. Keyframed CapCut draft JSON + agent schema)
  Audio & Pixels   ──▶ audio_dsp.rs    (   Native PCM envelope ducking + -1.5 dBFS limiter)
                   ──▶ silence.rs      (   WAV PCM reader, RMS silence detector & jump-cut graph)
                   ──▶ compositor.rs   (6. Multi-threaded RGB24 keyframe + karaoke engine)
                   ──▶ video_ops.rs    (   Parallel --jobs N FFmpeg worker pool + manifest.json)
                           │
                           ▼  1 MiB buffered rawvideo rgb24 (pipe:0, stderr=null)
                      pipe_encoder.rs  ──▶ FFmpeg (libx264 / h264_nvenc + AAC) + cover PNG
```

| Workflow Module | What It Does |
| :--- | :--- |
| `src/clipper.rs` | Parses SRT cues, scores viral/keypoint windows, snaps cuts to punctuation/pause boundaries, emits ranked clip proposals & chapter timestamps |
| `src/storyboard.rs` | Builds multi-scene reels (`9:16` / `4:5` / `16:9`) with `Cut`, `Crossfade`, and `WipeUp` transitions from CSV or scripts |
| `src/localize.rs` | Applies domain glossaries, enforces dubbing/reading pacing (`CPS` & `syl/s`), distributes word-level timings, exports `.srt` & karaoke `{\k}` `.ass` |
| `src/motion.rs` & `src/vram_tuner.rs` | Routes segments to `Sttn { skip_detection }`, `LaMa`, or `ProPainter` via temporal delta/jitter/saturation/edge heuristics; deterministically handles CUDA OOM step-downs |
| `src/draft.rs` | Compiles multi-track CapCut/JianYing `draft_content.json` + `draft_meta_info.json` with keyframe curves (`alpha`, `position_y`), plus `vidloom schema` for n8n/AI agents |
| `src/compositor.rs` & `src/audio_dsp.rs` | Parallel row-band rendering (`std::thread::scope`), single reused `5.93 MiB` `1080×1920` RGB24 buffer, integer fixed-point alpha blending, word-by-word karaoke pills, stereo PCM envelope ducking & EBU R128 filtergraph |
| `src/silence.rs` | Zero-dep RIFF/WAVE 16-bit PCM reader, sliding-window RMS silence detector (`-35 dBFS` default), padded keep-segments, deterministic JSON report & single-pass FFmpeg `select`/`aselect` jump-cut filtergraph |
| `src/video_ops.rs` | Real `16:9 -> 9:16` `CenterCrop`/`BlurPad` transcoding, parallel `--jobs N` FFmpeg worker pool (`std::thread::scope`), CapCut draft export, and structured `manifest.json` batch report |

## Quickstart

```bash
# Inspect real source media metadata via ffprobe
cargo run --release -- probe --input path/to/video.mp4

# Detect silences in a 16-bit PCM WAV & emit jump-cut FFmpeg filtergraph + JSON report
cargo run --release -- trim-silence --input path/to/audio.wav --out out/silence --threshold-db -35 --min-silence 0.4 --pad 0.08

# Real 16:9 -> 9:16 blur-pad auto-clip slicer with parallel workers + karaoke ASS + manifest.json
cargo run --release -- auto-clip --input video.mp4 --srt examples/sample_transcript.srt --out out/clips --ratio 9:16 --blur-pad --max-clips 2 --jobs 2

# Batch render CSV scenes with real footage (add --nvenc for NVIDIA GPU or --dry-run)
cargo run --release -- render --csv examples/sample_scenes.csv --out out/batch --blur-pad --jobs 2

# Single-thread vs. multi-thread 1080x1920 benchmark (no FFmpeg needed)
cargo run --release -- bench --frames 60 --width 1080 --height 1920

# Extract ranked highlight clips & chapters from an SRT transcript
cargo run --release -- clip --srt examples/sample_transcript.srt --out out/clips

# Compile storyboard -> karaoke ASS, SRT, CapCut draft JSON, and EBU R128 filtergraph
cargo run --release -- plan --csv examples/sample_scenes.csv --out out/plan

# Motion routing & CUDA OOM recovery walkthrough
cargo run --release -- route-demo

# Export JSON tool schema for n8n / AI-agent orchestration
cargo run --release -- schema

# Full 6-stage demo: 3-scene 90-frame 1080x1920 MP4 + ducked WAV + PNG cover + CapCut draft
cargo run --release -- demo --out out/demo --frames-per-scene 30 --fps 30
```

## Demo Samples

Animated `9:16` previews illustrating `vidloom`'s core pipelines (`demo` 3-scene storyboard compositor with `Cut -> Crossfade -> WipeUp` + karaoke `{\k}` pills, and `auto-clip --blur-pad` converting `16:9` widescreen footage into vertical `9:16` reels):

<p align="center">
  <img src="assets/demo_reel_9x16.gif" alt="vidloom 3-scene 9:16 reel demo" width="260" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/demo_autoclip_blurpad.gif" alt="vidloom 16:9 to 9:16 blur-pad auto-clip demo" width="260" />
  <br/>
  <sub>Left: 3-scene <code>9:16</code> reel (<code>Cut &rarr; Crossfade &rarr; WipeUp</code> + karaoke pills) &nbsp;|&nbsp; Right: <code>16:9 &rarr; 9:16</code> Gaussian blur-pad auto-clip</sub>
</p>

<p align="center">
  <img src="assets/preview_storyboard.png" alt="vidloom 3-scene 9:16 storyboard preview" width="860" />
</p>

## License

MIT — see [LICENSE](LICENSE).
