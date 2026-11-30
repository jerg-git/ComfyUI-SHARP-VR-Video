# v0.4.1 — Parallel off-axis compatibility hotfix

- Fix a v0.4.0 regression affecting neutral Parallel off-axis presets (including Mixed Shots and Comfortable) when optional GPU-packed export falls back to binary PLY. Check the actual geometry payload per frame, not only browser capability, before enabling single-context rendering.
- Keep Temporal Detail Stabilization available for ordinary SHARP PLY through the existing dual-context multi-view capture path, including calibration and Meta Batch. CuPy remains optional. The optimized packed path, stereo parameters, stabilization algorithm, workflow defaults, and model/engine setup are unchanged.
- Restart ComfyUI and reload the main browser page after updating. Actual browser/GPU compatibility on the affected user's setup remains to be verified.

---

# v0.4.0 — Temporal Detail Stabilization & faster rendering

## Highlights

- New **Temporal Detail Stabilization** On/Off control, enabled by default for new nodes and the sample workflow. Reduces binocular fine-detail jitter; turn Off for faster conversion or non-neutral camera settings. Existing explicit Off choices and old workflows without the setting retain their behavior.
- One-time hardware-adaptive reference resolution calibration, preferred CPU-parallel structural correction, and ordered overlap with reconstruction and rendering. Standard nominal floor 129,600 pixels; up to 259,200 when timing and correctness gates allow. Settings and temporal history carry through Meta Batch.
- Faster single-context browser renderer, shared GPU geometry/sorting, persistent sorting and deferred drawing. Benefits compatible unstabilized conversion too.
- Existing TensorRT setup, node IDs, audio and queue management retained. No new mandatory model or engine downloads.

## Tested performance (RTX 5080)

- Controlled 60-frame renderer tests: raw ~2.46 to 3.11 FPS (+26%); optimized raw, center and stabilized captures pixel-identical in those tests.
- 120-frame portrait Meta Batch production run: 3.34 FPS in the second chunk, vs 2.60 FPS in rc.4. rc.9 calibration completed in 4.85 s excluding warmup, selected 270 × 480 and exact sampled CPU Parallel parity. Final audio delivered in the logs. Performance excludes startup/encoding and varies by hardware and footage.

## Notes

Stabilization is supported with fixed neutral Parallel off-axis cameras, unit depth/splat scale and zero dolly/orbit. Turn it Off for other camera configurations or if the renderer/OpenCV/atlas requirements are not met. It does not remove global depth drift or camera shake. Short calibration samples cannot guarantee full-video numerical equivalence or optimal settings. Target under 10 s, cooperative cutoff 20 s excluding warmup. Existing TensorRT setup is reusable. Restart ComfyUI after updating; reload the main page if stale workers are detected. See README for setup and limitations.

---

# v0.4.0-rc.9 — Calibration worker readiness fix

- Remove the hidden one-second worker startup deadline; wait within the shared 20-second cooperative budget instead. The isolated reference audit no longer waits for a replay readiness handshake.
- Warm the first temporal sample before signaling readiness. Synchronize the two measured samples with reconstruction replay, and report `worker_warmup` separately in the trial log. Stop and release the worker on timeout or error; close the engine and cancel outstanding captures.
- Production CPU Parallel, 129600-pixel quality floor, numerical/overlap gates, grid order, target under 10 seconds and locked Meta Batch settings unchanged. No new optional launches after nine seconds. Cleanup of nonpreemptible work may overrun the soft cutoff.
- 23 production CPU/mock tests passed including delayed worker startup (>1 second), warmup barrier and deadline cleanup. Live GPU calibration and higher grid selection remain unverified.

# v0.4.0-rc.8 — Preserve the proven fast path

- CPU Parallel is the default plan even if calibration is skipped or times out. A completed incompatible numerical/device audit selects reference instead. Timeout before a completed audit retains CPU Parallel at the quality floor; this is a deliberate default based on rc.5 evidence, not a per-video parity guarantee.
- Prime the actual middle-sample inference generator before starting the calibration timer; reuse its first geometry. Log warmup separately. TensorRT initialization and first-inference export validation no longer consume the tuning budget. No duplicate reconstruction of the warmup sample within the initial capture pass.
- Aim under 10 s, no new optional trials after 9 s, cooperative cutoff 20 s excluding warmup. Already running operations cannot be forcibly preempted. Native higher grids get priority, optional full CPU composition is considered only if the chosen grid's cached samples and budget remain available.
- Existing quality floor, numerical gates, overlap gates, locked Meta Batch state, UI/default Off and renderer unchanged. 21 production CPU/mock regressions passed, including simulated 16.72 s cold start, timeout retaining CPU Parallel, and fallback on a completed incompatible audit. Live GPU validation pending.

# v0.4.0-rc.7 — Restore preferred CPU-parallel backend

- Based on rc.5 production path; retain its exact-output CPU-parallel proposals after sample correctness audit, regardless of noisy short-probe timing. Keep reference on failed or incomplete parity checks. Reference audit uses cached native samples without a redundant reconstruction replay.
- Retain rc.6 full CPU-parallel mode and narrow numerical gate. Optional backend change or larger native grid needs at least 15% timed worker/inference overlap and measured benefit or <=5% replay timing allowance against the chosen floor. No optional timing-based selection when the overlap is inadequate. Higher grids require their own reference parity check.
- Three unique middle frames, quality floor unchanged, target under 10 seconds and cooperative 15-second cutoff. No output frames from calibration. Grid and backend locked across Meta Batch.
- 20 CPU/mock regressions, persistent sort and compilation passed; Windows GPU calibration and performance remain unverified. Default Off and current UI label unchanged pending final release.

# v0.4.0-rc.6 — Balanced pipeline calibration

- New fully CPU parallel backend combines rc.5 per-eye CPU proposal parallelism and planar propagation with rc.4 optimized CPU composition. CUDA hybrid reference and CPU-parallel CUDA compositor remain available.
- Probe identical middle three source frames twice with bounded production-style FIFO capture and ordered stabilization, including RGB-to-float writes. Compare warm completion cadence and total replay wall; short replay fill/drain and repeated frames limit predictive accuracy. No probe output or temporal state leaks into conversion.
- CPU-only candidate may qualify with tightly bounded rounding tolerances, complete finite correction-field/pair audits and same capture hashes. Hybrid still requires exact RGB. No claim of full-video perceptual equivalence.
- Higher native grids qualify only when measured warm cadence, replay wall and worker time meet the floor-relative gate with 5% noise allowance; optimized higher-grid candidates are also checked against reference using the identical first three captured samples. Retain floor on failure. Aim under 10 seconds; no new trials after 9 seconds, cooperative 15-second cutoff. No thread/global setting or UI changes.
- 19 CPU/mock production tests passed. Real CUDA performance, selected grid, long-run parity and calibration duration still require live test.

# v0.4.0-rc.5 — Structural processing optimization

- Planar scalar CPU surface propagation uses the same four diffusion iterations, gates, weights and arithmetic order as the original NumPy implementation, with contiguous planes and reused iteration scratch. CPU synthetic parity and timing verified.
- Probe CPU surface only (CUDA guard and compositor unchanged), parallel per-eye CPU proposals (CUDA compositor unchanged), full CPU, and optional serial CPU proposals. Only exact RGB matches with nontrivial correction, comparable overlap and improved worker/replay timing can be selected. The original reference remains the default fallback.
- Log RGB mean/max error, fraction of channels differing by more than 1, consecutive error-image change and low-grid correction/paired-edge field differences. These are diagnostic proxies, not measured temporal jitter, depth retention or visual equivalence. No approximate parity relaxation.
- Calibrate using native center capture at the tested resolution, not resized maximum-grid samples. Same three first-batch frames, quality floor, 9 s launch target/15 s cooperative cutoff, locked mode/grid, no UI or global thread changes. Log per-eye summed structural work (can overlap; not additive with wall times).
- 16 CPU/mock regression tests, persistent sort and compilation passed. Actual CUDA parity, full-pipeline speedup, timing and visual quality remain unverified. No cross-frame precompute or new dependencies. Finish active jobs before upgrading.

# v0.4.0-rc.4 — Stabilization efficiency and concurrent calibration

- Specialized zero-residual composition skips redundant old-disparity and zero-residual interpolation/remapping. Nonzero residual uses the original compositor. Paired-edge blending and RGB interpolation remain unchanged.
- Compare reference, specialized hybrid and CPU-only modes on three cached samples while replaying inference and browser capture. Promote only exact RGB matches with nontrivial correction, observed overlap, >3% faster worker timing and no >3% replay wall regression. Keep selected backend and grid across video chunks.
- Preserve rc.2 grid quality floor and add a 162k intermediate candidate. Target under 10 s, 15 s cooperative cutoff; no guarantee for an already-running operation.
- Log disparity, proposal, composition, residual and accelerator timings. Existing UI default Off, audio, queue, renderer and temporal algorithm unchanged. Final release label/default changes remain deferred.
- 13 CPU/mock production tests, persistent sort and compilation passed. Actual GPU parity, replay duration and speed remain unverified. No new dependencies. Finish active jobs before upgrading.

# v0.4.0-rc.3 — Automatic analysis sizing

- Replace the strength slider with an Off/On toggle in the existing widget slot. Off is default; old nonzero values migrate to On (full correction).
- One calibration on the middle three frames of the first chunk or single batch. Aspect-aware candidate grids up to 259,200 pixels; 129,600-pixel rc.2 grid is fallback. Choose largest measured grid within 85% of estimated upstream frame interval or fastest completed grid if none fit. Lock native center and analysis grid for video; never recalibrate on a continuing chunk. Samples are not output frames and trial engines are discarded.
- Target under 10 s, cooperative cutoff at 15 s. No new trials after 9 s; browser timeout bounded by remaining budget. Running non-preemptible operations and initial model setup may exceed this target. Short clips and incomplete probes fall back. Log candidates, elapsed time and chosen grid separately from conversion timing.
- Existing OpenCV thread allocation and user-selected worker count are unchanged to avoid process-wide side effects and unreliable short-sample concurrency decisions. No new backend or dependencies.
- CPU/mocked regression checks passed. Real GPU calibration time, chosen size, speed and visual quality remain unverified. Finish current jobs before upgrading.

# v0.4.0-rc.2 — Aspect-aware reference resolution

- Cap stabilization analysis and center capture at 129,600 pixels while retaining the 480-pixel width ceiling and full-resolution stereo output. Existing 16:9 and wider landscape reference sizes remain unchanged.
- Log actual reference size and include it in the verified Meta Batch history signature. No change to the UI, rendering algorithm, inference backend, audio or queue handling.
- Portrait/square reference quality and actual speedup are not live-validated. Finish current jobs on rc.1 before installing rc.2.

# v0.4.0-rc.1 — Release candidate

- Promotes the v0.3.31 single-context renderer for eligible packed neutral parallel off-axis capture; automatic legacy fallback for other settings and workers.
- Optional stereo stabilization (strength 0 by default, 100 = validated DisparityLite). One capture job per frame with low-resolution center reference, bounded ordered overlap and continuous verified Meta Batch history.
- Original production node names, sockets, audio, FPS, inference backend and Queue Manager integration retained. Private tournament nodes/workflows removed. No batch-2 engine, CUDA graphs or GlobalShift in the release path.
- CPU integration tests and prior live rendering parity passed; RC itself requires live production validation. See README and internal handoff for constraints.

# SHARP VR Video v0.3.0 — Faster high-resolution stereo video

Major high-resolution rendering update, building on the v0.2.x performance improvements.

## What's new

- **Up to 4.8x faster 4K-per-eye rendering pipeline** in development benchmarks: lossless raw RGBA transfer replaces the expensive PNG path for frames up to 128 MiB. No global HTTP upload limit changes.
- **Dual render workers**: `2 (default)` overlaps stereo frame jobs while keeping neural inference sequential and output frame order intact. A second embedded browser worker starts on demand. `1 (compatibility)` remains available; the existing dedicated renderer launchers are optional.
- **Per-eye render resolution**: Source, 720p, 1080p, 1440p, 2160p (4K), or Custom. Preserves aspect ratio and camera framing; native Gaussian re-rendering, not an AI upscaler.
- **Optional TensorRT for RTX (ONNX FP16)**: use a trusted, locally built engine on supported Windows NVIDIA RTX systems. Auto discovers an FP16-compatible local engine in `models/sharp/tensorrt` or a custom folder and falls back to PyTorch if initial engine setup fails. It never switches silently mid-video. Explicit TensorRT mode reports errors. Preview remains PyTorch.
- Retains parallel-projection fixes, optional CuPy acceleration, camera animation, audio/FPS, VHS Meta Batch support and Queue Manager protection. Existing workflow and mandatory dependencies unchanged.

## Development benchmark (RTX 5080)

| Output per eye | Earlier v0.2.12 test, 1 worker | v0.2.14 test, 2 workers | Throughput improvement |
|---|---:|---:|---:|
| 1080p | 0.400 s/frame | 0.262 s/frame | 1.53x |
| 1440p | 0.503 s/frame | 0.276 s/frame | 1.82x |
| 4K (7680 x 2160 SBS) | 1.505 s/frame | 0.313 s/frame | 4.81x |

Same 720p source clip, 64 frames, Meta Batch 32, warmed second batch, TensorRT FP16 and CuPy, dedicated renderer windows. At 4K, raw capture with one worker reached 0.489 s/frame before enabling the second worker. All 64 decoded RGB frame MD5 checksums, timestamps and durations matched exactly between the one- and two-worker 4K outputs. This verifies output equivalence for that clip/configuration, not general TensorRT-vs-PyTorch equivalence or all hardware. Times exclude startup, video input and final encoding; results vary. The new embedded-worker startup path is not the one used for these benchmark numbers.

## Upgrade

Update the extension, restart ComfyUI and hard-refresh (Ctrl+F5). Keep a ComfyUI browser page open. Two workers are the default for new nodes; select one if needed for compatibility. close any old dedicated windows first, as the server prefers dedicated workers when present. For 4K use smaller VHS Meta Batches (16–32 depending on RAM). No TensorRT installation is required; ordinary PyTorch workflows still work. Optional TensorRT setup instructions are in the README; extract the separate kit into `ComfyUI/models/sharp/tensorrt` for automatic discovery. Apple's model license limits use to non-commercial scientific research and academic development.

The consolidated build passed local bridge, ordering, cancellation, timeout, audio/timeline and mocked Auto-selection checks. Actual integrated embedded-WebGL startup, NVIDIA engine initialization and wider hardware compatibility require live testing. Silent clips can still trigger upstream VHS lazy-audio cache warnings.

# v0.2.10 — Parallel stereo rendering fix and renderer launcher

- Added a **Launch optimized renderer (Windows)** button on the batch node to open the optional isolated browser renderer without leaving the workflow. Direct local Windows connections only; manual BAT and ordinary dedicated renderer options remain available.
- Fixed black speckling around bright specular highlights observed with parallel off-axis stereo, using precise float32 depth sorting and more robust Gaussian projection shader math.
- Added Windows display-awake protection during active rendering and an optional isolated Chrome/Edge renderer launcher to reduce background throttling. Normal Windows power settings remain unchanged.
- Safe batch RGB clipping before 8-bit conversion. No highlight compression or cosmetic repair is applied.
- Retains the v0.2.0 speedups, optional CuPy acceleration, existing camera controls, audio/FPS handling, VHS Meta Batch compatibility and Queue Manager protection.
- No new mandatory dependencies or changes to the included workflow.

The renderer fix was visually verified in v0.2.8 on an RTX 5080: all 40 frames of the affected 1400 x 784 clip completed, with warm processing times of 0.440–0.461 seconds/frame. The two fixes were tested together, so their individual contributions are not isolated. Broader compatibility remains to be tested.

Update the extension, restart ComfyUI and hard-refresh the browser (Ctrl+F5). The dedicated Windows renderer launcher is optional. Existing CuPy installations do not need to be changed. Intermediate diagnostic widgets have been removed; if upgrading from those test builds, reload the included workflow or replace the batch node if obsolete widgets persist.

# SHARP VR Video v0.2.0 — Major performance update

A substantial under-the-hood speed upgrade to batch stereoscopic video generation, with **no workflow changes required** for v0.1.5 users.

## What's improved

- Overlapped SHARP reconstruction and browser rendering, with reduced caching, memory cleanup and conversion overhead.
- Faster Gaussian decoding, shared stereo geometry preparation, reused WebGL resources and direct RGBA output.
- Optional CUDA acceleration (CuPy): specialized FP32 covariance decomposition and compact GPU-packed Gaussian transfer. Automatic fallback to PyTorch SVD / PLY when the optional paths are unavailable or rejected.
- Single-frame neural inference retained for responsiveness and stability; eight-patch encoder batching by default.
- Existing audio/FPS passthrough, animated camera controls, VHS Meta Batch compatibility and Queue Manager protection preserved.

## Performance

On the RTX 5080 development machine, the final tested single-frame configuration reached **0.430 seconds/frame** in the warmed-up final 49-frame batch of a 177-frame 720p video. The previous v0.1.16 build took 0.548 seconds/frame on the same clip. Earlier v0.1.5 tests measured 1.850 seconds/frame at a different source resolution, so the approximately 4.3x improvement is illustrative, not a controlled apples-to-apples benchmark. Actual gains vary; timings exclude video I/O and encoding. The optional CuPy paths were enabled in the final benchmark.

## Upgrading

Update the extension, restart ComfyUI and hard-refresh the browser (Ctrl+F5). No new mandatory dependencies, node settings or sample workflow changes. For optional CUDA acceleration, follow the simple CUDA 12/13 installation instructions in the README. Users without CuPy can continue to use the normal SVD/PLY paths.

The model weights, inference resolution and Gaussian count are unchanged. Small numerical/rendering differences are possible. The consolidated package still needs final visual and compatibility regression testing. Silent videos may produce an upstream VHS cache/audio warning even when rendering completes. Apple's SHARP model research-only license remains unchanged.
