# Release notes

## v0.4.4 - Stabilization throughput candidate

- Exact support-bound pruning and redundant calculation removal in stabilization proposals; no deliberate quality reduction.
- Automatic backpressure-aware CPU eye scheduling between Meta Batch chunks, preserving temporal history and per-eye calculations.
- Optional, bounded initial GPU-proposal qualification using sampled exact RGB parity, tight correction-field parity and concurrent speed gates.
- Expanded Essentials report: per-chunk stabilization timings, queue waits, output writes, line/pair counts, CPU process usage, thread configuration and scheduling decisions. No extra diagnostic benchmark passes.

No new mandatory dependencies or TensorRT engine rebuilds. Restart ComfyUI and hard-refresh renderer pages. Keep renderer visible and uncovered. Enable Essentials report and share the full JSONL for performance reports. This candidate has passed CPU regressions; RTX performance and long-video quality have not yet been verified. Existing initial calibration may spend part of its budget on the optional GPU trial.

## v0.4.3 — Renderer and performance diagnostics hotfix

- New optional **Essentials report** on the Batch node: captures normal-run timings, covariance solver and fallback counts, actual backend, worker overlap, renderer visibility and launcher flag diagnostics without extra benchmark passes or footage.
- TensorRT dedicated CUDA stream is locally qualified once per engine/device per process; retains the existing stream if sampled outputs differ or measured speed does not improve. Existing engines are reused.
- Demand-driven second-worker initialization; concurrency warnings now require meaningful measured warm browser wait rather than merely one active worker.
- Optimized Windows renderer launch flags are inspected where available. Keep renderer windows visible, uncovered and not minimized; flags do not guarantee identical covered-window speed.

No new mandatory dependencies or engine rebuilds. Restart ComfyUI and hard-refresh browser/renderer pages. To report performance, enable Essentials report, queue normally and share the `output/SHARP_reports/*-essentials.jsonl` file.

Thanks to the RTX 4080 contributor for the follow-up measurements. GPU performance, actual Windows flag verification and live browser behavior in this hotfix still need validation; no speed increase is claimed for v0.4.3.

## v0.4.2 — More robust covariance acceleration and renderer fixes

- New factor-based Jacobi SVD avoids forming the ill-conditioned squared covariance. Automatically qualifies native CuPy and Torch candidates against direct factor SVD; unresolved splats use a reference fallback. No fixed aspect-ratio rejection cutoff in the new path.
- Batch camera far plane extended from 200 to 2,000 to address distant-splat clipping (e.g. black sky holes), without moving splats or changing their parallax.
- Size-only binary PLY scaling now occurs before browser transfer. Non-neutral scaling still requires Temporal Detail Stabilization Off.
- Two-worker scheduling allows an embedded renderer to supplement a busy dedicated renderer.
- No new mandatory dependencies, workflow changes or TensorRT engine rebuilds. Restart ComfyUI and hard-refresh after updating. Do not use separate SHARP runtime patches alongside this version.

**Validation:** RTX 5080, TensorRT, CuPy, stabilization On, 4332 x 1440 SBS, 16 frames per main trial. Warm completion interval (excluding first five frames) improved from 0.492 to 0.447 s/frame (~10.1% higher throughput) versus the emulated legacy control. Native factor solver selected with zero rejected splats during qualification and normalized covariance error 8.55e-7 on the sampled FP64 reference comparison. Both workers active; size-only PLY test completed. No noticeable visual regression reported in VR across all six trials. This is one short clip, not a general speed guarantee; original RTX 4080 fallback, sky and worker issues still await independent confirmation. Experimental thickness compensation remains off by default.

Thanks to the RTX 4080 community contributor for the detailed diagnosis and proposed approach.

## v0.4.1 — Parallel off-axis compatibility hotfix

- Fix `Invalid browser experiment: neutral packed parallel off-axis capture required` when GPU-packed export is unavailable, including Mixed Shots and Comfortable presets.
- Retain temporal stabilization with ordinary PLY on compatible multi-view workers; the packed fast path is unchanged. CuPy is optional but recommended for speed.
- No workflow changes, new dependencies or engine rebuilds. Restart ComfyUI and hard-refresh the browser after updating.
- Validation: 27 CPU/mock production tests passed, including the actual Python bridge validator; live GPU/browser fallback output and throughput still require verification.

## Earlier public releases

- **v0.4.0:** temporal detail stabilization (default On for new nodes), one-time adaptive calibration, faster compatible single-context stereo rendering. Saved Off choices preserved. Controlled RTX 5080 renderer tests measured 2.46 to 3.11 FPS raw and 2.19 to 2.38 FPS stabilized; excludes cold start and encoding, results vary.
- **v0.3.0:** native output up to 4K per eye, two embedded render workers, optional TensorRT for RTX.
- **v0.2.10:** parallel stereo rendering fixes, dedicated optimized renderer launcher, Windows display-awake protection.
- **v0.2.0:** pipelined reconstruction/rendering, raw capture, optional CuPy covariance/packed export.
- **v0.1.x:** VHS batch video, audio/FPS support, stereo presets, camera animation and Meta Batch integration.
