# Release notes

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
