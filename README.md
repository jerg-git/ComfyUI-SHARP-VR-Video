# ComfyUI-SHARP-VR-Video

Convert 2D videos into full side-by-side (SBS) stereoscopic 3D videos for VR using Apple SHARP and ComfyUI. Supports VHS Meta Batch, audio, editable stereo presets, temporal detail stabilization and native rendering up to 4K per eye.

Independent, experimental fork of [ComfyUI-SHARP-Gaussian-Stereo](https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo). Not affiliated with Apple.

## What's new in v0.4.4

- Stabilization: skip provably unsupported line proposals and reuse identical source grayscale/depth statistics. Same correction math, reference grid floor, flow and temporal history.
- When CPU eye proposals create sustained queue backpressure, automatically try serial eye scheduling at the next Meta Batch boundary; keep it only on a material observed gain under similar measured workload. No frame replay or global CPU thread changes.
- Within the existing initial calibration budget, optionally compare the existing GPU-proposal path at the chosen grid; select only on exact sampled RGB parity, tight field parity and faster concurrent processing. No mid-video CPU/GPU backend switch.
- **Essentials report** (Off by default): structured calibration, per-chunk stabilization stage timings, queue wait, output write time, line/pair counts, scheduling decisions, CPU thread counts and process CPU time. No extra benchmark passes caused by reporting.
- Existing TensorRT, covariance, rendering and worker protections retained. No new dependencies. Keep renderer visible, uncovered and not minimized; restart ComfyUI and hard-refresh renderer pages after updating.

## Installation

Requires CUDA PyTorch, a WebGL-enabled browser and [ComfyUI-VideoHelperSuite (VHS)](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) for video I/O.

1. Clone or extract into `ComfyUI/custom_nodes/ComfyUI-SHARP-VR-Video` (the folder containing `__init__.py`).
2. Install requirements using ComfyUI's Python environment. From the Windows Portable root:
   ```powershell
   .\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-SHARP-VR-Video\requirements.txt
   ```
3. Restart ComfyUI and hard-refresh the browser (Ctrl+F5).
4. The loader reuses existing SHARP weights or downloads the official checkpoint (~2.7 GB). Read the [research-only model license](LICENSES/APPLE-MODEL-LICENSE.txt) first.

## Quick start

Open the [sample workflow](workflow/sharp-vr-video-batch-audio-sample.json). It also uses Impact Pack and RES4LYF for its Upload/Path switch. Alternatively, build a simple VHS workflow:

- Connect **SHARP VR Video Model Loader** and VHS Load Video `IMAGE` / `video_info` to **SHARP VR Video Batch**.
- Connect SHARP `stereo_frames`, `audio` and `fps` to VHS Video Combine's images, audio and frame_rate inputs. Leave the VHS loader's AUDIO output disconnected.
- For long videos, connect the **same VHS Meta Batch Manager** to the loader, SHARP and Video Combine. Start with 16–32 frames per chunk; audio is returned on the final chunk. Use loader format None or AnimateDiff and keep frame order/timing unchanged.
- Test 3–5 frames first, then remove the frame limit. Keep the ComfyUI browser open and visible during conversion.

For still images, use **SHARP VR Video Preview** instead.

## Recommended settings

| Setting | Start here |
|---|---|
| Stereo preset | VR Life-size / Mixed Shots (default); VR 3D Cinema / Comfortable for gentler depth |
| Projection | Parallel off-axis |
| Temporal Detail Stabilization | On (default for new nodes); Off for higher speed |
| Model precision | FP16 |
| Render workers | 2 (default); 1 for compatibility or lower resource use |
| Per-eye resolution | Source, 720p, 1080p, 1440p, 2160p or Custom |

| VR preset | Baseline | Convergence |
|---|---:|---:|
| Half Body | 60 mm | 2 m |
| Mixed Shots | 60 mm | 2.5 m |
| Full Body | 60 mm | 3.5 m |
| Comfortable | 35 mm | 3 m |
| Immersive | 50 mm | 3 m |

Presets fill editable settings; manual adjustments are saved. Match focal length to the source if known. Output is full left/right SBS: twice the selected per-eye width. Higher resolution is native re-rendering, not AI upscaling. Small fixed or animated dolly/orbit moves are available with stabilization Off.

**Stabilization:** reduces binocular fine-detail wobble, not general camera shake. It automatically calibrates on the first batch (settings carry across Meta Batch chunks). Requires neutral fixed Parallel off-axis, depth/splat scales of 1, zero dolly/orbit, current multi-view renderer and OpenCV DIS optical flow. Turn it Off for other camera modes or faster conversion. Existing saved Off settings and older workflows without the setting remain Off.

## Recommended acceleration: CuPy (NVIDIA)

CuPy speeds up covariance processing and enables compact GPU-packed transfer and faster single-context rendering when eligible. Without it, standard PyTorch/PLY fallback remains available, including compatible multi-view stabilization. Existing working CuPy installs can be reused.

Close ComfyUI. From the Windows Portable root, check the CUDA version:

```bat
python_embeded\python.exe -c "import torch; print(torch.version.cuda)"
```

Install **only the matching** package (CUDA 12 or 13):

**CUDA 12.x:**
```bat
python_embeded\python.exe -m pip install "cupy-cuda12x[ctk]"
```

**CUDA 13.x:**
```bat
python_embeded\python.exe -m pip install "cupy-cuda13x[ctk]"
```

Use the actual ComfyUI Python environment for other installations. Use `--dry-run` first if concerned about dependency changes; don't install both variants or the source `cupy` package. The `[ctk]` extra supplies CUDA components; a compatible NVIDIA driver is still required. Skip if CUDA is unsupported or installation would disrupt core dependencies. See [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html).

Restart and run a short clip. Look for `Factor qualification: native` (or `torch` / `reference`) and `Packed GPU export validated` in the console. First eligible use may compile and benchmark solvers; automatic selection uses an accuracy check and synchronized timing. Recoverable failures use a reference path. Packed export requires neutral depth/splat scales and an updated worker.

## Optional: TensorRT for RTX (Windows NVIDIA RTX)

For faster inference, reuse your existing compatible setup or download `SHARP-VR-Video-TensorRT-RTX-setup.zip` from Releases. Extract into `ComfyUI/models/sharp/tensorrt` and run `SETUP_TENSORRT.bat` with ComfyUI closed (allow at least 8 GiB free disk). The kit builds a local engine in an isolated runtime using the unofficial [SHARP ONNX FP16 derivative](https://huggingface.co/Cool2009/SHARP-onnx). Research-only model terms still apply; use trusted local engines.

Restart, select FP16 and `Auto` in the Model Loader. Auto uses a compatible local engine if initialized successfully, otherwise PyTorch. A custom engine folder can be supplied via `rtx_test_folder`. Preview uses PyTorch. Explicit TensorRT requires a working engine; use PyTorch if setup fails. TensorRT and PyTorch outputs are not numerically identical. Tested on Windows Portable / RTX 5080; other setups may need adaptation.

## Essentials performance report

Turn **Essentials report** On on SHARP VR Video Batch, then queue your usual workflow. The console prints the path to a small `*-essentials.jsonl` file in `ComfyUI/output/SHARP_reports/`. Each line is one completed or failed SHARP invocation; VHS Meta Batch chunks append to the same file for the video. Share this file (no footage, prompts, model paths or raw browser command lines). It includes environment versions, settings, actual backend, solver calls/fallbacks, normal stage and warm timings, exposed browser wait, worker pool/claims, renderer visibility and optimized launch flag inspection when available. The report also includes schema-2 stabilization details, line/pair totals, bound rejections, current/next eye scheduling decisions, process CPU time (not whole-system utilization), queue backpressure and output-write timing. Natural consecutive chunks are not a controlled A/B; use the same clip and settings for version comparisons. Solver calls include existing calibration passes. Node timings exclude VHS loading/encoding; warm completion is measured after five collected frames, not a full end-to-end video rate. A first-use TensorRT stream qualification is separate from reporting and can add a few forward passes once per engine/device per process. Set `SHARP_VR_TRT_STREAM=legacy` before startup to bypass it if needed. No advanced diagnostic/benchmark mode is added. The optional GPU-proposal trial uses the existing bounded first-video calibration independently of reporting. For troubleshooting, set `SHARP_VR_STAB_LEGACY=1` before startup to bypass the new proposal optimization, GPU trial and eye scheduling, or `SHARP_VR_STAB_EYES=parallel` / `serial` to isolate scheduling.

## Troubleshooting & limitations

- Keep a browser renderer open, visible, uncovered and not minimized. Even the optimized launcher cannot guarantee equal WebGL performance when covered. If flags are missing, close all windows of that dedicated profile while idle and relaunch. For manual launch, check the command line at `chrome://version` or `edge://version`. A visible document state does not prove a window is uncovered. If rendering stalls, use **Open dedicated SHARP renderer** or **Launch optimized renderer (Windows)** before queueing. Do not close/reload the active renderer mid-job. Windows automatically requests display-awake protection during rendering, but suspension is still possible.
- If stabilization is unavailable, check the neutral camera settings above. Update/restart and hard-refresh. For debugging, set `SHARP_VR_PACKED=0` to disable packed export, `SHARP_VR_FACTOR_NATIVE=0` to skip the native factor kernel, or `SHARP_VR_FACTOR_SOLVER=legacy` to restore the previous covariance path. On that legacy path, `SHARP_VR_COV_KERNEL=0` disables its optional kernel. Set before launching ComfyUI; remove overrides to restore defaults.
- If silent clips produce VHS audio-cache warnings, leave loader AUDIO disconnected; check the final output. Long batches can consume significant RAM; reduce Meta Batch size if needed.
- Monocular reconstruction may flicker or expose missing geometry; this is stereo video, not 6DoF volumetric video. VR depth is approximate; test for comfort. Broad GPU/browser compatibility and v0.4.4 long-video speed/quality remain unverified. The RTX 4080 contributor confirmed the original sky fix and v0.4.3 completion on a 665-frame clip.

## Earlier releases — at a glance

- **v0.4.2:** factor-based covariance solver, far-plane extension, PLY size handling and scheduling improvements.
- **v0.4.1:** compatibility hotfix for ordinary PLY fallback.
- **v0.4.0:** temporal detail stabilization, automatic calibration, faster compatible stereo rendering.
- **v0.3.0:** high-resolution per-eye rendering, two embedded workers, optional TensorRT.
- **v0.2.x:** faster inference and geometry transfer, renderer fixes and display-awake protection.
- **v0.1.x:** video batches, VR presets, camera animation, VHS audio/Meta Batch integration.

See [release notes](RELEASE_NOTES.md) for the short changelog.

## License & credits

The [Apple SHARP checkpoint](https://huggingface.co/apple/Sharp) is research-only under the [Apple Machine Learning Research Model License Agreement](LICENSES/APPLE-MODEL-LICENSE.txt), which excludes commercial exploitation, product development and commercial products/services. No weights are bundled. The adapted ComfyUI integration is GPL-3.0; third-party terms remain applicable.

Thanks to [Well-Made](https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo) for the original fork and encouragement, [Apple SHARP](https://github.com/apple/ml-sharp), [ComfyUI-Sharp](https://github.com/PozzettiAndrea/ComfyUI-Sharp), [comfy-3d-viewers](https://github.com/PozzettiAndrea/comfy-3d-viewers) and [gsplat.js](https://github.com/dylanebert/gsplat.js). See [upstream sources](UPSTREAM_SOURCES.md) and [third-party notices](LICENSES/THIRD_PARTY_NOTICES.md).

Thanks also to the RTX 4080 community contributor who investigated covariance conditioning, distant-splat clipping and PLY/worker issues. The native implementation here was developed independently; do not run a separate SHARP runtime patch alongside it.
