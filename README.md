# ComfyUI-SHARP-VR-Video

Convert 2D videos into full side-by-side (SBS) stereoscopic 3D videos for VR using Apple SHARP and ComfyUI. Supports VHS Meta Batch, audio, editable stereo presets, temporal detail stabilization and native rendering up to 4K per eye.

Independent, experimental fork of [ComfyUI-SHARP-Gaussian-Stereo](https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo). Not affiliated with Apple.

## What's new in v0.4.2

- More robust, automatically qualified factor-based covariance solver: native CuPy, Torch Jacobi or direct SVD.
- Extended batch camera far plane to reduce clipping of distant splats without compressing geometry.
- Improved size-only PLY handling and two-worker scheduling.
- No new mandatory dependencies, workflow changes or TensorRT engine rebuilds. Restart ComfyUI and hard-refresh after updating.

On one RTX 5080 test clip, warm throughput improved by about 10% versus the legacy control, with no noticeable VR quality regression. Gains depend on footage and hardware; the original reported RTX 4080 failure cases remain unverified with this release.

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

## Troubleshooting & limitations

- Keep a browser renderer open and visible. If rendering stalls, use **Open dedicated SHARP renderer** or **Launch optimized renderer (Windows)** before queueing. Do not close/reload the active renderer mid-job. Windows automatically requests display-awake protection during rendering, but suspension is still possible.
- If stabilization is unavailable, check the neutral camera settings above. Update/restart and hard-refresh. For debugging, set `SHARP_VR_PACKED=0` to disable packed export, `SHARP_VR_FACTOR_NATIVE=0` to skip the native factor kernel, or `SHARP_VR_FACTOR_SOLVER=legacy` to restore the previous covariance path. On that legacy path, `SHARP_VR_COV_KERNEL=0` disables its optional kernel. Set before launching ComfyUI; remove overrides to restore defaults.
- If silent clips produce VHS audio-cache warnings, leave loader AUDIO disconnected; check the final output. Long batches can consume significant RAM; reduce Meta Batch size if needed.
- Monocular reconstruction may flicker or expose missing geometry; this is stereo video, not 6DoF volumetric video. VR depth is approximate; test for comfort. Broad GPU/browser compatibility, long-video regressions and the originally reported RTX 4080 cases remain unverified.

## Earlier releases — at a glance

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
