"""Opt-in normal-run telemetry. No extra GPU work, images, prompt or paths."""
import contextvars
import functools
import inspect
import json
import logging
import os
import platform
import sys
import math
import time
import uuid
from pathlib import Path

_ACTIVE = contextvars.ContextVar('sharp_essentials', default=None)
LOG = logging.getLogger(__name__)


def record(**values):
    data = _ACTIVE.get()
    if data is not None:
        data.update(values)


def solver_frame(name, rejected=0, splats=0):
    data = _ACTIVE.get()
    if data is not None:
        row = data.setdefault('solver_calls', {}).setdefault(name, {'calls': 0, 'fallback_splats': 0, 'splats': 0})
        row['calls'] += 1
        row['fallback_splats'] += int(rejected)
        row['splats'] += int(splats)


def concurrency_limited(count, wait, total, warm_count=0, warm_wait=0, warm_total=0):
    # Ignore startup and short batches; exposed wait is a symptom, not proof
    # that additional workers will help. Use conservative dual thresholds.
    return (warm_count >= 5 and warm_wait / warm_count >= .025
            and warm_wait / max(warm_total, 1e-9) >= .10)


class _SafeLogs(logging.Handler):
    PREFIXES = ('Factor qualification:', 'Factor native: reference=', 'Factor torch: reference=',
                'CUDA covariance kernel: Jacobi selected', 'CUDA covariance kernel: SVD retained',
                'Packed GPU export validated', 'Stabilization reference:', 'Stabilization backend:',
                'Stabilization detail (s/frame):', 'Calibration:', 'Stabilization:', 'Renderer=', 'TensorRT stream:')
    def __init__(self, data):
        super().__init__(logging.INFO)
        self.data = data
    def emit(self, rec):
        if _ACTIVE.get() is not self.data:
            return
        try:
            message = rec.getMessage()
            prefix = '[SHARP VR Video] '
            if message.startswith(prefix) and message[len(prefix):].startswith(self.PREFIXES):
                rows = self.data.setdefault('qualification_logs', [])
                if len(rows) < 100:
                    rows.append(message[len(prefix):][:1000])
        except Exception:
            pass


def _environment():
    import torch
    import importlib.metadata as md
    env = {'os': platform.system(), 'os_release': platform.release(), 'python': platform.python_version(),
           'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'hip': getattr(torch.version,'hip',None)}
    env.update(logical_cpu_count=os.cpu_count(), torch_intraop_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    cv=sys.modules.get('cv2')
    if cv is not None:env['opencv_threads']=cv.getNumThreads()
    for package in ('cupy-cuda12x','cupy-cuda13x','cupy','tensorrt-rtx','comfyui-frontend-package'):
        try: env[package] = md.version(package)
        except md.PackageNotFoundError: pass
    if torch.cuda.is_available():
        try:
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            env.update(gpu=props.name, vram_bytes=props.total_memory, compute_capability=list(torch.cuda.get_device_capability(dev)))
        except Exception: pass
    allowed = ('SHARP_VR_SERIAL','SHARP_VR_PACKED','SHARP_VR_FACTOR_NATIVE','SHARP_VR_FACTOR_SOLVER','SHARP_VR_COV_KERNEL','SHARP_VR_SINGLE_CONTEXT','SHARP_VR_WORKER_LEGACY','SHARP_VR_BROWSER_LEGACY','SHARP_VR_TRT_STREAM','SHARP_VR_FAR_LEGACY','SHARP_VR_SIZE_LEGACY','SHARP_VR_THIN_SPLAT_FLOOR','SHARP_VR_STAB_LEGACY','SHARP_VR_STAB_EYES')
    # Only known modes/numeric flags; never copy arbitrary environment values.
    env['overrides'] = {k: os.environ[k] for k in allowed if os.environ.get(k) in ('0','1','auto','legacy','reference','torch','jacobi','native','parallel','serial')}
    return env


def _clean_json(value):
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, dict): return {str(k):_clean_json(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [_clean_json(v) for v in value]
    return value


def _report_path(args):
    import folder_paths
    meta = args.get('meta_batch')
    key = str(args.get('unique_id'))
    state = getattr(meta, '_sharp_essentials_reports', None) if meta is not None else None
    if state is None:
        state = {}
        if meta is not None: meta._sharp_essentials_reports = state
    if key not in state:
        path = Path(folder_paths.get_output_directory()) / 'SHARP_reports' / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8] + '-essentials.jsonl')
        state[key] = str(path)
    return Path(state[key]), state, key


def report_run(fn):
    sig = inspect.signature(fn)
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if not kwargs.get('essentials_report', False):
            # ComfyUI invokes by keyword; also support positional API callers.
            if len(args) < len(sig.parameters):
                return fn(*args, **kwargs)
        bound = sig.bind(*args, **kwargs); bound.apply_defaults()
        if not bound.arguments.get('essentials_report'):
            return fn(*args, **kwargs)
        try:
            path, state, key = _report_path(bound.arguments)
            data = {'schema': 2, 'version': '0.4.4', 'status': 'running', 'environment': _environment()}
        except Exception as exc:
            LOG.warning('[SHARP VR Video] Essentials report unavailable (%s); rendering continues', type(exc).__name__)
            return fn(*args, **kwargs)
        token = _ACTIVE.set(data); handler = _SafeLogs(data); root = logging.getLogger(); root.addHandler(handler)
        start = time.perf_counter(); cpu_start=time.process_time()
        try:
            result = fn(*args, **kwargs)
            data['status'] = 'complete'
            return result
        except BaseException as exc:
            data.update(status='failed', error_type=type(exc).__name__)
            raise
        finally:
            data['node_wall_seconds'] = time.perf_counter() - start
            data['process_cpu_seconds']=time.process_time()-cpu_start
            data['process_cpu_core_equivalents']=data['process_cpu_seconds']/max(data['node_wall_seconds'],1e-9)
            cv=sys.modules.get('cv2')
            if cv is not None:data['environment']['opencv_threads']=cv.getNumThreads()
            for name in ('cupy','tensorrt_rtx','cv2'):
                module = sys.modules.get(name)
                version = getattr(module,'__version__',None)
                if version is not None: data['environment'][name+'_loaded_version'] = str(version)
            root.removeHandler(handler); _ACTIVE.reset(token)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(_clean_json(data), allow_nan=False, default=str) + '\n')
                LOG.info('[SHARP VR Video] Essentials report saved: %s', path)
            except Exception as exc:
                LOG.warning('[SHARP VR Video] Essentials report write failed (%s)', type(exc).__name__)
            if data['status'] != 'complete' or data.get('final_chunk', True): state.pop(key, None)
    return wrapped
