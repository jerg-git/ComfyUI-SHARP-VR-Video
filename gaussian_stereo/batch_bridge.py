"""Browser-render bridge for the original gsplat viewer."""
import asyncio
import base64
import json
import logging
import math
import os
import threading
import time
import uuid
from aiohttp import web
from server import PromptServer
from .renderer_launcher import launch_renderer

_pending = {}
_lock = threading.Lock()
_registered = False
_dedicated_seen = None
_packed_seen = {}
_waiters = set()
_workers = {}
RAW_LIMIT_BYTES = 128 * 1024 * 1024
LEGACY_RAW_LIMIT_BYTES = 32 * 1024 * 1024
log = logging.getLogger(__name__)


def _prune_workers(now=None):
    now = time.monotonic() if now is None else now
    stale = [wid for wid, info in _workers.items() if now - info.get("last_seen", 0) > 60]
    for wid in stale:
        _workers.pop(wid, None)


def _queue_snapshot_locked():
    total = len(_pending)
    queued = sum(1 for item in _pending.values() if not item["claimed"] and not item["event"].is_set())
    active = sum(1 for item in _pending.values() if item["claimed"] and not item["event"].is_set())
    return total, queued, active


def _supplement_dedicated(item):
    # Called under _lock: a lone busy dedicated worker must not starve a
    # second eligible embedded renderer while another frame is queued.
    if os.environ.get('SHARP_VR_WORKER_LEGACY')=='1' or item['job'].get('parallel_workers',1)<2: return False
    active={p.get('claimed_by') for p in _pending.values() if p['claimed'] and not p['event'].is_set()}
    dedicated=[wid for wid,info in _workers.items() if info.get('dedicated') and time.monotonic()-info['last_seen']<10]
    return bool(dedicated and all(wid in active for wid in dedicated))


def _needs_secondary_locked(item, worker_id, now):
    job = item['job']
    if item['event'].is_set() or job.get('parallel_workers', 1) < 2 or job.get('benchmark_workers'):
        return False
    def eligible(info):
        return (info.get('shared') and now-info['last_seen'] < 30
                and (not job.get('packed') or info.get('packed'))
                and (not job.get('center_size') or info.get('multiview'))
                and (not job.get('render_experiment') or info.get('renderexp')))
    return eligible(_workers[worker_id]) and sum(eligible(v) for v in _workers.values()) < 2


def worker_diagnostics():
    with _lock:
        now = time.monotonic()
        _prune_workers(now)
        return [{'worker': wid[:12], 'last_seen_seconds': round(now-v['last_seen'],3),
                 **{k:v.get(k) for k in ('shared','dedicated','secondary','packed','multiview','renderexp','visibility','launch_hint','browser')}}
                for wid,v in _workers.items()]


def register_routes():
    global _registered
    if _registered:
        return
    routes = PromptServer.instance.routes
    routes.get("/sharp_vr_video_batch/next")(_next)
    routes.post("/sharp_vr_video_batch/complete")(_complete)
    routes.post("/sharp_vr_video_batch/rgba/{job_id}")(_complete_rgba)
    routes.get("/sharp_vr_video_batch/ply/{job_id}.ply")(_ply)
    routes.post("/sharp_vr_video_batch/launch_renderer")(_launch_renderer)
    _registered = True


def _dedicated_active():
    with _lock:
        return _dedicated_seen is not None and time.monotonic() - _dedicated_seen < 10


async def _launch_renderer(request):
    return await launch_renderer(request, _dedicated_active)


async def _next(request):
    global _dedicated_seen
    node_id = request.query.get("node_id")
    worker_id = (request.query.get("wid") or "anon")[:64]
    shared_worker = request.query.get("worker") == "1"
    dedicated = shared_worker and request.query.get("dedicated") == "1"
    secondary = shared_worker and request.query.get("secondary") == "1"
    visibility = request.query.get("visibility", "unknown")
    if visibility not in ("visible", "hidden", "prerender"): visibility = "unknown"
    launch_hint = "optimized" if request.query.get("optimized") == "1" else "ordinary"
    browser = request.query.get("browser", "unknown")
    if browser not in ("chrome", "edge", "firefox", "safari"): browser = "unknown"
    can_bootstrap = shared_worker and not dedicated and not secondary and request.query.get("secondary_started") != "1"
    # Long polling keeps browser timers out of the normal frame dispatch path.
    # Short requests from old viewers remain compatible.
    packed_capable = shared_worker and request.query.get("packed") == "1"
    multiview_capable = shared_worker and request.query.get("multiview") == "1"
    renderexp_capable = multiview_capable and request.query.get("renderexp") == "1"
    deadline = time.monotonic() + (20.0 if shared_worker and request.query.get("wait") == "1" else 0.0)
    while True:
        with _lock:
            now = time.monotonic()
            _prune_workers(now)
            _workers[worker_id] = {"last_seen": now, "shared": shared_worker, "dedicated": dedicated, "packed": packed_capable, "multiview": multiview_capable, "renderexp": renderexp_capable, "secondary": secondary, "visibility": visibility, "launch_hint": launch_hint, "browser": browser}
            if dedicated:
                _dedicated_seen = now
            if packed_capable:
                _packed_seen[dedicated] = now
            prefer_dedicated = (not dedicated and shared_worker and _dedicated_seen is not None
                                and now - _dedicated_seen < 10)
            want_secondary = can_bootstrap and any(_needs_secondary_locked(item, worker_id, now) for item in _pending.values())
            for item in _pending.values():
                if prefer_dedicated and not item["job"].get("benchmark_workers") and not _supplement_dedicated(item):
                    continue
                if (shared_worker or item["job"]["node_id"] == node_id) and not item["claimed"] and not item["event"].is_set() and (not item["job"].get("packed") or packed_capable) and (not item["job"].get("center_size") or multiview_capable) and (not item["job"].get("render_experiment") or renderexp_capable) and (not secondary or item["job"].get("parallel_workers", 1) > 1) and (not item["job"].get("benchmark_workers") or worker_id in item["job"]["benchmark_workers"]):
                    item["claimed"] = True
                    item["claimed_by"] = worker_id
                    item["claim_visibility"] = visibility
                    item["claimed_at"] = time.perf_counter()
                    total, queued, active = _queue_snapshot_locked()
                    item["active_at_claim"] = active
                    log.debug("[SHARP VR Video] Worker %s claimed job %s (queued=%d, active=%d, total=%d, dedicated=%s, packed=%s)", worker_id[:8], item["job"]["id"][:8], queued, active, total, dedicated, packed_capable)
                    return web.json_response({"job": item["job"], "want_secondary": bool(want_secondary)}, headers={"Cache-Control": "no-store"})
        if want_secondary:
            return web.json_response({"job": None, "want_secondary": True}, headers={"Cache-Control": "no-store"})
        if now >= deadline:
            return web.json_response({"job": None}, headers={"Cache-Control": "no-store"})
        transport = request.transport
        if transport is None or transport.is_closing():
            return web.json_response({"job": None})
        # Event-driven wakeup, retaining a short watchdog to cover the race
        # between checking the queue and registering a waiter.
        event = asyncio.Event()
        waiter = (asyncio.get_running_loop(), event)
        with _lock:
            _waiters.add(waiter)
            if any((not prefer_dedicated or item['job'].get('benchmark_workers') or _supplement_dedicated(item)) and (not item['job'].get('benchmark_workers') or worker_id in item['job']['benchmark_workers']) and not item['claimed'] and not item['event'].is_set() and (shared_worker or item['job']['node_id']==node_id) and (not item['job'].get('packed') or packed_capable) and (not item['job'].get('center_size') or multiview_capable) and (not item['job'].get('render_experiment') or renderexp_capable) and (not secondary or item['job'].get('parallel_workers', 1) > 1) for item in _pending.values()):
                event.set()
        try:
            await asyncio.wait_for(event.wait(), timeout=min(0.05, max(0.001, deadline-now)))
        except asyncio.TimeoutError:
            pass
        finally:
            with _lock:
                _waiters.discard(waiter)


async def _ply(request):
    # Only active, claimed jobs can be fetched; no arbitrary filesystem access.
    jid = request.match_info["job_id"]
    with _lock:
        item = _pending.get(jid)
        if item is None or not item["claimed"] or item["event"].is_set():
            raise web.HTTPNotFound(headers={"Cache-Control": "no-store"})
        payload = item["ply"]
    # The bytes are immutable. Keep a local reference while aiohttp sends the body.
    return web.Response(body=payload, content_type="application/octet-stream",
                        headers={"Cache-Control": "no-store, max-age=0", "Pragma": "no-cache"})


async def _complete(request):
    receive_started = time.perf_counter()
    data = await request.json()
    jid = str(data.get("id", ""))
    with _lock:
        item = _pending.get(jid)
        if item is None or item["event"].is_set():
            return web.json_response({"ok": False, "error": "Unknown/expired job"}, status=404)
        try:
            if data.get("error"):
                raise RuntimeError(str(data["error"]))
            raw = base64.b64decode(data["png"], validate=True)
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid PNG")
            item["result"] = raw
            item["browser_timings"] = _clean_timings(data.get("timings"))
            item["browser_timings"]["transfer_bytes"] = request.content_length or len(data["png"])
            item["browser_timings"]["server_receive"] = time.perf_counter() - receive_started
        except Exception as exc:
            item["error"] = str(exc)
        finally:
            item["completed_at"] = time.perf_counter()
            item["event"].set()
            total, queued, active = _queue_snapshot_locked()
            log.debug("[SHARP VR Video] Worker %s completed job %s via PNG in %.3fs (queued=%d, active=%d, total=%d)", str(item.get("claimed_by", "?"))[:8], jid[:8], item["completed_at"] - item.get("claimed_at", item["submitted_at"]), queued, active, total)
    return web.json_response({"ok": True})


_BROWSER_STAGES = ("load", "ready", "compose", "pixels", "fetch", "parse", "fast", "direct", "shared", "packed", "draw", "composite", "center_draw", "atlas", "direct_atlas", "persistent_sort", "prepare_only", "single_context", "draw_calls", "sort_worker_creations", "sort_requests", "texture_uploads", "right_texture_uploads")


def _clean_timings(data):
    if not isinstance(data, dict):
        return {}
    return {key: float(data[key]) for key in _BROWSER_STAGES
            if type(data.get(key)) in (int, float) and math.isfinite(data[key])
            and 0 <= data[key] <= 3600}


async def _complete_rgba(request):
    # An opaque sRGB canvas produces the same 8-bit RGB samples as lossless PNG.
    jid = request.match_info["job_id"]
    with _lock:
        item = _pending.get(jid)
        if item is None or not item["claimed"] or item["event"].is_set():
            return web.json_response({"ok": False, "error": "Unknown/expired job"}, status=404)
        size = item["job"].get("rgba_size")
    if not size or request.content_type != "application/octet-stream":
        return web.json_response({"ok": False, "error": "Raw pixels unavailable"}, status=400)
    expected = size[0] * size[1] * 4
    if request.content_length != expected:
        return web.json_response({"ok": False, "error": "Unexpected RGBA length"}, status=400)
    if not 0 < expected <= RAW_LIMIT_BYTES or request.headers.get("Content-Encoding", "identity").lower() != "identity":
        return web.json_response({"ok": False, "error": "Unsupported RGBA body"}, status=400)
    # Only one body allocation per live job, including overlapping workers.
    with _lock:
        if _pending.get(jid) is not item or item["event"].is_set():
            return web.json_response({"ok": False, "error": "Unknown/expired job"}, status=404)
        if item.get("receiving_rgba"):
            return web.json_response({"ok": False, "error": "Upload already in progress"}, status=409)
        item["receiving_rgba"] = True
    receive_started = time.perf_counter()
    async def read_body():
        if expected <= LEGACY_RAW_LIMIT_BYTES:
            return await request.read()
        # Request.read() applies aiohttp's application body-size limit. For this
        # one endpoint, accept only the exact pre-authorized frame size and
        # stream into one fixed allocation, rather than relaxing the global limit.
        buffer = bytearray(expected)
        view = memoryview(buffer)
        position = 0
        async for chunk in request.content.iter_chunked(1024 * 1024):
            if position + len(chunk) > expected:
                raise ValueError("Oversized RGBA body")
            with _lock:
                if _pending.get(jid) is not item or item["event"].is_set():
                    raise ValueError("Expired RGBA job")
            view[position:position + len(chunk)] = chunk
            position += len(chunk)
        if position != expected:
            raise ValueError("Incomplete RGBA frame")
        return buffer
    try:
        raw = await asyncio.wait_for(read_body(), timeout=max(0.001, item["deadline"] - time.monotonic()))
        if len(raw) != expected:
            raise ValueError("Incomplete RGBA frame")
    except (ValueError, OSError, asyncio.TimeoutError, web.HTTPException):
        with _lock:
            item.pop("receiving_rgba", None)
        return web.json_response({"ok": False, "error": "RGBA receive failed"}, status=400)
    except BaseException:
        with _lock:
            item.pop("receiving_rgba", None)
        raise
    try:
        timings = _clean_timings(json.loads(request.headers.get("X-Sharp-Timings", "{}")))
    except (ValueError, TypeError, OverflowError):
        timings = {}
    with _lock:
        if _pending.get(jid) is not item or item["event"].is_set():
            return web.json_response({"ok": False, "error": "Unknown/expired job"}, status=404)
        item.pop("receiving_rgba", None)
        item["result"] = (raw, size[0], size[1])
        item["browser_timings"] = timings
        timings["transfer_bytes"] = len(raw)
        timings["server_receive"] = time.perf_counter() - receive_started
        item["completed_at"] = time.perf_counter()
        item["event"].set()
        total, queued, active = _queue_snapshot_locked()
        log.debug("[SHARP VR Video] Worker %s completed job %s via RGBA in %.3fs (queued=%d, active=%d, total=%d)", str(item.get("claimed_by", "?"))[:8], jid[:8], item["completed_at"] - item.get("claimed_at", item["submitted_at"]), queued, active, total)
    return web.json_response({"ok": True})


def packed_browser_available():
    if os.environ.get('SHARP_VR_BROWSER_LEGACY','0') == '1' or os.environ.get('SHARP_VR_PACKED','1') == '0':
        return False
    with _lock:
        now = time.monotonic()
        dedicated = _dedicated_seen is not None and now-_dedicated_seen < 10
        return now-_packed_seen.get(dedicated, -1e9) < 30


def multiview_browser_available():
    if os.environ.get('SHARP_VR_BROWSER_LEGACY','0') == '1':
        return False
    with _lock:
        now = time.monotonic()
        _prune_workers(now)
        dedicated = _dedicated_seen is not None and now-_dedicated_seen < 10
        return any(v.get('multiview') and v.get('dedicated') == dedicated and now-v['last_seen'] < 30 for v in _workers.values())


def benchmark_worker_pool(capacity, packed=True, multiview=True, renderexp=False):
    """Snapshot eligible workers after bootstrap; private benchmark only."""
    with _lock:
        now=time.monotonic(); _prune_workers(now)
        dedicated = _dedicated_seen is not None and now-_dedicated_seen < 10
        eligible=[(wid, v) for wid,v in _workers.items() if v.get('shared') and v.get('dedicated') == dedicated and now-v['last_seen'] < 30 and (not packed or v.get('packed')) and (not multiview or v.get('multiview')) and (not renderexp or v.get('renderexp')) and (capacity>1 or not v.get('secondary'))]
        eligible.sort(key=lambda x:(bool(x[1].get('secondary')),x[0]))
        return tuple(wid for wid,_ in eligible[:capacity])


def scale_sharp_ply(payload, factor):
    """Exact SHARP binary PLY layout only; scale log axes, not positions."""
    import numpy as np
    marker=b"end_header\n"
    end=payload.find(marker)
    if end < 0: raise ValueError("Missing SHARP PLY header")
    end+=len(marker)
    header=payload[:end].decode("ascii").splitlines()
    props=[line for line in header if line.startswith("property ")]
    expected=["x","y","z","f_dc_0","f_dc_1","f_dc_2","opacity","scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"]
    if header[1]!="format binary_little_endian 1.0" or props!=["property float "+name for name in expected]:
        raise ValueError("Unexpected SHARP PLY layout")
    count=int(next(line.split()[-1] for line in header if line.startswith("element vertex ")))
    if len(payload)-end != count*56: raise ValueError("Invalid SHARP PLY vertex length")
    out=bytearray(payload); a=np.frombuffer(out,dtype="<f4",offset=end).reshape(count,14)
    a[:,7:10]+=np.float32(math.log(factor))
    return bytes(out)


def submit_capture(ply_bytes, extrinsics, intrinsics, node_id, timeout=180, stereo=None,
                   expected_size=None, render_size=None, parallel_workers=1, center_size=None,
                   benchmark_workers=None, direct_atlas=False, render_experiment=None):
    jid = uuid.uuid4().hex
    packed = isinstance(ply_bytes, bytes) and ply_bytes.startswith(b"SVRPACK1")
    if not isinstance(ply_bytes, bytes) or not (ply_bytes.startswith(b"ply\n") or packed):
        raise ValueError("Expected binary PLY bytes")
    url = f"/sharp_vr_video_batch/ply/{jid}.ply"
    job = {"id": jid, "node_id": str(node_id), "url": url, "filename": f"{jid}.ply",
           "extrinsics": extrinsics, "intrinsics": intrinsics, "timeout": timeout,
           "stereo": stereo, "packed": packed, "parallel_workers": int(parallel_workers), "browser_fast": os.environ.get("SHARP_VR_BROWSER_LEGACY", "0") != "1"}
    job['camera_far'] = 200 if os.environ.get('SHARP_VR_FAR_LEGACY') == '1' else 2000
    if (not packed and stereo and stereo.get('depth_scale') == 1 and stereo.get('splat_scale',1) != 1
            and os.environ.get('SHARP_VR_SIZE_LEGACY') != '1'):
        # Do not mutate caller settings; stabilization/fast-path eligibility remains unchanged upstream.
        ply_bytes=scale_sharp_ply(ply_bytes, stereo['splat_scale'])
        job['stereo']=dict(stereo,splat_scale=1)
        job['size_prescaled']=True
    if benchmark_workers:
        job['benchmark_workers'] = list(benchmark_workers)
    if render_experiment is not None:
        if render_experiment not in ('persistent','prepared','single') or not packed or not job['browser_fast'] or not stereo or stereo.get('mode')!='fixed' or stereo.get('projection')!='Parallel off-axis' or stereo.get('depth_scale')!=1 or stereo.get('splat_scale')!=1:
            raise ValueError('Invalid browser experiment: neutral packed parallel off-axis capture required')
        job['render_experiment']=render_experiment
    if center_size is not None:
        # The shared browser decoder supports SHARP binary PLY as well as
        # GPU-packed geometry. Only the experimental renderer requires packed.
        if not job['browser_fast'] or not stereo or stereo.get('mode') != 'fixed' or stereo.get('projection') != 'Parallel off-axis' or stereo.get('depth_scale') != 1 or stereo.get('splat_scale') != 1 or any(stereo.get(k, 0) != 0 for k in ('dolly_m', 'orbit_yaw_deg', 'orbit_pitch_deg')):
            raise ValueError('Multi-view capture requires neutral parallel off-axis rendering with a current fast browser')
        cw,ch = map(int, center_size)
        ew,eh = round(intrinsics[0][2]*2),round(intrinsics[1][2]*2)
        if not (0<cw<=ew and 0<ch<=eh and tuple(expected_size or ())==(2*ew,eh+ch)):
            raise ValueError('Invalid multi-view atlas dimensions')
        if 2*ew*(eh+ch)*4 > RAW_LIMIT_BYTES:
            raise ValueError('Multi-view atlas exceeds transfer bound')
        job['center_size'] = [cw,ch]
        if direct_atlas: job['direct_atlas'] = True
    if render_size:
        job["render_size"] = [int(render_size[0]), int(render_size[1])]
    # Bound raw transfer size; very large frames retain the previous PNG path.
    if expected_size and 0 < expected_size[0] * expected_size[1] * 4 <= RAW_LIMIT_BYTES:
        job["rgba_size"] = list(expected_size)
    item = {"event": threading.Event(), "result": None, "error": None,
            "job": job, "claimed": False, "ply": ply_bytes}
    item["submitted_at"] = time.perf_counter()
    item["deadline"] = time.monotonic() + timeout
    with _lock:
        _pending[jid] = item
        total, queued, active = _queue_snapshot_locked()
        waiters = tuple(_waiters)
    log.debug("[SHARP VR Video] Submitted job %s for node %s (queued=%d, active=%d, total=%d, rgba=%s, render=%s)", jid[:8], str(node_id), queued, active, total, "rgba_size" in job, job.get("render_size"))
    for loop, event in waiters:
        try:
            loop.call_soon_threadsafe(event.set)
        except RuntimeError:
            pass
    return jid, item


def cancel_capture(ticket):
    jid, item = ticket
    with _lock:
        if _pending.get(jid) is item:
            _pending.pop(jid)


def finish_capture(ticket, browser_timings=None):
    import comfy.model_management
    jid, item = ticket
    try:
        deadline = item["deadline"]
        comfy.model_management.throw_exception_if_processing_interrupted()
        while not item["event"].is_set():
            comfy.model_management.throw_exception_if_processing_interrupted()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for SHARP shared renderer. Keep a ComfyUI page or the dedicated SHARP renderer page open with WebGL enabled. Background browser throttling may require keeping the renderer window visible.")
            item["event"].wait(min(remaining, 0.25))
        if item["completed_at"] - item["submitted_at"] > item["job"]["timeout"]:
            raise TimeoutError("SHARP renderer exceeded the frame timeout")
        if item["error"]:
            raise RuntimeError(item["error"])
        if browser_timings is not None:
            browser_timings.update(item.get("browser_timings", {}))
            browser_timings["roundtrip"] = item["completed_at"] - item["submitted_at"]
            browser_timings["claim_wait"] = item.get("claimed_at", item["submitted_at"]) - item["submitted_at"]
            browser_timings["worker"] = str(item.get("claimed_by", "unknown"))[:12]
            browser_timings["active_at_claim"] = item.get("active_at_claim", 1)
            browser_timings["visibility"] = item.get("claim_visibility", "unknown")
        return item["result"]
    finally:
        cancel_capture(ticket)


def capture(ply_bytes, extrinsics, intrinsics, node_id, timeout=180, stereo=None,
            expected_size=None, browser_timings=None):
    ticket = submit_capture(ply_bytes, extrinsics, intrinsics, node_id, timeout, stereo, expected_size)
    return finish_capture(ticket, browser_timings)
