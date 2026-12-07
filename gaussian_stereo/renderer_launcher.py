"""Local-only optional Windows renderer launch; no shell or user commands."""
import ipaddress
import json
import threading
import logging
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import quote

from aiohttp import web

log = logging.getLogger(__name__)
_last_launch = None
_COOLDOWN = 20.0
_FLAGS = ("--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", "--disable-features=CalculateNativeWinOcclusion")
_launch_diagnostics = {"status": "not_requested_in_this_server"}

def launcher_diagnostics():
    return {k:v for k,v in _launch_diagnostics.items() if k != "token"}

def _verify_flags(profile, kind, token):
    global _launch_diagnostics
    result = {"status": "verification_unavailable", "browser": kind, "requested_flags": list(_FLAGS)}
    try:
        # Only on explicit optimized launch, off the render path. Never save raw process arguments.
        time.sleep(0.8)
        command = "Get-CimInstance Win32_Process | Where-Object {$_.Name -in @('chrome.exe','msedge.exe')} | Select-Object -ExpandProperty CommandLine | ConvertTo-Json -Compress"
        output = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True, text=True, timeout=6, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0), check=True)
        commands = json.loads(output.stdout or "null")
        if isinstance(commands,str): commands=[commands]
        matched = [c for c in (commands or []) if isinstance(c,str) and ("--user-data-dir="+str(profile)).lower() in c.replace(chr(34), "").lower() and "--type=" not in c]
        if matched:
            # Require all flags on one matching browser process, not a union.
            best = max(matched, key=lambda c:sum(flag.lower() in c.lower() for flag in _FLAGS))
            verified = {flag: flag.lower() in best.lower() for flag in _FLAGS}
            result.update(status="flags_present" if all(verified.values()) else "flags_missing", flags=verified)
        else: result["status"]="profile_process_not_found"
    except Exception:
        pass
    if _launch_diagnostics.get("token") == token:
        _launch_diagnostics = result
        log.info("[SHARP VR Video] Optimized renderer flag inspection: %s", result["status"])

_LOCAL_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?", re.IGNORECASE)


def _local_origin(request):
    """Reject remote peers, non-loopback Host, cross-origin and simple POSTs."""
    transport = request.transport
    peer = transport.get_extra_info("peername") if transport else None
    try:
        addr = ipaddress.ip_address(peer[0])
        if not addr.is_loopback and not (getattr(addr, "ipv4_mapped", None) and addr.ipv4_mapped.is_loopback):
            return None
    except (TypeError, ValueError, IndexError):
        return None
    host = request.headers.get("Host", "")
    match = _LOCAL_HOST.fullmatch(host)
    if not match or (match[1] and not 1 <= int(match[1]) <= 65535):
        return None
    if request.scheme not in ("http", "https"):
        return None
    origin = f"{request.scheme}://{host.lower()}"
    if request.headers.get("Origin", "").lower() != origin:
        return None
    if request.headers.get("X-Sharp-Renderer-Launch") != "1":
        return None
    if request.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
        return None
    return origin


def _find_browser():
    locations = [
        ("ProgramFiles", "Google/Chrome/Application/chrome.exe", "Chrome"),
        ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe", "Chrome"),
        ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe", "Chrome"),
        ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe", "Edge"),
        ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe", "Edge"),
    ]
    for env, suffix, kind in locations:
        base = os.environ.get(env)
        if base:
            path = Path(base) / suffix
            if path.is_absolute() and path.is_file():
                return path, kind
    return None, None


def _launch_browser(origin):
    global _launch_diagnostics
    browser, kind = _find_browser()
    if browser is None:
        raise FileNotFoundError("Chrome or Edge was not found in its usual Windows installation folders.")
    local = os.environ.get("LOCALAPPDATA")
    if not local or not Path(local).is_absolute():
        raise RuntimeError("Windows LOCALAPPDATA is unavailable.")
    profile = Path(local) / "SHARP-VR-Video" / "RendererProfile" / kind
    folder = quote(Path(__file__).resolve().parents[1].name, safe="")
    url = f"{origin}/extensions/{folder}/viewer_gaussian.html?batch=1&worker=1&v=sharp-043&optimized=1"
    args = [str(browser), f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
            *_FLAGS,
            "--new-window", url]
    subprocess.Popen(args, shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, close_fds=True)
    token = time.monotonic()
    _launch_diagnostics = {"status":"requested_not_verified", "browser":kind, "requested_flags":list(_FLAGS), "token":token}
    threading.Thread(target=_verify_flags, args=(profile,kind,token), daemon=True).start()
    return kind


async def launch_renderer(request, dedicated_active):
    global _last_launch
    def reply(status, message, code=200):
        return web.json_response({"status": status, "message": message}, status=code,
                                 headers={"Cache-Control": "no-store"})
    origin = _local_origin(request)
    if origin is None:
        return reply("error", "Launch is only available from the local ComfyUI browser (localhost or loopback).", 403)
    if os.name != "nt":
        return reply("error", "The optimized launcher is Windows-only. Use Open dedicated SHARP renderer instead.", 400)
    if dedicated_active():
        return reply("active", "A dedicated renderer is already active. To switch to the optimized browser, close it while idle and try again after a few seconds.")
    now = time.monotonic()
    if _last_launch is not None and now - _last_launch < _COOLDOWN:
        return reply("pending", "A renderer was just launched. Check the new browser window and allow it to connect.")
    try:
        kind = _launch_browser(origin)
    except FileNotFoundError as exc:
        return reply("error", str(exc), 404)
    except (OSError, RuntimeError):
        log.exception("[SHARP VR Video] Could not launch dedicated renderer")
        return reply("error", "Could not launch the browser. Try launch_renderer_windows.bat manually.", 500)
    _last_launch = now
    log.info("[SHARP VR Video] Dedicated renderer launch requested (%s)", kind)
    return reply("launched", f"Dedicated {kind} renderer launched. Keep the window open, visible, uncovered and not minimized.")
