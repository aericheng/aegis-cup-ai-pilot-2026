"""HOST window control for ``run_exe_selfplay.py``: launch the 10/08 official HOST exe, read its Tkinter
window, click INIT / START / STOP, stop the processes this module launched, read the Record CSV.

Self-contained copy of the parts of ``runs/host-parity-2026-10-08/{host_gui,run_cases,launch_host,
parity_lib}.py`` that the driver uses (the logic of the GUI part is unchanged; ``runs/`` is a locked
area and is neither imported nor executed). One deliberate difference: ``stop_host`` only terminates the
HOST processes recorded right after *this* module's launch (and their children), never a HOST process that
somebody else started.

Importing this module does not start anything. The functions that touch the HOST (``launch``, ``click``,
``status``, ``stop_host``) are only called by the driver, never at import.
"""
from __future__ import annotations

import csv
import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import psutil
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
HOST_DIR_NAME = "D.比賽用主辦方連線程式_驗證是否符合能正確連線"
PKG_HOST_DIR = REPO / "pkg1008" / "AirCombat_Train_Test" / HOST_DIR_NAME
OUTER_SHA256 = "751a938bab09105063e772540a1025be40ffb4e342d7124dbdc2041f6b2abae5"
INNER = Path(os.environ.get("LOCALAPPDATA", "")) / "JSBsimHost_1_0_0_0" / "JSB_host_GUI_publish.exe"
OLD_INNER_SHA256 = "00d29bf4ae4b98ad97211076320953bc27c436b6a9bcc680c731172304162a44"
NEW_INNER_SIZE = 21_328_384  # docs/package-diff-2026-10-08.md section 5.1
HOST_PROC_NAME = "jsb_host_gui_publish.exe"
STOP_XY = (405, 359)
P1_BOX, P2_BOX, STATE_PX = (130, 302), (340, 302), (180, 131)

HOST_TITLE_KEYS = ("JSBsim HOST", "Match Control")
SECURITY_TITLE_KEYS = ("Windows 安全性", "Windows Security", "Windows Defender", "防火牆", "Firewall")
SECURITY_EXES = ("pickerhost.exe", "consent.exe")
# known button face colours (docs/e2e-official-host.md section 6.2): INIT gold, START green
BUTTON_RGB = {"init": (200, 160, 0), "start": (46, 125, 50)}

RUNDIR: Path = Path(".")
LAUNCHED_PIDS: set = set()  # HOST processes seen right after our own launch (nothing else is ever stopped)

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

try:
    ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
except Exception:
    user32.SetProcessDPIAware()

WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
user32.EnumWindows.argtypes = [WNDENUMPROC, wt.LPARAM]
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetWindowThreadProcessId.restype = wt.DWORD
user32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
user32.GetForegroundWindow.restype = wt.HWND
kernel32.GetCurrentThreadId.restype = wt.DWORD


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
                ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


# ---------------------------------------------------------------- windows (host_gui)

def _title(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def _pid(hwnd) -> int:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _exe(pid: int) -> str:
    h = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return "?"
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value
        return "?"
    finally:
        kernel32.CloseHandle(h)


def _rect(hwnd):
    r = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def visible_windows():
    out = []

    def cb(hwnd, _lp):
        if user32.IsWindowVisible(hwnd):
            t = _title(hwnd)
            if t:
                pid = _pid(hwnd)
                out.append((hwnd, t, pid, _exe(pid), _rect(hwnd)))
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return out


def security_dialogs():
    hits = []
    for hwnd, t, pid, exe, rect in visible_windows():
        name = exe.lower().rsplit("\\", 1)[-1]
        if name in SECURITY_EXES or any(k.lower() in t.lower() for k in SECURITY_TITLE_KEYS):
            hits.append((hwnd, t, pid, exe, rect))
    return hits


def host_window():
    cands = [w for w in visible_windows() if any(k in w[1] for k in HOST_TITLE_KEYS)]
    return cands[0] if cands else None


def capture(hwnd) -> Image.Image:
    l, t, r, b = _rect(hwnd)
    w, h = r - l, b - t
    hdc = user32.GetWindowDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    gdi32.SelectObject(mdc, bmp)
    ok = user32.PrintWindow(hwnd, mdc, 2)
    bih = BITMAPINFOHEADER()
    bih.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bih.biWidth, bih.biHeight, bih.biPlanes, bih.biBitCount = w, -h, 1, 32
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bih), 0)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mdc)
    user32.ReleaseDC(hwnd, hdc)
    if not ok:
        raise RuntimeError("PrintWindow failed")
    arr = np.frombuffer(buf.raw, dtype=np.uint8).reshape(h, w, 4)
    return Image.fromarray(arr[:, :, [2, 1, 0]].copy(), "RGB")


def color_box(img: Image.Image, rgb, tol=12):
    a = np.asarray(img).astype(int)
    m = (np.abs(a - np.array(rgb)).max(axis=2) <= tol)
    if m.sum() < 50:
        return None
    ys, xs = np.nonzero(m)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), int(m.sum())


def _force_foreground(hwnd) -> bool:
    cur = kernel32.GetCurrentThreadId()
    tgt = user32.GetWindowThreadProcessId(hwnd, None)
    fg = user32.GetForegroundWindow()
    fgt = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = []
    for t in {tgt, fgt}:
        if t and t != cur and user32.AttachThreadInput(cur, t, True):
            attached.append(t)
    try:
        for _ in range(5):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            time.sleep(0.05)
            if user32.GetForegroundWindow() == hwnd:
                return True
            # ALT tap unlocks SetForegroundWindow on some systems
            user32.keybd_event(0x12, 0, 0, 0)
            user32.keybd_event(0x12, 0, 2, 0)
        return user32.GetForegroundWindow() == hwnd
    finally:
        for t in attached:
            user32.AttachThreadInput(cur, t, False)


def click_at(hwnd, x_rel: int, y_rel: int) -> bool:
    """Click inside the HOST window only (the pointer is moved with SetCursorPos: hands off the mouse)."""
    l, t, r, b = _rect(hwnd)
    if not (0 <= x_rel < r - l and 0 <= y_rel < b - t):
        raise ValueError("point outside the HOST window")
    if not _force_foreground(hwnd):
        return False
    user32.SetCursorPos(l + x_rel, t + y_rel)
    time.sleep(0.05)
    user32.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
    time.sleep(0.06)
    user32.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
    return True


# ---------------------------------------------------------------- driver helpers (run_cases)

def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}.{int((time.time() % 1) * 1000):03d} {msg}"
    print(line, flush=True)
    with open(RUNDIR / "driver.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def hostwin():
    w = host_window()
    if w is None:
        raise RuntimeError("HOST window not found")
    return w[0], w[2]


def status(tag: str) -> dict:
    hwnd, pid = hostwin()
    img = capture(hwnd)
    path = RUNDIR / "gui" / f"{time.strftime('%H%M%S')}_{tag}.png"
    path.parent.mkdir(exist_ok=True)
    img.save(path)
    px = {k: img.getpixel(v) for k, v in (("p1", P1_BOX), ("p2", P2_BOX), ("state", STATE_PX))}
    s = {"p1_ready": px["p1"][1] > 200, "p2_ready": px["p2"][1] > 200,
         "running": px["state"][2] > 120 and px["state"][0] < 100, "shot": path.name, "px": px}
    others = [w for w in visible_windows() if w[2] == pid and w[0] != hwnd]
    if others:
        s["extra_windows"] = [(w[1], w[4]) for w in others]
    sec = security_dialogs()
    if sec:
        s["security_dialogs"] = [(d[1], d[3]) for d in sec]
    log(f"[STATUS {tag}] {s}")
    return s


def click(button: str) -> float:
    if security_dialogs():
        raise RuntimeError("security dialog open: stop and ask the user")
    hwnd, _pid_ = hostwin()
    img = capture(hwnd)
    if button in BUTTON_RGB:
        box = color_box(img, BUTTON_RGB[button])
        if box is None:
            log(f"[CLICK {button}] button colour not found (disabled?)")
            return float("nan")
        x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    elif button == "stop":
        x, y = STOP_XY
    else:
        raise ValueError(button)
    ok = click_at(hwnd, x, y)
    t = time.time()
    log(f"[CLICK {button}] at ({x},{y}) foreground_ok={ok} t={t:.3f}")
    if not ok:
        raise RuntimeError(f"could not bring HOST to foreground for {button}")
    return t


def stop_proc(p, stop: Path, tag: str) -> None:
    """Stop a player process this driver started: stop-file first, kill only that Popen after 15 s."""
    stop.touch()
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    log(f"[STOPPED {tag}] rc={p.returncode}")


def cleanup_stops() -> None:
    for f in RUNDIR.glob("STOP_*"):
        f.unlink()


# ---------------------------------------------------------------- HOST launch / stop (launch_host)

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def host_procs() -> List[dict]:
    out = []
    for p in psutil.process_iter(["pid", "ppid", "name", "exe", "cmdline", "create_time"]):
        if (p.info["name"] or "").lower() == HOST_PROC_NAME:
            out.append({"pid": p.info["pid"], "ppid": p.info["ppid"], "exe": p.info["exe"],
                        "cmdline": p.info["cmdline"],
                        "created": time.strftime("%H:%M:%S", time.localtime(p.info["create_time"]))})
    return out


def _inner_info() -> dict:
    if not INNER.exists():
        return {"path": str(INNER), "exists": False}
    st = INNER.stat()
    return {"path": str(INNER), "exists": True, "size": st.st_size,
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)), "sha256": sha256(INNER)}


def _udp_ports(pids: set) -> List[dict]:
    return [{"pid": c.pid, "laddr": f"{c.laddr.ip}:{c.laddr.port}"}
            for c in psutil.net_connections(kind="udp") if c.pid in pids]


def _append(rec: dict) -> None:
    path = RUNDIR / "host_launch.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    data.append(rec)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _launch_status(label: str) -> dict:
    procs = host_procs()
    rec = {"event": label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "inner": _inner_info(),
           "procs": procs, "udp": _udp_ports({p["pid"] for p in procs})}
    rec["inner_is_old"] = rec["inner"].get("sha256") == OLD_INNER_SHA256
    rec["inner_size_is_new"] = rec["inner"].get("size") == NEW_INNER_SIZE
    _append(rec)
    return rec


def launch(host_dir: Path = PKG_HOST_DIR) -> None:
    """Start the HOST exe with the current RUNDIR as its cwd (Record CSV and ACMI land there).
    Refuses when any HOST process is already running or the outer exe hash is not the 10/08 one."""
    host_exe = host_dir / "JSB_host_GUI_publish.exe"
    RUNDIR.mkdir(parents=True, exist_ok=True)
    if host_procs():
        raise RuntimeError("refusing: a HOST process is already running")
    outer = sha256(host_exe)
    if outer != OUTER_SHA256:
        raise RuntimeError(f"refusing: outer sha256 {outer} != {OUTER_SHA256}")
    _launch_status("before_launch")
    t_launch = time.time()
    p = subprocess.Popen([str(host_exe)], cwd=str(RUNDIR),
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    LAUNCHED_PIDS.add(p.pid)
    _append({"event": "launched", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "t_launch": t_launch,
             "popen_pid": p.pid, "exe": str(host_exe), "outer_sha256": outer, "cwd": str(RUNDIR),
             "setting_txt_sha256": sha256(host_dir / "Setting.txt"),
             "setting_txt": (host_dir / "Setting.txt").read_text(encoding="utf-8", errors="replace")})
    time.sleep(6)
    rec = _launch_status("after_launch_6s")
    LAUNCHED_PIDS.update(pr["pid"] for pr in rec["procs"])  # nothing else was running before the launch
    if rec["inner_is_old"]:
        raise RuntimeError("launch failed: inner exe is still the OLD HOST")
    log(f"[LAUNCH] ok ({host_dir})")
    time.sleep(1.0)
    status("after_launch")


def stop_host(host_dir: Path = PKG_HOST_DIR) -> None:
    """Copy player2_runtime.log, then terminate only the HOST processes of our own launch (and their children)."""
    src = host_dir / "player2_runtime.log"
    if src.exists():
        shutil.copy2(src, RUNDIR / "player2_runtime.log")
    victims = []
    for pid in sorted(LAUNCHED_PIDS):
        try:
            pr = psutil.Process(pid)
            if (pr.name() or "").lower() != HOST_PROC_NAME:
                continue  # a recycled pid is not ours
            victims.append(pr)
            victims += [c for c in pr.children(recursive=True) if (c.name() or "").lower() == HOST_PROC_NAME]
        except psutil.Error:
            pass
    seen = set()
    for pr in victims:
        if pr.pid in seen:
            continue
        seen.add(pr.pid)
        try:
            pr.terminate()
        except psutil.Error:
            pass
    time.sleep(2)
    _launch_status("after_stop")
    LAUNCHED_PIDS.clear()
    log("[HOST] terminated (own launch only); player2_runtime.log copied")


# ---------------------------------------------------------------- Record CSV (parity_lib)

def host_csv_path(rundir: Path) -> Path:
    found = sorted(Path(rundir).glob("飛行競賽Host端Record_*.csv"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected exactly one HOST CSV in {rundir}, got {[p.name for p in found]}")
    return found[0]


def load_host_csv(rundir: Path, path: Path | None = None) -> List[Dict[str, float]]:
    """The HOST Record CSV as a list of dicts of floats (the HOST writes repr()-precision float64)."""
    p = path or host_csv_path(rundir)
    rows = []
    with open(p, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows
