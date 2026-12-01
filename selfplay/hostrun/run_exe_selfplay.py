"""A self-play snapshot (selfplay/out/sp-v4/pool/snap_000010000000.npz + ground guard 100 m / 5 s) against the
real 10/08 HOST exe: P1 or P2 seat, N rounds per session, one HOST launch per round.

Adapted from runs/korea-exe-p2-2026-11-02/run_exe_korea_p2.py (read and copied, never imported or run:
``runs/`` is a locked area). Its HOST/GUI helpers live in ``selfplay/hostrun/host_ctl.py``. Differences:
our agent is the ``selfplay`` spec (selfplay/deploy.py); no Korean weights anywhere, and no third-party
opponent (the <another participant> group is gone); outputs go to selfplay/out/sp-v6-p0/host/<timestamp>/ only.

Opponent (the other seat), all of it from this repository, none of it a Korean model:
  builtin   (P1 seat only; default there) the HOST's own built-in Player2 (it starts at INIT and flies
            its random level-flight PID law). No agent spec involved.
  host_p2   (default for the P2 seat) arena/agents/host_p2.py, our re-implementation of that built-in law,
            run as an external player on the other seat.
  bfm_v0 / bfm_v1   the rule-based BFM agents (arena/agents/bfm_v0.py, bfm_v1.py, default configs).
The P2 seat is special: the HOST has no built-in Player1, and the HOST's built-in Player2 binds
127.0.0.1:8201 at INIT, so whoever flies P2 (us, or an external opponent on the P2 side) must hold
127.0.0.1:8201 BEFORE INIT (measured on Windows, see the Korean-era driver's docstring); every round then
checks ``player2_runtime.log``: zero ``[OWN STATE]`` blocks means the built-in P2 never got an OBS.

Per round (own folder <group>-rNN/ is the HOST's cwd, so the Record CSV and output_acmi/ land in it):
  1. host_ctl.launch (refuses if a HOST process already runs or the outer exe sha256 differs)
  2. start the player(s) (stdout+stderr -> <tag>_stdout.txt), check [BOOT]
  3. INIT; both READY (<= 15 s); record who binds 8099/8101/8199/8201; wait GAP s; START
  4. every 2 s: security dialogs, player output ([ERROR] / obs[14] sign warning / Traceback), new rows of our
     player CSV (own altitude, distance), HOST state pixel; the round is over when the HOST shows STOPPED on two
     consecutive reads, or at START + 320 s (then the driver clicks STOP)
  5. screenshot; stop the players (stop files); copy player2_runtime.log; stop the HOST processes of this
     launch only; analyse -> round_summary.json, rounds.jsonl, REPORT.md

Abort (the session stops at once, exit 3, and <out>/ABORT.txt says why): BOOT mismatch, no READY, START not
taken, HOST not RUNNING, "[ERROR]" / "[WARN] obs[14] sign check" / Traceback in a player's output, any Windows
security / firewall dialog (never clicked: the user handles it), a failed click, our altitude < 50 m, distance
< 30 m, error_fallback rows, built-in P2 received OBS while an external P2 was expected, our CMD not found in
the HOST record. Nothing that this driver did not start is ever killed.

Needs: an unlocked interactive desktop, nobody touching the mouse or keyboard while it runs (clicks go through
the global cursor), UDP 8099/8101/8199/8201 free and no HOST / mock_host / player process running.
Usage (repo root):
  .venv/Scripts/python.exe selfplay/hostrun/run_exe_selfplay.py --help
  .venv/Scripts/python.exe selfplay/hostrun/run_exe_selfplay.py --seat p1 --rounds 3
  .venv/Scripts/python.exe selfplay/hostrun/run_exe_selfplay.py --seat p2 --rounds 3
  .venv/Scripts/python.exe selfplay/hostrun/run_exe_selfplay.py --report-only --out-dir selfplay/out/sp-v6-p0/host/<timestamp>
Exit codes: 0 done, 2 bad arguments / preflight refusal / dry-run failure, 3 aborted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import psutil  # noqa: E402

import host_ctl as hc  # noqa: E402
from arena import geometry as geo  # noqa: E402

DEFAULT_MODEL = "selfplay/out/sp-v4/pool/snap_000010000000.npz"
OUT_ROOT = (REPO / "selfplay" / "out" / "sp-v6-p0" / "host").resolve()
EXPECT_TYPE, EXPECT_INNER = "TimedAgent", "GuardedAgent"
ALLOWED_MODES = ("", "guard", "gate_closed", "hold")
OPP_SPECS = {"host_p2": "host_p2", "bfm_v0": "bfm_v0", "bfm_v1": "bfm_v1"}  # builtin = the HOST's own P2
HOST_IP = "127.0.0.1"
HOST_DIR = hc.PKG_HOST_DIR
HOST_EXE = HOST_DIR / "JSB_host_GUI_publish.exe"
OUTER_SHA256 = hc.OUTER_SHA256
SETTING_SHA256 = "d643c849a655fd519efa98338ca4e1d358f8d954662f11aa93e120e3fcef14e1"
TOTAL_ROUNDS_CAP = 10
DEFAULT_ROUNDS = 3
GAPS_S = (3.0, 10.0)
READY_TIMEOUT_S = 15.0
RUNNING_TIMEOUT_S = 6.0
POLL_S = 2.0
SHOT_EVERY_S = 30.0
ROUND_CAP_S = 320.0
PLAYER_DURATION_S = 1200
ALT_ABORT_M = 50.0
DIST_ABORT_M = 30.0  # default of --dist-abort-m (0 = no distance abort)
DIST_REPORT_M = 30.0  # fixed threshold of the rows_dist_lt30 statistic
DIST_COUNT_M = 50.0
CMD_TOL = 6e-7  # the player CSV writes CMD with 6 decimals, the HOST records float32
FRAME_MS = 1000.0 / 60.0
BUSY_PORTS = (8099, 8101, 8199, 8201)
VERSION_FILES = ("player/player_bfm.py", "player/__main__.py", "arena/host_obs.py", "arena/agent_spec.py",
                 "arena/agents/safety.py", "arena/agents/host_p2.py", "arena/agents/straight.py",
                 "arena/agents/bfm_v0.py", "arena/agents/bfm_v1.py",
                 "selfplay/deploy.py", "selfplay/policy.py", "selfplay/guard.py", "selfplay/features.py",
                 "selfplay/actions.py", "selfplay/config.py")
PORTS = {"p1": {"send": 8099, "recv": 8199, "bind": "0.0.0.0"},
         "p2": {"send": 8101, "recv": 8201, "bind": "127.0.0.1"}}
CMD_NAMES = ("aileron", "elevator", "rudder", "throttle")
BASE: Path = OUT_ROOT
SEAT, OPP, GROUP = "p1", "builtin", "p1builtin"
MODEL, GUARD = DEFAULT_MODEL, 1
START_VERSIONS: dict = {}


class Abort(RuntimeError):
    pass


def own_tag() -> str:
    return SEAT


def opp_tag() -> str:
    return "p2" if SEAT == "p1" else "p1"


def external_opp() -> bool:
    """An opponent player process (on the other seat) is ours to start; False = the HOST's built-in Player2."""
    return OPP != "builtin"


def prefix(tag: str) -> str:
    return "player1" if tag == "p1" else "player2"


def ts() -> str:
    return f"{time.strftime('%Y-%m-%d %H:%M:%S')}.{int((time.time() % 1) * 1000):03d}"


def slog(msg: str) -> None:
    line = f"{ts()} [{GROUP}] {msg}"
    print(line, flush=True)
    with open(BASE / "session.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def launches_log(msg: str) -> None:
    with open(BASE / "launches.log", "a", encoding="utf-8") as f:
        f.write(f"{ts()} [{GROUP}] {msg}\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path() -> Path:
    p = Path(MODEL)
    return p if p.is_absolute() else REPO / p


def version_hashes() -> dict:
    d = {f: (sha256(REPO / f) if (REPO / f).exists() else "MISSING") for f in VERSION_FILES}
    d[MODEL] = sha256(model_path()) if model_path().is_file() else "MISSING"
    return d


def own_spec(rundir: Path | None = None) -> str:
    """The ``selfplay`` spec of this session. With a round folder, the latency JSON goes into it."""
    spec = f"selfplay:model={Path(MODEL).as_posix()},guard={GUARD}"
    if rundir is not None:
        spec += f",latency_log={(rundir / f'latency_{own_tag()}.json').resolve().as_posix()}"
    return spec


def spec_of(tag: str, rundir: Path | None = None) -> str:
    return own_spec(rundir) if tag == own_tag() else OPP_SPECS[OPP]


# ---------------------------------------------------------------- processes / ports

def player_like(cmd: str) -> bool:
    return " -m player" in cmd or "player_bfm" in cmd


def udp_owners() -> list:
    out = []
    for c in psutil.net_connections(kind="udp"):
        if c.laddr and c.laddr.port in BUSY_PORTS:
            try:
                name = psutil.Process(c.pid).name() if c.pid else None
            except psutil.Error:
                name = None
            out.append({"port": c.laddr.port, "ip": c.laddr.ip, "pid": c.pid, "name": name})
    return sorted(out, key=lambda x: (x["port"], x["ip"]))


def internal_p2_procs() -> list:
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if "--internal-player2" in cmd:
            out.append({"pid": p.info["pid"], "cmdline": cmd[-120:]})
    return out


def preflight() -> list:
    problems = []
    for p in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        name = (p.info["name"] or "").lower()
        cmd = " ".join(p.info["cmdline"] or []).lower()
        if name == hc.HOST_PROC_NAME:
            problems.append(f"HOST already running: pid {p.info['pid']} {p.info['exe']}")
        if "python" in name and ("mock_host" in cmd or "probe_client" in cmd or player_like(cmd)):
            problems.append(f"conflicting python process: pid {p.info['pid']} {cmd[:200]}")
    for c in psutil.net_connections(kind="udp"):
        if c.laddr and c.laddr.port in BUSY_PORTS:
            problems.append(f"UDP {c.laddr.ip}:{c.laddr.port} already bound by pid {c.pid}")
    return problems


def check_preflight() -> bool:
    problems = preflight()
    if not problems:
        slog("[PREFLIGHT] ok: no HOST, no mock/probe/player process, UDP 8099/8101/8199/8201 free")
        return True
    for p in problems:
        slog(f"[PREFLIGHT] busy: {p}")
    slog("[PREFLIGHT] refusing: free the ports / close the other programs yourself (nothing is killed)")
    return False


def leftover_report(own_pids=()) -> dict:
    """HOST processes, python player processes and UDP listeners on the busy ports."""
    host, players = [], []
    for p in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        name = (p.info["name"] or "").lower()
        cmd = " ".join(p.info["cmdline"] or [])
        if name == hc.HOST_PROC_NAME:
            host.append({"pid": p.info["pid"], "exe": p.info["exe"], "cmdline": cmd})
        elif "python" in name and (player_like(cmd.lower()) or p.info["pid"] in own_pids):
            players.append({"pid": p.info["pid"], "cmdline": cmd})
    udp = [{"pid": c.pid, "laddr": f"{c.laddr.ip}:{c.laddr.port}"}
           for c in psutil.net_connections(kind="udp") if c.laddr and c.laddr.port in BUSY_PORTS]
    still = [pid for pid in own_pids if psutil.pid_exists(pid)]
    return {"host_procs": host, "player_procs": players, "udp_busy": udp, "own_pids_alive": still}


# ---------------------------------------------------------------- HOST GUI / players

def light_state() -> dict:
    hwnd, _pid = hc.hostwin()
    img = hc.capture(hwnd)
    px = {k: img.getpixel(v) for k, v in (("p1", hc.P1_BOX), ("p2", hc.P2_BOX), ("state", hc.STATE_PX))}
    return {"p1_ready": px["p1"][1] > 200, "p2_ready": px["p2"][1] > 200,
            "running": px["state"][2] > 120 and px["state"][0] < 100, "px": px}


def player_cmd(rundir: Path, tag: str, spec: str, stop: Path) -> list:
    pt = PORTS[tag]
    return [hc.PY, "-u", "-m", "player", "--agent-spec", spec, "--host-ip", HOST_IP,
            "--send-port", str(pt["send"]), "--recv-port", str(pt["recv"]), "--bind-ip", pt["bind"],
            "--log-dir", str(rundir / tag), "--dump-raw", str(rundir / f"{tag}_raw_obs.bin"),
            "--stop-file", str(stop), "--duration", str(PLAYER_DURATION_S)]


def start_player(rundir: Path, tag: str, spec: str, duration: float | None = None):
    stop = rundir / f"STOP_{tag}"
    if stop.exists():
        stop.unlink()
    (rundir / tag).mkdir(exist_ok=True)
    cmd = player_cmd(rundir, tag, spec, stop)
    if duration is not None:
        cmd[-1] = str(duration)
    out = open(rundir / f"{tag}_stdout.txt", "w", encoding="utf-8")
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=str(REPO),
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    time.sleep(0.3)
    try:
        real = [c.pid for c in psutil.Process(p.pid).children(recursive=True)]
    except psutil.Error:
        real = []
    hc.log(f"[PLAYER {tag}] started pid={p.pid}: {' '.join(cmd[1:])}")
    launches_log(f"PLAYER {rundir.name}/{tag} pid={p.pid} children={real} cmd={' '.join(cmd)}")
    return p, stop, out


def player_text(rundir: Path, tag: str) -> str:
    path = rundir / f"{tag}_stdout.txt"
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def wait_text(rundir: Path, tag: str, text: str, timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if text in player_text(rundir, tag):
            return True
        time.sleep(0.2)
    return False


def check_boot(rundir: Path, tag: str, spec: str) -> str:
    if not wait_text(rundir, tag, "[BOOT]", 30):
        raise Abort(f"player {tag} printed no [BOOT] line within 30 s")
    line = next(ln for ln in player_text(rundir, tag).splitlines() if "[BOOT]" in ln)
    pt = PORTS[tag]
    need = (f"agent={spec} ", f"recv={pt['bind']}:{pt['recv']} ", f"send-to={HOST_IP}:{pt['send']} ",
            "start-gate=on ", "resume=off ", "obs14=HOST raw -> agent pull-positive")
    missing = [n for n in need if n not in line]
    hc.log(f"[BOOT CHECK {tag}] {'ok' if not missing else 'MISSING ' + repr(missing)}: {line.strip()}")
    if missing:
        raise Abort(f"BOOT line of {tag} does not match: missing {missing}")
    return line.strip()


def check_player_output(rundir: Path, tag: str) -> None:
    for ln in player_text(rundir, tag).splitlines():
        if "[WARN] obs[14] sign check" in ln or "[ERROR]" in ln or "Traceback" in ln:
            raise Abort(f"player {tag} output: {ln.strip()}")


class CsvTail:
    """Reads the complete new rows of our player CSV (flushed by the player >= 1/s)."""

    def __init__(self, logdir: Path) -> None:
        self.logdir, self.path, self.off, self.header = logdir, None, 0, None
        self.n = 0
        self.min_alt_m = math.inf
        self.min_dist_m = math.inf
        self.n_fallback = 0

    def poll(self) -> list:
        if self.path is None:
            c = sorted(self.logdir.glob("player_bfm_*.csv"))
            if not c:
                return []
            self.path = c[-1]
        with open(self.path, "rb") as f:
            f.seek(self.off)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return []
        self.off += end + 1
        out = []
        for raw in data[:end].decode("utf-8", errors="replace").splitlines():
            cells = raw.strip().split(",")
            if self.header is None:
                self.header = {k: i for i, k in enumerate(cells)}
                continue
            if len(cells) != len(self.header):
                continue
            out.append(cells)
        events = []
        H = self.header
        for c in out:
            self.n += 1
            mode = c[H["mode"]]
            if mode == "error_fallback":
                self.n_fallback += 1
            if mode == "gate_closed":
                continue
            try:
                lat, lon, alt_ft = float(c[H["obs0"]]), float(c[H["obs1"]]), float(c[H["obs2"]])
                elat, elon, ealt_ft = float(c[H["obs20"]]), float(c[H["obs21"]]), float(c[H["obs22"]])
            except ValueError:
                continue
            alt_m = alt_ft * geo.FT2M
            me = geo.latlon_alt_to_ned_m(lat, lon, alt_m, lat, lon)
            en = geo.latlon_alt_to_ned_m(elat, elon, ealt_ft * geo.FT2M, lat, lon)
            d = float(((en - me) ** 2).sum() ** 0.5)
            self.min_alt_m = min(self.min_alt_m, alt_m)
            self.min_dist_m = min(self.min_dist_m, d)
            if alt_m < ALT_ABORT_M:
                events.append(f"own altitude {alt_m:.1f} m < {ALT_ABORT_M} m (player CSV t={c[H['t']]})")
            if d < DIST_ABORT_M:
                events.append(f"distance {d:.1f} m < {DIST_ABORT_M} m (player CSV t={c[H['t']]})")
        if self.n_fallback:
            events.append(f"error_fallback rows: {self.n_fallback}")
        return events


# ---------------------------------------------------------------- analysis

def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def classify(rows) -> dict:
    last = rows[-1]
    hp1, hp2 = last["player1_Score_RemainingHP"], last["player2_Score_RemainingHP"]
    alt1_m, alt2_m = last["player1_alt_ft"] * geo.FT2M, last["player2_alt_ft"] * geo.FT2M
    w = last["system_Final_whoiswinner"]
    if hp2 <= 0 and hp1 > 0 and alt2_m >= 50.0:
        label = "P1_kill"
    elif hp1 <= 0 and hp2 > 0 and alt1_m >= 50.0:
        label = "P2_kill"
    elif hp1 <= 0 and alt1_m < 50.0:
        label = "P1_below_50m"
    elif hp2 <= 0 and alt2_m < 50.0:
        label = "P2_below_50m"
    elif w != 0:
        label = "winner_without_hp0"
    elif last["system_time_remaining"] <= 0.5 or last["time"] >= 299.0:
        label = "timeout"
    else:
        label = "no_result"
    me = "P1" if SEAT == "p1" else "P2"
    other = "P2" if me == "P1" else "P1"
    ours = {f"{me}_kill": "we_kill", f"{other}_kill": "we_killed", f"{me}_below_50m": "we_below_50m",
            f"{other}_below_50m": "opp_below_50m"}.get(label, label)
    return {"label": label, "our_result": ours, "rows": len(rows), "time_last": last["time"],
            "time_remaining_last": last["system_time_remaining"], "whoiswinner": w,
            "hp1": hp1, "hp2": hp2, "kills1": last["player1_Score_Kills"], "kills2": last["player2_Score_Kills"],
            "alt1_last_m": alt1_m, "alt2_last_m": alt2_m,
            "fa1": last["player1_Score_FinalAdvantage"], "fa2": last["player2_Score_FinalAdvantage"]}


def analyse_host(rows) -> dict:
    """Own side = SEAT's prefix. G is the raw HOST value (n-pilot-z-norm, pull negative)."""
    po, pe = prefix(own_tag()), prefix(opp_tag())
    dists, alts, oalts, g, og = [], [], [], [], []
    for r in rows:
        lat0, lon0 = r["player1_lat_deg"], r["player1_lon_deg"]
        a = geo.latlon_alt_to_ned_m(lat0, lon0, r["player1_alt_ft"] * geo.FT2M, lat0, lon0)
        b = geo.latlon_alt_to_ned_m(r["player2_lat_deg"], r["player2_lon_deg"],
                                    r["player2_alt_ft"] * geo.FT2M, lat0, lon0)
        dists.append(float(((b - a) ** 2).sum() ** 0.5))
        alts.append(r[f"{po}_alt_ft"] * geo.FT2M)
        oalts.append(r[f"{pe}_alt_ft"] * geo.FT2M)
        g.append(r[f"{po}_g_acc"])
        og.append(r[f"{pe}_g_acc"])
    below = [d < DIST_COUNT_M for d in dists]
    entries = sum(1 for i, b in enumerate(below) if b and (i == 0 or not below[i - 1]))
    imin = min(range(len(dists)), key=dists.__getitem__)
    gabs = [abs(x) for x in g]
    igmax = max(range(len(gabs)), key=gabs.__getitem__)
    last = rows[-1]

    def cmd_stats(pfx):
        cm = [tuple(r[f"{pfx}_{n}_cmd"] for n in CMD_NAMES) for r in rows]
        same = [cm[i] == cm[i - 1] for i in range(1, len(cm))]
        run = best = 0
        for s in same:
            run = run + 1 if s else 0
            best = max(best, run)
        return {"distinct": len(set(cm)), "rows_same_as_prev": sum(same), "longest_same_run": best,
                "state_values": dict(Counter(r[f"{pfx}_state"] for r in rows))}

    return {"min_dist_m": dists[imin], "min_dist_time": rows[imin]["time"],
            "rows_dist_lt50": sum(below), "entries_dist_lt50": entries,
            "rows_dist_lt30": sum(d < DIST_REPORT_M for d in dists),
            "own_min_alt_m": min(alts), "opp_min_alt_m": min(oalts),
            "own_g_raw_min": min(g), "own_g_raw_max": max(g),
            "own_g_raw_neg_frac": sum(x < 0.0 for x in g) / len(g),  # level flight is about -1 on this HOST
            "own_max_abs_g": gabs[igmax], "own_max_abs_g_raw": g[igmax], "own_max_abs_g_time": rows[igmax]["time"],
            "own_rows_abs_g_gt9": sum(x > 9.0 for x in gabs),
            "own_secs_abs_g_gt9": sum(rows[i + 1]["time"] - rows[i]["time"]
                                      for i in range(len(rows) - 1) if gabs[i] > 9.0),
            "own_g_overload_frames_last": last.get(f"{po}_score_g_overload_frames"),
            "own_GForceOverload_last": last.get(f"{po}_Score_GForceOverload"),
            "opp_max_abs_g": max(abs(x) for x in og),
            "own_cmd": cmd_stats(po), "opp_cmd": cmd_stats(pe)}


def seat_check(host_rows, logdir: Path, tag: str) -> dict:
    """Is the player in <logdir> really seat <tag>? Its non-hold OBS rows are linked to Record CSV rows
    by exact own lat/lon text; then the HOST <prefix>_*_cmd at lag 0..4 is compared with the CMD the
    player logged for that OBS."""
    c = sorted(logdir.glob("player_bfm_*.csv"))
    if not c or not host_rows:
        return {"seat_check": "no data"}
    pfx, other = prefix(tag), prefix("p2" if tag == "p1" else "p1")
    key, key_other = {}, set()
    for i, r in enumerate(host_rows):
        key.setdefault((f"{r[f'{pfx}_lat_deg']:.9g}", f"{r[f'{pfx}_lon_deg']:.9g}"), i)
        key_other.add((f"{r[f'{other}_lat_deg']:.9g}", f"{r[f'{other}_lon_deg']:.9g}"))
    import numpy as np
    mine, n_rows, n_other = {}, 0, 0
    with open(c[-1], encoding="utf-8", newline="") as f:
        for rw in csv.DictReader(f):
            if rw["hold"] == "1":
                continue
            n_rows += 1
            k = (rw["obs0"], rw["obs1"])
            if k in key_other:
                n_other += 1
            i = key.get(k)
            if i is not None:
                mine[i] = tuple(float(np.float32(float(rw[n]))) for n in CMD_NAMES)
    lags = {}
    for lag in range(0, 5):
        ok = tot = 0
        for i, cmd in mine.items():
            j = i + lag
            if j >= len(host_rows):
                continue
            tot += 1
            if all(abs(host_rows[j][f"{pfx}_{n}_cmd"] - cmd[k]) <= CMD_TOL for k, n in enumerate(CMD_NAMES)):
                ok += 1
        lags[lag] = round(ok / tot, 4) if tot else 0.0
    best = max(lags, key=lags.get)
    st2 = sum(r[f"{pfx}_state"] == 2.0 for r in host_rows) / len(host_rows)
    return {"seat": tag, "player_obs_rows": n_rows, "linked_to_own_prefix_rows": len(mine),
            "own_rows_also_equal_other_prefix": n_other, "host_rows": len(host_rows),
            "cmd_match_by_lag": lags, "best_lag": best, "best_lag_rate": lags[best],
            "host_state2_frac": round(st2, 4)}


def analyse_player(logdir: Path) -> dict:
    c = sorted(logdir.glob("player_bfm_*.csv"))
    if not c:
        return {"player_csv": None}
    ts_new, ts_all, modes = [], [], Counter()
    ts_new_ingame = []
    with open(c[-1], encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["t"])
            ts_all.append(t)
            modes[row["mode"]] += 1
            if row["hold"] == "0":
                ts_new.append(t)
                if row["mode"] not in ("gate_closed",):
                    ts_new_ingame.append(t)

    def gaps(t):
        g = [(t[i + 1] - t[i]) * 1000.0 for i in range(len(t) - 1)]
        if not g:
            return {}
        return {"n": len(g), "median_ms": pct(g, 0.5), "p90_ms": pct(g, 0.9), "p99_ms": pct(g, 0.99),
                "max_ms": max(g), "n_gt50ms": sum(x > 50 for x in g), "n_gt33ms": sum(x > 33.3 for x in g)}

    return {"player_csv": str(c[-1].relative_to(BASE)), "player_rows": len(ts_all),
            "player_obs_rows": len(ts_new),
            "modes": dict(modes.most_common()), "error_fallback": modes.get("error_fallback", 0),
            "guard_ticks_csv": modes.get("guard", 0),
            "unexpected_modes": {k: v for k, v in modes.items() if k not in ALLOWED_MODES},
            "recv_gaps_all_obs": gaps(ts_new), "recv_gaps_after_gate": gaps(ts_new_ingame)}


def analyse_latency(rd: Path) -> dict:
    """act() wall time from the TimedAgent JSON (selfplay/deploy.py); the agent-facing first obs[14] of each round."""
    p = rd / f"latency_{own_tag()}.json"
    if not p.exists():
        return {"latency": None}
    j = json.loads(p.read_text(encoding="utf-8"))
    return {"latency": {k: j.get(k) for k in ("n", "mean_ms", "p50_ms", "p99_ms", "max_ms", "n_over_frame", "guard_ticks")},
            "first_obs14_agent_facing": [r.get("first_obs14_agent_facing") for r in j.get("rounds", [])]}


def gsign_verdict(rec: dict) -> dict:
    """The obs[14] sign evidence of one round: [GSIGN] line (agent +, HOST raw -), the first agent-facing obs[14]
    the agent really got, the raw G column of the Record CSV (level flight about -1)."""
    m = re.search(r"agent obs\[14\]=([+-][0-9.]+) \(HOST raw ([+-][0-9.]+)\)", rec.get("gsign_line") or "")
    agent_g, host_g = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    first = (rec.get("first_obs14_agent_facing") or [None])[0]
    neg = rec.get("own_g_raw_neg_frac")
    checks = {"gsign_line_agent_positive_host_negative": bool(m and agent_g > 0 and host_g < 0),
              "agent_first_obs14_positive": first is not None and first > 0,
              "record_csv_raw_g_mostly_negative": neg is not None and neg >= 0.8,
              "no_sign_warning": rec.get("player_warn_sign_lines", 0) == 0}
    return {"gsign_ok": all(checks.values()), "gsign_checks": checks, "gsign_agent": agent_g, "gsign_host_raw": host_g}


def analyse_p2rt(rd: Path) -> dict:
    p = rd / "player2_runtime.log"
    if not p.exists():
        return {"p2rt": None}
    txt = p.read_text(encoding="utf-8", errors="replace")
    lines = txt.splitlines()
    bad = [ln.strip() for ln in lines if any(k in ln for k in ("Traceback", "Error", "error", "10048", "10013"))]
    return {"p2rt_bytes": p.stat().st_size, "p2rt_lines": len(lines),
            "p2rt_own_state_blocks": txt.count("[OWN STATE]"), "p2rt_head": [ln.rstrip() for ln in lines[:14]],
            "p2rt_error_lines": bad[:12], "p2rt_tail": [ln.rstrip() for ln in lines[-6:]]}


# ---------------------------------------------------------------- one round

def run_round(idx: int, gap: float) -> dict:
    rd = BASE / f"{GROUP}-r{idx:02d}"
    if rd.exists() and any(rd.iterdir()):
        raise Abort(f"{rd} already has files; refusing to overwrite")
    rd.mkdir(parents=True, exist_ok=True)
    hc.RUNDIR = rd
    rec = {"group": GROUP, "seat": SEAT, "opponent": OPP, "round": idx, "dir": rd.name, "gap_s": gap,
           "own_spec": own_spec(rd), "versions_same": version_hashes() == START_VERSIONS}
    hc.log(f"[ROUND {idx}] group={GROUP} gap={gap} s, folder {rd}")
    players = {}  # tag -> (proc, stop, out)
    err = None
    live_events = []
    me, op = own_tag(), opp_tag()
    tail = CsvTail(rd / me)
    t_start = None
    try:
        hc.launch(HOST_DIR)
        hl = json.loads((rd / "host_launch.json").read_text(encoding="utf-8"))
        la = next(x for x in hl if x["event"] == "launched")
        rec["host_popen_pid"] = la["popen_pid"]
        rec["host_outer_sha256_ok"] = la["outer_sha256"] == OUTER_SHA256
        rec["setting_sha256_ok"] = la["setting_txt_sha256"] == SETTING_SHA256
        after = [x for x in hl if x["event"] == "after_launch_6s"][-1]
        rec["host_procs"] = [(p["pid"], p["exe"]) for p in after["procs"]]
        rec["host_inner_sha256"] = after["inner"].get("sha256")
        launches_log(f"HOST {rd.name} popen_pid={la['popen_pid']} exe={la['exe']} cwd={la['cwd']} "
                     f"outer_sha256={la['outer_sha256']} setting_sha256={la['setting_txt_sha256']} "
                     f"procs={rec['host_procs']} inner_sha256={rec['host_inner_sha256']}")
        if not (rec["host_outer_sha256_ok"] and rec["setting_sha256_ok"]):
            raise Abort(f"HOST hash mismatch: outer_ok={rec['host_outer_sha256_ok']} setting_ok={rec['setting_sha256_ok']}")
        if external_opp():
            players[op] = start_player(rd, op, spec_of(op))
            rec["opp_pid"] = players[op][0].pid
            rec["opp_boot"] = check_boot(rd, op, spec_of(op))
        players[me] = start_player(rd, me, spec_of(me, rd))
        rec["player_pid"] = players[me][0].pid
        rec["boot"] = check_boot(rd, me, spec_of(me, rd))
        time.sleep(1.0)
        if hc.security_dialogs():
            raise Abort(f"security dialog open before INIT: {[(d[1], d[3]) for d in hc.security_dialogs()]}")
        rec["udp_before_init"] = udp_owners()
        t_init = hc.click("init")
        if math.isnan(t_init):
            raise Abort("INIT button not found")
        rec["t_init"] = t_init
        t0 = time.time()
        while True:
            if hc.security_dialogs():
                raise Abort(f"security dialog open after INIT: {[(d[1], d[3]) for d in hc.security_dialogs()]}")
            st = light_state()
            if st["p1_ready"] and st["p2_ready"]:
                break
            if time.time() - t0 > READY_TIMEOUT_S:
                hc.status("no_ready")
                raise Abort(f"READY not reached within {READY_TIMEOUT_S} s after INIT: {st['px']}")
            time.sleep(0.5)
        rec["t_ready"] = time.time()
        hc.status("ready")
        rec["udp_after_ready"] = udp_owners()
        rec["internal_p2_after_ready"] = internal_p2_procs()
        hc.log(f"[PORTS after READY] {rec['udp_after_ready']} internal-player2={rec['internal_p2_after_ready']}")
        for tag in players:
            if "[ROUND] starting round 1" not in player_text(rd, tag):
                raise Abort(f"player {tag} shows no '[ROUND] starting round 1' after INIT")
        time.sleep(gap)
        t_start = hc.click("start")
        if math.isnan(t_start):
            raise Abort("START button not found")
        rec["t_start"] = t_start
        t0 = time.time()
        while not light_state()["running"]:
            if time.time() - t0 > RUNNING_TIMEOUT_S:
                hc.status("not_running")
                raise Abort("HOST not RUNNING after START")
            time.sleep(0.3)
        rec["t_running_seen"] = time.time()
        hc.status("running")
        last_shot, stopped_reads, saw = time.time(), 0, {"gate": False, "gsign": False}
        while True:
            time.sleep(POLL_S)
            if hc.security_dialogs():
                raise Abort(f"security dialog open: {[(d[1], d[3]) for d in hc.security_dialogs()]}")
            ev = tail.poll()
            if ev:
                live_events = ev
                hc.log(f"[LIVE ABORT] {ev}")
                try:
                    if light_state()["running"]:
                        hc.click("stop")
                except Exception as e2:  # noqa: BLE001
                    hc.log(f"[LIVE ABORT] stop click failed: {e2!r}")
                raise Abort(f"live abort condition: {ev}")
            for tag in players:
                check_player_output(rd, tag)
            txt = player_text(rd, me)
            for key, marker in (("gate", "[GATE] round 1 opened"), ("gsign", "[GSIGN] round 1")):
                if not saw[key] and marker in txt:
                    saw[key] = True
                    hc.log(f"[PLAYER] {next(ln.strip() for ln in txt.splitlines() if marker in ln)}")
            st = light_state()
            if time.time() - last_shot >= SHOT_EVERY_S:
                hc.status("poll")
                last_shot = time.time()
            if not st["running"]:
                stopped_reads += 1
                if stopped_reads >= 2:
                    rec["end_mode"] = "host_stopped_itself"
                    break
            else:
                stopped_reads = 0
            if time.time() - t_start > ROUND_CAP_S:
                hc.status("cap_reached")
                hc.click("stop")
                rec["end_mode"] = "driver_clicked_stop"
                break
        rec["t_end_seen"] = time.time()
        rec["wall_round_s"] = rec["t_end_seen"] - t_start
        hc.log(f"[ROUND {idx}] ended: {rec['end_mode']} after {rec['wall_round_s']:.1f} s")
        time.sleep(2.0)
        end = hc.status("end")
        if end.get("extra_windows"):
            rec["extra_windows_at_end"] = end["extra_windows"]
        if not (saw["gate"] and saw["gsign"]):
            hc.log(f"[PLAYER] WARNING: gate/gsign lines seen = {saw}")
        rec["player_lines_seen"] = saw
        gs = [ln.strip() for ln in player_text(rd, me).splitlines() if "[GSIGN]" in ln]
        rec["gsign_line"] = gs[0] if gs else None
    except Exception as e:  # noqa: BLE001 - everything below must still be cleaned up
        err = e
        hc.log(f"[ERROR] {e!r}")
        try:
            hc.status("error")
        except Exception as e2:  # noqa: BLE001
            hc.log(f"[ERROR] status after error failed: {e2!r}")
    finally:
        own_pids = []
        for tag, (p, stop, out) in reversed(list(players.items())):
            hc.stop_proc(p, stop, tag)
            out.close()
            rec[f"{tag}_rc"] = p.returncode
            own_pids.append(p.pid)
        rec["player_rc"] = rec.get(f"{me}_rc")
        hc.stop_host(HOST_DIR)
        hc.cleanup_stops()
        time.sleep(1.0)
        lo = leftover_report(own_pids)
        rec["after_round_leftovers"] = lo
        launches_log(f"STOPPED {rd.name} rcs={ {k: rec.get(k) for k in ('p1_rc', 'p2_rc')} } "
                     f"leftovers={json.dumps(lo, ensure_ascii=False)}")
    rec["live_events"] = live_events
    rec["live_min_alt_m"] = tail.min_alt_m if tail.n else None
    rec["live_min_dist_m"] = tail.min_dist_m if tail.n else None
    csvs = sorted(rd.glob("飛行競賽Host端Record_*.csv"), key=lambda q: q.stat().st_mtime)
    rec["host_csvs"] = [c.name for c in csvs]
    rows = hc.load_host_csv(rd, csvs[-1]) if csvs else []
    if rows:
        rec.update(classify(rows))
        rec.update(analyse_host(rows))
        rec["seat_check_own"] = seat_check(rows, rd / me, me)
        if external_opp():
            rec["seat_check_opp"] = seat_check(rows, rd / op, op)
    rec.update(analyse_player(rd / me))
    rec.update(analyse_latency(rd))
    rec.update(analyse_p2rt(rd))
    pout = player_text(rd, me)
    rec["player_error_lines"] = sum("[ERROR]" in ln or "Traceback" in ln for ln in pout.splitlines())
    rec["player_warn_lines"] = sum("[WARN]" in ln for ln in pout.splitlines())
    rec["player_warn_sign_lines"] = sum("[WARN] obs[14] sign check" in ln for ln in pout.splitlines())
    rec["player_summary"] = [ln.split("[SUMMARY]", 1)[1].strip() for ln in pout.splitlines() if "[SUMMARY]" in ln]
    if external_opp():
        sp = player_text(rd, op)
        rec["opp_error_lines"] = sum("[ERROR]" in ln or "Traceback" in ln for ln in sp.splitlines())
        rec["opp_summary"] = [ln.split("[SUMMARY]", 1)[1].strip() for ln in sp.splitlines() if "[SUMMARY]" in ln]
    rec.update(gsign_verdict(rec))
    (rd / "round_summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    hc.log(f"[ROUND {idx}] record written to round_summary.json")
    with open(BASE / "rounds.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if err is not None:
        raise Abort(f"round {idx}: {err!r}")
    post = []
    if rec.get("own_min_alt_m") is not None and rec["own_min_alt_m"] < ALT_ABORT_M:
        post.append(f"own min alt {rec['own_min_alt_m']:.1f} m")
    if rec.get("min_dist_m") is not None and rec["min_dist_m"] < DIST_ABORT_M:
        post.append(f"min dist {rec['min_dist_m']:.1f} m")
    if rec.get("error_fallback"):
        post.append(f"error_fallback {rec['error_fallback']}")
    if rec.get("player_error_lines"):
        post.append(f"player [ERROR]/Traceback lines {rec['player_error_lines']}")
    if rec.get("unexpected_modes"):
        post.append(f"unexpected player CSV modes (wrong chain?) {rec['unexpected_modes']}")
    if rec.get("opp_error_lines"):
        post.append(f"opponent [ERROR]/Traceback lines {rec['opp_error_lines']}")
    if not rec.get("host_csvs"):
        post.append("no Record CSV")
    if (SEAT == "p2" or external_opp()) and rec.get("p2rt_own_state_blocks"):
        post.append(f"built-in Player2 received OBS ({rec['p2rt_own_state_blocks']} [OWN STATE] blocks)")
    sc = rec.get("seat_check_own") or {}
    if rows and sc.get("best_lag_rate", 0) < 0.9:
        post.append(f"our CMD not found in HOST {prefix(me)}_*_cmd: {sc}")
    if external_opp() and rows and (rec.get("seat_check_opp") or {}).get("best_lag_rate", 0) < 0.9:
        post.append(f"opponent CMD not found in HOST {prefix(op)}_*_cmd: {rec.get('seat_check_opp')}")
    hard = ("gsign_line_agent_positive_host_negative", "agent_first_obs14_positive", "no_sign_warning")
    if rows and not all(rec["gsign_checks"][k] for k in hard):
        post.append(f"obs[14] sign evidence failed: {rec['gsign_checks']}")
    if rows and not rec["gsign_ok"]:
        hc.log(f"[WARN] obs[14] sign evidence incomplete (not an abort): {rec['gsign_checks']}")
    if rec["after_round_leftovers"]["host_procs"] or rec["after_round_leftovers"]["udp_busy"] \
            or rec["after_round_leftovers"]["own_pids_alive"]:
        post.append(f"leftovers after round: {rec['after_round_leftovers']}")
    if post:
        raise Abort(f"round {idx} post-check: {post}")
    return rec


# ---------------------------------------------------------------- dry run (no HOST exe is started)

def dry_run() -> int:
    """Checks files and hashes, builds both specs in a child python and starts each player for 5 s with no HOST
    (no exe, no click). Not part of the user-in-the-loop run; use it before the first real session."""
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        slog(f"[DRY] {'PASS' if cond else 'FAIL'} {name} {detail}")

    chk("exe exists", HOST_EXE.exists(), str(HOST_EXE))
    if HOST_EXE.exists():
        h = sha256(HOST_EXE)
        chk("exe sha256", h == OUTER_SHA256, h)
    s = HOST_DIR / "Setting.txt"
    if s.exists():
        h = sha256(s)
        chk("Setting.txt sha256", h == SETTING_SHA256, h)
        txt = s.read_text(encoding="utf-8", errors="replace")
        chk("Setting.txt has P1 8099/8199 and P2 8101/8201",
            all(x in txt for x in ("PLAYER1_INPUT_PORT: 8099", "PLAYER1_OUTPUT_PORT: 8199",
                                   "PLAYER2_INPUT_PORT: 8101", "PLAYER2_OUTPUT_PORT: 8201")))
    else:
        chk("Setting.txt exists", False)
    chk("model snapshot exists", model_path().is_file(), str(model_path()))
    specs = [spec_of(own_tag())] + ([spec_of(opp_tag())] if external_opp() else [])
    for sp in specs:
        probe = ("import sys, json; import player.player_bfm; "
                 "from arena.agent_spec import expand_named_spec, build_light_agent; "
                 f"a = build_light_agent({sp!r}); "
                 "print(json.dumps({'desc': expand_named_spec(" + repr(sp) + "), 'type': type(a).__name__, "
                 "'inner': type(getattr(a, 'inner', None)).__name__, "
                 "'heavy': [m for m in ('torch', 'stable_baselines3', 'gymnasium') if m in sys.modules]}))")
        r = subprocess.run([hc.PY, "-c", probe], cwd=str(REPO), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        try:
            info = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            info = {}
        chk(f"spec {sp} builds", r.returncode == 0 and info.get("desc") == sp, f"{info} {r.stderr[-300:]}")
        chk(f"spec {sp}: no torch / SB3 / gymnasium", info.get("heavy") == [])
        if sp.startswith("selfplay:"):
            inner = EXPECT_INNER if GUARD else "PolicyAgent"
            chk(f"chain = {EXPECT_TYPE}({inner})", info.get("type") == EXPECT_TYPE and info.get("inner") == inner,
                json.dumps(info))
    for f, h in version_hashes().items():
        chk(f"version file {f}", h != "MISSING", h)
    sec = hc.security_dialogs()
    chk("no security dialog open", not sec, repr(sec))
    problems = preflight()
    chk("preflight (no HOST / player / busy port)", not problems, repr(problems))
    if not problems:
        dd = BASE / f"dryrun-{GROUP}"
        dd.mkdir(exist_ok=True)
        hc.RUNDIR = dd
        for tag in ([opp_tag()] if external_opp() else []) + [own_tag()]:
            sp = spec_of(tag, dd)
            p, stop, out = start_player(dd, tag, sp, duration=5)
            boot_ok = True
            try:
                check_boot(dd, tag, sp)
            except Abort as e:
                boot_ok = False
                slog(f"[DRY] {e}")
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                hc.stop_proc(p, stop, tag)
            out.close()
            hc.cleanup_stops()
            txt = player_text(dd, tag)
            chk(f"player {tag} [BOOT] line (no HOST, --duration 5)", boot_ok,
                next((ln.strip() for ln in txt.splitlines() if "[BOOT]" in ln), ""))
            chk(f"player {tag} exited 0, no [ERROR]/Traceback", p.returncode == 0 and "[ERROR]" not in txt
                and "Traceback" not in txt, f"rc={p.returncode}")
            time.sleep(0.5)
            lo = leftover_report([p.pid])
            chk(f"no leftover player / port after dry player {tag}", not lo["player_procs"] and not lo["udp_busy"]
                and not lo["own_pids_alive"], json.dumps(lo))
    slog(f"[DRY] overall {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 2


# ---------------------------------------------------------------- report

def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_report() -> None:
    path = BASE / "rounds.jsonl"
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    L = [f"# selfplay snapshot vs 10-08 HOST exe", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `run_exe_selfplay.py` from `rounds.jsonl`.", "",
         "Our chain: `selfplay` spec = TimedAgent(GuardedAgent(PolicyAgent(NumpyPolicy))) (selfplay/deploy.py); "
         "no Korean model, no third-party opponent.", ""]
    for g in sorted({r.get("group") for r in recs}):
        gr = [r for r in recs if r.get("group") == g]
        L += [f"## {g} (seat {gr[0].get('seat')}, opponent {gr[0].get('opponent')})", "",
              "| round | gap s | result (ours) | end | t_last s | HP1/HP2 | own min alt m | min dist m | own max abs G (raw) | "
              "G raw min / max | raw G < 0 frac | [GSIGN] line | gsign_ok | guard ticks (JSON / CSV) | error_fallback | [WARN] | "
              "act() p99 / max ms (over 16.7 ms) | recv p99 ms (max) | own CMD in HOST (lag, rate) | built-in P2 OBS blocks |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in gr:
            gg = r.get("recv_gaps_after_gate") or {}
            sc = r.get("seat_check_own") or {}
            lat = r.get("latency") or {}
            L.append("| " + " | ".join([
                r["dir"], fmt(r.get("gap_s"), 0), f"{r.get('our_result', '-')} ({r.get('label', '-')})",
                r.get("end_mode", "-"), fmt(r.get("time_last"), 3), f"{fmt(r.get('hp1'), 0)}/{fmt(r.get('hp2'), 0)}",
                fmt(r.get("own_min_alt_m")), fmt(r.get("min_dist_m")),
                f"{fmt(r.get('own_max_abs_g'), 2)} ({fmt(r.get('own_max_abs_g_raw'), 2)})",
                f"{fmt(r.get('own_g_raw_min'), 2)} / {fmt(r.get('own_g_raw_max'), 2)}", fmt(r.get("own_g_raw_neg_frac"), 3),
                f"agent {fmt(r.get('gsign_agent'), 3)} / HOST raw {fmt(r.get('gsign_host_raw'), 3)}", str(r.get("gsign_ok", "-")),
                f"{lat.get('guard_ticks', '-')} / {r.get('guard_ticks_csv', '-')}",
                str(r.get("error_fallback", "-")), str(r.get("player_warn_lines", "-")),
                f"{fmt(lat.get('p99_ms'), 3)} / {fmt(lat.get('max_ms'), 3)} ({lat.get('n_over_frame', '-')})",
                f"{fmt(gg.get('p99_ms'))} ({fmt(gg.get('max_ms'))})",
                f"{sc.get('best_lag', '-')}, {fmt(sc.get('best_lag_rate'), 4)}",
                str(r.get("p2rt_own_state_blocks", "-"))]) + " |")
        flown = [r for r in gr if "label" in r]
        L += ["", f"- rounds recorded: {len(gr)}; with a Record CSV: {len(flown)}; "
                  f"results (ours): {dict(Counter(r['our_result'] for r in flown))}",
              f"- obs[14] sign evidence ok in {sum(bool(r.get('gsign_ok')) for r in flown)} of {len(flown)} flown rounds"]
        boots = [r["boot"] for r in gr if r.get("boot")]
        if boots:
            L += ["", f"BOOT line of our player, round {gr[0]['dir']} (verbatim):", "", "```", boots[0], "```"]
        L.append("")
    L += ["## Evidence", "",
          "- per round `<group>-rNN/`: `飛行競賽Host端Record_*.csv`, `output_acmi/`, `<tag>_stdout.txt`, "
          "`<tag>/player_bfm_*.csv|.log`, `<tag>_raw_obs.bin`, `latency_<tag>.json`, `player2_runtime.log`, "
          "`host_launch.json`, `driver.log`, `gui/*.png`, `round_summary.json`",
          "- `session.log`, `launches.log`, `rounds.jsonl`"]
    (BASE / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main

def write_abort_note(reason: str) -> None:
    (BASE / "ABORT.txt").write_text(
        f"{ts()} session aborted ({GROUP}).\n\nReason: {reason}\n\n"
        "What to do: read driver.log and session.log in this folder and the last <group>-rNN/ folder. If a Windows "
        "security / firewall dialog is open, close it yourself (the driver never clicks it); a click that failed "
        "usually means the screen was locked or another window held the foreground. Check with Task Manager that no "
        "JSB_host_GUI_publish.exe or python player is left over (the driver stopped its own; it never kills anything "
        "else), then start a new session (a new timestamp folder).\n", encoding="utf-8")


def main(argv) -> int:
    global BASE, START_VERSIONS, SEAT, OPP, GROUP, MODEL, GUARD, DIST_ABORT_M
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seat", choices=("p1", "p2"), default="p1", help="our seat (default p1)")
    ap.add_argument("--opponent", choices=("builtin", *OPP_SPECS), default=None,
                    help="other seat: builtin = the HOST's built-in Player2 (P1 seat only, default there); "
                         "host_p2 (default for the P2 seat) / bfm_v0 / bfm_v1 = external player process")
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help=f"rounds in this session (default {DEFAULT_ROUNDS}, max {TOTAL_ROUNDS_CAP})")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="snapshot .npz, relative to the repo root (no comma in the path)")
    ap.add_argument("--guard", type=int, choices=(0, 1), default=1, help="ground guard 100 m / 5 s (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="checks + each player for 5 s without any HOST exe, then exit")
    ap.add_argument("--report-only", action="store_true", help="rebuild REPORT.md from rounds.jsonl of --out-dir")
    ap.add_argument("--out-dir", default=None, help=f"default {OUT_ROOT}/<timestamp>; must stay inside {OUT_ROOT}")
    ap.add_argument("--dist-abort-m", type=float, default=DIST_ABORT_M,
                    help=f"abort the session when the two aircraft get closer than this (default {DIST_ABORT_M} m; 0 = never, "
                         "the minimum distance is still recorded)")
    a = ap.parse_args(argv)
    if not 0.0 <= a.dist_abort_m <= 1000.0:
        print("refusing: --dist-abort-m must be 0..1000")
        return 2
    DIST_ABORT_M = a.dist_abort_m
    if "," in a.model:
        print("refusing: --model must not contain a comma (spec syntax)")
        return 2
    SEAT = a.seat
    OPP = a.opponent or ("builtin" if SEAT == "p1" else "host_p2")
    if SEAT == "p2" and OPP == "builtin":
        print("refusing: the HOST has no built-in Player1; use --opponent host_p2 / bfm_v0 / bfm_v1 on the P1 side")
        return 2
    MODEL, GUARD = a.model, a.guard
    GROUP = f"{SEAT}-{OPP}"
    BASE = (Path(a.out_dir).resolve() if a.out_dir else OUT_ROOT / time.strftime("%Y%m%d-%H%M%S"))
    if OUT_ROOT != BASE and OUT_ROOT not in BASE.parents:
        print(f"refusing: --out-dir must be inside {OUT_ROOT}")
        return 2
    BASE.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        write_report()
        print(f"wrote {BASE / 'REPORT.md'}")
        return 0
    if a.dry_run:
        slog(f"[SESSION] dry run, base={BASE}")
        return dry_run()
    if not 1 <= a.rounds <= TOTAL_ROUNDS_CAP:
        print(f"refusing: --rounds must be 1..{TOTAL_ROUNDS_CAP}")
        return 2
    slog(f"[SESSION] base={BASE} seat={SEAT} opponent={OPP} model={MODEL} guard={GUARD} rounds={a.rounds} "
         f"dist_abort_m={DIST_ABORT_M}")
    START_VERSIONS = version_hashes()
    for f, h in START_VERSIONS.items():
        slog(f"[VERSION] {f} sha256={h}")
    if "MISSING" in START_VERSIONS.values():
        slog("[SESSION] refusing: a version file or the model is missing")
        return 2
    if not check_preflight():
        return 2
    rc_out = 0
    for idx in range(1, a.rounds + 1):
        gap = GAPS_S[(idx - 1) % len(GAPS_S)]
        try:
            rec = run_round(idx, gap)
        except Abort as e:
            slog(f"[ABORT] {e}")
            write_abort_note(str(e))
            rc_out = 3
            break
        slog(f"[ROUND {idx}] {rec.get('our_result')} ({rec.get('label')}) end_mode={rec.get('end_mode')} "
             f"t_last={rec.get('time_last')} own_min_alt={rec.get('own_min_alt_m'):.1f} "
             f"min_dist={rec.get('min_dist_m'):.1f} max|G|={rec.get('own_max_abs_g'):.2f} gsign_ok={rec.get('gsign_ok')} "
             f"fallback={rec.get('error_fallback')} seat_cmd={(rec.get('seat_check_own') or {}).get('best_lag_rate')} "
             f"act_p99_ms={(rec.get('latency') or {}).get('p99_ms')} versions_same={rec.get('versions_same')}")
        time.sleep(2.0)
    slog(f"[SESSION] version files unchanged during session: {version_hashes() == START_VERSIONS}")
    time.sleep(1.0)
    lo = leftover_report()
    slog(f"[FINAL] leftovers: {json.dumps(lo, ensure_ascii=False)}")
    launches_log(f"FINAL leftovers={json.dumps(lo, ensure_ascii=False)}")
    write_report()
    slog(f"[SESSION] done rc={rc_out}; REPORT.md written")
    return rc_out


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
