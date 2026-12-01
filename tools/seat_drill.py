# -*- coding: utf-8 -*-
"""
seat_drill.py -- P1/P2 seat drill on loopback (new file; does not touch player/, arena/,
tools/mock_host.py, tools/preflight.py).

Why: the organizer (arena-spec Q33) draws P1/P2 once per match and does not swap between
rounds. P1 = 192.168.1.3, listen 8199, send to Host 8099. P2 = 192.168.1.4, listen 8201,
send to Host 8101. We have never run as P2. This drill checks only "after drawing P2, does
the player connect and handshake normally". It does not touch the control law.

Runs (each: mock_host --strict-player-state --hold-init-s 1.5, agent-spec =
tools/preflight.py FINALS_CANDIDATE_SPEC, player started first, mock after [BOOT]):
  (a) P1            mock recv 8099 / send 8199 ; player --send-port 8099 --recv-port 8199
  (b) P2            mock recv 8101 / send 8201 ; player --send-port 8101 --recv-port 8201
  (c) P2 restart    the same ports as (b), player launched again after (b) ended
  (d) seat change   a P1 run, ended cleanly, then a P2 run ("last match P1, next match P2")
  (n) negative      P2 mock + a player WITHOUT port flags (defaults 8099/8199) -> must FAIL

Five checks per run:
  1 ports    player [BOOT] recv/send-to ports (and the mock's [BOOT]) match the expected seat
  2 handshake  player_state in the player CSV is non-decreasing within {0,1,2}, reaches 1 then
               2, and mock [SUMMARY] strict evaluation (preflight.evaluate_mock_strict_summary)
               says 0 CMD ignored after START (and > 0 CMD after START)
  3 flow     player OBS recv, player CMD sent, mock CMD recv each > 0.9 * 60 Hz * seconds;
               largest gap between consecutive non-hold OBS rows < MAX_GAP_S
  4 no-swap  own/enemy not swapped: every non-hold CSV row (the OBS as the player parsed it)
               is compared with the mock's own generator tools.mock_host.build_obs(t), where t
               is recovered from the own yaw (obs5, linear in t). Own position vs mock own
               position and enemy position vs mock enemy position must agree to < 1 m, and the
               own-vs-mock-enemy separation must stay large (so a swap would be caught).
  5 clean exit  player rc 0 and [SUMMARY] in its log, mock rc 0 and [SUMMARY], none of our
               PIDs alive, the seat's UDP ports are free again.

Exit code 0 only when (a)-(d) all PASS and the negative control FAILED as expected.
Usage:  .venv/Scripts/python.exe tools/seat_drill.py --seconds 30 --out runs/seat-drill-.../desktop
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tools.mock_host import build_obs  # noqa: E402  (read-only import, not modified)
from tools.preflight import (  # noqa: E402
    FINALS_CANDIDATE_SPEC,
    _parse_summary,
    _wait_for_player_boot,
    evaluate_mock_strict_summary,
)

SEATS = {
    "P1": {"mock_recv": 8099, "mock_send": 8199, "player_send": 8099, "player_recv": 8199},
    "P2": {"mock_recv": 8101, "mock_send": 8201, "player_send": 8101, "player_recv": 8201},
}
HOLD_INIT_S = 1.5
RATE_HZ = 60
MIN_FRACTION = 0.9
MAX_GAP_S = 0.5          # = player STALE_TIMEOUT_S; a longer OBS gap would make the player fall back
POS_TOL_M = 1.0          # CSV is %.9g formatted: lon resolution ~0.1 m
FIELD_REL_TOL = 1e-6
SWAP_MIN_SEP_M = 100.0
PLAYER_EXTRA_S = 2.5     # player --duration = seconds + this (player starts before the mock)
BOOT_TIMEOUT_S = 25.0


def say(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# process helpers (only ever touch processes we spawned ourselves)
# ---------------------------------------------------------------------------
def cmdline_of(pid: int) -> str:
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
            capture_output=True, text=True, timeout=20,
        )
        return r.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"(cmdline lookup failed: {e!r})"


def kill_ours(proc: subprocess.Popen, label: str, expect_token: str) -> bool:
    """Kill a process we spawned, by exact PID, after printing PID + full CommandLine and
    checking it still contains our token. Returns True if a kill was issued."""
    if proc.poll() is not None:
        return False
    cl = cmdline_of(proc.pid)
    say(f"[KILL-CHECK] {label} PID={proc.pid} CommandLine={cl}")
    if expect_token not in cl or proc.pid == os.getpid():
        say(f"[KILL-CHECK] {label} PID={proc.pid} does not match our launch (token {expect_token!r}); NOT killing")
        return False
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        pass
    return True


def port_free(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# ---------------------------------------------------------------------------
# one run = one player + one mock
# ---------------------------------------------------------------------------
def run_one(name: str, out_dir: Path, seconds: float, mock_seat: str, player_seat: Optional[str]) -> dict:
    """mock_seat selects the mock's ports. player_seat = None launches the player WITHOUT any
    port flag (negative control)."""
    run_dir = out_dir / name
    log_dir = run_dir / "player_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    m = SEATS[mock_seat]
    py = sys.executable

    player_cmd = [
        py, "-u", "-m", "player", "--agent-spec", FINALS_CANDIDATE_SPEC,
        "--duration", f"{seconds + PLAYER_EXTRA_S:g}", "--log-dir", str(log_dir),
        "--stop-file", str(run_dir / "no_such_stop_file"),
    ]
    if player_seat is not None:
        p = SEATS[player_seat]
        player_cmd += ["--send-port", str(p["player_send"]), "--recv-port", str(p["player_recv"])]
    mock_cmd = [
        py, "-u", "tools/mock_host.py", "--duration", f"{seconds:g}", "--hold-init-s", f"{HOLD_INIT_S:g}",
        "--strict-player-state", "--recv-port", str(m["mock_recv"]), "--send-port", str(m["mock_send"]),
    ]
    (run_dir / "commands.txt").write_text(
        "player: " + " ".join(player_cmd) + "\nmock:   " + " ".join(mock_cmd) + "\n", encoding="utf-8")

    res: dict = {"name": name, "mock_seat": mock_seat, "player_seat": player_seat or "(no port flags)",
                 "seconds": seconds, "checks": {}, "metrics": {}, "errors": []}
    pf = open(run_dir / "player.stdout.txt", "w", encoding="utf-8")
    mf = open(run_dir / "mock.stdout.txt", "w", encoding="utf-8")
    player_proc = host_proc = None
    killed: List[str] = []
    try:
        player_proc = subprocess.Popen(player_cmd, cwd=str(PROJECT_ROOT), stdout=pf, stderr=subprocess.STDOUT)
        say(f"[{name}] player PID {player_proc.pid}")
        boot_problem = _wait_for_player_boot(log_dir, player_proc, BOOT_TIMEOUT_S)
        res["pids"] = {"player": player_proc.pid}
        if boot_problem is None:
            host_proc = subprocess.Popen(mock_cmd, cwd=str(PROJECT_ROOT), stdout=mf, stderr=subprocess.STDOUT)
            res["pids"]["mock"] = host_proc.pid
            say(f"[{name}] mock PID {host_proc.pid}")
            try:
                host_proc.wait(timeout=seconds + 20)
            except subprocess.TimeoutExpired:
                res["errors"].append("mock did not exit in time")
            try:
                player_proc.wait(timeout=seconds + 30)
            except subprocess.TimeoutExpired:
                res["errors"].append("player did not exit in time")
        else:
            res["errors"].append(boot_problem)
    finally:
        if player_proc is not None and kill_ours(player_proc, f"{name} player", "player"):
            killed.append("player")
        if host_proc is not None and kill_ours(host_proc, f"{name} mock", "mock_host.py"):
            killed.append("mock")
        pf.close()
        mf.close()
    res["killed_by_us"] = killed
    res["player_rc"] = player_proc.returncode if player_proc else None
    res["mock_rc"] = host_proc.returncode if host_proc else None

    evaluate(res, run_dir, log_dir, seconds, mock_seat, player_proc, host_proc)
    res["pass"] = all(c["pass"] for c in res["checks"].values()) and not res["errors"]
    return res


def chk(res: dict, key: str, ok: bool, detail: str) -> None:
    res["checks"][key] = {"pass": bool(ok), "detail": detail}


def evaluate(res: dict, run_dir: Path, log_dir: Path, seconds: float, mock_seat: str,
             player_proc, host_proc) -> None:
    exp = SEATS[mock_seat]
    logs = sorted(log_dir.glob("player_bfm_*.log"))
    csvs = sorted(log_dir.glob("player_bfm_*.csv"))
    ptext = logs[-1].read_text(encoding="utf-8", errors="replace") if logs else ""
    mtext = (run_dir / "mock.stdout.txt").read_text(encoding="utf-8", errors="replace")
    psum = _parse_summary(ptext)
    need = MIN_FRACTION * RATE_HZ * seconds

    # 1 ports ---------------------------------------------------------------
    m_boot = re.search(r"\[BOOT\] player_bfm\.py .*?recv=([\d.]+):(\d+) send-to=([\d.]+):(\d+)", ptext)
    mock_recv = re.search(r"\[BOOT\] recv CMD on [\d.]+:(\d+)", mtext)
    mock_send = re.search(r"\[BOOT\] send OBS to [\d.]+:(\d+)", mtext)
    if m_boot:
        got = (int(m_boot.group(2)), int(m_boot.group(4)))
        res["metrics"]["player_boot_ports"] = {"recv": got[0], "send_to": got[1]}
        ok = got == (exp["player_recv"], exp["player_send"])
        d = f"player BOOT recv={got[0]} send-to={got[1]}, expected recv={exp['player_recv']} send-to={exp['player_send']}"
    else:
        ok, d = False, "no player [BOOT] line"
    if mock_recv and mock_send:
        ok = ok and int(mock_recv.group(1)) == exp["mock_recv"] and int(mock_send.group(1)) == exp["mock_send"]
        d += f"; mock BOOT recv={mock_recv.group(1)} send={mock_send.group(1)}"
    else:
        ok, d = False, d + "; no mock [BOOT] lines"
    chk(res, "1_ports", ok, d)

    # CSV rows --------------------------------------------------------------
    rows: List[dict] = []
    if csvs:
        with open(csvs[-1], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    live = [r for r in rows if r["hold"] == "0"]

    # 2 handshake -----------------------------------------------------------
    states = [float(r["player_state"]) for r in rows]
    if states:
        mono = all(b >= a for a, b in zip(states, states[1:]))
        in_set = set(states) <= {0.0, 1.0, 2.0}
        first2 = next((i for i, s in enumerate(states) if s == 2.0), None)
        seq_ok = mono and in_set and states[0] <= 1.0 and 1.0 in states and first2 is not None
        d = (f"states seen {sorted(set(states))}, first row state {states[0]}, monotone={mono}, "
             f"state 2 from row {first2} (expect ~61)")
        res["metrics"]["state_first_row"] = states[0]
        res["metrics"]["state2_from_row"] = first2
    else:
        seq_ok, d = False, "no CSV rows"
    s_ok, s_detail = evaluate_mock_strict_summary(mtext)
    mv = _parse_summary(mtext)
    ign = mv.get("CMD ignored after START", "?")
    res["metrics"]["mock_cmd_after_start"] = mv.get("CMD after START")
    res["metrics"]["mock_cmd_ignored_after_start"] = ign
    chk(res, "2_handshake", seq_ok and s_ok, f"{d}; {s_detail}")

    # 3 flow ----------------------------------------------------------------
    def to_int(x: Optional[str]) -> int:
        try:
            return int(x)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0
    p_obs, p_cmd = to_int(psum.get("OBS recv")), to_int(psum.get("CMD sent"))
    m_cmd, m_obs = to_int(mv.get("CMD recv")), to_int(mv.get("OBS sent"))
    ts = [float(r["t"]) for r in live]
    max_gap = max((b - a for a, b in zip(ts, ts[1:])), default=float("inf"))
    res["metrics"].update({"player_obs_recv": p_obs, "player_cmd_sent": p_cmd, "mock_cmd_recv": m_cmd,
                           "mock_obs_sent": m_obs, "player_hold_ticks": to_int(psum.get("hold ticks")),
                           "max_obs_gap_s": None if max_gap == float("inf") else round(max_gap, 4),
                           "min_required": round(need, 1)})
    flow_ok = p_obs > need and p_cmd > need and m_cmd > need and max_gap < MAX_GAP_S
    chk(res, "3_flow", flow_ok,
        f"player OBS recv={p_obs}, CMD sent={p_cmd}, mock CMD recv={m_cmd} (need > {need:.0f}), "
        f"mock OBS sent={m_obs}, max OBS gap={'n/a' if max_gap == float('inf') else format(max_gap, '.3f') + 's'} (need < {MAX_GAP_S})")

    # 4 no-swap -------------------------------------------------------------
    if live:
        errs = _swap_metrics(live, seconds)
        res["metrics"]["no_swap"] = errs
        ok4 = (errs["own_pos_err_m_max"] < POS_TOL_M and errs["enemy_pos_err_m_max"] < POS_TOL_M
               and errs["other_field_rel_err_max"] < FIELD_REL_TOL
               and errs["own_to_mock_enemy_min_sep_m"] > SWAP_MIN_SEP_M and errs["rows"] > 0.9 * RATE_HZ * seconds)
        d = (f"rows={errs['rows']}, own pos err max={errs['own_pos_err_m_max']:.4f} m, "
             f"enemy pos err max={errs['enemy_pos_err_m_max']:.4f} m, other fields rel err max="
             f"{errs['other_field_rel_err_max']:.2e}, own-vs-mock-enemy min separation="
             f"{errs['own_to_mock_enemy_min_sep_m']:.0f} m")
    else:
        ok4, d = False, "no live OBS rows in player CSV"
    chk(res, "4_no_swap", ok4, d)

    # 5 clean exit ----------------------------------------------------------
    alive = [n for n, p in (("player", player_proc), ("mock", host_proc)) if p is not None and p.poll() is None]
    ports = sorted({exp["mock_recv"], exp["mock_send"], exp["player_recv"], exp["player_send"]})
    busy = [p for p in ports if not port_free(p)]
    ok5 = (res["player_rc"] == 0 and res["mock_rc"] == 0 and "[SUMMARY] OBS recv" in ptext
           and "[SUMMARY] CMD recv" in mtext and not res["killed_by_us"] and not alive and not busy)
    chk(res, "5_clean_exit", ok5,
        f"player rc={res['player_rc']}, mock rc={res['mock_rc']}, player [SUMMARY]={'[SUMMARY] OBS recv' in ptext}, "
        f"mock [SUMMARY]={'[SUMMARY] CMD recv' in mtext}, killed_by_us={res['killed_by_us']}, "
        f"alive={alive}, busy ports={busy}")


def _swap_metrics(live: List[dict], seconds: float) -> dict:
    cols = [f"obs{i}" for i in range(26)]
    kv = 111320.0

    def pos_m(a, b):  # (lat, lon, alt_ft) pairs -> metres
        dlat = (a[0] - b[0]) * kv
        dlon = (a[1] - b[1]) * kv * math.cos(math.radians(b[0]))
        dalt = (a[2] - b[2]) * 0.3048
        return math.sqrt(dlat * dlat + dlon * dlon + dalt * dalt)

    own_max = en_max = fld_max = 0.0
    min_sep = float("inf")
    n_wraps = int(seconds / 120.0) + 2
    for r in live:
        v = [float(r[c]) for c in cols]
        base = ((v[5] - 352.0) % 360.0) / 3.0   # mock own yaw = (352 + 3 t) % 360
        best = None
        for k in range(n_wraps):
            t = base + 120.0 * k
            mv = struct.unpack("<26d", build_obs(t))
            e = pos_m(v[0:3], mv[0:3]) + pos_m(v[20:23], mv[20:23])
            if best is None or e < best[0]:
                best = (e, mv)
        mv = best[1]
        own_max = max(own_max, pos_m(v[0:3], mv[0:3]))
        en_max = max(en_max, pos_m(v[20:23], mv[20:23]))
        min_sep = min(min_sep, pos_m(v[0:3], mv[20:23]))
        for i in range(26):
            if i in (0, 1, 2, 20, 21, 22):
                continue
            fld_max = max(fld_max, abs(v[i] - mv[i]) / max(1.0, abs(mv[i])))
    return {"rows": len(live), "own_pos_err_m_max": own_max, "enemy_pos_err_m_max": en_max,
            "other_field_rel_err_max": fld_max, "own_to_mock_enemy_min_sep_m": min_sep}


# ---------------------------------------------------------------------------
# environment info
# ---------------------------------------------------------------------------
def sh(cmd: List[str]) -> str:
    try:
        return subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return f"(failed: {e!r})"


def env_info() -> dict:
    tracked = [l for l in sh(["git", "status", "--porcelain", "--untracked-files=no"]).splitlines() if l.strip()]
    untracked = [l for l in sh(["git", "ls-files", "--others", "--exclude-standard"]).splitlines() if l.strip()]
    frozen = [l for l in sh(["git", "status", "--porcelain", "--", "player", "arena", "tools/mock_host.py",
                             "tools/preflight.py"]).splitlines() if l.strip()]
    freeze = sh([sys.executable, "-m", "pip", "freeze"])
    if not freeze.strip():
        freeze = sh(["uv", "pip", "freeze", "--python", sys.executable])
    return {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "python_exe": sys.executable,
        "git_head": sh(["git", "rev-parse", "HEAD"]).strip(),
        "git_working_tree_clean": not tracked,   # tracked files only; untracked listed separately
        "git_tracked_modified": {"count": len(tracked), "entries": tracked},
        "git_untracked": {"count": len(untracked)},
        "git_frozen_paths_dirty": frozen,
        "pip_freeze_sha256": hashlib.sha256(freeze.encode("utf-8")).hexdigest(),
        "pip_freeze_lines": len([l for l in freeze.splitlines() if l.strip()]),
        "agent_spec": FINALS_CANDIDATE_SPEC,
    }


def show(r: dict, tag: str) -> None:
    say(f"  [{'PASS' if r['pass'] else 'FAIL'}] {tag}: {r['name']} (mock={r['mock_seat']}, player={r['player_seat']})")
    for k, c in r["checks"].items():
        say(f"       {'ok  ' if c['pass'] else 'FAIL'} {k}: {c['detail']}")
    for e in r["errors"]:
        say(f"       ERROR {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description="P1/P2 seat drill on loopback (see module docstring)")
    ap.add_argument("--seconds", type=float, default=30.0, help="mock seconds per run (default 30)")
    ap.add_argument("--out", required=True, help="output directory (summary.json, logs, env info)")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    S = args.seconds

    env = env_info()
    say(f"[ENV] host={env['hostname']} head={env['git_head'][:10]} tracked-clean={env['git_working_tree_clean']} "
        f"tracked-modified={env['git_tracked_modified']['count']} untracked={env['git_untracked']['count']} "
        f"frozen-paths-dirty={len(env['git_frozen_paths_dirty'])} pip_sha256={env['pip_freeze_sha256'][:12]}")
    busy = [p for p in (8099, 8199, 8101, 8201) if not port_free(p)]
    if busy:
        say(f"[ABORT] UDP ports already in use: {busy} -- another player/mock is running; not touching it")
        return 2

    t0 = time.time()
    items: Dict[str, dict] = {}

    say("== (a) P1 ==")
    ra = run_one("a_P1", out, S, "P1", "P1")
    show(ra, "a")
    items["a_P1"] = {"pass": ra["pass"], "runs": [ra]}

    say("== (b) P2 ==")
    rb = run_one("b_P2", out, S, "P2", "P2")
    show(rb, "b")
    items["b_P2"] = {"pass": rb["pass"], "runs": [rb]}

    say("== (c) P2 restart (same ports, after (b) ended) ==")
    rc_ = run_one("c_P2_restart", out, S, "P2", "P2")
    show(rc_, "c")
    ports_ok_after_b = all(port_free(p) for p in (8101, 8201))
    fresh = "[ROUND] starting round 1 " in next(iter((out / "c_P2_restart" / "player_logs").glob("*.log")),
                                                Path(os.devnull)).read_text(encoding="utf-8", errors="replace") \
        if list((out / "c_P2_restart" / "player_logs").glob("*.log")) else False
    pid_new = rc_.get("pids", {}).get("player") != rb.get("pids", {}).get("player")
    extra_ok = ports_ok_after_b and fresh and pid_new
    say(f"       restart extras: ports free after (b)={ports_ok_after_b}, fresh round-1 handshake in new log={fresh}, "
        f"new player PID={pid_new}")
    items["c_P2_restart"] = {"pass": rc_["pass"] and rb["pass"] and extra_ok, "runs": [rc_],
                             "restart_extras": {"ports_free_after_b": ports_ok_after_b, "fresh_round1": fresh,
                                                "new_player_pid": pid_new}}

    say("== (d) seat change: P1 segment, clean exit, then P2 ==")
    rd1 = run_one("d1_P1_segment", out, S, "P1", "P1")
    show(rd1, "d1")
    rd2 = run_one("d2_then_P2", out, S, "P2", "P2")
    show(rd2, "d2")
    items["d_seat_change"] = {"pass": rd1["pass"] and rd2["pass"], "runs": [rd1, rd2]}

    say("== (n) negative control: P2 mock + player without port flags (must FAIL) ==")
    rn = run_one("n_negative_P2_mock_default_player", out, min(S, 10.0), "P2", None)
    show(rn, "n")
    exp_p = SEATS["P2"]
    bp = rn["metrics"].get("player_boot_ports")
    # detected only if the player really booted, its BOOT ports parsed, and they differ from the expected seat
    detected = (not rn["pass"]) and bp is not None and (bp["recv"], bp["send_to"]) != (exp_p["player_recv"], exp_p["player_send"])
    items["n_negative_control"] = {"pass": detected, "expected_fail": True, "runs": [rn],
                                   "detected_wrong_port": detected}

    main_pass = all(items[k]["pass"] for k in ("a_P1", "b_P2", "c_P2_restart", "d_seat_change"))
    overall = main_pass and detected
    summary = {"overall_pass": overall, "seconds_per_run": S, "elapsed_s": round(time.time() - t0, 1),
               "env": env, "items": items}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")

    say("================ SEAT DRILL SUMMARY ================")
    tm = env["git_tracked_modified"]
    say(f"  git tracked files clean: {env['git_working_tree_clean']} (modified tracked: {tm['count']}; "
        f"untracked: {env['git_untracked']['count']})")
    for e in tm["entries"]:
        say(f"    tracked-modified: {e}")
    for k in ("a_P1", "b_P2", "c_P2_restart", "d_seat_change"):
        say(f"  {k:<22} {'PASS' if items[k]['pass'] else 'FAIL'}")
    say(f"  {'n_negative_control':<22} {'FAIL (expected, wrong port detected)' if detected else 'NOT DETECTED -> drill cannot catch a wrong port'}")
    say(f"  OVERALL: {'PASS' if overall else 'FAIL'}  (summary: {out / 'summary.json'})")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
