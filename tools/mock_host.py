# -*- coding: utf-8 -*-
"""
mock_host.py — 本機 UDP 自測用的「假主辦方」（不是官方程式，新增檔案）。

目的：在拿不到人手操作官方 JSB_host_GUI_publish.exe（純 GUI，需按 INIT/START）的情況下，
用最小規模的 UDP 收發模擬「比賽用主辦方連線程式」的封包格式與頻率，讓
AirCombat_Train_Test/player1_Loadmodel.py 能被動測到完整收發迴圈與 player_state 0→1→2 轉換。

封包格式與位址依據（本機測試設定，非比賽當天 192.168.1.x 設定）：
- Host -> Player1（OBS）：208 bytes = 26 個 little-endian double
  官方欄位順序見 official/pdftxt_pypdf/announcement-0918.txt PAGE 5-6 表1；
  216.7 對照 AirCombat_Train_Test/player1_Loadmodel.py:59-86 的 OBS_ICD_KEYS。
  目的位址 = player1_Loadmodel.py:25-26 的 LISTEN_IP/LISTEN_PORT (127.0.0.1:8199)，
  與 AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/Setting.txt:6-7
  的 PLAYER1_OUTPUT_IP/PORT 一致。
- Player1 -> Host（CMD）：30 bytes = 5 個 little-endian float + 10 bytes 尾碼 "PLAYER_CMD"
  官方欄位順序見 announcement-0918.txt PAGE 6 表2；
  對照 player1_Loadmodel.py:325 的 struct.pack("<fffff10s", ...)。
  接收位址 = player1_Loadmodel.py:28-29 的 target_ip/target_port (127.0.0.1:8099)，
  與 Setting.txt:1-2 的 PLAYER1_INPUT_IP/PORT 一致（Setting.txt 的 0.0.0.0 是官方範本的
  監聽萬用位址寫法，本機測試一律用 127.0.0.1）。
- 送包頻率：60Hz，依據 Setting.txt:16 「RUN_FPS: 60」（比賽用主辦方連線程式的模擬迴圈頻率）。

OBS 數值不是真實 JSBSim 輸出，是依 D.../player2_runtime.log（官方內建 Player2 的實測封包）
的起始經緯度/高度/速度為基準，疊加小幅正弦擾動構造出的「看起來合理」的己機/敵機軌跡——
重點是驗證封包格式與握手時序，不是物理精確度（player1_Loadmodel.py 的手冊本身也註明
「本程式不具備 F-16 之運動模擬」）。
G 值（obs[14]）照 10/08 新版 HOST 實測送 JSBSim 原值的符號：平飛約 −1，拉桿更負
（docs/host-parity-runtime-2026-10-08.md §2；player_bfm.py 收到後才轉成 agent 用的拉桿為正，
見 arena/host_obs.py）。

CMD 的 player_state 怎麼算「採用」（這個 mock 不飛，只計數，結果印在 [SUMMARY]）：
- 預設：照 10/08 新版 HOST 實測（docs/host-parity-runtime-2026-10-08.md §4），
  回合 START 之後任何 state 的 CMD 都採用，沒有新 CMD 就沿用上一筆。
- --strict-player-state：照主辦 Q26 答覆的文字，回合 START 之後 state≠2 的 CMD 不採用、
  沿用上一筆採用的 CMD；用來檢查 client 在「決賽 HOST 真的照 Q26 執行」時的行為。
  這裡的 START＝--hold-init-s 的靜止期結束、飛機開始動（--hold-init-s 0 時一開始就是 START）。
  正常開局要讓 client 在 START 前完成 0→1→2 握手（約 61 個封包），所以嚴格模式通常
  搭配 --hold-init-s 1.5 以上。

用法：
    ../.venv/Scripts/python.exe tools/mock_host.py --duration 30
（cwd 建議在專案根目錄；不依賴 AirCombat_Train_Test 內任何檔案，純 socket + struct + stdlib）
"""

import argparse
import math
import random
import socket
import struct
import threading
import time

# ---- 官方位址與頻率設定（本機測試組），來源見檔頭註解 ----
HOST_RECV_IP_DEFAULT = "127.0.0.1"
HOST_RECV_PORT_DEFAULT = 8099   # = player1_Loadmodel.py 的 target_port
PLAYER_SEND_IP_DEFAULT = "127.0.0.1"
PLAYER_SEND_PORT_DEFAULT = 8199  # = player1_Loadmodel.py 的 LISTEN_PORT
RUN_FPS = 60                     # Setting.txt:16

OBS_VALUE_COUNT = 26
OBS_PACKET_BYTES = OBS_VALUE_COUNT * 8
CMD_PACKET_BYTES = 30
CMD_TAIL_EXPECTED = b"PLAYER_CMD"


def build_obs(t: float) -> bytes:
    """依 announcement-0918.txt PAGE5-6 表1 順序（OWN 20 + ENEMY 6）組出 26 個 double。

    基準數值取自 D.../player2_runtime.log 的官方內建 Player2 實測封包首筆
    （Lat=25.330959 / Lon=121.237602 / Alt=15657ft ...），疊加小幅正弦擾動避免整段測試
    完全靜止，方便從 log 目視確認資料持續在變化。
    """
    own_lat = 25.330959 + 0.0000005 * t
    own_lon = 121.237602 + 0.00003 * math.sin(t * 0.05)
    own_alt_ft = 15657.0 + 20.0 * math.sin(t * 0.2)
    own_roll = 5.0 * math.sin(t * 0.3)
    own_pitch = 2.0 * math.sin(t * 0.17)
    own_yaw = (352.0 + 3.0 * t) % 360.0
    own_vn = 706.8
    own_ve = -99.3
    own_vd = 0.2 * math.sin(t * 0.4)
    own_p = 0.001 * math.sin(t)
    own_q = -0.0034
    own_r = 0.0005 * math.cos(t)
    own_vc = 573.7
    own_vt = 713.7
    own_g = -(1.0 + 0.05 * math.sin(t * 0.5))  # raw n-pilot-z-norm sign, like the 10/08 HOST (level about -1)
    own_u = 713.7
    own_v = 0.0
    own_w = 0.2
    own_alpha = 0.02
    own_beta = 0.0

    enemy_lat = 25.328251 - 0.0000003 * t
    enemy_lon = 121.216911 + 0.00002 * math.cos(t * 0.05)
    enemy_alt_ft = 15657.0 + 15.0 * math.cos(t * 0.2)
    enemy_vn = -706.8
    enemy_ve = 99.3
    enemy_vd = 0.2 * math.cos(t * 0.4)

    values = (
        own_lat, own_lon, own_alt_ft,
        own_roll, own_pitch, own_yaw,
        own_vn, own_ve, own_vd,
        own_p, own_q, own_r,
        own_vc, own_vt, own_g,
        own_u, own_v, own_w,
        own_alpha, own_beta,
        enemy_lat, enemy_lon, enemy_alt_ft,
        enemy_vn, enemy_ve, enemy_vd,
    )
    assert len(values) == OBS_VALUE_COUNT
    return struct.pack("<26d", *values)


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.sent = 0
        self.dropped = 0
        self.recv = 0
        self.bad_size = 0
        self.unpack_errors = 0
        self.bad_tail = 0
        self.state_seen = set()
        self.last_cmd = None
        # player_state acceptance (module docstring): START = the current
        # round's --hold-init-s period is over; reset to False between rounds
        self.started = False
        self.cmd_after_start = 0
        self.ignored_after_start = 0
        self.ignored_by_state = {}
        self.applied_cmd = None


def cmd_applied(state: float, started: bool, strict: bool) -> bool:
    """Whether a CMD with this player_state counts as applied.

    Default (as measured on the 10/08 HOST): every CMD is applied whatever
    its state. ``strict`` (--strict-player-state, the organizer's Q26 text):
    after START only player_state == 2 is applied; the last applied CMD
    stays in effect. Before START nothing flies, so every CMD only feeds
    the handshake and counts as applied here."""
    return not (strict and started and state != 2.0)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"{ts} {msg}", flush=True)


def recv_loop(sock: socket.socket, stats: Stats, stop_evt: threading.Event, strict: bool = False) -> None:
    sock.settimeout(0.5)
    while not stop_evt.is_set():
        try:
            data, addr = sock.recvfrom(4096)
        except socket.timeout:
            continue
        except OSError:
            break

        if len(data) != CMD_PACKET_BYTES:
            with stats.lock:
                stats.bad_size += 1
            log(f"[HOST][WARN] CMD 封包長度錯誤: {len(data)} bytes (預期 {CMD_PACKET_BYTES})")
            continue

        try:
            roll, pitch, yaw, throttle, state, tail = struct.unpack("<fffff10s", data)
        except struct.error as e:
            with stats.lock:
                stats.unpack_errors += 1
            log(f"[HOST][ERROR] CMD unpack 失敗: {e}")
            continue

        tail_str = tail.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        if tail != CMD_TAIL_EXPECTED:
            with stats.lock:
                stats.bad_tail += 1
            log(f"[HOST][WARN] 尾碼檢查字串不符: {tail_str!r} (預期 'PLAYER_CMD')")

        with stats.lock:
            stats.recv += 1
            stats.state_seen.add(int(state))
            stats.last_cmd = (roll, pitch, yaw, throttle, state, tail_str, addr)
            n = stats.recv
            started = stats.started
            applied = cmd_applied(state, started, strict)
            n_ignored = 0
            if applied:
                stats.applied_cmd = (roll, pitch, yaw, throttle, state)
            if started:
                stats.cmd_after_start += 1
                if not applied:
                    stats.ignored_after_start += 1
                    stats.ignored_by_state[int(state)] = stats.ignored_by_state.get(int(state), 0) + 1
                    n_ignored = stats.ignored_after_start

        if n <= 5 or n % 60 == 0:
            log(
                f"[HOST][RX #{n}] from {addr} roll={roll:+.3f} pitch={pitch:+.3f} "
                f"yaw={yaw:+.3f} throttle={throttle:.3f} state={int(state)} tail={tail_str!r}"
            )
        if n_ignored and (n_ignored <= 5 or n_ignored % 60 == 0):
            log(f"[HOST][IGNORED #{n_ignored}] state={int(state)}: after START only state 2 is applied (--strict-player-state)")


def send_loop(
    sock: socket.socket,
    stats: Stats,
    stop_evt: threading.Event,
    duration: float,
    send_ip: str,
    send_port: int,
    drop_p: float = 0.0,
    hold_init_s: float = 0.0,
) -> None:
    """Send OBS for one round (``duration`` seconds, restarting ``elapsed``
    from 0 each call so ``--rounds`` gets fresh, reproducible per-round
    trajectories). Does NOT touch ``stop_evt`` on normal completion --
    that is the caller's job (main()), so a multi-round run can pause and
    start the next round's send_loop instead of tearing down recv_loop too.

    ``hold_init_s``: for the first ``hold_init_s`` seconds of the round,
    send the exact same static packet (``build_obs(0.0)``) every tick
    instead of a moving trajectory, simulating the host's real INIT
    behavior of holding position steady before the aircraft actually starts
    moving (default 0.0 = move immediately, matching this mock's original
    behavior; player/player_bfm.py's start gate needs a real hold period to
    self-test against, see docs/player-client.md and test_start_gate.py).
    After the hold, the moving trajectory's own clock restarts from 0 (no
    jump) rather than continuing from ``elapsed`` (which would skip ahead by
    ``hold_init_s`` worth of motion instantly).

    The end of the hold is this mock's START: ``stats.started`` turns True
    there (for the player_state acceptance count, module docstring) and back
    to False when the round's sending ends (STOP).
    """
    period = 1.0 / RUN_FPS
    # perf_counter (QueryPerformanceCounter on Windows), not monotonic
    # (GetTickCount64, ~15.6ms resolution on this box -- measured
    # 2026-09-19): at 60Hz the whole tick period is only ~16.7ms, so
    # monotonic()'s quantization alone would be larger than a single
    # dropped-tick's effect on inter-packet gaps, making send timing and
    # any downstream gap-based hold/drop detection unreliable.
    t0 = time.perf_counter()
    next_t = t0
    started = False
    while not stop_evt.is_set():
        elapsed = time.perf_counter() - t0
        if duration is not None and elapsed >= duration:
            break

        if not started and elapsed >= hold_init_s:
            started = True
            with stats.lock:
                stats.started = True
            log(f"[ROUND] START at t={elapsed:.2f}s (hold-init over, aircraft moving)")
        t_eff = 0.0 if elapsed < hold_init_s else (elapsed - hold_init_s)
        payload = build_obs(t_eff)
        dropped = drop_p > 0.0 and random.random() < drop_p
        if dropped:
            with stats.lock:
                stats.dropped += 1
                n = stats.dropped
            if n <= 5 or n % 20 == 0:
                log(f"[HOST][DROP #{n}] OBS dropped (simulated, p={drop_p}) t={elapsed:.2f}s")
        else:
            try:
                sock.sendto(payload, (send_ip, send_port))
            except OSError as e:
                log(f"[HOST][ERROR] OBS send 失敗: {e}")
            with stats.lock:
                stats.sent += 1
                n = stats.sent
            if n <= 5 or n % 60 == 0:
                log(f"[HOST][TX #{n}] sent OBS to {send_ip}:{send_port} t={elapsed:.2f}s")

        next_t += period
        # Hybrid sleep: coarse time.sleep() down to ~2ms of the deadline
        # (Windows Sleep() itself is only accurate to ~15.6ms, but sleeping
        # most of the ~16.7ms period still saves CPU), then a short busy
        # spin for the last couple ms to actually hit the deadline instead
        # of overshooting by a whole OS tick (measured: this took p99 gap
        # jitter from ~32ms/bimodal down to <21ms, see docs/player-client.md).
        while True:
            remaining = next_t - time.perf_counter()
            if remaining <= 0:
                break
            if remaining > 0.003:
                time.sleep(remaining - 0.002)
        if time.perf_counter() - next_t > period:
            # fell behind by more than one full tick (e.g. GC pause,
            # scheduler hiccup) -- resync instead of bursting to catch up
            next_t = time.perf_counter()
    with stats.lock:
        stats.started = False  # STOP: this round's sending is over


def main() -> None:
    ap = argparse.ArgumentParser(description="Mock host for player1_Loadmodel.py / player_bfm.py UDP self-test")
    ap.add_argument("--duration", type=float, default=30.0, help="每回合送包秒數（單回合模式即該回合總秒數），跑完自動進下一回合或結束並印出總結")
    ap.add_argument(
        "--rounds", type=int, default=1,
        help="回合數。>1 時每回合結束會停止送 OBS --pause 秒（模擬 host STOP，等待下一次 INIT）再開下一回合；"
        "recv 執行緒與 socket 全程不重建，符合『Player1 程式不必重啟』的 SOP",
    )
    ap.add_argument(
        "--pause", type=float, default=2.5,
        help="回合之間的停頓秒數（不送 OBS）。需夠長讓客戶端的回合邊界偵測門檻（player/player_bfm.py "
        "ROUND_GAP_TIMEOUT_S，預設 2.0s）判定為『新回合』而非單純掉包/hold",
    )
    ap.add_argument(
        "--drop", type=float, default=0.0,
        help="隨機丟棄 OBS 封包的機率 (0.0-1.0)，模擬 host -> player 方向掉包（不影響送包節奏，只是該筆不 sendto）",
    )
    ap.add_argument(
        "--hold-init-s", type=float, default=0.0,
        help="每回合開頭先送幾秒『靜止不動』的封包（lat/lon 等於 INIT 當下那筆，不隨時間變化），"
        "模擬主辦方 INIT 後、飛機真正開始動之前的靜止期，供 player_bfm.py 的開賽閘門"
        "（announcement-0918.txt PAGE13 六.2）自測；預設 0.0 秒＝一開始就動（本 mock 原行為不變）。"
        "靜止期結束後軌跡從自己的 t=0 重新起算，不會瞬跳",
    )
    ap.add_argument(
        "--strict-player-state", action="store_true",
        help="照主辦 Q26 答覆的文字：回合 START（--hold-init-s 結束、飛機開始動）之後，"
        "player_state≠2 的 CMD 不採用、沿用上一筆採用的 CMD（只計數，印在 [SUMMARY]）。"
        "預設關閉＝照 10/08 新版 HOST 實測：任何 state 的 CMD 都採用。"
        "正常開局要在 START 前完成 0→1→2 握手，所以通常搭配 --hold-init-s 1.5 以上",
    )
    ap.add_argument("--recv-ip", default=HOST_RECV_IP_DEFAULT, help="Host 接收 CMD 的監聽 IP")
    ap.add_argument("--recv-port", type=int, default=HOST_RECV_PORT_DEFAULT, help="Host 接收 CMD 的監聽 Port")
    ap.add_argument("--send-ip", default=PLAYER_SEND_IP_DEFAULT, help="送 OBS 的目的 IP（Player1 監聽位址）")
    ap.add_argument("--send-port", type=int, default=PLAYER_SEND_PORT_DEFAULT, help="送 OBS 的目的 Port（Player1 監聽埠）")
    args = ap.parse_args()

    log(
        f"[BOOT] mock_host.py started, rounds={args.rounds}, duration/round={args.duration}s, "
        f"pause={args.pause}s, drop={args.drop}, hold_init_s={args.hold_init_s}, RUN_FPS={RUN_FPS}, "
        f"player_state={'strict (Q26)' if args.strict_player_state else 'as measured 10/08 (any state applied)'}"
    )
    log(f"[BOOT] recv CMD on {args.recv_ip}:{args.recv_port} (30 bytes, expect tail={CMD_TAIL_EXPECTED!r})")
    log(f"[BOOT] send OBS to {args.send_ip}:{args.send_port} ({OBS_PACKET_BYTES} bytes @ {RUN_FPS}Hz)")

    sock_in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_in.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock_in.bind((args.recv_ip, args.recv_port))

    sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    stats = Stats()
    stop_evt = threading.Event()

    t_recv = threading.Thread(target=recv_loop, args=(sock_in, stats, stop_evt, args.strict_player_state), daemon=True)
    t_recv.start()

    try:
        for round_idx in range(1, args.rounds + 1):
            log(f"[ROUND] ==== round {round_idx}/{args.rounds} start ====")
            send_loop(
                sock_out, stats, stop_evt, args.duration, args.send_ip, args.send_port,
                args.drop, args.hold_init_s,
            )
            if stop_evt.is_set():
                break
            if round_idx < args.rounds:
                log(f"[ROUND] round {round_idx} done; pausing {args.pause}s (simulated STOP -> INIT gap)")
                time.sleep(args.pause)
    except KeyboardInterrupt:
        log("[STOP] interrupted by user")
    finally:
        stop_evt.set()
        t_recv.join(timeout=1.5)
        sock_in.close()
        sock_out.close()

    with stats.lock:
        log("==================== SUMMARY ====================")
        log(f"[SUMMARY] rounds requested    : {args.rounds}")
        log(f"[SUMMARY] OBS sent            : {stats.sent}")
        log(f"[SUMMARY] OBS dropped (sim)   : {stats.dropped}")
        log(f"[SUMMARY] CMD recv            : {stats.recv}")
        log(f"[SUMMARY] states seen (player_state values observed): {sorted(stats.state_seen)}")
        log(f"[SUMMARY] bad-size CMD packets: {stats.bad_size}")
        log(f"[SUMMARY] unpack errors       : {stats.unpack_errors}")
        log(f"[SUMMARY] bad-tail CMD packets: {stats.bad_tail}")
        log(
            "[SUMMARY] player-state mode   : "
            + ("strict (Q26 text: after START only state 2 is applied)" if args.strict_player_state
               else "as measured on the 10/08 HOST (every state is applied)")
        )
        log(f"[SUMMARY] CMD after START     : {stats.cmd_after_start}")
        log(
            f"[SUMMARY] CMD ignored after START: {stats.ignored_after_start} "
            f"(by state: {dict(sorted(stats.ignored_by_state.items()))})"
        )
        if stats.applied_cmd:
            roll, pitch, yaw, throttle, state = stats.applied_cmd
            log(
                f"[SUMMARY] last applied CMD: roll={roll:+.3f} pitch={pitch:+.3f} yaw={yaw:+.3f} "
                f"throttle={throttle:.3f} state={int(state)}"
            )
        if stats.last_cmd:
            roll, pitch, yaw, throttle, state, tail_str, addr = stats.last_cmd
            log(
                f"[SUMMARY] last CMD: roll={roll:+.3f} pitch={pitch:+.3f} yaw={yaw:+.3f} "
                f"throttle={throttle:.3f} state={int(state)} tail={tail_str!r} from={addr}"
            )
        log("==================================================")


if __name__ == "__main__":
    main()
