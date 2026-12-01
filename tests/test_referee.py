"""T2-T5 (docs/arena-spec.md §6): referee unit tests fed synthetic states."""
import numpy as np
import pytest

from arena import geometry as geo
from arena.config import ArenaConfig
from arena.referee import AircraftState, Referee


def _state(pos, psi=0.0, theta=0.0, vel=(300.0, 0.0, 0.0), alt_m=3000.0, g=1.0):
    return AircraftState(
        pos_ned_m=np.array(pos, dtype=np.float64),
        psi_deg=psi,
        theta_deg=theta,
        vel_ned_mps=np.array(vel, dtype=np.float64),
        alt_m=alt_m,
        g=g,
    )


def _in_envelope_states(cfg: ArenaConfig):
    """A directly behind B, in cone and in range, both level -> A attacks B."""
    range_m = 1000.0 * 0.3048  # inside [500,3000] ft window
    a = _state(pos=(-range_m, 0.0, 0.0), psi=0.0)  # A south of B, nose north (at B)
    b = _state(pos=(0.0, 0.0, 0.0), psi=0.0, vel=(300.0, 0.0, 0.0))  # B heading north, A on its six
    return a, b


def test_t2_kill_at_180_ticks_and_s_kill_formula():
    cfg = ArenaConfig()
    ref = Referee(cfg)
    dt = cfg.dt
    result = None
    ticks = 0
    a, b = _in_envelope_states(cfg)
    while result is None:
        result = ref.step(a, b, dt)
        ticks += 1
        assert ticks <= 200, "kill should trigger by tick 180"
    assert ticks == 180
    assert result.reason == "kill"
    assert result.winner == "a"
    assert abs(result.round_time_s - 3.0) < 1e-6
    expected_s_kill = cfg.w_base * (1.0 + (cfg.round_seconds - 3.0) / cfg.round_seconds)
    assert abs(result.scores["a"].s_kill - expected_s_kill) < 1e-6
    assert result.scores["b"].s_kill == 0.0


def test_t3_cumulative_vs_continuous_kill():
    a, b = _in_envelope_states(ArenaConfig())
    outside = _state(pos=(-5000.0, 0.0, 0.0), psi=0.0)  # far outside range -> not in envelope

    # cumulative (default): 2s in, 1s out, 1s in -> total 3s in-envelope -> kill
    cfg_cum = ArenaConfig(kill_requires_continuous=False)
    ref_cum = Referee(cfg_cum)
    dt = cfg_cum.dt
    result = None
    for _ in range(120):  # 2.0s in envelope
        result = ref_cum.step(a, b, dt)
        assert result is None
    for _ in range(60):  # 1.0s out of envelope
        result = ref_cum.step(outside, b, dt)
        assert result is None
    for i in range(60):  # 1.0s back in envelope -> hits cumulative 3.0s
        result = ref_cum.step(a, b, dt)
        if result is not None:
            break
    assert result is not None
    assert result.reason == "kill"
    assert result.winner == "a"

    # continuous: same sequence must NOT kill (longest streak is 2s then 1s)
    cfg_cont = ArenaConfig(kill_requires_continuous=True)
    ref_cont = Referee(cfg_cont)
    result = None
    for _ in range(120):
        result = ref_cont.step(a, b, dt)
        assert result is None
    for _ in range(60):
        result = ref_cont.step(outside, b, dt)
        assert result is None
    for _ in range(60):
        result = ref_cont.step(a, b, dt)
        assert result is None  # streak only reaches 1.0s, never kills
    assert result is None


def test_t4_crash_below_50m():
    cfg = ArenaConfig()
    ref = Referee(cfg)
    a = _state(pos=(0.0, 0.0, 0.0), alt_m=49.0)  # A crashed
    b = _state(pos=(-2000.0, 0.0, 0.0), alt_m=3000.0)
    result = ref.step(a, b, cfg.dt)
    assert result is not None
    assert result.reason == "crash"
    assert result.winner == "b"


def test_t5_collision_below_15m():
    cfg = ArenaConfig()
    ref = Referee(cfg)
    # 14m apart, craft asymmetric attitudes so advantage scores differ (A behind B)
    a = _state(pos=(-14.0, 0.0, 0.0), psi=0.0, alt_m=3000.0)
    b = _state(pos=(0.0, 0.0, 0.0), psi=0.0, vel=(300.0, 0.0, 0.0), alt_m=3000.0)
    result = ref.step(a, b, cfg.dt)
    assert result is not None
    assert result.reason == "collision"
    assert result.winner in ("a", "b")
    # winner must actually be the higher-S_adv side
    assert result.scores[result.winner].s_adv >= result.scores["a" if result.winner == "b" else "b"].s_adv


def test_referee_rejects_reuse_after_finish():
    cfg = ArenaConfig()
    ref = Referee(cfg)
    a = _state(pos=(0.0, 0.0, 0.0), alt_m=10.0)
    b = _state(pos=(-2000.0, 0.0, 0.0), alt_m=3000.0)
    result = ref.step(a, b, cfg.dt)
    assert result is not None
    with pytest.raises(RuntimeError):
        ref.step(a, b, cfg.dt)


# --- same-frame priority (organizer LINE reply 2026-10-15, docs/arena-spec.md Q32):
#     collision > crash > kill > timeout ---


def test_same_frame_collision_beats_crash_winner_by_s_adv():
    cfg = ArenaConfig()
    ref = Referee(cfg)
    # A is 14 m directly behind B (A holds the position advantage) AND A is below 50 m.
    # Old order (crash first) would hand the win to B; collision-first decides by S_adv -> A.
    a = _state(pos=(-14.0, 0.0, 0.0), psi=0.0, alt_m=49.0)
    b = _state(pos=(0.0, 0.0, 0.0), psi=0.0, vel=(300.0, 0.0, 0.0), alt_m=3000.0)
    result = ref.step(a, b, cfg.dt)
    assert result is not None
    assert result.reason == "collision"
    assert result.scores["a"].s_adv > result.scores["b"].s_adv
    assert result.winner == "a"  # not "b" (the side that did not crash)


def test_collision_uses_3d_distance():
    cfg = ArenaConfig()
    # horizontal 0 m, vertical 14 m (NED down differs) -> 14 m < 15 m -> collision
    ref = Referee(cfg)
    a = _state(pos=(0.0, 0.0, 0.0))
    b = _state(pos=(0.0, 0.0, -14.0))
    result = ref.step(a, b, cfg.dt)
    assert result is not None and result.reason == "collision"
    # horizontal 10 m, vertical 12 m -> 3D ~15.62 m >= 15 m -> no collision
    ref = Referee(cfg)
    a = _state(pos=(0.0, 0.0, 0.0))
    b = _state(pos=(10.0, 0.0, -12.0))
    assert ref.step(a, b, cfg.dt) is None


def test_cone_and_range_boundaries_are_inclusive():
    cfg = ArenaConfig()
    dt = cfg.dt
    min_m = cfg.attack_min_range_ft * geo.FT2M
    max_m = cfg.attack_max_range_ft * geo.FT2M

    def a_in_env(a, b):
        ref = Referee(cfg)
        assert ref.step(a, b, dt) is None
        return ref._t_att["a"] > 0.0

    # Range: A due south of B, nose north (TA = 0), distance is a single axis component so it
    # equals min_m / max_m exactly (no sqrt rounding). `<=` at both ends -> inside.
    for rng in (min_m, max_m):
        a = _state(pos=(-rng, 0.0, 0.0), psi=0.0)
        b = _state(pos=(0.0, 0.0, 0.0))
        assert a_in_env(a, b)
    # One ulp outside each end -> out.
    for rng in (np.nextafter(min_m, 0.0), np.nextafter(max_m, np.inf)):
        a = _state(pos=(-float(rng), 0.0, 0.0), psi=0.0)
        b = _state(pos=(0.0, 0.0, 0.0))
        assert not a_in_env(a, b)

    # Cone: LOS is due north, so TA == |psi|. Float round-trip through acos may not return
    # exactly cone_half_angle_deg, so walk psi by ulps to the largest value whose computed TA
    # is still <= cone_half_angle_deg (the exact boundary the referee compares with `<=`).
    a_pos = np.array([-1000.0 * geo.FT2M, 0.0, 0.0])
    b_pos = np.array([0.0, 0.0, 0.0])
    psi = cfg.cone_half_angle_deg
    for _ in range(200):
        if geo.track_angle_deg(psi, 0.0, a_pos, b_pos) <= cfg.cone_half_angle_deg:
            break
        psi = float(np.nextafter(psi, 0.0))
    for _ in range(200):
        nxt = float(np.nextafter(psi, np.inf))
        if geo.track_angle_deg(nxt, 0.0, a_pos, b_pos) <= cfg.cone_half_angle_deg:
            psi = nxt
        else:
            break
    ta_edge = geo.track_angle_deg(psi, 0.0, a_pos, b_pos)
    assert ta_edge <= cfg.cone_half_angle_deg and abs(ta_edge - cfg.cone_half_angle_deg) < 1e-9
    assert a_in_env(_state(pos=tuple(a_pos), psi=psi), _state(pos=tuple(b_pos)))
    # Clearly outside the cone (TA = 1.01 deg) -> out.
    assert not a_in_env(_state(pos=tuple(a_pos), psi=cfg.cone_half_angle_deg + 0.01), _state(pos=tuple(b_pos)))


def test_same_frame_kill_beats_timeout():
    cfg = ArenaConfig(round_seconds=3.0)  # timeout and 3 s kill land on the same tick
    ref = Referee(cfg)
    a, b = _in_envelope_states(cfg)
    result = None
    for _ in range(int(round(3.0 / cfg.dt))):
        result = ref.step(a, b, cfg.dt)
        if result is not None:
            break
    assert result is not None
    assert ref.t >= cfg.round_seconds - 1e-9  # the timeout condition was also true on this frame
    assert result.reason == "kill"
    assert result.winner == "a"


def test_same_frame_crash_beats_kill():
    cfg = ArenaConfig()
    ref = Referee(cfg)
    a, b = _in_envelope_states(cfg)  # A attacks B
    result = None
    for _ in range(int(round(cfg.kill_seconds / cfg.dt)) - 1):  # one tick short of the kill
        result = ref.step(a, b, cfg.dt)
        assert result is None
    a_low = _state(pos=tuple(a.pos_ned_m), psi=0.0, alt_m=cfg.crash_alt_m - 1.0)  # kill tick + A below 50 m
    result = ref.step(a_low, b, cfg.dt)
    assert result is not None
    assert result.reason == "crash"  # not "kill"
    assert result.winner == "b"
