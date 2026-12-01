"""selfplay/diag6/trace.py --g-limit-mode: the switch reaches ArenaConfig of every traced round.

Single rounds are played through trace.play_traced (the function each worker process runs) with a scripted
"full pull" agent on one seat. Under instant_loss the referee must end the round with reason 'g_limit' and the
side that went over the limit must lose; under penalty the same round must not end on g_limit.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from arena.agents.base import Agent  # noqa: E402
from arena.agents.directions import ELEVATOR_PULL_SIGN  # noqa: E402
from selfplay.diag6 import trace  # noqa: E402

SEED = trace.gate_seeds(1, 420)[0]


class FullPull(Agent):
    """Full-throttle dive (stick fully forward) for PUSH_TICKS sim ticks, then stick fully back.

    A plain full pull from the host_1008 opening peaks near 5 G (probed: 4.6 / 5.3 G); the dive builds
    the speed that makes the pull exceed 9 G (probed: first over-limit tick about 7 s into the pull).
    """

    PUSH_TICKS = 1200  # 60 Hz sim -> 20 s

    def __init__(self):
        self.n = 0

    def reset(self, side, init):
        self.n = 0

    def act(self, obs):
        self.n += 1
        pull = ELEVATOR_PULL_SIGN * (-1.0 if self.n <= self.PUSH_TICKS else 1.0)
        return np.array([0.0, pull, 0.0, 1.0], dtype=np.float64)


def make_full_pull(seed):
    return FullPull()


PULLER = "factory=selfplay.tests.test_trace_glimit:make_full_pull"


def _task(tmp_path, seat, mode=None, round_seconds=60.0, puller_side="L"):
    L = trace.parse_spec(PULLER if puller_side == "L" else "straight")
    E = trace.parse_spec(PULLER if puller_side == "E" else "straight")
    task = {"L": L, "E": E, "seat": seat, "seed": SEED, "round_seconds": round_seconds,
            "action_curve": None, "proxy_cone_deg": None, "run_dir": str(tmp_path)}
    if mode is not None:
        task["g_limit_mode"] = mode
    return task


@pytest.mark.parametrize("seat", ["a", "b"])
@pytest.mark.parametrize("puller_side,expected", [("L", -1), ("E", 1)])
def test_instant_loss_ends_on_g_limit_and_overg_side_loses(tmp_path, seat, puller_side, expected):
    out = trace.play_traced(_task(tmp_path, seat, "instant_loss", puller_side=puller_side))
    assert "error" not in out, out.get("error")
    assert out["reason"] == "g_limit"
    assert out["result"] == expected  # the side that pulled (the only one that can exceed 9 G) loses
    assert out["length_s"] < 60.0
    S = np.load(Path(tmp_path) / f"{seat}_{SEED}.npz")["S"]
    g_col = trace.COLS.index("L_g")
    assert S.shape[0] >= 1 and np.isfinite(S[:, g_col]).all()


def test_penalty_same_round_does_not_end_on_g_limit(tmp_path):
    for mode in (None, "penalty"):  # no key (what the default CLI produces) and the explicit default
        d = Path(tmp_path) / str(mode)
        d.mkdir()
        out = trace.play_traced(_task(d, "a", mode))
        assert "error" not in out, out.get("error")
        assert out["reason"] != "g_limit"


def test_cli_parser_and_default(monkeypatch, tmp_path, capsys):
    seen = {}

    def fake_play(task):
        seen.setdefault("modes", []).append(task.get("g_limit_mode", "<absent>"))
        return {"error": "stub", "seat": task["seat"], "seed": task["seed"]}

    class Inline:  # runs workers in-process so the monkeypatched play_traced is used
        def __init__(self, max_workers=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, fn, it):
            return [fn(x) for x in it]

    monkeypatch.setattr(trace, "play_traced", fake_play)
    monkeypatch.setattr(trace, "ProcessPoolExecutor", Inline)
    base = ["--L", "straight", "--E", "a150", "--n-seeds", "1", "--seed-start", "420", "--seats", "a"]
    with pytest.raises(SystemExit):  # stub returns an error row -> exit 1, results.json is still written
        trace.main(["--run", "d", "--out-root", str(tmp_path), *base])
    with pytest.raises(SystemExit):
        trace.main(["--run", "i", "--out-root", str(tmp_path), "--g-limit-mode", "instant_loss", *base])
    with pytest.raises(SystemExit) as bad:
        trace.main(["--run", "x", "--out-root", str(tmp_path), "--g-limit-mode", "bogus", *base])
    assert bad.value.code == 2
    assert seen["modes"] == ["<absent>", "instant_loss"]
    import json
    rd = json.loads((Path(tmp_path) / "d" / "results.json").read_text(encoding="utf-8"))
    ri = json.loads((Path(tmp_path) / "i" / "results.json").read_text(encoding="utf-8"))
    assert "g_limit_mode" not in rd
    assert ri["g_limit_mode"] == "instant_loss"
    assert set(ri) - set(rd) == {"g_limit_mode"}
    assert "[g_limit_mode=instant_loss]" in capsys.readouterr().out
