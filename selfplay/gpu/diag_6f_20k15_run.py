"""6f section 11 (selfplay/gpu/DESIGN-6f.md): evaluate the ten current-setting runs that have no 20k numbers yet
(Q0_s5..Q0_s9, F2_s15..F2_s19), last three snapshots, 100 games each against korea_gylee20k_rg. CPU only.
Output: selfplay/out/gpu/eval6f_20k15/. Reuses the evaluation loop of chain_6f3.py (STOP file, deadline, retry).

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/diag_6f_20k15_run.py [--dry-run]
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chain_6f3 as f3

c = f3.c
GPU = f3.GPU
c.EVAL = GPU / "eval6f_20k15"
RUNS = dict({"Q0_s%d" % s: GPU / "train6e" for s in range(5, 10)},
            **{"F2_s%d" % s: GPU / "train6f2" for s in range(15, 20)})
f3.RUN_DIR = RUNS


def eval_list():
    return [(run, s, f3.K_SPEC, f3.K_SPEC, f3.K_SEEDS) for s in f3.SNAPS for run in RUNS]


f3.eval_list = eval_list


def main():
    for run, root in RUNS.items():
        for s in f3.SNAPS:
            assert (root / run / "pool" / ("snap_%012d.npz" % s)).is_file(), (run, s)
    if "--dry-run" in sys.argv:
        ev = eval_list()
        print(len(ev), ev[0][:3], ev[-1][:3])
        return
    f3.DEADLINE_TS = f3.next_occurrence("06:30")
    c.log("diag_6f_20k15 start")
    ok = f3.phase_eval()
    c.log("diag_6f_20k15 done, eval ok=%s" % ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
