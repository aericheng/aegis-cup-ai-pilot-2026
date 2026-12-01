"""Frozen-strength trajectory of one training run against the 10 population members, in the GPU simulator.
Each snapshot is played frozen with gpu_duel.py's settings of condition G5 (env features, both sides sample,
training opening pool, 10 members x 2 reps = 2,000 games). Inference only, no training.

usage (repo root): .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/snaptraj.py
Writes selfplay/out/gpu/diag6e_gap/gpu/traj_<label>.json (by gpu_duel.py) and snaptraj.log / snaptraj_summary.json there."""
import json, pathlib, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
REPO = pathlib.Path(__file__).resolve().parents[3]
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "gpu"
MEMBERS = "R0_s0,R1_s0,R2_s0,R3_s0,R0_s1,R1_s1,R2_s1,R3_s1,R1_s2,R3_s2"
POOL = REPO / "selfplay" / "out" / "gpu" / "train6e" / "Q1_s8" / "pool"
PARAMS = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "restore" / "Q1_s8_B" / "params"
JOBS = [(f"s8_{s}", POOL / f"snap_{s:012d}.npz") for s in
        (294010880, 282001408, 276004864, 270008320, 264011776, 252002304, 240009216)]
JOBS += [(f"s8B_k{k:06d}", PARAMS / f"p_k{k:06d}.npz") for k in (512, 1024, 1504)]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "snaptraj.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


summ = {}
for label, path in JOBS:
    assert path.is_file(), path
    tag = f"traj_{label}"
    out = OUT / f"{tag}.json"
    if not out.is_file():
        cmd = [PY, "-B", "selfplay/gpu/diag6e_gap/gpu_duel.py", "--tag", tag, "--obs", "env", "--L", "sample",
               "--E", "sample", "--pool", "train", "--members", MEMBERS, "--reps", "2", "--learner", str(path)]
        log(f"{tag}: run")
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 or not out.is_file():
            log(f"{tag}: FAILED rc {r.returncode}: {(r.stderr or '')[-500:]}")
            continue
        last = [l for l in (r.stdout or "").splitlines() if l.strip()]
        log(f"{tag}: {last[-1][:300] if last else 'no stdout'}")
    summ[label] = str(out)
(OUT / "snaptraj_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8", newline="\n")
log("snaptraj done")
