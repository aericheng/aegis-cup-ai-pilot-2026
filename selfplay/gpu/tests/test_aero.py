"""aero 元件（大氣＋查表＋氣動＋Auxiliary 中間量＋質量常數）對 CPU JSBSim 的逐位元對拍。

執行：.venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_aero.py -q -s
（-s 會印出每個輸出量的最大誤差表）

誤差定義（BRIEF-6b2 / PLAN §4.2）：|ours - ref| / (|ref| + scale * 1e-9)，
scale = 該量在整個資料集（191 條、全部列）絕對值的第 95 百分位；取全部列的最大值，門檻 1e-9。
輸入全部取錄到的值（teacher forcing），不挑軌跡、不抽樣、不放寬門檻。
"""
import glob
import math
import os
import sys
from collections import OrderedDict

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from selfplay.gpu.f16 import atmosphere as A  # noqa: E402
from selfplay.gpu.f16.aero import AeroModel  # noqa: E402
from selfplay.gpu.f16.mass import MassModel  # noqa: E402
from selfplay.gpu.f16 import tables  # noqa: E402

RUNS = sorted(glob.glob(os.path.join(ROOT, "selfplay", "out", "gpu", "ref", "runs", "*.npz")))
TOL = 1e-9
F64 = torch.float64

FCS_COLS = ["fcs/aileron-pos-rad", "fcs/elevator-pos-rad", "fcs/rudder-pos-rad", "fcs/lef-pos-rad",
            "fcs/speedbrake-pos-rad", "fcs/flaperon-mix-rad", "gear/gear-pos-norm"]
# 無對應 property（只用於內部）的鍵不比較
SKIP_KEYS = {"Tw2b", "Tb2w", "atmosphere/kinematic-viscosity", "atmosphere/viscosity"}
# 第 0 列不比：alphadot/betadot 的輸入（上一列 udot）、cl-squared 的輸入（上一步 vFw）在第 0 列之前沒有紀錄
ROW0_EXEMPT = {"aero/alphadot-rad_sec", "aero/betadot-rad_sec", "aero/alphadot-deg_sec", "aero/betadot-deg_sec",
               "aero/cl-squared"}  # cl-squared 第 0 列用 run_ic 階段的 vFw（無紀錄）


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a))


def _run_file(path, mass_row0, mass_steady):
    """回傳 (cols, X, ours: OrderedDict[name -> ndarray (N,)])。"""
    d = np.load(path, allow_pickle=False)
    cols = [str(c) for c in d["cols"]]
    X = d["X"]
    ci = {c: i for i, c in enumerate(cols)}
    g = lambda n: _t(X[:, ci[n]])
    T3 = lambda *ns: torch.stack([g(n) for n in ns], -1)
    N = X.shape[0]
    atm = A.atmosphere(g("position/h-sl-ft"))
    # 質量常數：第 0 列用「過期 cg」那組，第 1 列起穩態
    mp = OrderedDict()
    for k in mass_steady:
        if k in ("J", "Jinv", "cg", "rp_body", "eyept_body", "vrp_body"):
            continue
        v = mass_steady[k].expand(N).clone()
        v[0] = mass_row0[k][0]
        mp[k] = v
    rp_body = mass_steady["rp_body"].expand(N, 3)  # 氣動只用 rp_body，cg 恆定（第 0 列的 cg 與第 1 列起相同）
    udot = T3("accelerations/udot-ft_sec2", "accelerations/vdot-ft_sec2", "accelerations/wdot-ft_sec2")
    udot_prev = torch.cat([udot[:1], udot[:-1]], 0)
    fcs = {k: g(k) for k in FCS_COLS}
    am = AeroModel()
    res = am.step(
        T3("velocities/u-fps", "velocities/v-fps", "velocities/w-fps"),
        T3("velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec"),
        atm, g("attitude/phi-rad"), g("attitude/theta-rad"), g("position/h-agl-ft"), fcs, rp_body,
        uvwdot_prev=udot_prev,
        vel_ned=T3("velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps"),
        psi=g("attitude/psi-rad"),
        wind_ned=T3("atmosphere/total-wind-north-fps", "atmosphere/total-wind-east-fps", "atmosphere/total-wind-down-fps"),
    )
    ours = OrderedDict()
    for dct in (atm, res, mp):
        for k, v in dct.items():
            if k in SKIP_KEYS or v.dim() != 1:
                continue
            ours[k] = v.expand(N).numpy() if v.shape[0] != N else v.numpy()
    # aero/cl-squared：用上一列的 vFw 升力、本列 qbar；上一列的舊值（qbar<=1 時保持）
    qbar = res["aero/qbar-psf"]
    fwz_prev = torch.cat([g("forces/fwz-aero-lbs")[:1], g("forces/fwz-aero-lbs")[:-1]])
    cls_prev = torch.cat([g("aero/cl-squared")[:1], g("aero/cl-squared")[:-1]])
    ours["aero/cl-squared"] = am.cl_squared(fwz_prev, qbar, am.wingarea, cls_prev).numpy()
    # 從這條軌跡自己的 constants：常數屬性
    for k, v in am.metrics_props.items():
        ours[k] = np.full(N, v)
    ours["aero/alpha-wing-rad"] = res["aero/alpha-rad"].numpy() + am.wing_incidence
    return cols, X, ours, res


@pytest.fixture(scope="module")
def results():
    assert len(RUNS) == 191, len(RUNS)
    mm = MassModel()
    tank = torch.tensor([[3486.0, 3486.0, 2991.0, 2991.0]], dtype=F64)
    steady = mm.compute(tank)
    row0 = mm.compute(tank, mm.initial_stale_cg())
    # pass 1：ref 絕對值（float32 暫存）-> scale
    keys = None
    absref = {}
    per_file = []
    for p in RUNS:
        cols, X, ours, _ = _run_file(p, row0, steady)
        ci = {c: i for i, c in enumerate(cols)}
        if keys is None:
            keys = [k for k in ours if k in ci]
            for k in keys:
                absref[k] = []
        for k in keys:
            absref[k].append(np.abs(X[:, ci[k]]).astype(np.float32))
    scale = {k: float(np.percentile(np.concatenate(absref[k]), 95)) for k in keys}
    del absref
    # pass 2：誤差
    worst = {k: (0.0, "", -1) for k in keys}
    nrows = 0
    tabs = _all_tables()
    sup = {"rows": 0, "worst": 0.0}
    cover = {}  # (表名或自變數組合) -> [下夾住列數, 上夾住列數, 恰在斷點上的列數, 總列數]
    for p in RUNS:
        cols, X, ours, res = _run_file(p, row0, steady)
        ci = {c: i for i, c in enumerate(cols)}
        nrows += X.shape[0]
        env = dict(res)
        for c in FCS_COLS:
            env[c] = _t(X[:, ci[c]])
        for ti, t in enumerate(tabs):
            for ax_i, nm in enumerate(t.input_names):
                bp = (t.row_bp if ax_i == 0 else t.col_bp)
                key = env[nm]
                c = cover.setdefault((ti, nm), [0, 0, 0, 0])
                c[0] += int((key <= bp[0]).sum()); c[1] += int((key >= bp[-1]).sum())
                c[2] += int(torch.isin(key, bp).sum()); c[3] += key.numel()
        for k in keys:
            ref = X[:, ci[k]]
            o = ours[k]
            if k == "forces/lod-norm":  # 阻力為 0 時 JSBSim 保留舊值（狀態）；資料中阻力恆非 0，nan 處不比
                o = np.where(np.isnan(o), ref, o)
            e = np.abs(o - ref) / (np.abs(ref) + scale[k] * 1e-9 + 1e-300)
            if k == "velocities/vc-fps":  # 超音速分支（Mach>=1）單獨統計
                msk = X[:, ci["velocities/mach"]] >= 1.0
                sup["rows"] += int(msk.sum())
                if msk.any():
                    sup["worst"] = max(sup["worst"], float(e[msk].max()))
            if k in ROW0_EXEMPT:
                e = e.copy()
                e[0] = 0.0
            i = int(np.nanargmax(e))
            if not np.isfinite(e).all():
                i = int(np.argmax(~np.isfinite(e)))
                m = float("inf")
            else:
                m = float(e[i])
            if m > worst[k][0]:
                worst[k] = (m, os.path.basename(p), i)
    return {"keys": keys, "scale": scale, "worst": worst, "nrows": nrows, "cover": cover, "tabs": tabs, "sup": sup}


def _print_table(results):
    w = results["worst"]
    print(f"\n{'quantity':46s} {'max err':>10s}  {'scale(p95)':>11s}  where")
    for k in results["keys"]:
        m, f, i = w[k]
        flag = "PASS" if m <= TOL else "FAIL"
        print(f"{k:46s} {m:10.3e}  {results['scale'][k]:11.4g}  {f}:{i}  {flag}")
    print(f"rows compared: {results['nrows']}  files: {len(RUNS)}")
    print(f"vc supersonic branch (Mach>=1): rows {results['sup']['rows']}, max err {results['sup']['worst']:.3e}")
    print()
    print("table input coverage per table input (rows key<=first bp | key>=last bp | key exactly on a bp | total)")
    for (ti, nm), c in sorted(results["cover"].items()):
        t = results["tabs"][ti]
        print(f"  table#{ti:02d} {t.ndim}D {nm:26s} lo {c[0]:7d}  hi {c[1]:7d}  on-bp {c[2]:7d}  / {c[3]}")


def test_component_errors(results):
    _print_table(results)
    fails = {k: v for k, v in results["worst"].items() if v[0] > TOL}
    assert not fails, fails
    assert results["sup"]["rows"] > 0 and results["sup"]["worst"] <= TOL


def test_all_forty_coefficients_present(results):
    coef = [k for k in results["keys"] if k.startswith("aero/coefficient/")]
    assert len(coef) == 40, len(coef)
    assert "aero/function/kCLge" in results["keys"]


# ---------------------------------------------------------------------------
# FGTable：與 C++ 原文逐行轉寫的純量版對照（含斷點上、範圍外、單格）
# ---------------------------------------------------------------------------
def _ref1d(x, y, key):  # FGTable::GetValue(double key)，行 598-622
    n = len(x)
    if key <= x[0]:
        return y[0]
    if key >= x[n - 1]:
        return y[n - 1]
    r = 1
    while x[r] < key:
        r += 1
    x0 = x[r - 1]
    span = x[r] - x0
    factor = (key - x0) / span
    y0 = y[r - 1]
    return factor * (y[r] - y0) + y0


def _constrain(lo, v, hi):
    return lo if v < lo else hi if v > hi else v


def _ref2d(cb, rb, D, row_key, col_key):  # FGTable::GetValue(rowKey, colKey)，行 626-655（0 起算索引）
    nC, nR = len(cb), len(rb)
    c = 1
    while cb[c] < col_key and c < nC - 1:
        c += 1
    x0 = cb[c - 1]
    cF = _constrain(0.0, (col_key - x0) / (cb[c] - x0), 1.0)
    r = 1
    while rb[r] < row_key and r < nR - 1:
        r += 1
    x0 = rb[r - 1]
    rF = _constrain(0.0, (row_key - x0) / (rb[r] - x0), 1.0)
    c1 = rF * D[r][c - 1] + (1.0 - rF) * D[r - 1][c - 1]
    c2 = rF * D[r][c] + (1.0 - rF) * D[r - 1][c]
    return cF * (c2 - c1) + c1


def _all_tables():
    import xml.etree.ElementTree as ET

    root = ET.parse(tables.f16_xml_path()).getroot()
    return [tables.Table(e) for e in root.find("aerodynamics").iter("table")]


def test_tables_vs_scalar_transcription():
    rng = np.random.default_rng(0)
    tabs = _all_tables()
    assert len(tabs) == 35
    n1 = n2 = 0
    for t in tabs:
        if t.ndim == 1:
            n1 += 1
            x, y = t.row_bp.tolist(), t.y.tolist()
            lo, hi = x[0] - 1.0, x[-1] + 1.0
            keys = np.concatenate([np.array(x), rng.uniform(lo, hi, 2000), np.array([lo, hi, x[0], x[-1], -1e30, 1e30]),
                                   np.array(x) + 1e-12, np.array(x) - 1e-12])
            got = t.value(torch.tensor(keys)).numpy()
            exp = np.array([_ref1d(x, y, float(k)) for k in keys])
            assert np.array_equal(got, exp), (t.input_names, np.abs(got - exp).max())
        else:
            n2 += 1
            cb, rb, D = t.col_bp.tolist(), t.row_bp.tolist(), t.data.tolist()
            gr = np.concatenate([rb, [rb[0] - 1.0, rb[-1] + 1.0]])
            gc = np.concatenate([cb, [cb[0] - 1.0, cb[-1] + 1.0]])
            R, C = np.meshgrid(gr, gc, indexing="ij")  # 含全部格點與範圍外
            rr = np.concatenate([R.ravel(), rng.uniform(rb[0] - 0.3, rb[-1] + 0.3, 3000)])
            cc = np.concatenate([C.ravel(), rng.uniform(cb[0] - 0.3, cb[-1] + 0.3, 3000)])
            got = t.value(torch.tensor(rr), torch.tensor(cc)).numpy()
            exp = np.array([_ref2d(cb, rb, D, float(a), float(b)) for a, b in zip(rr, cc)])
            assert np.array_equal(got, exp), (t.input_names, np.abs(got - exp).max())
    assert (n1, n2) == (26, 9)


def test_atmosphere_negative_and_high_altitude_branches():
    """資料涵蓋 62 m–約 20 km；其餘分支只做自洽檢查（單調、連續、與位勢高度轉換互逆）。"""
    h = torch.tensor([-1000.0, -1.0, 0.0, 1.0, 36000.0, 36089.0, 36090.0, 60000.0, 80000.0, 100000.0, 150000.0, 250000.0], dtype=F64)
    o = A.atmosphere(h)
    assert torch.isfinite(o["atmosphere/P-psf"]).all() and torch.isfinite(o["atmosphere/rho-slugs_ft3"]).all()
    assert (o["atmosphere/P-psf"][1:] <= o["atmosphere/P-psf"][:-1] + 1e-9).all()
    gp = A.geopotential_altitude(h)
    assert torch.allclose(A.geometric_altitude(gp), h, rtol=1e-12, atol=1e-9)
    # 海平面值 = 標準值
    assert abs(o["atmosphere/P-psf"][2].item() - 2116.228) < 1e-9 and abs(o["atmosphere/T-R"][2].item() - 518.67) < 1e-12


def test_supersonic_vc_branch_selfconsistent():
    """vc 的超音速（Mach>1）分支：資料有涵蓋，此外檢查 Mach -> vc -> 與 qc 反推的一致性（固定點迭代已收斂）。"""
    from selfplay.gpu.f16.aero import mach_from_impact_pressure, pitot_total_pressure, vcalibrated_from_mach
    m = torch.tensor([0.3, 0.9, 0.999, 1.0, 1.001, 1.4, 2.0, 3.0], dtype=F64)
    p = torch.full_like(m, 1000.0)
    vc = vcalibrated_from_mach(m, p)
    assert torch.isfinite(vc).all() and (vc[1:] >= vc[:-1]).all()
    qc = pitot_total_pressure(m, p) - p
    m_back = mach_from_impact_pressure(qc, 1000.0)  # 在 p 處反推的 Mach 應回到 m
    assert torch.allclose(m_back, m, rtol=1e-6)


def test_f16_xml_pinned():
    import hashlib
    h = hashlib.sha256(open(tables.f16_xml_path(), "rb").read()).hexdigest()
    assert h.startswith("78edd905") and h.endswith("ea2f"), h


def test_mass_row0_vs_steady_difference_explained():
    mm = MassModel()
    # run_ic 之後（第一次 run() 之前）jsbsim 實測 cg-x = -191.8917111003393（用預設油量 1500/1500/0/0 算出）
    assert abs(mm.initial_stale_cg().numpy()[0, 0] + 191.8917111003393) < 1e-12
    tank = torch.tensor([[3486.0, 3486.0, 2991.0, 2991.0]], dtype=F64)
    s, r0 = mm.compute(tank), mm.compute(tank, mm.initial_stale_cg())
    assert abs(s["inertia/iyy-slugs_ft2"].item() - 57774.21093838903) < 1e-9
    assert abs(r0["inertia/iyy-slugs_ft2"].item() - 58241.070317176054) < 1e-9
    # 質量、質心兩組相同
    assert s["inertia/weight-lbs"].item() == r0["inertia/weight-lbs"].item() == 30584.0
    assert torch.equal(s["cg"], r0["cg"])


def test_batch_independence():
    """同一輸入重複放進批次的不同位置、不同批次大小，結果逐位元相同。"""
    path = RUNS[0]
    d = np.load(path, allow_pickle=False)
    cols = [str(c) for c in d["cols"]]
    ci = {c: i for i, c in enumerate(cols)}
    X = d["X"][1000:1064]
    g = lambda n: _t(X[:, ci[n]])
    atm = A.atmosphere(g("position/h-sl-ft"))
    atm1 = A.atmosphere(g("position/h-sl-ft")[5:6])
    assert atm["atmosphere/P-psf"][5].item() == atm1["atmosphere/P-psf"][0].item()
    assert atm["atmosphere/density-altitude"][5].item() == atm1["atmosphere/density-altitude"][0].item()
