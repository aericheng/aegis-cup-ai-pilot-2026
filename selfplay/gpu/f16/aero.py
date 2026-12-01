"""氣動：Auxiliary 中間量、f16 的 40 個氣動係數＋kCLge、力與力矩合成（純函式，float64，批次）。

移植自 JSBSim 1.3.1（LGPL 2.1）：
  src/models/FGAuxiliary.cpp   -- Run()（行 144-240）：alpha/beta/Vt/qbar/Mach/vcas/veas/tat/pt/
      h_b-mac/h_b-cg/歐拉角速率/alphadot/betadot；PitotTotalPressure（244-274）、
      MachFromImpactPressure（281-299）、VcalibratedFromMach（303-307）、UpdateWindMatrices（334-354）
  src/models/FGAerodynamics.cpp -- Run()（行 134-316）：bi2vel/ci2vel、各軸係數函式求和、
      風軸 -> 機體軸（atWind：vFnative(Drag,Lift) 乘 -1，再 Tw2b*vFnative）、
      力矩（atBodyXYZ）、力矩參考點轉質心（vMoments = vMomentsMRC + vDXYZcg × vForces）、
      vFw = Tb2w*vForces 並翻 Drag/Lift 號、穩定軸與風軸力矩（.h:191、200）、BuildStabilityTransformMatrices
  src/math/FGFunction.cpp / FGTable.cpp -- 見 tables.py
  係數定義來自 f16.xml 的 <aerodynamics>（執行時解析，不抄進原始碼）。

【執行順序（整機接線最重要的資訊；FGFDMExec.cpp 的 Models 順序與 LoadInputs，已用資料確認）】
  每次 run()：Propagate（用上一步的加速度積分）-> Input -> Atmosphere（用「本步」Propagate 後的高度）->
  Winds -> FCS -> MassBalance -> Auxiliary（用本步 Propagate 後的 u,v,w,p,q,r 與本步大氣）->
  Propulsion -> Aerodynamics（用本步 Auxiliary 的 alpha/beta/qbar/mach/Vt、本步 FCS 舵面位置）->
  GroundReactions -> ExternalReactions -> BuoyantForces -> Aircraft -> Accelerations。
  所以第 k 列的 aero/*、atmosphere/*、velocities/vc|vt|mach 等，全部對應「第 k 列的狀態量」
  （u,v,w,p,q,r,h,phi,theta 與第 k 列的 fcs 位置），不是上一列。
  例外（用上一步結果）：alphadot/betadot（Auxiliary 讀 Accelerations 的 uvwdot，Accelerations 在
  Auxiliary 之後才跑 -> 用第 k-1 列的 accelerations/udot,vdot,wdot）、aero/cl-squared（用上一步的 vFw
  升力）。

【沒有的分支（f16 HostPlant 路徑）】風、亂流、地面效應以外的 apply_at_cg 函式、AeroRPShift、
alphalimits/hysteresis_limits（f16 沒有 -> aero/stall-hyst-norm 與 systems/stall-warn-norm 恆 0，且 f16 氣動
函式不依賴它們）。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple, Union

import torch

from .atmosphere import (
    SHRATIO,
    STD_DAY_SL_DENSITY,
    STD_DAY_SL_SOUNDSPEED,
    STD_SL_P,
)
from . import num
from .tables import F64, Function, f16_xml_path

Tensor = torch.Tensor

KTSTOFPS = 1852.0 / (3600.0 * 0.3048)  # FGJSBBase.h:302
FPSTOKTS = 1.0 / KTSTOFPS


def matvec(M: Tensor, v: Tensor) -> Tensor:
    """FGMatrix33*FGColumnVector3（FGMatrix33.cpp:481-500）：逐列 v1*M(r,1)+v2*M(r,2)+v3*M(r,3)。
    M (B,3,3)，v (B,3) -> (B,3)。"""
    v1, v2, v3 = v[..., 0], v[..., 1], v[..., 2]
    return torch.stack(
        [v1 * M[..., r, 0] + v2 * M[..., r, 1] + v3 * M[..., r, 2] for r in range(3)], dim=-1
    )


def cross(a: Tensor, b: Tensor) -> Tensor:
    """FGColumnVector3::operator*（FGColumnVector3.h:186-190）。"""
    return torch.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        dim=-1,
    )


def _mat3(rows) -> Tensor:
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


# ---------------------------------------------------------------------------
# Auxiliary 的皮托／校正空速公式
# ---------------------------------------------------------------------------
_G = SHRATIO
_PT_A = (_G - 1.0) / 2.0
_PT_B = _G / (_G - 1.0)
_PT_C = 2.0 * _PT_B
_PT_D = 1.0 / (_G - 1.0)
_PT_COEFF = math.pow(0.5 * (_G + 1.0), _PT_B) * math.pow((_G + 1.0) / (_G - 1.0), _PT_D)

_MI_A = 2.0 / (_G - 1.0)
_MI_B = (_G - 1.0) / _G
_MI_C = 2.0 / _MI_B
_MI_D = 0.5 * _MI_A
_MI_COEFF = math.pow(0.5 * (_G + 1.0), -0.25 * _MI_C) * math.pow(0.5 * (_G + 1.0) / _G, -0.5 * _MI_D)


def pitot_total_pressure(mach: Tensor, pressure: Union[Tensor, float]) -> Tensor:
    """FGAuxiliary::PitotTotalPressure（行 244-274）。mach<0 回傳靜壓；<1 等熵；>=1 Rayleigh 皮托管公式。"""
    pressure = torch.as_tensor(pressure, dtype=mach.dtype, device=mach.device)
    sub = pressure * num.pow(1.0 + _PT_A * mach * mach, _PT_B)
    m_sup = torch.where(mach >= 1.0, mach, torch.full_like(mach, 2.0))  # 避免未使用分支出現 nan
    sup = pressure * _PT_COEFF * num.pow(m_sup, _PT_C) / num.pow(_PT_C * m_sup * m_sup - 1.0, _PT_D)
    out = torch.where(mach < 1.0, sub, sup)
    return torch.where(mach < 0.0, pressure.expand_as(out), out)


def mach_from_impact_pressure(qc: Tensor, pressure: Union[Tensor, float]) -> Tensor:
    """FGAuxiliary::MachFromImpactPressure（行 281-299）；M>1 時做 10 次固定點迭代（式 4.17）。"""
    A = qc / pressure + 1.0
    M = num.sqrt(_MI_A * (num.pow(A, _MI_B) - 1.0))
    sup = M > 1.0
    Mi = torch.where(sup, M, torch.full_like(M, 2.0))
    for _ in range(10):
        Mi = _MI_COEFF * num.sqrt(A * num.pow(1.0 - 1.0 / (_MI_C * Mi * Mi), _MI_D))
    return torch.where(sup, Mi, M)


def vcalibrated_from_mach(mach: Tensor, pressure: Tensor) -> Tensor:
    """FGAuxiliary::VcalibratedFromMach（行 303-307）-> ft/s。"""
    qc = pitot_total_pressure(mach, pressure) - pressure
    return STD_DAY_SL_SOUNDSPEED * mach_from_impact_pressure(qc, STD_SL_P)


# ---------------------------------------------------------------------------
class AeroModel:
    """f16 氣動：參數與 40 個係數函式於建構時由 f16.xml 解析。"""

    def __init__(self, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = F64):
        self.device = torch.device(device)
        self.dtype = dtype
        root = ET.parse(f16_xml_path()).getroot()
        met = root.find("metrics")
        assert met.find("wingarea").get("unit") == "FT2" and met.find("wingspan").get("unit") == "FT"
        assert met.find("chord").get("unit") == "FT"
        self.wingarea = float(met.findtext("wingarea"))
        self.wingspan = float(met.findtext("wingspan"))
        self.wingchord = float(met.findtext("chord"))
        self.wing_incidence = 0.0  # f16.xml 沒有 <wing_incidence>（資料 metrics/iw-rad 恆 0）
        # metrics 屬性（FGAircraft::bind）：Sw、bw、cbarw
        self.metrics_props = {
            "metrics/Sw-sqft": self.wingarea,
            "metrics/bw-ft": self.wingspan,
            "metrics/cbarw-ft": self.wingchord,
        }
        aero = root.find("aerodynamics")
        for ch in aero:
            assert ch.tag in ("function", "axis"), ch.tag
        # 頂層（軸外）函式：kCLge（依 XML 順序先求值）
        self.pre_functions: List[Function] = [Function(f, self.device, dtype) for f in aero.findall("function")]
        self.axis_functions: Dict[str, List[Function]] = {}
        for ax in aero.findall("axis"):
            assert ax.get("frame") is None  # DRAG/SIDE/LIFT -> 風軸；ROLL/PITCH/YAW -> 機體軸（預設）
            assert all(f.get("apply_at_cg") is None for f in ax.findall("function"))
            self.axis_functions[ax.get("name")] = [Function(f, self.device, dtype) for f in ax.findall("function")]
        assert aero.find("aero_ref_pt_shift_x") is None and aero.find("alphalimits") is None
        self.coefficient_names = [
            f.name for fl in self.axis_functions.values() for f in fl
        ]
        # 常數張量只建一次（避免每步 host->device 複製）
        self._metrics_t = {k: torch.tensor(v, dtype=dtype, device=self.device) for k, v in self.metrics_props.items()}
        self.used_ops = set()
        for f in self.pre_functions + [g for fl in self.axis_functions.values() for g in fl]:
            self.used_ops |= f.used_ops

    # ----- Auxiliary -----------------------------------------------------------
    def auxiliary(
        self,
        uvw: Tensor,
        pqr: Tensor,
        atm: Dict[str, Tensor],
        phi: Tensor,
        theta: Tensor,
        h_agl_ft: Tensor,
        rp_body: Tensor,
        uvwdot_prev: Optional[Tensor] = None,
        vel_ned: Optional[Tensor] = None,
        psi: Optional[Tensor] = None,
        wind_ned: Optional[Tensor] = None,
        trig: Optional[Tuple[Tensor, Tensor, Tensor, Tensor]] = None,
        Tl2b: Optional[Tensor] = None,
        Tb2l: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """FGAuxiliary::Run 中氣動需要的量（無亂流；風只在給 psi 與 wind_ned 時才套用）。

        6b-3 整機接線用的選用參數（不給時行為與 6b-2 完全相同）：
        trig = (sinφ, cosφ, sinθ, cosθ)：FGPropagate 快取的 in.SinPhi／CosPhi／SinTht／CosTht
        （eom.kinematics 的 sin_euler／cos_euler；JSBSim 的 SinTht 是 −Tl2b(1,3)，不是 sin(θ)）；
        Tl2b、Tb2l：FGPropagate 的矩陣（風的轉換用 Tl2b，h_b-mac 的 vMac = Tb2l*RPBody）。

        uvw (B,3) 機體軸速度 ft/s（= velocities/u,v,w-fps，本列）；pqr (B,3) rad/s（本列）；
        atm：atmosphere.atmosphere(h) 的回傳（本列高度）；phi/theta：本列姿態 rad；
        h_agl_ft：position/h-agl-ft；rp_body：MassModel 的 rp_body（AERORP 在機體軸，ft，(B,3)）；
        uvwdot_prev (B,3)：上一列的 accelerations/udot,vdot,wdot（只用於 alphadot/betadot）；
        vel_ned (B,3)：velocities/v-north,east,down-fps（只用於 vg/gamma/psi-gt）。
        psi、wind_ned (B,3)：atmosphere/total-wind-north,east,down-fps。資料裡每條軌跡都有一個「常數、量級 1e-13 ft/s」
        的殘留風（IC 還原時的捨入殘渣，62 條為 0），vAeroUVW = vUVW - Tl2b*TotalWindNED（行 159）。為了讓
        v≈0 附近的 beta 與係數逐位元對上，元件對拍時要傳；整機模擬可不傳（影響 <= 5e-13 ft/s）。
        """
        u, v, w = uvw[:, 0], uvw[:, 1], uvw[:, 2]
        out: Dict[str, Tensor] = {}
        if trig is not None:
            sphi, cphi, sth, cth = trig
        else:
            cphi, sphi, cth, sth = num.cos(phi), num.sin(phi), num.cos(theta), num.sin(theta)
        # 歐拉角速率（行 151-155；cos(theta)==0 分支未覆蓋）
        thetadot = pqr[:, 1] * cphi - pqr[:, 2] * sphi
        psidot = (pqr[:, 1] * sphi + pqr[:, 2] * cphi) / cth
        phidot = pqr[:, 0] + psidot * sth
        out["velocities/phidot-rad_sec"] = phidot
        out["velocities/thetadot-rad_sec"] = thetadot
        out["velocities/psidot-rad_sec"] = psidot
        # vAeroUVW = vUVW - Tl2b*TotalWindNED；vAeroPQR = vPQR - TurbPQR（亂流 0）
        if wind_ned is not None:
            if Tl2b is None:
                cps, sps = num.cos(psi), num.sin(psi)
                Tl2b = _mat3([
                    [cth * cps, cth * sps, -sth],
                    [sphi * sth * cps - cphi * sps, sphi * sth * sps + cphi * cps, sphi * cth],
                    [cphi * sth * cps + sphi * sps, cphi * sth * sps - sphi * cps, cphi * cth],
                ])
            wb = matvec(Tl2b, wind_ned)
            u, v, w = u - wb[:, 0], v - wb[:, 1], w - wb[:, 2]
        out["velocities/u-aero-fps"], out["velocities/v-aero-fps"], out["velocities/w-aero-fps"] = u, v, w
        out["velocities/p-aero-rad_sec"], out["velocities/q-aero-rad_sec"], out["velocities/r-aero-rad_sec"] = (
            pqr[:, 0], pqr[:, 1], pqr[:, 2])

        AeroU2, AeroV2, AeroW2 = u * u, v * v, w * w
        mUW = AeroU2 + AeroW2
        Vt2 = mUW + AeroV2
        Vt = num.sqrt(Vt2)
        moving = Vt > 0.001
        beta = torch.where(moving, num.atan2(v, num.sqrt(mUW)), torch.zeros_like(v))
        has_uw = moving & (mUW >= 1e-6)
        alpha = torch.where(has_uw, num.atan2(w, u), torch.zeros_like(v))
        adot = torch.zeros_like(v)
        bdot = torch.zeros_like(v)
        if uvwdot_prev is not None:
            ud, vd, wd = uvwdot_prev[:, 0], uvwdot_prev[:, 1], uvwdot_prev[:, 2]
            Vt_s = torch.where(moving, Vt, torch.ones_like(Vt))
            mUW_s = torch.where(has_uw, mUW, torch.ones_like(mUW))
            Vtdot = (u * ud + v * vd + w * wd) / Vt_s
            adot = torch.where(has_uw, (u * wd - w * ud) / mUW_s, adot)
            bdot = torch.where(has_uw, (vd * Vt_s - v * Vtdot) / (Vt_s * num.sqrt(mUW_s)), bdot)
        out["aero/alpha-rad"], out["aero/beta-rad"] = alpha, beta
        out["aero/alpha-deg"], out["aero/beta-deg"] = alpha * (180.0 / math.pi), beta * (180.0 / math.pi)
        out["aero/mag-beta-rad"] = torch.abs(beta)
        out["aero/alphadot-rad_sec"], out["aero/betadot-rad_sec"] = adot, bdot
        out["aero/alphadot-deg_sec"], out["aero/betadot-deg_sec"] = adot * (180.0 / math.pi), bdot * (180.0 / math.pi)
        out["velocities/vt-fps"] = Vt

        # 風軸矩陣（UpdateWindMatrices）
        ca, sa, cb, sb = num.cos(alpha), num.sin(alpha), num.cos(beta), num.sin(beta)
        zero = torch.zeros_like(ca)
        Tw2b = _mat3([
            [ca * cb, -ca * sb, -sa],
            [sb, cb, zero],
            [sa * cb, -sa * sb, ca],
        ])
        out["Tw2b"] = Tw2b
        out["Tb2w"] = Tw2b.transpose(-1, -2)

        rho, a, P, T = (atm["atmosphere/rho-slugs_ft3"], atm["atmosphere/a-fps"],
                        atm["atmosphere/P-psf"], atm["atmosphere/T-R"])
        out["aero/Re"] = Vt * self.wingchord / atm["atmosphere/kinematic-viscosity"]
        densityD2 = 0.5 * rho
        qbar = densityD2 * Vt2
        out["aero/qbar-psf"] = qbar
        out["aero/qbarUW-psf"] = densityD2 * mUW
        out["aero/qbarUV-psf"] = densityD2 * (AeroU2 + AeroV2)
        mach = Vt / a
        out["velocities/mach"] = mach
        out["velocities/machU"] = u / a
        # 總溫、皮托總壓、校正／等效空速
        tat = T * (1.0 + 0.2 * mach * mach)
        out["propulsion/tat-r"] = tat
        out["propulsion/tat-c"] = (tat - 491.67) / 1.8
        out["propulsion/pt-lbs_sqft"] = pitot_total_pressure(mach, P)
        vcas = torch.where(torch.abs(mach) > 0.0, vcalibrated_from_mach(mach, P), torch.zeros_like(mach))
        veas = torch.where(torch.abs(mach) > 0.0, num.sqrt(2.0 * qbar / STD_DAY_SL_DENSITY), torch.zeros_like(mach))
        out["velocities/vc-fps"], out["velocities/vc-kts"] = vcas, vcas * FPSTOKTS
        out["velocities/ve-fps"], out["velocities/ve-kts"] = veas, veas * FPSTOKTS
        out["velocities/vtrue-fps"], out["velocities/vtrue-kts"] = Vt, Vt * FPSTOKTS

        # 離地高度比（地面效應表的自變數）：vMac = Tb2l*RPBody，只需第 3 列 = (-sinθ, sinφcosθ, cosφcosθ)
        if Tb2l is not None:
            vmac3 = rp_body[:, 0] * Tb2l[:, 2, 0] + rp_body[:, 1] * Tb2l[:, 2, 1] + rp_body[:, 2] * Tb2l[:, 2, 2]
        else:
            vmac3 = (-sth) * rp_body[:, 0] + (sphi * cth) * rp_body[:, 1] + (cphi * cth) * rp_body[:, 2]
        out["aero/h_b-cg-ft"] = h_agl_ft / self.wingspan
        out["aero/h_b-mac-ft"] = (h_agl_ft - vmac3) / self.wingspan

        if vel_ned is not None:
            vg = num.sqrt(vel_ned[:, 0] * vel_ned[:, 0] + vel_ned[:, 1] * vel_ned[:, 1])
            psigt = num.atan2(vel_ned[:, 1], vel_ned[:, 0])
            psigt = torch.where(psigt < 0.0, psigt + 2 * math.pi, psigt)
            out["velocities/vg-fps"] = vg
            out["flight-path/psi-gt-rad"] = psigt
            out["flight-path/gamma-rad"] = num.atan2(-vel_ned[:, 2], vg)
        return out

    # ----- Aerodynamics --------------------------------------------------------
    def coefficients(self, aux: Dict[str, Tensor], fcs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """求 aero/function/kCLge 與 40 個 aero/coefficient/*。

        aux：auxiliary() 的回傳；fcs：本列的 fcs/aileron-pos-rad、elevator-pos-rad、rudder-pos-rad、
        lef-pos-rad、speedbrake-pos-rad、flaperon-mix-rad，以及 gear/gear-pos-norm（皆 (B,)）。
        另外會計算 aero/bi2vel、aero/ci2vel（FGAerodynamics::Run 行 158-161）放進回傳。
        """
        B = aux["velocities/vt-fps"].shape[0]
        Vt = aux["velocities/vt-fps"]
        twovel = 2 * Vt
        zero = torch.zeros_like(Vt)
        tv = torch.where(twovel != 0, twovel, torch.ones_like(twovel))
        bi2vel = torch.where(twovel != 0, num.sdiv(self.wingspan, tv), zero)
        ci2vel = torch.where(twovel != 0, num.sdiv(self.wingchord, tv), zero)
        env: Dict[str, Tensor] = {}
        env.update(aux)
        env.update(fcs)
        env["aero/bi2vel"], env["aero/ci2vel"] = bi2vel, ci2vel
        env.update(self._metrics_t)
        out: Dict[str, Tensor] = {"aero/bi2vel": bi2vel, "aero/ci2vel": ci2vel}
        for f in self.pre_functions:  # kCLge
            val = f(env)
            env[f.name] = val
            out[f.name] = val
        for fl in self.axis_functions.values():
            for f in fl:
                val = f(env)
                if val.dim() == 0:
                    val = val.expand(B)
                env[f.name] = val
                out[f.name] = val
        return out

    def forces_moments(
        self, aux: Dict[str, Tensor], coef: Dict[str, Tensor], rp_body: Tensor
    ) -> Dict[str, Tensor]:
        """FGAerodynamics::Run 行 187-307。rp_body：AERORP 的機體軸位置 ft (B,3)（= StructuralToBody(AERORP)）。

        回傳 forces/fbx|fby|fbz-aero-lbs、moments/l|m|n-aero-lbsft、forces/fwx|fwy|fwz-aero-lbs、
        forces/fsx|fsy|fsz-aero-lbs、moments/roll|pitch|yaw-stab-aero-lbsft、
        moments/roll|pitch|yaw-wind-aero-lbsft、forces/lod-norm（Drag==0 時未更新，回 nan 供呼叫端處理）。
        """
        B = rp_body.shape[0]
        zero = torch.zeros(B, dtype=rp_body.dtype, device=rp_body.device)

        def axis_sum(names: List[str]) -> Tensor:
            tot = zero
            for n in names:
                tot = tot + coef[n]  # vFnative(axis) += value（由 0 起、依 XML 順序）
            return tot

        ax = {k: [f.name for f in v] for k, v in self.axis_functions.items()}
        Fn = torch.stack([axis_sum(ax["DRAG"]), axis_sum(ax["SIDE"]), axis_sum(ax["LIFT"])], dim=-1)
        # atWind：vFnative(eDrag)*=-1; vFnative(eLift)*=-1; vForces = Tw2b*vFnative
        Fn = torch.stack([-Fn[:, 0], Fn[:, 1], -Fn[:, 2]], dim=-1)
        Tw2b, Tb2w = aux["Tw2b"], aux["Tb2w"]
        F = matvec(Tw2b, Fn)
        # 力矩（atBodyXYZ）
        Mmrc = torch.stack([axis_sum(ax["ROLL"]), axis_sum(ax["PITCH"]), axis_sum(ax["YAW"])], dim=-1)
        # vDeltaRP=0（沒有 aero_ref_pt_shift_x）：vDXYZcg = RPBody - 0（X、Z）、RPBody + 0（Y）
        dxyz = torch.stack([rp_body[:, 0] - 0.0, rp_body[:, 1] + 0.0, rp_body[:, 2] - 0.0], dim=-1)
        Mom = Mmrc + cross(dxyz, F)
        # vForces += vForcesAtCG（0，f16 沒有 apply_at_cg）
        Fw = matvec(Tb2w, F)
        Fw = torch.stack([-Fw[:, 0], Fw[:, 1], -Fw[:, 2]], dim=-1)
        # 穩定軸
        alpha = aux["aero/alpha-rad"]
        ca, sa = num.cos(alpha), num.sin(alpha)
        one, zer = torch.ones_like(ca), torch.zeros_like(ca)
        Ts2b = _mat3([[ca, zer, -sa], [zer, one, zer], [sa, zer, ca]])
        Tb2s = Ts2b.transpose(-1, -2)
        Fs = matvec(Tb2s, F)
        Fs = torch.stack([-Fs[:, 0], Fs[:, 1], -Fs[:, 2]], dim=-1)
        Ms = matvec(Tb2s, Mom)
        Mw = matvec(Tb2w, Mom)
        drag = torch.abs(Fw[:, 0])
        lod = torch.where(drag > 0.0, torch.abs(Fw[:, 2] / torch.where(drag > 0.0, Fw[:, 0], torch.ones_like(drag))),
                          torch.full_like(drag, float("nan")))
        return {
            "forces/fbx-aero-lbs": F[:, 0], "forces/fby-aero-lbs": F[:, 1], "forces/fbz-aero-lbs": F[:, 2],
            "moments/l-aero-lbsft": Mom[:, 0], "moments/m-aero-lbsft": Mom[:, 1], "moments/n-aero-lbsft": Mom[:, 2],
            "forces/fwx-aero-lbs": Fw[:, 0], "forces/fwy-aero-lbs": Fw[:, 1], "forces/fwz-aero-lbs": Fw[:, 2],
            "forces/fsx-aero-lbs": Fs[:, 0], "forces/fsy-aero-lbs": Fs[:, 1], "forces/fsz-aero-lbs": Fs[:, 2],
            "moments/roll-stab-aero-lbsft": Ms[:, 0], "moments/pitch-stab-aero-lbsft": Ms[:, 1],
            "moments/yaw-stab-aero-lbsft": Ms[:, 2],
            "moments/roll-wind-aero-lbsft": Mw[:, 0], "moments/pitch-wind-aero-lbsft": Mw[:, 1],
            "moments/yaw-wind-aero-lbsft": Mw[:, 2],
            "forces/lod-norm": lod,
        }

    @staticmethod
    def cl_squared(fw_lift_prev: Tensor, qbar: Tensor, wingarea: float, prev: Tensor) -> Tensor:
        """aero/cl-squared（FGAerodynamics::Run 行 146-152）：用「上一步」vFw 升力與本步 qbar；qbar<=1 時保持舊值。"""
        c = fw_lift_prev / (wingarea * qbar)
        return torch.where(qbar > 1.0, c * c, prev)

    def step(
        self,
        uvw: Tensor,
        pqr: Tensor,
        atm: Dict[str, Tensor],
        phi: Tensor,
        theta: Tensor,
        h_agl_ft: Tensor,
        fcs: Dict[str, Tensor],
        rp_body: Tensor,
        uvwdot_prev: Optional[Tensor] = None,
        vel_ned: Optional[Tensor] = None,
        psi: Optional[Tensor] = None,
        wind_ned: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Auxiliary -> 係數 -> 力與力矩 的一次呼叫（純函式，無狀態；所有輸入皆為「同一步」的值）。"""
        aux = self.auxiliary(uvw, pqr, atm, phi, theta, h_agl_ft, rp_body, uvwdot_prev, vel_ned, psi, wind_ned)
        coef = self.coefficients(aux, fcs)
        fm = self.forces_moments(aux, coef, rp_body)
        out = dict(aux)
        out.update(coef)
        out.update(fm)
        return out
