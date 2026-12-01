"""標準大氣（純函式，float64，批次）。

移植自 JSBSim 1.3.1（LGPL 2.1）：
  src/models/atmosphere/FGStandardAtmosphere.cpp  -- 溫度表、GetTemperature/GetPressure、
      CalculatePressureBreakpoints、CalculatePressureAltitude/DensityAltitude、
      ValidateVaporMassFraction、CalculateVaporPressure
  src/models/FGAtmosphere.cpp  -- Calculate()（行 146-197）：Temperature/Pressure/Density/
      Soundspeed/Viscosity/KinematicViscosity；bind() 的各比值
  src/models/FGAtmosphere.h    -- 常數（StdDaySLtemperature 518.67、StdDaySLpressure 2116.228、
      SHRatio 1.4、Rstar、Mair、g0、Beta、SutherlandConstant）
  src/models/atmosphere/FGStandardAtmosphere.h -- EarthRadius、Rdry、Rwater、a/b/c（飽和蒸氣壓）
  src/FGJSBBase.h -- fttom、kgtoslug、單位轉換

輸入高度：`Atmosphere->in.altitudeASL = Propagate->GetAltitudeASL()`（FGFDMExec.cpp:446），
即海平面以上的「幾何高度」（ft，資料欄 position/h-sl-ft）。FGStandardAtmosphere 內以
GeopotentialAltitude(h) = h*R/(R+h)（R = 6356766 m）轉成位勢高度再查溫度表（表的第一欄就是位勢高度 ft）。

HostPlant 的路徑上沒有溫度偏差、沒有濕度（VaporMassFraction 恆 0 -> Reng = Rdry）、沒有風；
這些旋鈕（TemperatureBias、TemperatureDeltaGradient、SLpressure 改設）一律固定為標準值，未移植。
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from . import num

Tensor = torch.Tensor
F64 = torch.float64

# ---- 常數（FGJSBBase.h / FGAtmosphere.h / FGStandardAtmosphere.h）-----------------
FTTOM = 0.3048  # FGJSBBase.h:301
KGTOSLUG = 0.06852168  # FGJSBBase.h:317
SHRATIO = 1.4  # FGAtmosphere.h:218
STD_SL_T = 518.67  # FGAtmosphere.h:215
STD_SL_P = 2116.228  # FGAtmosphere.h:216
SUTHERLAND = 198.72  # FGAtmosphere.h:234
VISC_BETA = 2.269690e-08  # FGAtmosphere.h:235
PSFTOPA = 47.88  # FGJSBBase.h:300
RSTAR = 8.31432 * KGTOSLUG / ((FTTOM * FTTOM) * 1.8)  # FGAtmosphere.h:288（KelvinToRankine(x)=x*1.8）
MAIR = 28.9645 * KGTOSLUG / 1000.0  # FGAtmosphere.h:290
G0 = 9.80665 / FTTOM  # FGAtmosphere.h:296
RDRY = RSTAR / MAIR  # FGStandardAtmosphere.h:370（= Reng0）
EARTH_RADIUS = 6356766.0 / FTTOM  # FGStandardAtmosphere.h:361
VP_A = 611.2 / PSFTOPA  # 飽和蒸氣壓 a（psf）
VP_B = 17.62
VP_C = 243.12
MIN_PRESSURE = 1e-15 * 0.0208854342  # ConvertToPSF(1e-15, ePascals)
MIN_TEMPERATURE = 1.0 * 1.8  # KelvinToRankine(1.0)

# StdAtmosTemperatureTable（FGStandardAtmosphere.cpp:90-98；位勢高度 ft, 溫度 R）
_STD_T_TABLE = [
    (0.0000, 518.67),
    (36089.2388, 389.97),
    (65616.7979, 389.97),
    (104986.8766, 411.57),
    (154199.4751, 487.17),
    (167322.8346, 487.17),
    (232939.6325, 386.37),
    (278385.8268, 336.5028),
    (298556.4304, 336.5028),
]
_ALT = [r[0] for r in _STD_T_TABLE]
_TEMP = [r[1] for r in _STD_T_TABLE]
_NROW = len(_STD_T_TABLE)
# CalculateLapseRates（行 460-473，TemperatureDeltaGradient=0）
_LAPSE = [(_TEMP[i + 1] - _TEMP[i]) / (_ALT[i + 1] - _ALT[i]) - 0.0 for i in range(_NROW - 1)]


def _pressure_breakpoints(slp: float) -> list:
    """CalculatePressureBreakpoints（行 477-498），TemperatureBias=0、DeltaGradient=0。"""
    pb = [0.0] * _NROW
    pb[0] = slp
    for b in range(_NROW - 1):
        base_t = _TEMP[b]
        dh = _ALT[b + 1] - _ALT[b]
        tmb = base_t + 0.0 + (_ALT[-1] - _ALT[b]) * 0.0
        lmb = _LAPSE[b]
        if lmb != 0.0:
            pb[b + 1] = pb[b] * math.pow(tmb / (tmb + lmb * dh), G0 / (RDRY * lmb))
        else:
            pb[b + 1] = pb[b] * math.exp(-G0 * dh / (RDRY * tmb))
    return pb


_PBP = _pressure_breakpoints(STD_SL_P)
# CalculateStdDensityBreakpoints（行 523-528）
_DBP = [_PBP[i] / (RDRY * _TEMP[i]) for i in range(_NROW)]
STD_SL_DENSITY_ATM = STD_SL_P / (RDRY * _TEMP[0])  # StdSLdensity（FGStandardAtmosphere.cpp:137）
# FGAtmosphere::StdDaySLsoundspeed（FGAtmosphere.cpp:59）：sqrt(SHRatio*Reng0*518.67)
STD_DAY_SL_SOUNDSPEED = math.sqrt(SHRATIO * RDRY * STD_SL_T)
STD_DAY_SL_DENSITY = STD_SL_P / (RDRY * STD_SL_T)  # FGAtmosphere.h:307
SL_SOUNDSPEED = math.sqrt(SHRATIO * RDRY * _TEMP[0])  # FGStandardAtmosphere.cpp:140


def geopotential_altitude(h: Tensor) -> Tensor:
    return (h * EARTH_RADIUS) / (EARTH_RADIUS + h)  # FGAtmosphere.h:319


def geometric_altitude(gp):
    return (gp * EARTH_RADIUS) / (EARTH_RADIUS - gp)  # FGAtmosphere.h:322


class _Consts:
    """依 device 快取的常數張量。"""

    def __init__(self, device, dtype=None):
        dtype = F64 if dtype is None else dtype
        mk = lambda v: torch.tensor(v, dtype=dtype, device=device)
        self.alt = mk(_ALT)
        self.temp = mk(_TEMP)
        self.lapse = mk(_LAPSE)
        self.pbp = mk(_PBP)
        self.dbp = mk(_DBP)
        # 每層底部（b = 0..7）以幾何高度往返後再取溫度（GetPressure 內 GetTemperature(GeometricAltitude(BaseAlt))）
        base_gp = geopotential_altitude(geometric_altitude(self.alt[:_NROW - 1]))
        self.tmb = self._temp_from_gp(base_gp)

    def _temp_from_gp(self, gp: Tensor) -> Tensor:
        """GetTemperature 在 DeltaGradient=Bias=0 下：gp>=0 查表（夾住），gp<0 線性外推。"""
        n = _NROW
        r = torch.searchsorted(self.alt, gp.contiguous(), right=False).clamp(1, n - 1)
        x0 = self.alt[r - 1]
        span = self.alt[r] - x0
        factor = (gp - x0) / span
        y0 = self.temp[r - 1]
        mid = factor * (self.temp[r] - y0) + y0
        t = torch.where(gp <= self.alt[0], self.temp[0].expand_as(mid), mid)
        t = torch.where(gp >= self.alt[n - 1], self.temp[n - 1].expand_as(mid), t)
        # gp < 0：StdAtmosTemperatureTable.GetValue(0.0) + GeoPotAlt*LapseRates[0]
        t = torch.where(gp < 0.0, self.temp[0] + gp * self.lapse[0], t)
        # 後續 `T -= Delta*gp; T += Bias; T += Delta*Fadeout` 在 Delta=Bias=0 時為 +/-0，逐位元不變
        return t


_CACHE: Dict[str, _Consts] = {}


def _consts(device, dtype=None) -> _Consts:
    key = (str(device), str(dtype))
    if key not in _CACHE:
        _CACHE[key] = _Consts(device, dtype)
    return _CACHE[key]


def atmosphere(h: Tensor) -> Dict[str, Tensor]:
    """h：幾何高度 ft（= position/h-sl-ft，張量 (B,) float64）。

    回傳（鍵 = JSBSim property 名；皆 (B,)）：
      atmosphere/T-R, P-psf, rho-slugs_ft3, a-fps, theta, delta, sigma, a-ratio,
      pressure-altitude, density-altitude, saturated-vapor-pressure-psf,
      kinematic-viscosity（無 property，供 Auxiliary 的 Re 使用）、viscosity
    以及與高度無關的常數：T-sl-R、rho-sl-slugs_ft3、a-sl-fps、P-sl-psf（純量張量）。
    """
    C = _consts(h.device, h.dtype)
    gp = geopotential_altitude(h)

    # --- GetPressure：層索引 b = 表中 index 1..7 內 alt <= gp 的個數 ---
    b = torch.searchsorted(C.alt[1:_NROW - 1].contiguous(), gp.contiguous(), right=True)  # 0..7
    base_alt = C.alt[b]
    tmb = C.tmb[b]
    dh = gp - base_alt
    lmb = C.lapse[b]
    nz = lmb != 0.0
    lsafe = torch.where(nz, lmb, torch.ones_like(lmb))
    p_poly = C.pbp[b] * num.pow(tmb / (tmb + lsafe * dh), num.sdiv(G0, RDRY * lsafe))
    p_iso = C.pbp[b] * num.exp(-G0 * dh / (RDRY * tmb))
    p = torch.where(nz, p_poly, p_iso)

    t = C._temp_from_gp(gp)
    # FGAtmosphere::Calculate：ValidateTemperature / ValidatePressure
    t = torch.clamp(t, min=MIN_TEMPERATURE)
    p = torch.clamp(p, min=MIN_PRESSURE)
    reng = RDRY  # VaporMassFraction = 0 -> Reng = (0*Rwater + Rdry)/(1+0) = Rdry（逐位元）
    rho = p / (reng * t)
    a = num.sqrt(SHRATIO * reng * t)

    # --- CalculatePressureAltitude（行 563-591）---
    bp = (p.unsqueeze(-1) < C.pbp[1:_NROW - 1]).sum(-1)  # 0..7
    tm, hb, lm, pb = C.temp[bp], C.alt[bp], C.lapse[bp], C.pbp[bp]
    nzp = lm != 0.0
    lms = torch.where(nzp, lm, torch.ones_like(lm))
    alt_a = hb + (tm / lms) * (num.pow(p / pb, -RDRY * lms / G0) - 1.0)
    alt_b = hb + (-RDRY * tm / G0) * num.log(p / pb)
    pressure_alt = geometric_altitude(torch.where(nzp, alt_a, alt_b))

    # --- CalculateDensityAltitude（行 532-559）---
    bd = (rho.unsqueeze(-1) < C.dbp[1:_NROW - 1]).sum(-1)
    tm, hb, lm, pbd = C.temp[bd], C.alt[bd], C.lapse[bd], C.dbp[bd]
    nzd = lm != 0.0
    lms = torch.where(nzd, lm, torch.ones_like(lm))
    dalt_a = hb + (tm / lms) * (num.pow(rho / pbd, -1.0 / (1.0 + num.sdiv(G0, RDRY * lms))) - 1.0)
    dalt_b = hb + (-RDRY * tm / G0) * num.log(rho / pbd)
    density_alt = geometric_altitude(torch.where(nzd, dalt_a, dalt_b))

    visc = VISC_BETA * num.pow(t, 1.5) / (SUTHERLAND + t)
    kvisc = visc / rho
    tc = (t - 491.67) / 1.8
    svp = VP_A * num.exp(VP_B * tc / (VP_C + tc))

    one = torch.ones((), dtype=h.dtype, device=h.device)
    sl_t, sl_p, sl_rho = _TEMP[0], STD_SL_P, STD_SL_DENSITY_ATM
    return {
        "atmosphere/T-R": t,
        "atmosphere/P-psf": p,
        "atmosphere/rho-slugs_ft3": rho,
        "atmosphere/a-fps": a,
        "atmosphere/theta": t / sl_t,
        "atmosphere/delta": p / sl_p,
        "atmosphere/sigma": rho / sl_rho,
        "atmosphere/a-ratio": a / SL_SOUNDSPEED,
        "atmosphere/pressure-altitude": pressure_alt,
        "atmosphere/density-altitude": density_alt,
        "atmosphere/saturated-vapor-pressure-psf": svp,
        "atmosphere/kinematic-viscosity": kvisc,
        "atmosphere/viscosity": visc,
        "atmosphere/T-sl-R": one * sl_t,
        "atmosphere/rho-sl-slugs_ft3": one * sl_rho,
        "atmosphere/a-sl-fps": one * SL_SOUNDSPEED,
        "atmosphere/P-sl-psf": one * sl_p,
    }
