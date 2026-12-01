"""質量常數：重量、質心、慣量張量（純函式，float64，批次）。

移植自 JSBSim 1.3.1（LGPL 2.1）：
  src/models/FGMassBalance.cpp  -- Run()（行 182-263）、ReadInertiaMatrix（行 101-129）、
      StructuralToBody（行 363-392）、GetPointMassMoment/CalculatePMInertias
  src/models/FGMassBalance.h    -- GetPointmassInertia（行 161-173）、GetIxx...GetIyz 的符號（行 229-234）
  src/models/FGPropulsion.cpp   -- GetTanksWeight / GetTanksMoment / CalculateTankInertias（行 579-616）
  src/models/propulsion/FGTank.cpp -- GetXYZ（行 266-276）、CalculateInertias（行 379-429；f16 油箱沒有
      radius，Ixx=Iyy=Izz=0）
  FGFDMExec.cpp:556-564 -- MassBalance 的輸入來源（TanksWeight/TanksMoment/TankInertia 皆在
      MassBalance::Run 之前、由 Propulsion 以「當下油箱量」算出）

數值全部從 f16.xml 解析（mass_balance、propulsion 的 tank）。

重要：第 0 列與第 1 列起慣量不同的原因（已用 jsbsim 小實驗確認）
  `in.TankInertia` 在 LoadInputs 時（MassBalance::Run 之前）就用「上一次 Run 算出的 vXYZcg」算好
  （GetPointmassInertia 內的 StructuralToBody 讀的是 MassBalance 成員 vXYZcg），而 Run() 內其他慣量項
  （空重、pointmass）用的是「剛算出的新 cg」。所以油箱慣量那一項用的是「過期一步的 cg」。
    * HostPlant 建構時：run_ic() 以 XML 預設油量（1500/1500/0/0 lb）跑過一次 MassBalance，
      cg = (-191.8917, 0, -3.5744)；接著寫滿四個油箱、第一次 run()：油箱慣量用「滿油量 + 過期的預設油量 cg」
      -> 第 0 列（iyy 58241.07、ixz -925.02）。
    * 第 1 步起：上一步 Run 已把 cg 更新為滿油量的 cg（-186.1988, 0, -4.6956），此後恆定 -> 慣量恆定
      （iyy 57774.21、ixz -972.53）。
  整機接線：初始狀態（第 0 列）本身不需要慣量；第 1 步（第一次 step）起請一律用「穩態」組
  （`stale_cg=None` 或傳入滿油量 cg），第 0 列那組只用於重現第 0 列的 `inertia/*` 讀數。
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Union

import torch

from .tables import f16_xml_path

Tensor = torch.Tensor
F64 = torch.float64

SLUGTOLB = 32.174049  # FGJSBBase.h:314
LBTOSLUG = 1.0 / SLUGTOLB  # FGJSBBase.h:315
INCHTOFT = 1.0 / 12.0  # FGJSBBase.h:304


def _triplet(el: ET.Element, unit_in_to_in: bool = True) -> List[float]:
    # location 皆為 unit="IN"（f16.xml），FindElementTripletConvertTo("IN") 不換算
    assert el.get("unit") == "IN", el.attrib
    return [float(el.findtext(k)) for k in ("x", "y", "z")]


class MassModel:
    def __init__(self, device: Union[str, torch.device] = "cpu"):
        self.device = torch.device(device)
        root = ET.parse(f16_xml_path()).getroot()
        mb = root.find("mass_balance")
        f = lambda tag: float(mb.findtext(tag))
        for tag in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"):
            assert mb.find(tag).get("unit") == "SLUG*FT2"
        assert mb.find("emptywt").get("unit") == "LBS"
        bixx, biyy, bizz, bixy, bixz, biyz = (f(t) for t in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
        negated = mb.get("negated_crossproduct_inertia")
        if negated == "false":  # ReadInertiaMatrix
            base = [[bixx, bixy, -bixz], [bixy, biyy, biyz], [-bixz, biyz, bizz]]
        else:
            base = [[bixx, -bixy, bixz], [-bixy, biyy, -biyz], [bixz, -biyz, bizz]]
        mk = lambda v: torch.tensor(v, dtype=F64, device=self.device)
        self.baseJ = mk(base)
        self.empty_weight = f("emptywt")
        cg_el = [e for e in mb.findall("location") if e.get("name") == "CG"][0]
        self.base_cg = mk(_triplet(cg_el))
        # pointmass（f16 只有 Pilot；沒有 <form>，MoI 由 ReadInertiaMatrix 讀到 0）
        self.pm_weight: List[float] = []
        self.pm_loc: List[Tensor] = []
        for pm in mb.findall("pointmass"):
            assert pm.find("weight").get("unit") == "LBS"
            self.pm_weight.append(float(pm.findtext("weight")))
            self.pm_loc.append(mk(_triplet(pm.find("location"))))
            assert pm.find("form") is None and all(pm.find(t) is None for t in ("ixx", "iyy", "izz"))
        # 油箱
        prop = root.find("propulsion")
        self.tank_loc: List[Tensor] = []
        self.tank_cap: List[float] = []
        self.tank_default: List[float] = []
        for tk in prop.findall("tank"):
            assert tk.find("capacity").get("unit") == "LBS" and tk.find("contents").get("unit") == "LBS"
            assert tk.find("radius") is None and tk.find("drain_location") is None  # 油箱自身慣量 0、GetXYZ 恆為 location
            self.tank_loc.append(mk(_triplet(tk.find("location"))))
            self.tank_cap.append(float(tk.findtext("capacity")))
            self.tank_default.append(float(tk.findtext("contents")))
        self.n_tanks = len(self.tank_loc)
        # 眼點／VRP／AERORP（metrics）
        met = root.find("metrics")
        locs = {e.get("name"): _triplet(e) for e in met.findall("location")}
        self.aerorp = mk(locs["AERORP"])
        self.eyepoint = mk(locs["EYEPOINT"])
        self.vrp = mk(locs["VRP"])

    # --- helpers --------------------------------------------------------------
    @staticmethod
    def structural_to_body(r: Tensor, cg: Tensor) -> Tensor:
        """FGMassBalance::StructuralToBody（行 389-391）。r 為 (3,) 或 (B,3)，cg (B,3)，回傳 (B,3) ft。"""
        return torch.stack(
            [INCHTOFT * (cg[..., 0] - r[..., 0]), INCHTOFT * (r[..., 1] - cg[..., 1]), INCHTOFT * (cg[..., 2] - r[..., 2])],
            dim=-1,
        )

    def pointmass_inertia(self, mass_sl: Union[float, Tensor], r: Tensor, cg: Tensor) -> Tensor:
        """FGMassBalance::GetPointmassInertia（.h:161-173）-> (B,3,3)。"""
        v = self.structural_to_body(r, cg)
        if isinstance(mass_sl, Tensor) and mass_sl.dim() >= 1:
            mass_sl = mass_sl.unsqueeze(-1)
        sv = mass_sl * v
        xx = sv[..., 0] * v[..., 0]
        yy = sv[..., 1] * v[..., 1]
        zz = sv[..., 2] * v[..., 2]
        xy = -sv[..., 0] * v[..., 1]
        xz = -sv[..., 0] * v[..., 2]
        yz = -sv[..., 1] * v[..., 2]
        row0 = torch.stack([yy + zz, xy, xz], dim=-1)
        row1 = torch.stack([xy, xx + zz, yz], dim=-1)
        row2 = torch.stack([xz, yz, xx + yy], dim=-1)
        return torch.stack([row0, row1, row2], dim=-2)

    def _weight_cg(self, tank_lbs: Tensor):
        """Weight、vXYZcg（FGMassBalance::Run 行 197-207）。tank_lbs (B,n)。"""
        B = tank_lbs.shape[0]
        tw = torch.zeros(B, dtype=F64, device=self.device)
        for i in range(self.n_tanks):  # GetTanksWeight：由左到右累加
            tw = tw + tank_lbs[:, i]
        pmw = 0.0
        for w in self.pm_weight:
            pmw = pmw + w
        weight = self.empty_weight + tw + pmw + 0.0 * SLUGTOLB  # + in.GasMass*slugtolb(=0) + ChildFDMWeight(=0)
        pm_moment = torch.zeros(3, dtype=F64, device=self.device)
        for w, loc in zip(self.pm_weight, self.pm_loc):
            pm_moment = pm_moment + w * loc
        tank_moment = torch.zeros(B, 3, dtype=F64, device=self.device)
        for i in range(self.n_tanks):  # GetXYZ()*contents，GetXYZ()=drain+(c/cap)*(loc-drain)=loc
            tank_moment = tank_moment + self.tank_loc[i] * tank_lbs[:, i : i + 1]
        # FGColumnVector3::operator/(double) 是「乘以 1/scalar」（FGColumnVector3.cpp:84-87），不是逐元素除法；
        # 兩者差 1 ulp，經 RPBody 乘上 1.3e5 lb 的力會在俯仰力矩（兩項 ~3e4 相消）造成 3e-10 級差異。
        cg = (self.empty_weight * self.base_cg + pm_moment + tank_moment + 0.0) * (1.0 / weight.unsqueeze(-1))
        return tw, weight, cg

    # --- 主函式 ---------------------------------------------------------------
    def compute(self, tank_lbs: Optional[Tensor] = None, stale_cg: Optional[Tensor] = None, batch: int = 1) -> Dict[str, Tensor]:
        """tank_lbs：(B,4) 油箱量 lb（host_full 為 3486/3486/2991/2991）；None -> 滿油量，批次 `batch`。
        stale_cg：油箱慣量那一項所用的「上一次 Run 的 cg」(B,3) 或 (3,)；None -> 取本次新算的 cg
        （= 第 1 步起的穩態，因為 host_full 每步寫滿油、cg 不再改變）。

        回傳：weight-lbs、mass-slugs、cg（structural, in, (B,3)）、J (B,3,3) = mJ、Jinv (B,3,3)，
        以及 property 名鍵：inertia/mass-slugs、weight-lbs、empty-weight-lbs、cg-x/y/z-in、
        ixx/iyy/izz/ixy/ixz/iyz-slugs_ft2（符號依 FGMassBalance.h:229-234：ixy=-J12、ixz=+J13、iyz=-J23）。
        另有 body 軸中的 AERORP / EYEPOINT / VRP 位置（StructuralToBody，ft）：rp_body、eyept_body、vrp_body。
        """
        if tank_lbs is None:
            tank_lbs = torch.tensor(self.tank_cap, dtype=F64, device=self.device).expand(batch, -1).clone()
        tank_lbs = tank_lbs.to(self.device, F64)
        tw, weight, cg = self._weight_cg(tank_lbs)
        mass = LBTOSLUG * weight
        if stale_cg is None:
            stale = cg
        else:
            stale = stale_cg.to(self.device, F64).expand_as(cg)

        # FGPropulsion::CalculateTankInertias：用「過期」cg（FGFDMExec.cpp:562 先於 MassBalance::Run 呼叫）
        tankJ = torch.zeros_like(self.pointmass_inertia(1.0, self.tank_loc[0], cg))
        for i in range(self.n_tanks):
            tankJ = tankJ + self.pointmass_inertia(LBTOSLUG * tank_lbs[:, i], self.tank_loc[i], stale)
            # tankJ(k,k) += tank->GetIxx/Iyy/Izz()  (=0，f16 油箱沒有 radius)
        # MassBalance::Run（行 223-230）
        mJ = self.baseJ.expand_as(tankJ)
        mJ = mJ + self.pointmass_inertia(LBTOSLUG * self.empty_weight, self.base_cg, cg)
        pmJ = torch.zeros_like(mJ)
        for w, loc in zip(self.pm_weight, self.pm_loc):
            pmJ = pmJ + self.pointmass_inertia(LBTOSLUG * w, loc, cg)  # + pm->GetPointMassInertia() = 0
        mJ = mJ + pmJ
        mJ = mJ + tankJ
        # + in.GasInertia (0)

        Ixx, Iyy, Izz = mJ[..., 0, 0], mJ[..., 1, 1], mJ[..., 2, 2]
        Ixy, Ixz, Iyz = -mJ[..., 0, 1], -mJ[..., 0, 2], -mJ[..., 1, 2]
        k1 = Iyy * Izz - Iyz * Iyz
        k2 = Iyz * Ixz + Ixy * Izz
        k3 = Ixy * Iyz + Iyy * Ixz
        denom = 1.0 / (Ixx * k1 - Ixy * k2 - Ixz * k3)
        k1 = k1 * denom
        k2 = k2 * denom
        k3 = k3 * denom
        k4 = (Izz * Ixx - Ixz * Ixz) * denom
        k5 = (Ixy * Ixz + Iyz * Ixx) * denom
        k6 = (Ixx * Iyy - Ixy * Ixy) * denom
        Jinv = torch.stack(
            [torch.stack([k1, k2, k3], -1), torch.stack([k2, k4, k5], -1), torch.stack([k3, k5, k6], -1)], -2
        )
        out = {
            "weight": weight,
            "mass": mass,
            "cg": cg,
            "J": mJ,
            "Jinv": Jinv,
            "inertia/mass-slugs": mass,
            "inertia/weight-lbs": weight,
            "inertia/empty-weight-lbs": torch.full_like(weight, self.empty_weight),
            "inertia/cg-x-in": cg[:, 0],
            "inertia/cg-y-in": cg[:, 1],
            "inertia/cg-z-in": cg[:, 2],
            "inertia/ixx-slugs_ft2": mJ[:, 0, 0],
            "inertia/iyy-slugs_ft2": mJ[:, 1, 1],
            "inertia/izz-slugs_ft2": mJ[:, 2, 2],
            "inertia/ixy-slugs_ft2": -mJ[:, 0, 1],
            "inertia/ixz-slugs_ft2": mJ[:, 0, 2],
            "inertia/iyz-slugs_ft2": -mJ[:, 1, 2],
            "rp_body": self.structural_to_body(self.aerorp, cg),
            "eyept_body": self.structural_to_body(self.eyepoint, cg),
            "vrp_body": self.structural_to_body(self.vrp, cg),
        }
        return out

    def initial_stale_cg(self, batch: int = 1) -> Tensor:
        """run_ic() 之後、第一次 run() 之前 MassBalance 的 cg：以 XML 預設油量（1500/1500/0/0）算出。"""
        t = torch.tensor(self.tank_default, dtype=F64, device=self.device).expand(batch, -1).clone()
        return self._weight_cg(t)[2]
