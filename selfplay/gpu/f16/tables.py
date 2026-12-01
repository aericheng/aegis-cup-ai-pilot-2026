"""FGTable 查表與 FGFunction（f16 氣動用到的子集）的 PyTorch 批次版。

移植自 JSBSim 1.3.1（LGPL 2.1）：
  src/math/FGTable.cpp   -- 建構（InferLeafDimension / AppendNumericData）與
                            GetValue(double)（1D，行 598-622）、
                            GetValue(double, double)（2D，行 626-655）
  src/math/FGFunction.cpp -- Load()（行 315-）：property / value / pi / table /
                            product / sum / difference / quotient / abs ...
                            product 為 temp=1.0; temp*=p->GetValue()（行 384-392）

全部 float64、第一維為批次；表與係數在執行時從 f16.xml 解析，不抄進原始碼。

邊界行為（以原始碼為準，已與 CPU 對拍）：
  1D：key <= 第一個斷點 → 回傳第一個 y；key >= 最後一個斷點 → 回傳最後一個 y（夾住不外推）。
      內部：找第一個 x[r] >= key 的 r，factor = (key-x[r-1])/(x[r]-x[r-1])，
      值 = factor*(y[r]-y[r-1]) + y[r-1]（與 C++ 同一運算式）。
  2D：沒有提早返回；欄、列各自找第一個斷點 >= key（夾在 [第 2 個, 最後一個]），
      factor 以 Constrain(0, ., 1) 夾住，故同樣不外推。
      值 = cF*(col2temp-col1temp)+col1temp，col?temp = rF*D[r][c?]+(1-rF)*D[r-1][c?]。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import torch

Tensor = torch.Tensor
F64 = torch.float64


def f16_xml_path() -> Path:
    import jsbsim

    return Path(jsbsim.get_default_root_dir()) / "aircraft" / "f16" / "f16.xml"


def _numbers(text: str) -> List[List[float]]:
    """tableData 文字 -> 每行一串 float（略過空行）。"""
    rows = []
    for line in text.strip().splitlines():
        parts = line.split()
        if parts:
            rows.append([float(x) for x in parts])
    return rows


class Table:
    """FGTable 的批次版（1D 與 2D；3D 以上 f16 沒有，未實作）。"""

    def __init__(self, el: ET.Element, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = F64):
        self.name = el.get("name")
        # independentVar：lookup 屬性空白或 row -> 0，column -> 1
        self.lookup: Dict[int, str] = {}
        for iv in el.findall("independentVar"):
            axis = {"": 0, "row": 0, "axis1": 0, "column": 1, "axis2": 1}[iv.get("lookup") or ""]
            self.lookup[axis] = iv.text.strip()
        rows = _numbers(el.find("tableData").text)
        # InferLeafDimension：第二行欄數 == 第一行欄數 + 1 -> 2D
        if len(rows) >= 2 and len(rows[1]) == len(rows[0]) + 1:
            self.ndim = 2
            self.col_bp = torch.tensor(rows[0], dtype=dtype, device=device)
            self.row_bp = torch.tensor([r[0] for r in rows[1:]], dtype=dtype, device=device)
            self.data = torch.tensor([r[1:] for r in rows[1:]], dtype=dtype, device=device)
        else:
            self.ndim = 1
            self.row_bp = torch.tensor([r[0] for r in rows], dtype=dtype, device=device)
            self.y = torch.tensor([r[1] for r in rows], dtype=dtype, device=device)
        self.input_names = [self.lookup[i] for i in range(self.ndim)]

    # ---- 1D ----
    def _lookup1d(self, key: Tensor, x: Tensor, y: Tensor) -> Tensor:
        n = x.numel()
        r = torch.searchsorted(x, key.contiguous(), right=False)  # 第一個 x[r] >= key
        r_in = r.clamp(1, n - 1)  # 內部區間的上端索引
        x0 = x[r_in - 1]
        span = x[r_in] - x0
        factor = (key - x0) / span
        y0 = y[r_in - 1]
        mid = factor * (y[r_in] - y0) + y0
        out = torch.where(key <= x[0], y[0].expand_as(mid), mid)
        out = torch.where(key >= x[n - 1], y[n - 1].expand_as(mid), out)
        return out

    # ---- 2D ----
    def _lookup2d(self, row_key: Tensor, col_key: Tensor) -> Tensor:
        cb, rb, D = self.col_bp, self.row_bp, self.data
        nC, nR = cb.numel(), rb.numel()
        if nC == 1:
            return self._lookup1d(row_key, rb, D[:, 0])
        c = torch.searchsorted(cb, col_key.contiguous(), right=False).clamp(1, nC - 1)
        x0 = cb[c - 1]
        cF = ((col_key - x0) / (cb[c] - x0)).clamp(0.0, 1.0)
        if nR == 1:
            y0 = D[0, c - 1]
            return cF * (D[0, c] - y0) + y0
        r = torch.searchsorted(rb, row_key.contiguous(), right=False).clamp(1, nR - 1)
        x0 = rb[r - 1]
        rF = ((row_key - x0) / (rb[r] - x0)).clamp(0.0, 1.0)
        col1 = rF * D[r, c - 1] + (1.0 - rF) * D[r - 1, c - 1]
        col2 = rF * D[r, c] + (1.0 - rF) * D[r - 1, c]
        return cF * (col2 - col1) + col1

    def value(self, *keys: Tensor) -> Tensor:
        if self.ndim == 1:
            return self._lookup1d(keys[0], self.row_bp, self.y)
        return self._lookup2d(keys[0], keys[1])

    def __call__(self, env: Dict[str, Tensor]) -> Tensor:
        return self.value(*[env[n] for n in self.input_names])


# ---------------------------------------------------------------------------
# FGFunction 子集
# ---------------------------------------------------------------------------
Node = Callable[[Dict[str, Tensor]], Tensor]


class Function:
    """一個 <function name=...>：樹狀運算，env 為 {property 名: (B,) 張量}。

    支援的運算（f16 氣動實際用到：product、property、value、table；
    其餘為順手補上、f16 氣動未用到，未對拍）：
      property/p, value/v, pi, table/t, product, sum, difference, quotient, abs
    """

    def __init__(self, el: ET.Element, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = F64):
        self.name = el.get("name")
        self.description = (el.findtext("description") or "").strip()
        kids = [c for c in el if c.tag != "description"]
        if len(kids) != 1:
            raise ValueError(f"function {self.name}: expected 1 child, got {len(kids)}")
        self.root = self._build(kids[0], device, dtype)
        self.used_ops = set()
        self._collect(kids[0])

    def _collect(self, el: ET.Element) -> None:
        self.used_ops.add(el.tag)
        for c in el:
            if c.tag != "description":
                self._collect(c)

    @staticmethod
    def _build(el: ET.Element, device, dtype=F64) -> Node:
        # 常數在建構時建好（0 維張量），求值時不再每次 torch.tensor()（CUDA 上會是 host->device 複製）
        tag = el.tag
        if tag in ("property", "p"):
            name = el.text.strip()
            return lambda env, name=name: env[name]
        if tag in ("value", "v"):
            v = torch.tensor(float(el.text.strip()), dtype=dtype, device=device)
            return lambda env, v=v: v
        if tag == "pi":
            pi_t = torch.tensor(math.pi, dtype=dtype, device=device)
            return lambda env: pi_t
        if tag in ("table", "t"):
            tbl = Table(el, device, dtype)
            return lambda env, tbl=tbl: tbl(env)
        kids = [Function._build(c, device, dtype) for c in el if c.tag != "description"]
        one_t = torch.tensor(1.0, dtype=dtype, device=device)
        zero_t = torch.tensor(0.0, dtype=dtype, device=device)
        if tag == "product":
            def f(env, kids=kids):
                temp = one_t
                for k in kids:
                    temp = temp * k(env)  # 與 C++ 相同的由左到右累乘
                return temp
            return f
        if tag == "sum":
            def f(env, kids=kids):
                temp = zero_t
                for k in kids:
                    temp = temp + k(env)
                return temp
            return f
        if tag == "difference":
            def f(env, kids=kids):
                temp = kids[0](env)
                for k in kids[1:]:
                    temp = temp - k(env)
                return temp
            return f
        if tag == "quotient":
            def f(env, kids=kids):
                y = kids[1](env)
                x = kids[0](env)
                return torch.where(y != 0.0, x / torch.where(y != 0.0, y, torch.ones_like(y)),
                                   torch.full_like(x, float("inf")))
            return f
        if tag == "abs":
            return lambda env, kids=kids: torch.abs(kids[0](env))
        raise NotImplementedError(f"FGFunction op <{tag}> not ported")

    def __call__(self, env: Dict[str, Tensor]) -> Tensor:
        return self.root(env)
