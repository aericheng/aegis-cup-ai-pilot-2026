# -*- coding: utf-8 -*-
"""6f 第 26 節：讓 selfplay/diag6/trace.py 能用種子編號 1000–1999。

trace.py 的種子是 SeedSequence(0).spawn(SEED_K)[start:start+n]，SEED_K 寫死 1000；編號 0–999 在本路線已全部用過。
子種子只取決於自己的編號，所以把 SEED_K 改成 2000 之後，編號 0–999 的種子值不變，1000–1999 是新的。
本檔不改 trace.py，只在本行程內改 SEED_K 再呼叫 trace.main()。results.json 會記下 seed_k = 2000。
"""
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import selfplay.diag6.trace as T  # noqa: E402

T.SEED_K = 2000

if __name__ == "__main__":
    sys.exit(T.main())
