# -*- coding: utf-8 -*-
"""6f 第 19.1 節：讓 selfplay/diag6/trace.py 接受 korea_gylee46k_rg（黑盒對打，不讀其程式與權重）。

trace.py 把 46k 寫死為封存量尺而拒絕。使用者 2026-11-25 同意解封 46k；本檔不改 trace.py，只在本行程內把
它從 SEALED 移到 KOREA 再呼叫 trace.main()。只給 selfplay/gpu/exam_46k.py 使用（46k 只當考卷，不當訓練對手）。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import selfplay.diag6.trace as T  # noqa: E402

T.SEALED = ()
T.KOREA = tuple(T.KOREA) + ("korea_gylee46k_rg",)

if __name__ == "__main__":
    sys.exit(T.main())
