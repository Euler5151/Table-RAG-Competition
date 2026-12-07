# -*- coding: utf-8 -*-
"""P2 OCR-结构交叉校验（spec 8.6）。

VLM 一次性出「文字 + 结构」时，「字对格错」「看错字」无法被自身发现。
qwen-vl-ocr 是独立的 OCR 链路，只出纯文本、不出结构，两条链路互为旁证。

交叉方式（与 EV-4 文本层交叉同构，但证据源换成云端 OCR）：
  1. 结构侧：从本次取回的行上提取全部数值 token；
  2. OCR 侧：从 qwen-vl-ocr 输出的整页纯文本提取全部数值 token；
  3. 只算「结构侧数值有多少能在 OCR 文本里找到」这一向的召回率。
     OCR 覆盖整页，正文数字必然多出，反方向（OCR 有而结构无）会被正文
     严重污染，只作为修复线索记录，不参与一致性判定。
  recall 低于 1 - mismatch_ratio 即判定不一致，并把结构里存在、OCR 里
  看不到的 token 对应的单元格作为可疑 Cell 输出，交 P3 裁剪放大重识别。

设计纪律：
  - 不做兜底：两侧任一侧数值不足即跳过并记录原因，不伪造一致；
  - 只标记不下结论：本模块不修改任何单元格文本，覆盖权在 P3；
  - 判定只看召回率，避免用「OCR 一定更全」的假设反向改坏结构。
"""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional, Tuple

# 合法千分位分隔符：逗号后必须紧跟恰好三位数字，避免把 4,0 这类中文小数点
# 误当成 40。先抹掉千分位再匹配数字，可同时处理 1,472 与 1 472 两种写法。
_THOUSANDS = re.compile(r"(?<=\d)[,，](?=\d{3}(?!\d))")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class OcrCrosscheckOptions:
    """交叉校验开关与阈值，全部来自 config.yaml 的 ocr_crosscheck 段。"""

    enabled: bool
    max_tokens: int
    min_tokens: int
    mismatch_ratio: float


@dataclass
class CrosscheckResult:
    """一次交叉校验的结论。checked=False 时 skipped 说明跳过原因。"""

    checked: bool
    skipped: str = ""
    structure_tokens: int = 0
    ocr_tokens: int = 0
    matched: int = 0
    recall: Optional[float] = None
    consistent: bool = False
    missing_in_ocr: Tuple[str, ...] = ()
    extra_in_ocr: Tuple[str, ...] = ()
    suspicious_cells: Tuple[dict, ...] = ()
    rows: Tuple[int, ...] = ()

    def to_dict(self):
        return {
            "checked": self.checked,
            "skipped": self.skipped,
            "structure_tokens": self.structure_tokens,
            "ocr_tokens": self.ocr_tokens,
            "matched": self.matched,
            "recall": self.recall,
            "consistent": self.consistent,
            "missing_in_ocr": list(self.missing_in_ocr),
            "extra_in_ocr": list(self.extra_in_ocr),
            "suspicious_cells": [dict(item) for item in self.suspicious_cells],
            "rows": list(self.rows),
        }


def numeric_tokens(text):
    """提取数值 token 集合，按 Decimal 归一去掉尾随零。

    1,472 与 1472 视为同一 token；1234.50 与 1234.5 视为同一 token。
    解析失败的片段直接丢弃，不猜测数值。
    """
    tokens = set()
    if not text:
        return tokens
    cleaned = _THOUSANDS.sub("", str(text))
    for match in _NUMBER.finditer(cleaned):
        try:
            value = Decimal(match.group(0))
        except InvalidOperation:
            continue
        tokens.add("{:f}".format(value.normalize()))
    return tokens


def cells_in_scope(record, rows, cols=None):
    """取与给定行集合相交的单元格；合并单元格按覆盖区域判定。"""
    wanted_rows = set(rows)
    wanted_cols = set(cols) if cols else None
    selected = []
    for cell in record.cells:
        positions = cell.covered_positions()
        if not any(r in wanted_rows for r, _ in positions):
            continue
        if wanted_cols is not None and not any(
                c in wanted_cols for _, c in positions):
            continue
        selected.append(cell)
    return selected


def crosscheck(record, ocr_text, rows, cols, options):
    """比对结构侧与 OCR 侧的数值 token，返回 CrosscheckResult。"""
    result = CrosscheckResult(checked=False, rows=tuple(sorted(set(rows))))

    cells = cells_in_scope(record, rows, cols)
    structure = set()
    for cell in cells:
        structure.update(numeric_tokens(cell.text))
    result.structure_tokens = len(structure)
    if len(structure) < options.min_tokens:
        result.skipped = ("结构侧数值 token 仅 %d 个，少于 min_tokens=%d，"
                          "无足够客观依据可比对"
                          % (len(structure), options.min_tokens))
        return result

    ocr = numeric_tokens(ocr_text)
    result.ocr_tokens = len(ocr)
    if len(ocr) < options.min_tokens:
        result.skipped = ("OCR 侧数值 token 仅 %d 个，少于 min_tokens=%d，"
                          "OCR 结果不足以作为旁证"
                          % (len(ocr), options.min_tokens))
        return result

    shared = structure & ocr
    missing = structure - ocr
    extra = ocr - structure
    recall = len(shared) / float(len(structure))

    result.checked = True
    result.matched = len(shared)
    result.recall = round(recall, 4)
    result.consistent = recall >= (1.0 - options.mismatch_ratio)
    result.missing_in_ocr = tuple(sorted(missing)[:50])
    result.extra_in_ocr = tuple(sorted(extra)[:50])

    # 结构里存在、OCR 里看不到的数值所在单元格即可疑 Cell，交 P3 裁剪重识别
    suspicious = []
    if missing:
        for cell in cells:
            cell_tokens = numeric_tokens(cell.text)
            if cell_tokens & missing:
                suspicious.append({
                    "table_id": record.table_id,
                    "row": cell.row,
                    "col": cell.col,
                    "text": cell.text,
                    "tokens": sorted(cell_tokens & missing)[:5],
                })
    result.suspicious_cells = tuple(suspicious[:50])
    return result
