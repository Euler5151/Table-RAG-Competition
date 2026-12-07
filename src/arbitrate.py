# -*- coding: utf-8 -*-
"""分歧仲裁：用另一证据源的复核结论，在两条作答结果之间做选择（spec 8.6）。

背景：同一套流水线在模型或参数变化后，会对同一批题给出不同答案。哪些改动
可以采纳，不能靠人工比对，也不能全盘替换（实测全盘替换有升有降）。本模块
把「独立证据源复核」作为判据：

  - 复核结论为 confirmed，说明另一证据源（页图像素 <-> 表格结构）独立给出了
    与候选版相同的答案，且与基线不同 -> 采纳候选版
  - 复核结论为 mismatch 且复核答案等于基线 -> 保留基线
  - 其余情况（复核无结论、对双方都不支持）-> 保留基线

采纳还要求：复核的多次采样全部一致，且与基线存在真实语义差异（纯标点、
大小写、全角波浪线之类不改），避免把格式差异当成修正。

本模块只做「读两份明细 + 合并 + 写出」，不发起任何云端调用；复核证据由
`python main.py solve --recheck-all` 产生。
"""

import json

from .normalizer import NormalizeError
from .recheck import _canonical

CONFIRMED = "confirmed"
MISMATCH = "mismatch"


def _safe_canonical(answer, answer_format, options):
    """规范化失败时返回 None，让调用方按「无法比较」处理而不是整批中断。

    明细里可能存在历史遗留的非法答案（如 number 题存了整段说明文字），
    仲裁必须能跳过这类记录，不能因为个别坏数据让整份合并失败。
    """
    try:
        return _canonical(answer, answer_format, options)
    except (NormalizeError, ValueError):
        return None


def load_detail(path):
    """按 id 读取逐题明细；同一 id 重复时以最后一次为准并报告。"""
    entries = {}
    duplicates = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            qid = str(record.get("id"))
            if qid in entries:
                duplicates.append(qid)
            entries[qid] = record
    return entries, sorted(set(duplicates), key=_id_sort_key)


def _id_sort_key(value):
    text = str(value)
    return int(text) if text.isdigit() else 0


def _unanimous(record, answer_format, options):
    """复核的每次采样是否都与候选答案一致（判定只看规范化后的形态）。"""
    recheck = record.get("recheck") or {}
    raw = [str(item) for item in (recheck.get("raw_samples") or [])]
    if len(raw) < 2:
        return False
    target = _safe_canonical(record.get("answer", ""), answer_format, options)
    if not target:
        return False
    for item in raw:
        if _safe_canonical(item, answer_format, options) != target:
            return False
    return True


def select_overrides(base, candidate, options, require_unanimous=True):
    """计算可采纳的题号，返回 (题号列表, 判定明细)。"""
    overrides = []
    decisions = []
    for qid in sorted(candidate, key=_id_sort_key):
        record = candidate[qid]
        recheck = record.get("recheck") or {}
        status = recheck.get("status")
        answer_format = record.get("answer_format", "")

        base_record = base.get(qid)
        if base_record is None:
            continue
        new_answer = str(record.get("answer", "")).strip()
        old_answer = str(base_record.get("answer", "")).strip()

        if status != CONFIRMED:
            if status == MISMATCH:
                verdict = "keep_base_corroborated"
            else:
                verdict = "no_evidence"
            decisions.append({"id": qid, "status": status or "",
                              "verdict": verdict,
                              "base": old_answer, "candidate": new_answer,
                              "recheck": str(recheck.get("sample") or "")})
            continue

        if new_answer == old_answer:
            decisions.append({"id": qid, "status": status, "verdict": "same",
                              "base": old_answer, "candidate": new_answer,
                              "recheck": str(recheck.get("sample") or "")})
            continue

        new_canonical = _safe_canonical(new_answer, answer_format, options)
        old_canonical = _safe_canonical(old_answer, answer_format, options)
        if new_canonical is None or old_canonical is None:
            # 任一侧无法规范化（历史脏数据）：不做判断，保留基线
            verdict = "uncomparable"
        elif new_canonical == old_canonical:
            verdict = "formatting_only"
        elif require_unanimous and not _unanimous(record, answer_format, options):
            verdict = "confirmed_but_unsure"
        else:
            verdict = "use_candidate"
            overrides.append(qid)

        decisions.append({"id": qid, "status": status, "verdict": verdict,
                          "base": old_answer, "candidate": new_answer,
                          "recheck": str(recheck.get("sample") or "")})
    return overrides, decisions


def merge(base, candidate, override_ids):
    """以基线为底、按题号替换候选记录，返回按题号升序排列的明细列表。"""
    wanted = set(override_ids)
    merged = []
    for qid in sorted(base, key=_id_sort_key):
        merged.append(candidate[qid] if qid in wanted else base[qid])
    return merged


def write_detail(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
