# -*- coding: utf-8 -*-
"""FR-10 提交产物生成与阻断性校验。

流程：
  1. 读取 solve_detail.jsonl，按 id 建索引（重复 id 直接阻断，赛题不允许重复提交）；
  2. 按 tests.xlsx 的题序（question_loader 已按 id 升序装载，与 tests.xlsx 实测一致）
     构造 908 行答案，缺失条目一律阻断——spec 6.1 要求 id 与题目清单完全一致；
  3. 生成后强制执行 EV-1 与 EV-2，任一不通过则不写出文件并以非零码退出（FR-10.2）；
  4. 通过后写出 submission.xlsx 与 submission_detail.jsonl（FR-10.4）。

无法作答的题目按 FR-10.3 填空字符串；空答案本身不阻断 EV-1，
但会在报告与 --strict 告警清单中列出。
"""

import json
import os

from openpyxl import Workbook

from . import anomaly_log
from .evaluator import evaluate_structure, evaluate_submission_format, load_solve_detail


class SubmissionError(RuntimeError):
    """提交前置条件不满足或阻断性校验未通过。"""


class SubmissionBuilder:
    """把逐题明细组装为 submission.xlsx。"""

    def __init__(self, config, anomalies, output_dir=None):
        self.config = config
        self.anomalies = anomalies
        self.output_dir = output_dir or config.path("paths.output_dir")
        self.solve_detail_path = config.path("paths.solve_detail")
        self.default_out_path = os.path.join(self.output_dir, "submission.xlsx")
        self.detail_out_path = os.path.join(self.output_dir, "submission_detail.jsonl")
        self.threshold = config.require("solve.consistency_threshold")

    # -------------------- 主入口 --------------------

    def build(self, questions, strict=False, out_path=None):
        """生成并校验提交物，返回汇总 dict；不满足条件时抛 SubmissionError。"""
        detail = load_solve_detail(self.solve_detail_path)

        if detail.malformed_lines:
            raise SubmissionError(
                "solve_detail.jsonl 有 %d 行无法解析，拒绝生成提交物"
                % detail.malformed_lines)
        if detail.duplicates:
            raise SubmissionError(
                "solve_detail.jsonl 中 id 重复 %s，赛题不允许重复提交"
                % _id_list(sorted(set(detail.duplicates))))

        question_ids = {question.id for question in questions}
        missing = sorted(question_ids - set(detail.by_id))
        if missing:
            raise SubmissionError(
                "solve_detail 缺少 %d 道题，无法生成 908 行提交物；"
                "请先对缺失题号运行 python main.py solve --ids ...。缺失题号: %s"
                % (len(missing), _id_list(missing)))
        extras = sorted(set(detail.by_id) - question_ids)

        rows = [
            {
                "id": question.id,
                "answer": _answer_text(detail.by_id[question.id]),
            }
            for question in questions
        ]

        ev1 = evaluate_submission_format(questions, detail.by_id)
        if ev1["violations"]:
            raise SubmissionError(
                "EV-1 提交格式合规率 %.2f%% 未达 100%%：%s"
                % (ev1["rate"] * 100.0, _violation_text(ev1["violations"])))

        ev2 = evaluate_structure(questions, detail.by_id)
        if ev2["rate"] != 1.0:
            detail_parts = []
            if ev2["missing_ids"]:
                detail_parts.append("未作答/空答案题号 %s" % _id_list(ev2["missing_ids"]))
            if ev2["violations"]:
                detail_parts.append("结构不自洽题号 %s"
                                    % _id_list([item["id"] for item in ev2["violations"]]))
            raise SubmissionError(
                "EV-2 structure JSON 结构自洽率 %.2f%% 未达 100%%：%s"
                % (ev2["rate"] * 100.0, "；".join(detail_parts)))

        target = out_path or self.default_out_path
        self._write_xlsx(rows, target)
        self._write_detail(questions, detail.by_id, rows)

        low_confidence_ids = [
            entry.get("id") for entry in detail.entries
            if isinstance(entry.get("consistency"), (int, float))
            and entry["consistency"] < self.threshold
        ]
        warnings = self._collect_warnings(ev1, extras, low_confidence_ids)
        return {
            "path": target,
            "detail_path": self.detail_out_path,
            "rows": len(rows),
            "empty_ids": ev1["empty_ids"],
            "low_confidence_ids": low_confidence_ids,
            "ev1_rate": ev1["rate"],
            "ev2_rate": ev2["rate"],
            "warnings": warnings,
            "anomalies": anomaly_log.read_counts(
                os.path.join(self.output_dir, "anomalies.jsonl")),
            "strict": strict,
        }

    # -------------------- 写出 --------------------

    def _write_xlsx(self, rows, target):
        """写两列 id / answer 的提交文件，先写临时文件再原子替换。"""
        directory = os.path.dirname(target)
        if directory:
            os.makedirs(directory, exist_ok=True)

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Sheet1"
        sheet.append(["id", "answer"])
        for row in rows:
            # FR-10.3 的空字符串在 xlsx 中即空白单元格：
            # openpyxl 把 "" 保存为空单元格，读取方按空值处理，与空字符串等价
            sheet.append([row["id"], row["answer"]])

        temp = target + ".tmp"
        workbook.save(temp)
        os.replace(temp, target)

    def _write_detail(self, questions, entries, rows):
        """写出 submission_detail.jsonl（FR-10.4）。"""
        cost_by_id = _load_cost_by_question(self.output_dir)
        anomalies_by_id = _load_anomalies_by_id(self.output_dir)

        os.makedirs(os.path.dirname(self.detail_out_path), exist_ok=True)
        with open(self.detail_out_path, "w", encoding="utf-8") as handle:
            for question, row in zip(questions, rows):
                entry = entries.get(question.id) or {}
                cost = cost_by_id.get(question.id, {})
                payload = {
                    "id": question.id,
                    "file_name": question.resolved_file_name or question.raw_file_name,
                    "question_type": question.question_type,
                    "answer_format": question.answer_format,
                    "table_id": entry.get("table_id", ""),
                    "samples": entry.get("samples", []),
                    "normalized": entry.get("normalized", []),
                    "answer": row["answer"],
                    "consistency": entry.get("consistency", 0.0),
                    "route": entry.get("route", {}),
                    "tokens": {
                        "input": cost.get("input_tokens", 0),
                        "output": cost.get("output_tokens", 0),
                        "image": cost.get("image_tokens", 0),
                    },
                    "elapsed_seconds": round(cost.get("elapsed_seconds", 0.0), 3),
                    "anomaly_codes": anomalies_by_id.get(question.id, []),
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    # -------------------- 告警 --------------------

    def _collect_warnings(self, ev1, extras, low_confidence_ids):
        """收集 --strict 需要以非零码退出的告警项。

        口径限定在「提交前需要人工复核的作答质量信号」：空答案、低一致性、
        题目清单外的 id。异常留痕计数只作信息展示——DirtyQuestionType（DA-2
        已修复）、TableLocateFallback（089.png 本就无表）等是流程的正常留痕，
        把它们算作告警会让 --strict 永远无法通过。
        """
        warnings = []
        if ev1["empty_ids"]:
            warnings.append("空答案 %d 题: %s"
                            % (len(ev1["empty_ids"]), _id_list(ev1["empty_ids"])))
        if low_confidence_ids:
            warnings.append("LowConfidence %d 题: %s"
                            % (len(low_confidence_ids), _id_list(low_confidence_ids)))
        if extras:
            warnings.append("solve_detail 存在题目清单外的 id: %s" % _id_list(extras))
        return warnings


# -------------------- 辅助 --------------------


def _answer_text(entry):
    """从明细条目取最终答案，缺失或非字符串一律按空字符串处理。"""
    answer = entry.get("answer")
    if not isinstance(answer, str):
        return ""
    return answer


def _load_cost_by_question(output_dir):
    """按题目 id 聚合成本明细，供 submission_detail 记录单题 token 消耗。"""
    path = os.path.join(output_dir, "cost_detail.jsonl")
    if not os.path.exists(path):
        return {}

    result = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            question_id = entry.get("question_id")
            if not isinstance(question_id, int):
                continue
            bucket = result.setdefault(question_id, {
                "input_tokens": 0, "output_tokens": 0,
                "image_tokens": 0, "elapsed_seconds": 0.0,
            })
            bucket["input_tokens"] += int(entry.get("input_tokens") or 0)
            bucket["output_tokens"] += int(entry.get("output_tokens") or 0)
            bucket["image_tokens"] += int(entry.get("image_tokens") or 0)
            bucket["elapsed_seconds"] += float(entry.get("elapsed_seconds") or 0.0)
    return result


def _load_anomalies_by_id(output_dir):
    """按题目 id 聚合异常码，供 submission_detail 标注该题的异常标记。"""
    path = os.path.join(output_dir, "anomalies.jsonl")
    if not os.path.exists(path):
        return {}

    result = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            question_id = entry.get("id")
            if not isinstance(question_id, int):
                continue
            codes = result.setdefault(question_id, [])
            code = entry.get("code")
            if code and code not in codes:
                codes.append(code)
    return result


def _id_list(ids):
    """题号列表摘要，超过 30 个时截断。"""
    if not ids:
        return "无"
    prefix = ", ".join(str(item) for item in ids[:30])
    if len(ids) > 30:
        return "%s ...（共 %d 个）" % (prefix, len(ids))
    return prefix


def _violation_text(violations):
    """违规条目摘要，最多列出 10 条。"""
    parts = []
    for item in violations[:10]:
        parts.append("id=%s %s" % (item.get("id"), item.get("reason")))
    if len(violations) > 10:
        parts.append("...（共 %d 条）" % len(violations))
    return "；".join(parts)
