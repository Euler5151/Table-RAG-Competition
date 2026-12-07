# -*- coding: utf-8 -*-
"""FR-9 离线评测与自检（EV-1 ~ EV-15）。

赛题无训练集与本地标注，且 RC-4 禁止人工填答案，因此评测只能基于可自动
计算的代理指标。本模块只读取流水线产物（solve_detail / 表格库 / 成本明细 /
异常留痕），不做任何业务决策，也不修改已落盘的答案。

阻断性指标：
  EV-1 提交格式合规率
  EV-2 structure JSON 结构自洽率

质量性指标：
  EV-3 解析结构自洽率      EV-4 文本层-VLM 交叉一致率
  EV-5 采样一致性          EV-6 取数计划可解析率
  EV-7 双通道一致率        EV-8 表格定位命中率
  EV-9 成本与耗时          EV-10 第二段取数命中率
  EV-11 骨架完整率         EV-12 页面上下文覆盖率
  EV-13 规则校验通过率（P0，只标记不覆盖答案）
  EV-14 分歧复核命中率（P1，只提置信或标可疑，不覆盖答案）
  EV-15 OCR-结构交叉一致率（P2，只标可疑 Cell，不覆盖答案）

EV-2 严格按 spec 3.4.4 只做越界 / 重叠 / 覆盖检查，不做 row_count / col_count
与 cells 的等值反推检查：官方整表示例声明 row_count=4 而 cells 最大 row=2。
"""

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List

from . import anomaly_log, question_router, recheck, text_layer
from .html_table import TableCell, validate_cells, validate_record

# 页面上下文题对 PageContextRecord 字段的依赖口径（FR-6.4 / EV-12）
_CORNER_KEYWORDS = ("右上角", "左上角", "右下角", "左下角", "页角", "标准号")
_VERTICAL_KEYWORDS = ("竖排",)
_PAGE_COUNT_KEYWORDS = ("页数", "文档共")
_LAYOUT_KEYWORDS = ("主表", "跨页", "续表", "同时出现", "版面")

STRUCTURE_KEYS = ("row_count", "col_count", "cells")
CELL_KEYS = ("text", "row", "col", "rowspan", "colspan")


@dataclass
class SolveDetail:
    """solve_detail.jsonl 的装载结果。"""

    entries: List[dict]
    by_id: Dict[int, dict]
    duplicates: List[int]
    malformed_lines: int

    def __len__(self):
        return len(self.entries)


def load_solve_detail(path):
    """读取逐题作答明细，按 id 建索引并记录重复与坏行。"""
    if not os.path.exists(path):
        raise FileNotFoundError("solve_detail.jsonl 不存在: %s" % path)

    entries = []
    by_id = {}
    duplicates = []
    malformed = 0

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            question_id = entry.get("id")
            if not isinstance(question_id, int):
                malformed += 1
                continue
            if question_id in by_id:
                duplicates.append(question_id)
            by_id[question_id] = entry
            entries.append(entry)

    return SolveDetail(entries=entries, by_id=by_id,
                       duplicates=duplicates, malformed_lines=malformed)


# -------------------- EV-1 / EV-2 的共用校验 --------------------


def check_answer_format(text, answer_format):
    """按 answer_format 校验单条答案，返回问题描述，None 表示合规。

    FR-10.3 允许无法作答的题目填空字符串，因此空串不在此处判违规，
    由调用方单独统计为空答案。
    """
    if not text.strip():
        return None

    if answer_format == "number":
        try:
            value = float(text.replace(",", "").replace(" ", ""))
        except ValueError:
            return "number 答案无法转为数值: %r" % text[:80]
        if not math.isfinite(value):
            return "number 答案是 NaN 或无穷大: %r" % text[:80]
        return None

    if answer_format in ("json", "json_array"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            return "%s 答案不是合法 JSON: %s" % (answer_format, error)
        if answer_format == "json_array" and not isinstance(payload, list):
            return "json_array 答案不是数组，实际 %s" % type(payload).__name__
        if answer_format == "json" and not isinstance(payload, dict):
            return "json 答案不是对象，实际 %s" % type(payload).__name__
        return None

    return None


def _require_int(payload, key, problems, label):
    """校验整数字段，bool 是 int 子类必须排除。"""
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        problems.append("%s 的 %s 必须是整数，实际 %r" % (label, key, value))
        return None
    return value


def verify_structure_answer(answer):
    """校验一条 structure 答案，返回问题描述列表，空列表表示自洽。

    检查项对齐 EV-2：可解析、字段齐全且键序符合 SR-8、类型正确、
    rowspan/colspan >= 1、坐标不越界、单元格区间互不重叠、
    被合并覆盖的位置未重复输出。不做 row_count 与 cells 的等值反推。
    """
    problems = []

    try:
        payload = json.loads(answer)
    except json.JSONDecodeError as error:
        return ["JSON 解析失败: %s" % error]

    if not isinstance(payload, dict):
        return ["答案不是 JSON 对象，实际 %s" % type(payload).__name__]

    if tuple(payload.keys()) != STRUCTURE_KEYS:
        problems.append(
            "顶层键序不符合 SR-8: %r，期望 %r"
            % (tuple(payload.keys()), STRUCTURE_KEYS))

    row_count = _require_int(payload, "row_count", problems, "顶层")
    col_count = _require_int(payload, "col_count", problems, "顶层")
    if row_count is not None and row_count < 1:
        problems.append("row_count=%d 小于 1" % row_count)
    if col_count is not None and col_count < 1:
        problems.append("col_count=%d 小于 1" % col_count)

    raw_cells = payload.get("cells")
    if not isinstance(raw_cells, list):
        problems.append("cells 必须是数组，实际 %r" % type(raw_cells).__name__)
        return problems

    cells = []
    for index, item in enumerate(raw_cells):
        label = "cells[%d]" % index
        if not isinstance(item, dict):
            problems.append("%s 不是对象，实际 %s" % (label, type(item).__name__))
            continue
        if tuple(item.keys()) != CELL_KEYS:
            problems.append(
                "%s 键序不符合 SR-8: %r，期望 %r"
                % (label, tuple(item.keys()), CELL_KEYS))
        if not isinstance(item.get("text"), str):
            problems.append("%s 的 text 必须是字符串，实际 %r"
                            % (label, item.get("text")))
            continue
        row = _require_int(item, "row", problems, label)
        col = _require_int(item, "col", problems, label)
        rowspan = _require_int(item, "rowspan", problems, label)
        colspan = _require_int(item, "colspan", problems, label)
        if None in (row, col, rowspan, colspan):
            continue
        cells.append(TableCell(text=item["text"], row=row, col=col,
                               rowspan=rowspan, colspan=colspan))

    problems.extend(validate_cells(cells, row_count, col_count))
    return problems


def evaluate_submission_format(questions, entries):
    """EV-1 提交格式合规率（阻断性）。

    entries 为 id -> solve_detail 条目。缺少条目、answer 缺失、
    按 answer_format 无法解析都计入违规；空字符串按 FR-10.3 视为合法。
    """
    violations = []
    empty_ids = []
    total = len(questions)

    for question in questions:
        entry = entries.get(question.id)
        if entry is None:
            violations.append({"id": question.id, "reason": "solve_detail 缺少该题"})
            continue

        answer = entry.get("answer")
        if answer is None:
            violations.append({"id": question.id, "reason": "answer 字段缺失"})
            continue
        if not isinstance(answer, str):
            violations.append({
                "id": question.id,
                "reason": "answer 不是字符串，实际 %s" % type(answer).__name__,
            })
            continue

        if not answer.strip():
            empty_ids.append(question.id)
            continue

        reason = check_answer_format(answer, question.answer_format)
        if reason:
            violations.append({
                "id": question.id,
                "answer_format": question.answer_format,
                "reason": reason,
            })

    compliant = total - len(violations)
    return {
        "total": total,
        "compliant": compliant,
        "rate": round(compliant / float(total), 4) if total else 0.0,
        "empty_answers": len(empty_ids),
        "empty_ids": empty_ids,
        "violations": violations,
    }


def evaluate_structure(questions, entries):
    """EV-2 structure JSON 结构自洽率（阻断性）。

    分母固定为题目清单中的全部 structure 题：未作答与未通过校验都算不达标，
    因为 spec 6.1 要求 39 题 100% 通过。
    """
    structure_questions = [q for q in questions if q.question_type == "structure"]
    missing = []
    violations = []
    checked = 0

    for question in structure_questions:
        entry = entries.get(question.id)
        answer = "" if entry is None else entry.get("answer")
        if not isinstance(answer, str):
            answer = ""
        if not answer.strip():
            missing.append(question.id)
            continue

        checked += 1
        problems = verify_structure_answer(answer)
        if problems:
            violations.append({"id": question.id, "problems": problems[:20]})

    total = len(structure_questions)
    ok = total - len(missing) - len(violations)
    return {
        "total": total,
        "checked": checked,
        "compliant": ok,
        "rate": round(ok / float(total), 4) if total else 0.0,
        "missing_ids": missing,
        "violations": violations,
    }


# -------------------- 评测器 --------------------


class Evaluator:
    """按 EV-1 ~ EV-12 逐项计算并输出报告。"""

    def __init__(self, config, store, anomalies, output_dir=None):
        self.config = config
        self.store = store
        self.anomalies = anomalies
        self.output_dir = output_dir or config.path("paths.output_dir")
        self.normalize_options = config.normalize_options()
        self.threshold = config.require("solve.consistency_threshold")
        self._md5_by_path = {}
        self._contexts_by_md5 = {}

    # -------------------- 主入口 --------------------

    def run(self, questions, sample_vision=0):
        """计算全部指标，返回报告 dict。"""
        detail = load_solve_detail(self.config.path("paths.solve_detail"))
        report = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "models": {
                "vision": self.config.require("models.vision"),
                "text": self.config.require("models.text"),
            },
            "prompt_versions": dict(self.config.section("prompt_versions")),
            "coverage": {
                "questions": len(questions),
                "solve_entries": len(detail.entries),
                "distinct_ids": len(detail.by_id),
                "duplicate_ids": detail.duplicates,
                "malformed_lines": detail.malformed_lines,
                "missing_ids": sorted({q.id for q in questions}
                                      - set(detail.by_id)),
            },
        }

        report["EV-1"] = evaluate_submission_format(questions, detail.by_id)
        report["EV-2"] = evaluate_structure(questions, detail.by_id)
        report["EV-3"] = self.evaluate_parse_consistency()
        report["EV-4"] = self.evaluate_text_layer_consistency(questions)
        report["EV-5"] = self.evaluate_sampling(detail.entries)
        report["EV-6"] = self.evaluate_plan(detail.entries)
        report["EV-7"] = self.evaluate_dual_channel(
            questions, detail, sample_vision)
        report["EV-8"] = self.evaluate_locate(detail.entries)
        # EV-9 放在 EV-7 之后，使抽样视觉调用的成本一并进入报表
        report["EV-9"] = self.evaluate_cost()
        report["EV-10"] = self.evaluate_fetch(detail.entries)
        report["EV-11"] = self.evaluate_skeleton()
        report["EV-12"] = self.evaluate_page_context(questions, detail)
        report["EV-13"] = self.evaluate_rules(detail)
        report["EV-14"] = self.evaluate_disagreement_recheck(detail)
        report["EV-15"] = self.evaluate_ocr_crosscheck(detail)
        report["anomalies"] = anomaly_log.read_counts(
            os.path.join(self.output_dir, "anomalies.jsonl"))
        report["blocking"] = {
            "EV-1": report["EV-1"]["rate"] == 1.0,
            "EV-2": report["EV-2"]["rate"] == 1.0,
        }
        return report

    # -------------------- EV-3 --------------------

    def evaluate_parse_consistency(self):
        """EV-3 表格解析结构自洽率：对表格库全部 TableRecord 跑同一套校验。"""
        records = self.store.all_tables()
        violations = []
        confidence = []
        by_file = {}

        for record in records:
            confidence.append(record.parse_confidence)
            problems = validate_record(record)
            bucket = by_file.setdefault(record.file_name, {"tables": 0, "violations": 0})
            bucket["tables"] += 1
            if problems:
                bucket["violations"] += 1
                violations.append({"table_id": record.table_id,
                                   "problems": problems[:10]})

        total = len(records)
        ok = total - len(violations)
        return {
            "total": total,
            "compliant": ok,
            "rate": round(ok / float(total), 4) if total else 0.0,
            "parse_confidence_mean": round(
                sum(confidence) / float(len(confidence)), 4) if confidence else 0.0,
            "by_file": by_file,
            "violations": violations[:200],
            "violations_truncated": max(0, len(violations) - 200),
        }

    # -------------------- EV-4 --------------------

    def _file_md5(self, path):
        """按路径缓存文件内容 MD5，避免同一份文件被反复读。"""
        if path not in self._md5_by_path:
            from .doc_loader import file_md5
            self._md5_by_path[path] = file_md5(path)
        return self._md5_by_path[path]

    def evaluate_text_layer_consistency(self, questions):
        """EV-4 文本层-VLM 交叉一致率。

        只在文本层可靠的文件上计算；文本层不可靠（DA-6）的文件仅留痕、
        不进入分母。VLM 侧只取 is_complete=True 的表格：骨架表的 cells
        只有表头与已取回行，拿它与整页文本比会把「按需取数」误判为漏识别。
        """
        unique_paths = {}
        for question in questions:
            if not question.resolved_path:
                continue
            if os.path.splitext(question.resolved_path)[1].lower() != ".pdf":
                continue
            digest = self._file_md5(question.resolved_path)
            unique_paths[digest] = question.resolved_path

        details = []
        skipped = []
        cache_dir = self.config.path("paths.text_layer_cache")

        for digest, path in sorted(unique_paths.items()):
            records = self.store.tables_for_file(file_md5=digest)
            if not records:
                continue

            layer = text_layer.extract_pdf_text(path, cache_dir=cache_dir)
            layer_report = text_layer.is_text_layer_reliable(layer, self.config)
            file_name = os.path.basename(path)

            if not layer_report.reliable:
                skipped.append({
                    "file_name": file_name,
                    "reason": "；".join(layer_report.problems),
                    "metrics": layer_report.to_dict(),
                })
                self.anomalies.record(
                    anomaly_log.TEXT_LAYER_UNRELIABLE,
                    "文本层判定为乱码或无文本，禁用 EV-4 交叉校验: %s"
                    % "；".join(layer_report.problems),
                    file_name=file_name, file_md5=digest,
                    metrics=layer_report.to_dict(),
                )
                continue

            complete = [record for record in records if record.is_complete]
            if not complete:
                skipped.append({
                    "file_name": file_name,
                    "reason": "无 is_complete=True 的表格，骨架表不参与 EV-4",
                })
                continue

            vlm_tokens = set()
            for record in complete:
                for cell in record.cells:
                    vlm_tokens.update(text_layer.tokenize(cell.text))
            text_tokens = set(text_layer.tokenize(layer.full_text()))
            score = text_layer.jaccard(vlm_tokens, text_tokens)

            # 数字一致率（辅助信号，spec 4.9 偏离说明）：
            # 整页 Jaccard 在论文/研报页会被大量正文稀释，且文本层数字常带
            # 千分位（1,472）而表格 cell 不带（1472），两者叠加会把正确识别
            # 误判为低一致（063.pdf 实测页图核对识别无误而 Jaccard 仅 0.074）。
            # 因此补充只比数字、两侧先归一千分位的指标：
            # vlm 侧数字有多少能在文本层找到，用于发现读错数与幻觉。
            vlm_numbers = _numeric_tokens(vlm_tokens)
            text_numbers = _numeric_tokens(text_tokens)
            shared_numbers = vlm_numbers & text_numbers

            details.append({
                "file_name": file_name,
                "tables": len(complete),
                "jaccard": round(score, 4),
                "vlm_tokens": len(vlm_tokens),
                "text_tokens": len(text_tokens),
                "shared_tokens": len(vlm_tokens & text_tokens),
                "vlm_numbers": len(vlm_numbers),
                "numeric_recall": round(
                    len(shared_numbers) / float(len(vlm_numbers)), 4
                ) if vlm_numbers else None,
                "unmatched_numbers": sorted(vlm_numbers - text_numbers)[:20],
            })

        rate = (sum(item["jaccard"] for item in details) / float(len(details))
                if details else None)
        numeric_recalls = [item["numeric_recall"] for item in details
                           if item["numeric_recall"] is not None]
        numeric_rate = (sum(numeric_recalls) / float(len(numeric_recalls))
                        if numeric_recalls else None)
        return {
            "files": len(details) + len(skipped),
            "evaluated": len(details),
            "rate": round(rate, 4) if rate is not None else None,
            "numeric_recall_mean": round(numeric_rate, 4) if numeric_rate is not None else None,
            "details": details,
            "skipped": skipped,
        }

    # -------------------- EV-5 --------------------

    def evaluate_sampling(self, entries):
        """EV-5 采样一致性：众数占比均值与分布。"""
        scores = [float(entry["consistency"]) for entry in entries
                  if isinstance(entry.get("consistency"), (int, float))]
        buckets = {"1.0": 0, "0.8-1.0": 0, "0.6-0.8": 0, "<0.6": 0}
        low_confidence = []
        for score in scores:
            if score >= 1.0:
                buckets["1.0"] += 1
            elif score >= 0.8:
                buckets["0.8-1.0"] += 1
            elif score >= self.threshold:
                buckets["0.6-0.8"] += 1
            else:
                buckets["<0.6"] += 1
        for entry in entries:
            score = entry.get("consistency")
            if isinstance(score, (int, float)) and score < self.threshold:
                low_confidence.append(entry.get("id"))

        return {
            "questions": len(scores),
            "mean": round(sum(scores) / float(len(scores)), 4) if scores else None,
            "buckets": buckets,
            "low_confidence_threshold": self.threshold,
            "low_confidence_ids": low_confidence,
        }

    # -------------------- EV-6 --------------------

    def evaluate_plan(self, entries):
        """EV-6 取数计划可解析率：operands 中被 TableRecord 命中的比例。"""
        plans = 0
        parse_failed = 0
        operands = 0
        resolved = 0
        questions = 0

        for entry in entries:
            stats_list = entry.get("plan_stats") or []
            if not stats_list:
                continue
            questions += 1
            for stats in stats_list:
                if not isinstance(stats, dict):
                    continue
                plans += 1
                if stats.get("parse_failed"):
                    parse_failed += 1
                    continue
                operands += int(stats.get("operands") or 0)
                resolved += int(stats.get("resolved") or 0)

        return {
            "questions_with_plan": questions,
            "plans": plans,
            "parse_failed": parse_failed,
            "operands": operands,
            "resolved": resolved,
            "rate": round(resolved / float(operands), 4) if operands else None,
        }

    # -------------------- EV-7 --------------------

    def evaluate_dual_channel(self, questions, detail, sample_count):
        """EV-7 双通道一致率：对抽样题目实际跑一次视觉通道并与文本答案比对。

        未指定 --sample-vision 时不发起调用，明确标注为跳过，不伪造数值。
        """
        if sample_count <= 0:
            return {"skipped": "未指定 --sample-vision N，EV-7 需实际调用视觉通道"}

        from . import voting
        from .answerer import AnswerError
        from .answerer.context import page_images
        from .answerer.extract import ExtractAnswerer
        from .cost_ledger import CostLedger
        from .doc_loader import DocLoadError
        from .qwen_client import QwenCallError, QwenClient
        from .table_fetch import TableFetcher

        candidates = []
        for question in questions:
            if question.question_type != "extract" or not question.answerable:
                continue
            entry = detail.by_id.get(question.id)
            if entry is None:
                continue
            route = entry.get("route") or {}
            if route.get("channel") != "extract_text":
                continue
            if not str(entry.get("answer") or "").strip():
                continue
            candidates.append((question, entry))

        if not candidates:
            return {"skipped": "没有可抽样的文本通道 extract 题"}

        step = max(1, len(candidates) // sample_count)
        selected = candidates[::step][:sample_count]

        ledger = CostLedger(os.path.join(self.output_dir, "cost_detail.jsonl"))
        client = QwenClient(self.config, ledger, self.anomalies)
        fetcher = TableFetcher(self.config, client, self.anomalies)
        extract = ExtractAnswerer(self.config, client, fetcher, self.anomalies)

        compared = 0
        agreed = 0
        details = []
        skipped = []

        for question, entry in selected:
            records = self._records_for_entry(question, entry)
            images = page_images(question, records, self.config)
            if not images:
                skipped.append({"id": question.id, "reason": "无可用页图"})
                continue

            try:
                samples = extract.answer_vision(
                    question, images, 1, True, stage="eval_dual_vision")
            except (QwenCallError, AnswerError, DocLoadError) as error:
                skipped.append({
                    "id": question.id,
                    "reason": "%s: %s" % (type(error).__name__, error),
                })
                continue

            outcome = voting.vote(
                samples, question.answer_format, self.normalize_options,
                self.threshold, self.anomalies, question.id,
                entry.get("file_name", ""))
            text_answer = entry.get("answer") or ""
            same = outcome.answer == text_answer
            compared += 1
            if same:
                agreed += 1
            details.append({
                "id": question.id,
                "file_name": entry.get("file_name", ""),
                "text_answer": text_answer,
                "vision_answer": outcome.answer,
                "agree": same,
            })

        return {
            "sampled": len(selected),
            "compared": compared,
            "agreed": agreed,
            "rate": round(agreed / float(compared), 4) if compared else None,
            "details": details,
            "skipped": skipped,
        }

    def _records_for_entry(self, question, entry):
        """按明细里的 table_id 取表，取不到时用该文件全部表格。"""
        table_id = entry.get("table_id")
        if table_id:
            record = self.store.table_by_id(table_id)
            if record is not None:
                return [record]
        file_name = entry.get("file_name") or question.resolved_file_name
        return self.store.tables_for_file(file_name=file_name) if file_name else []

    # -------------------- EV-8 --------------------

    def evaluate_locate(self, entries):
        """EV-8 表格定位命中率与分层占比。"""
        located = [entry for entry in entries if entry.get("locate")]
        stages = {}
        fallback_ids = []
        hit = 0

        for entry in located:
            locate = entry["locate"]
            stage = locate.get("stage", "")
            stages[stage] = stages.get(stage, 0) + 1
            if locate.get("fallback"):
                fallback_ids.append(entry.get("id"))
            elif locate.get("table_id"):
                hit += 1

        total = len(located)
        return {
            "questions_with_locate": total,
            "hit": hit,
            "rate": round(hit / float(total), 4) if total else None,
            "by_stage": stages,
            "fallback": len(fallback_ids),
            "fallback_ids": fallback_ids,
        }

    # -------------------- EV-9 --------------------

    def evaluate_cost(self):
        """EV-9 成本与耗时：读取 cost_detail.jsonl 做聚合。"""
        from .cost_ledger import CostLedger

        detail_path = os.path.join(self.output_dir, "cost_detail.jsonl")
        if not os.path.exists(detail_path):
            return {"skipped": "无成本明细: %s" % detail_path}

        ledger = CostLedger()
        ledger.load_detail(detail_path)
        report = ledger.save_report(
            os.path.join(self.output_dir, "cost_report.json"))
        return {
            "totals": report["totals"],
            "by_stage_model": report["by_stage_model"],
            "by_question_type": report["by_question_type"],
        }

    # -------------------- EV-10 --------------------

    def evaluate_fetch(self, entries):
        """EV-10 第二段取数命中率：目标行标签成功定位的比例。"""
        labels = 0
        located = 0
        tables = 0
        failed = []

        for entry in entries:
            prefetch = entry.get("prefetch") or {}
            if not isinstance(prefetch, dict):
                continue
            for table_id, note in prefetch.items():
                if not isinstance(note, dict):
                    continue
                table_labels = note.get("labels") or []
                if not table_labels:
                    continue
                tables += 1
                labels += len(table_labels)
                located += len(note.get("located") or {})
                for item in note.get("failures") or []:
                    failed.append({
                        "id": entry.get("id"),
                        "table_id": table_id,
                        "label": item.get("label"),
                        "reason": item.get("reason"),
                    })

        return {
            "tables": tables,
            "labels": labels,
            "located": located,
            "rate": round(located / float(labels), 4) if labels else None,
            "failures": failed,
        }

    # -------------------- EV-11 --------------------

    def evaluate_skeleton(self):
        """EV-11 骨架完整率：header_cells 与 row_labels 均非空且表头自洽。"""
        records = self.store.all_tables()
        violations = []
        complete = 0

        for record in records:
            problems = []
            if not record.header_cells:
                problems.append("header_cells 为空")
            if not record.row_labels:
                problems.append("row_labels 为空")
            if record.header_cells:
                problems.extend(validate_cells(
                    record.header_cells, record.header_depth, record.col_count))
            if problems:
                violations.append({"table_id": record.table_id,
                                   "problems": problems[:10]})
            else:
                complete += 1

        total = len(records)
        return {
            "total": total,
            "complete": complete,
            "rate": round(complete / float(total), 4) if total else 0.0,
            "violations": violations[:200],
            "violations_truncated": max(0, len(violations) - 200),
        }

    # -------------------- EV-12 --------------------

    def evaluate_page_context(self, questions, detail):
        """EV-12 页面上下文覆盖率。

        分母为命中页面上下文关键词的 extract 题（FR-6.4 的适用对象）；
        命中题若未作答、未走页面上下文通道、或所需字段为空，都计入未覆盖。
        """
        candidates = [
            question for question in questions
            if question.question_type == "extract"
            and question_router.matched_keywords(
                question.question, question_router.PAGE_CONTEXT_KEYWORDS)
        ]

        covered = 0
        uncovered = []
        for question in candidates:
            entry = detail.by_id.get(question.id)
            if entry is None:
                uncovered.append({"id": question.id, "reason": "未作答"})
                continue
            route = entry.get("route") or {}
            if route.get("channel") != "extract_page_context":
                uncovered.append({"id": question.id,
                                  "reason": "未走页面上下文通道: %s"
                                            % route.get("channel", "")})
                continue

            pages = entry.get("page_context_pages") or []
            if not pages:
                uncovered.append({"id": question.id, "reason": "无页面上下文记录"})
                continue

            missing = self._missing_context_fields(question, entry, pages)
            if missing:
                uncovered.append({
                    "id": question.id,
                    "reason": "缺少字段 %s" % "、".join(missing),
                })
            else:
                covered += 1

        total = len(candidates)
        return {
            "total": total,
            "covered": covered,
            "rate": round(covered / float(total), 4) if total else 0.0,
            "uncovered": uncovered,
        }

    # -------------------- EV-13 --------------------

    def evaluate_rules(self, detail):
        """EV-13 规则校验通过率：无 RuleViolation 异常的题目占比（P0）。

        分母为 solve_detail 中的全部题目；分子为 anomalies.jsonl 中没有
        RuleViolation 记录的题目。命中明细供 P1/P2 定位复核对象。
        本题只读数、不改答案，与 spec 8.6 的「只标记」纪律一致。
        """
        total = len(detail.entries)
        flagged_ids = set()
        rule_violation_total = 0
        by_rule = {}

        anomaly_path = os.path.join(self.output_dir, "anomalies.jsonl")
        if os.path.exists(anomaly_path):
            with open(anomaly_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if record.get("code") != anomaly_log.RULE_VIOLATION:
                        continue
                    rule_violation_total += 1
                    rule_code = record.get("rule_code") or "unknown"
                    by_rule[rule_code] = by_rule.get(rule_code, 0) + 1
                    question_id = record.get("id")
                    if isinstance(question_id, int):
                        flagged_ids.add(question_id)

        passed = total - len(flagged_ids)
        return {
            "total": total,
            "passed": passed,
            "rate": round(passed / float(total), 4) if total else 0.0,
            "flagged": len(flagged_ids),
            "rule_violation_total": rule_violation_total,
            "by_rule": by_rule,
            "flagged_ids": sorted(flagged_ids)[:200],
            "flagged_truncated": max(0, len(flagged_ids) - 200),
        }

    # -------------------- EV-14 --------------------

    def evaluate_disagreement_recheck(self, detail):
        """EV-14 分歧复核命中率（P1，spec 8.6）。

        先按 recheck.should_recheck 的同一口径从 solve_detail 独立算出
        「应复核题数」，再统计其中实际写了 recheck 记录的题目。两者相减即
        「应复核但未复核」，用来暴露尚未重跑的风险，不掩盖。

        主 rate 按 spec 定义（复核后答案被替换且采纳的比例）。当前 P1 纪律是
        复核只提置信或标可疑、不覆盖答案，故 rate 预期为 0；真正反映复核价值
        的是 confirm_rate（一致率）与 mismatch（存疑题数）。
        """
        options = self.config.recheck_options()
        candidates = []
        for entry in detail.entries:
            # 与 recheck.should_recheck 保持同一口径：长度超限的字符串题
            # 永远不会被复核，不能算进「应复核」分母，否则未复核数虚高
            if not recheck.should_recheck(entry, options):
                continue
            candidates.append(entry)

        rechecked = 0
        confirmed = 0
        mismatch = 0
        skipped = 0
        invalid = 0
        changed_adopted = 0
        mismatch_ids = []

        for entry in candidates:
            record = entry.get("recheck")
            if not isinstance(record, dict):
                continue
            status = record.get("status")
            if status in ("confirmed", "mismatch"):
                rechecked += 1
            if status == "confirmed":
                confirmed += 1
            elif status == "mismatch":
                mismatch += 1
                mismatch_ids.append(entry.get("id"))
            elif status == "skipped":
                skipped += 1
            elif status == "invalid":
                invalid += 1
            if record.get("applied") and \
                    record.get("sample") != record.get("original_answer"):
                changed_adopted += 1

        disputed = len(candidates)
        return {
            "trigger_consistency_below": options.trigger_consistency_below,
            "formats": list(options.formats),
            "disputed": disputed,
            "rechecked": rechecked,
            "confirmed": confirmed,
            "mismatch": mismatch,
            "skipped": skipped,
            "invalid": invalid,
            "unrechecked": max(0, disputed - rechecked - skipped - invalid),
            "changed_adopted": changed_adopted,
            "rate": round(changed_adopted / float(disputed), 4) if disputed else None,
            "confirm_rate": round(confirmed / float(rechecked), 4) if rechecked else None,
            "mismatch_ids": mismatch_ids[:200],
            "mismatch_truncated": max(0, len(mismatch_ids) - 200),
        }

    # -------------------- EV-15 --------------------

    def evaluate_ocr_crosscheck(self, detail):
        """EV-15 OCR-结构交叉一致率（P2，spec 8.6）。

        数据源是 solve_detail 的 `ocr_crosscheck` 快照（按 table_id 去重）：
        交叉发生在取数后段，结论不会回写表格库，只有随题目落进 solve_detail
        才能离线统计。分母只统计「实际完成交叉」的表，无法判定与未覆盖单列，
        不伪装成不一致。
        """
        checked = {}
        skipped = {}
        questions_covered = 0

        for entry in detail.entries:
            snapshots = entry.get("ocr_crosscheck") or {}
            if snapshots:
                questions_covered += 1
            for table_id, payload in snapshots.items():
                if not isinstance(payload, dict):
                    continue
                if not payload.get("checked"):
                    # 同一张表多次跳过只记一次，保留最近一次原因
                    skipped[table_id] = payload.get("skipped", "")
                    continue
                checked[table_id] = payload

        # 同一张表既可能被一次判定通过、另一次跳过，已完成的核验优先
        for table_id in list(checked):
            skipped.pop(table_id, None)

        mismatch_ids = [table_id for table_id, payload in checked.items()
                        if not payload.get("consistent")]
        recalls = [payload["recall"] for payload in checked.values()
                   if isinstance(payload.get("recall"), (int, float))]
        consistent = len(checked) - len(mismatch_ids)

        return {
            "checked": len(checked),
            "consistent": consistent,
            "mismatch": len(mismatch_ids),
            "skipped": len(skipped),
            "questions_covered": questions_covered,
            "rate": round(consistent / float(len(checked)), 4) if checked else None,
            "recall_mean": round(sum(recalls) / float(len(recalls)), 4)
            if recalls else None,
            "mismatch_table_ids": sorted(mismatch_ids)[:200],
            "mismatch_truncated": max(0, len(mismatch_ids) - 200),
            "skipped_details": [
                {"table_id": table_id, "reason": reason}
                for table_id, reason in sorted(skipped.items())
            ][:50],
            "skipped_truncated": max(0, len(skipped) - 50),
        }

    def _contexts_for(self, question):
        """按文件 MD5 取回该文档的全部页面上下文记录。"""
        if not question.resolved_path:
            return []
        digest = self._file_md5(question.resolved_path)
        if digest not in self._contexts_by_md5:
            self._contexts_by_md5[digest] = self.store.page_contexts_for_file(digest)
        return self._contexts_by_md5[digest]

    def _missing_context_fields(self, question, entry, pages):
        """按题目关键词检查所需字段是否齐全，返回缺失字段列表。"""
        required = _required_context_fields(question.question)
        by_page = {record.page: record for record in self._contexts_for(question)}
        missing = []

        for page in pages:
            record = by_page.get(page)
            if record is None:
                missing.append("p%d 记录" % page)
                continue
            if "corner_marks" in required and not record.corner_marks:
                missing.append("corner_marks")
            if "vertical_texts" in required and not record.vertical_texts:
                missing.append("vertical_texts")
            if "page_count" in required and record.page_count < 1:
                missing.append("page_count")
            if "layout_description" in required and not record.layout_description:
                missing.append("layout_description")

        return sorted(set(missing))

    # -------------------- 报告输出 --------------------

    def write_report(self, report, report_path):
        """写出 JSON 报告与同名 Markdown 摘要，返回 Markdown 路径。"""
        directory = os.path.dirname(report_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)

        markdown_path = os.path.splitext(report_path)[0] + ".md"
        with open(markdown_path, "w", encoding="utf-8") as handle:
            handle.write(format_markdown(report))
        return markdown_path

    def format_summary(self, report):
        """返回可直接打印的指标摘要。"""
        lines = [
            "离线自检（EV-1 ~ EV-15）",
            "题目总数 %d，solve_detail 覆盖 %d 题，缺失 %d 题"
            % (report["coverage"]["questions"],
               report["coverage"]["distinct_ids"],
               len(report["coverage"]["missing_ids"])),
            "",
            "阻断性指标:",
            "  EV-1 提交格式合规率      %s（%d/%d）"
            % (_rate_text(report["EV-1"]["rate"]),
               report["EV-1"]["compliant"], report["EV-1"]["total"]),
            "  EV-2 structure 自洽率    %s（%d/%d，未作答 %d）"
            % (_rate_text(report["EV-2"]["rate"]),
               report["EV-2"]["compliant"], report["EV-2"]["total"],
               len(report["EV-2"]["missing_ids"])),
            "",
            "质量性指标:",
            "  EV-3 解析自洽率          %s（%d/%d）"
            % (_rate_text(report["EV-3"]["rate"]),
               report["EV-3"]["compliant"], report["EV-3"]["total"]),
            "  EV-4 文本层交叉一致率    %s（评估 %d 个文件，数字一致率 %s）"
            % (_rate_text(report["EV-4"]["rate"]), report["EV-4"]["evaluated"],
               _rate_text(report["EV-4"].get("numeric_recall_mean"))),
            "  EV-5 采样一致性均值      %s（%d 题）"
            % (_rate_text(report["EV-5"]["mean"]), report["EV-5"]["questions"]),
            "  EV-6 取数计划可解析率    %s（%d/%d 个操作数）"
            % (_rate_text(report["EV-6"]["rate"]),
               report["EV-6"]["resolved"], report["EV-6"]["operands"]),
            "  EV-7 双通道一致率        %s"
            % _ev7_text(report["EV-7"]),
            "  EV-8 定位命中率          %s（%d/%d）"
            % (_rate_text(report["EV-8"]["rate"]),
               report["EV-8"]["hit"], report["EV-8"]["questions_with_locate"]),
            "  EV-9 成本                 %s"
            % _cost_text(report["EV-9"]),
            "  EV-10 第二段取数命中率   %s（%d/%d 个行标签）"
            % (_rate_text(report["EV-10"]["rate"]),
               report["EV-10"]["located"], report["EV-10"]["labels"]),
            "  EV-11 骨架完整率         %s（%d/%d）"
            % (_rate_text(report["EV-11"]["rate"]),
               report["EV-11"]["complete"], report["EV-11"]["total"]),
            "  EV-12 页面上下文覆盖率   %s（%d/%d）"
            % (_rate_text(report["EV-12"]["rate"]),
               report["EV-12"]["covered"], report["EV-12"]["total"]),
            "  EV-13 规则校验通过率     %s（%d/%d，命中规则 %d 条）"
            % (_rate_text(report["EV-13"]["rate"]),
               report["EV-13"]["passed"], report["EV-13"]["total"],
               report["EV-13"]["rule_violation_total"]),
            "  EV-14 分歧复核           %s"
            % _ev14_text(report["EV-14"]),
            "  EV-15 OCR-结构交叉一致率 %s"
            % _ev15_text(report["EV-15"]),
        ]

        blocking = report["blocking"]
        lines.append("")
        lines.append("阻断性验收: EV-1 %s，EV-2 %s"
                     % ("通过" if blocking["EV-1"] else "未通过",
                        "通过" if blocking["EV-2"] else "未通过"))
        return "\n".join(lines)


# -------------------- 辅助 --------------------


def _numeric_tokens(tokens):
    """提取数字 token 并去掉千分位逗号，使 1,472 与 1472 视为同一数字。"""
    return {token.replace(",", "") for token in tokens
            if any(char.isdigit() for char in token)}


def _required_context_fields(question_text):
    """按题目表述判定 EV-12 所需的页面上下文字段。"""
    required = set()
    if any(keyword in question_text for keyword in _CORNER_KEYWORDS):
        required.add("corner_marks")
    if any(keyword in question_text for keyword in _VERTICAL_KEYWORDS):
        required.add("vertical_texts")
    if any(keyword in question_text for keyword in _PAGE_COUNT_KEYWORDS):
        required.add("page_count")
    if any(keyword in question_text for keyword in _LAYOUT_KEYWORDS):
        required.add("layout_description")
    if not required:
        required.add("layout_description")
    return required


def _rate_text(value):
    """把比率格式化为百分比文本，None 表示未计算。"""
    if value is None:
        return "未计算"
    return "%.2f%%" % (value * 100.0)


def _ev7_text(ev7):
    """EV-7 的一行摘要。"""
    if ev7.get("skipped"):
        return "跳过（%s）" % ev7["skipped"]
    return "%s（%d/%d）" % (_rate_text(ev7["rate"]),
                            ev7["agreed"], ev7["compared"])


def _ev14_text(ev14):
    """EV-14 的一行摘要：应复核 / 已复核 / 一致 / 存疑 / 无效 / 跳过 / 未复核。"""
    return ("应复核 %d 题，已复核 %d（一致 %d / 存疑 %d），"
            "无效 %d，跳过 %d，未复核 %d"
            % (ev14["disputed"], ev14["rechecked"], ev14["confirmed"],
               ev14["mismatch"], ev14["invalid"], ev14["skipped"],
               ev14["unrechecked"]))


def _ev15_text(ev15):
    """EV-15 的一行摘要：已核验表数 / 一致 / 不一致 / 无法判定 / 覆盖题数。"""
    return ("已核验 %d 张表（一致 %d / 不一致 %d），无法判定 %d，覆盖 %d 题，"
            "召回均值 %s"
            % (ev15["checked"], ev15["consistent"], ev15["mismatch"],
               ev15["skipped"], ev15["questions_covered"],
               _rate_text(ev15["recall_mean"])))


def _cost_text(ev9):
    """EV-9 的一行摘要。"""
    if ev9.get("skipped"):
        return ev9["skipped"]
    totals = ev9["totals"]
    return ("计费 %d 次 / 输入 %d token（图像 %d）/ 输出 %d token / %.1fs"
            % (totals["billed_calls"], totals["input_tokens"],
               totals["image_tokens"], totals["output_tokens"],
               totals["elapsed_seconds"]))


def format_markdown(report):
    """生成可读的 Markdown 摘要。"""
    lines = [
        "# 离线自检报告（EV-1 ~ EV-15）",
        "",
        "- 生成时间：%s" % report["generated_at"],
        "- 模型：vision=%s，text=%s"
        % (report["models"]["vision"], report["models"]["text"]),
        "- 题目 %d 道，solve_detail 覆盖 %d 道，缺失 %d 道"
        % (report["coverage"]["questions"], report["coverage"]["distinct_ids"],
           len(report["coverage"]["missing_ids"])),
        "",
        "## 阻断性指标",
        "",
        "| 指标 | 结果 | 明细 | 状态 |",
        "| --- | --- | --- | --- |",
        "| EV-1 提交格式合规率 | %s | %d/%d，空答案 %d | %s |"
        % (_rate_text(report["EV-1"]["rate"]), report["EV-1"]["compliant"],
           report["EV-1"]["total"], report["EV-1"]["empty_answers"],
           "通过" if report["blocking"]["EV-1"] else "未通过"),
        "| EV-2 structure 自洽率 | %s | %d/%d，未作答 %d | %s |"
        % (_rate_text(report["EV-2"]["rate"]), report["EV-2"]["compliant"],
           report["EV-2"]["total"], len(report["EV-2"]["missing_ids"]),
           "通过" if report["blocking"]["EV-2"] else "未通过"),
        "",
        "## 质量性指标",
        "",
        "| 指标 | 结果 | 明细 |",
        "| --- | --- | --- |",
        "| EV-3 解析自洽率 | %s | %d/%d，parse_confidence 均值 %.4f |"
        % (_rate_text(report["EV-3"]["rate"]), report["EV-3"]["compliant"],
           report["EV-3"]["total"], report["EV-3"]["parse_confidence_mean"]),
        "| EV-4 文本层交叉一致率 | %s | 评估 %d 个文件，跳过 %d 个；数字一致率 %s |"
        % (_rate_text(report["EV-4"]["rate"]), report["EV-4"]["evaluated"],
           len(report["EV-4"]["skipped"]),
           _rate_text(report["EV-4"].get("numeric_recall_mean"))),
        "| EV-5 采样一致性 | %s | %d 题，LowConfidence %d 题 |"
        % (_rate_text(report["EV-5"]["mean"]), report["EV-5"]["questions"],
           len(report["EV-5"]["low_confidence_ids"])),
        "| EV-6 取数计划可解析率 | %s | %d/%d 个操作数，失败计划 %d |"
        % (_rate_text(report["EV-6"]["rate"]), report["EV-6"]["resolved"],
           report["EV-6"]["operands"], report["EV-6"]["parse_failed"]),
        "| EV-7 双通道一致率 | %s | %s |"
        % (_rate_text(report["EV-7"].get("rate")),
           report["EV-7"].get("skipped") or "%d 题参与比对"
           % report["EV-7"].get("compared", 0)),
        "| EV-8 定位命中率 | %s | %d/%d，fallback %d |"
        % (_rate_text(report["EV-8"]["rate"]), report["EV-8"]["hit"],
           report["EV-8"]["questions_with_locate"], report["EV-8"]["fallback"]),
        "| EV-9 成本与耗时 | - | %s |" % _cost_text(report["EV-9"]),
        "| EV-10 第二段取数命中率 | %s | %d/%d 个行标签 |"
        % (_rate_text(report["EV-10"]["rate"]), report["EV-10"]["located"],
           report["EV-10"]["labels"]),
        "| EV-11 骨架完整率 | %s | %d/%d |"
        % (_rate_text(report["EV-11"]["rate"]), report["EV-11"]["complete"],
           report["EV-11"]["total"]),
        "| EV-12 页面上下文覆盖率 | %s | %d/%d |"
        % (_rate_text(report["EV-12"]["rate"]), report["EV-12"]["covered"],
           report["EV-12"]["total"]),
        "| EV-13 规则校验通过率 | %s | %d/%d，命中规则 %d 条 |"
        % (_rate_text(report["EV-13"]["rate"]), report["EV-13"]["passed"],
           report["EV-13"]["total"], report["EV-13"]["rule_violation_total"]),
        "| EV-14 分歧复核 | %s | %s |"
        % (_rate_text(report["EV-14"]["confirm_rate"]),
           _ev14_text(report["EV-14"])),
        "| EV-15 OCR-结构交叉一致率 | %s | %s |"
        % (_rate_text(report["EV-15"]["rate"]),
           _ev15_text(report["EV-15"])),
        "",
        "## 阻断性与异常",
        "",
        "- 缺失题号：%s" % _id_list(report["coverage"]["missing_ids"]),
        "- 空答案题号：%s" % _id_list(report["EV-1"]["empty_ids"]),
        "- EV-2 未作答/不合规题号：%s"
        % _id_list(report["EV-2"]["missing_ids"]
                   + [item["id"] for item in report["EV-2"]["violations"]]),
        "- 异常留痕：%s" % _anomaly_text(report["anomalies"]),
        "",
    ]
    return "\n".join(lines)


def _id_list(ids):
    """题号列表摘要，超过 30 个时截断。"""
    if not ids:
        return "无"
    prefix = ", ".join(str(item) for item in ids[:30])
    if len(ids) > 30:
        return "%s ...（共 %d 个）" % (prefix, len(ids))
    return prefix


def _anomaly_text(counts):
    """异常码计数摘要。"""
    if not counts:
        return "无"
    return "，".join("%s=%d" % (code, count) for code, count in sorted(counts.items()))
