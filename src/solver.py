# -*- coding: utf-8 -*-
"""FR-6 / FR-7 / FR-8 的作答编排。

单题流程：
  定位（FR-5）-> 路由（FR-6）-> 采样作答 -> 规范化后投票（FR-8）-> 写明细

逐题明细追加写 solve_detail.jsonl，包含定位结果、采样原文、规范化结果、
投票统计与一致性，满足 NFR-7「可单题回放」，也是 Phase 5 评测与提交的数据源。
"""

import json
import os
import traceback

from . import anomaly_log, doc_loader, question_router, recheck, rules, voting
from .answerer import AnswerError
from .answerer.context import page_images
from .answerer.extract import ExtractAnswerer
from .answerer.thinking import PlanError, ThinkingAnswerer
from .doc_loader import DocLoadError
from .html_table import TableDataIncomplete
from .qwen_client import QwenCallError
from .range_parser import RangeKind, RangeParseError, RecoveryRange, parse_range
from .structure_assembler import StructureAssemblyError, assemble, resolve_selection
from .table_fetch import TableFetcher, TableFetchError
from .table_retriever import TableRetriever


class Solver:
    """把题目清单跑成逐题答案明细。"""

    def __init__(self, config, client, store, anomalies, prompt_dir=None,
                 detail_path=None):
        self.config = config
        self.client = client
        self.store = store
        self.anomalies = anomalies
        self.detail_path = detail_path or config.path("paths.solve_detail")

        self.retriever = TableRetriever(
            config, client, store, anomalies, prompt_dir=prompt_dir)
        self.fetcher = TableFetcher(
            config, client, anomalies, prompt_dir=prompt_dir)
        self.extract = ExtractAnswerer(
            config, client, self.fetcher, anomalies, prompt_dir=prompt_dir)
        self.thinking = ThinkingAnswerer(
            config, client, self.fetcher, anomalies, prompt_dir=prompt_dir,
            extract=self.extract)

        self.normalize_options = config.normalize_options()
        self.default_samples = config.require("solve.samples")
        self.threshold = config.require("solve.consistency_threshold")
        self.rules_options = config.rules_options()
        self.recheck_options = config.recheck_options()
        # 强制仲裁开关：忽略「采样有无分歧」，对全部客观格式题都做交叉复核。
        # 默认关闭，仅在需要排查高一致性答案漂移时由 CLI 打开
        self.recheck_all = False
        self.final_temperature = config.require("solve.final_temperature")

        directory = os.path.dirname(self.detail_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    # -------------------- 主入口 --------------------

    def solve(self, questions, samples=None, use_cache=True, reset_detail=True):
        """逐题作答并写明细，返回汇总 dict。"""
        if reset_detail and os.path.exists(self.detail_path):
            os.remove(self.detail_path)

        sample_count = samples or self.default_samples
        summary = {
            "questions": 0,
            "by_route": {},
            "by_type": {},
            "low_confidence": [],
            "empty": [],
            "consistency": [],
            "vision": 0,
            "skipped": 0,
        }

        for question in questions:
            try:
                entry = self._solve_one(question, sample_count, use_cache)
            except Exception as error:
                # 批处理护栏：单题出现未预期异常时留全量堆栈并继续，
                # 避免 908 题的长跑因一题中断；该题按空答案参与提交
                file_name = question.resolved_file_name or question.raw_file_name
                self.anomalies.record(
                    anomaly_log.ANSWER_FAILED,
                    "未预期异常，该题提交空字符串: %s: %s"
                    % (type(error).__name__, error),
                    id=question.id, file_name=file_name,
                    traceback=traceback.format_exc()[-1200:],
                )
                entry = {
                    "id": question.id,
                    "file_name": file_name,
                    "question_type": question.question_type,
                    "answer_format": question.answer_format,
                    "question": question.question,
                    "route": {"channel": "failed",
                              "reason": "%s: %s" % (type(error).__name__, error)},
                    "answer": "",
                    "consistency": 0.0,
                    "samples": [""],
                }
            self._write_detail(entry)
            self._accumulate(summary, entry)

        return summary

    def _accumulate(self, summary, entry):
        summary["questions"] += 1
        route = entry.get("route", {}).get("channel", "skipped")
        summary["by_route"][route] = summary["by_route"].get(route, 0) + 1
        question_type = entry["question_type"]
        summary["by_type"][question_type] = summary["by_type"].get(question_type, 0) + 1

        if route == "skipped":
            summary["skipped"] += 1
            return
        if route.endswith("vision"):
            summary["vision"] += 1

        consistency = entry.get("consistency")
        if isinstance(consistency, (int, float)):
            summary["consistency"].append(float(consistency))
        if entry.get("answer", "") == "":
            summary["empty"].append(entry["id"])
        if isinstance(consistency, (int, float)) and consistency < self.threshold:
            summary["low_confidence"].append(entry["id"])

    def _write_detail(self, entry):
        with open(self.detail_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # -------------------- 单题 --------------------

    def _solve_one(self, question, samples, use_cache):
        file_name = question.resolved_file_name or question.raw_file_name
        entry = {
            "id": question.id,
            "file_name": file_name,
            "question_type": question.question_type,
            "answer_format": question.answer_format,
            "question": question.question,
            "prompt_versions": {
                "table_locate": self.config.prompt_version("table_locate"),
                "extract_text": self.config.prompt_version("extract_text"),
                "extract_vision": self.config.prompt_version("extract_vision"),
                "thinking_plan": self.config.prompt_version("thinking_plan"),
            },
        }

        if not question.answerable:
            entry.update({
                "route": {"channel": "skipped",
                          "reason": "DA-1 文件未解析，按赛题只能提交空字符串"},
                "answer": "",
                "consistency": 0.0,
            })
            return entry

        try:
            locate = self.retriever.locate(question)
            records = self._records_for(question, locate)
        except (QwenCallError, AnswerError) as error:
            # 定位阶段的云端调用失败：该题留痕并提交空字符串，不阻断整批
            self.anomalies.record(
                anomaly_log.ANSWER_FAILED,
                "表格定位失败，该题提交空字符串: %s" % error,
                id=question.id, file_name=entry["file_name"])
            entry.update({"route": {"channel": "failed", "reason": str(error)},
                          "answer": "", "consistency": 0.0, "samples": [""]})
            return entry

        decision = question_router.route_question(
            question, records, locate, self.config)
        entry["locate"] = locate.to_dict()
        entry["route"] = decision.to_dict()

        try:
            self._dispatch(question, records, decision, entry, samples, use_cache)
        except (PlanError, AnswerError, TableFetchError) as error:
            # 文本链路失败（取数计划不成立、缺少表格或页图）时转视觉直答
            self.anomalies.record(
                anomaly_log.PLAN_RESOLVE_FAILED,
                "文本通道作答失败，转视觉直答: %s" % error,
                id=question.id, file_name=entry["file_name"])
            stats = getattr(error, "stats", None)
            if stats:
                entry["plan_stats"] = [stats]
            self._solve_vision(question, records, entry, samples, use_cache,
                               stage="answer_%s_vision" % decision.channel)
        except (QwenCallError, DocLoadError) as error:
            # 云端调用或页图渲染在重试后仍失败：留痕并提交空字符串，不阻断整批
            self.anomalies.record(
                anomaly_log.ANSWER_FAILED,
                "作答链路异常，该题提交空字符串: %s" % error,
                id=question.id, file_name=entry["file_name"],
                channel=decision.channel)
            entry.update({"answer": "", "consistency": 0.0, "samples": [""]})

        try:
            self._maybe_disagreement_recheck(
                question, records, entry, samples, use_cache)
        except Exception as error:
            # 复核为附加校验：自身异常只留痕，绝不能影响已生成的答案
            self.anomalies.record(
                anomaly_log.DISAGREEMENT_RECHECK_SKIPPED,
                "分歧复核执行异常，保留原众数答案: %s: %s"
                % (type(error).__name__, error),
                id=question.id, file_name=entry["file_name"],
                traceback=traceback.format_exc()[-800:],
            )

        self._snapshot_ocr_crosscheck(records, entry)

        try:
            self._apply_rule_checks(question, records, entry)
        except Exception as error:
            # 规则校验为 best-effort：自身异常只留痕，绝不能影响已生成的答案
            self.anomalies.record(
                anomaly_log.ANSWER_FAILED,
                "规则校验异常，忽略不影响作答: %s: %s"
                % (type(error).__name__, error),
                id=question.id, file_name=entry["file_name"],
                traceback=traceback.format_exc()[-800:],
            )
        return entry

    def _snapshot_ocr_crosscheck(self, records, entry):
        """把本次作答所用表格的 OCR 交叉结论快照进 solve_detail。

        P2 的交叉发生在 TableFetcher.fetch_rows 后段，结论只存在内存 record 上；
        cmd_solve 关闭表格库时不回写 store，若不在此快照，EV-15 将永远读不到数据。
        多表时按 table_id 去重，只记录真正做过交叉的表。
        """
        snapshots = {}
        for record in records or []:
            payload = getattr(record, "ocr_crosscheck", None)
            if payload:
                snapshots[record.table_id] = payload
        if snapshots:
            entry["ocr_crosscheck"] = snapshots

    def _maybe_disagreement_recheck(self, question, records, entry, samples,
                                    use_cache):
        """P1 分歧样本交叉复核（spec 8.6）。

        条件：consistency 低于触发阈值且答案格式客观（recheck.should_recheck）。
        动作：换一个「证据源」复核一次，而不是换提示词。
          - 原通道基于表格结构（text / thinking_text / thinking_calc / structure）
            -> 复核走页图视觉通道（像素证据）
          - 原通道基于页图（vision / thinking_vision / thinking_calc_vision）
            -> 复核走表格结构通道（Cell 文本证据）
          页面上下文只是页眉页脚与版面描述、不含数值，不能作为证据源。
        裁决：
          - 一致 -> 采纳众数并把 consistency 提到 confirm_consistency（提置信）
          - 不一致 -> 保留众数并把该题升级为可疑（DisagreementUnresolved 留痕，
            交 P2/P3），绝不直接覆盖答案
          - 无法判定 -> 记 DisagreementRecheckSkipped 并保留原答案

        复核结果整段写入 entry["recheck"]，含原始采样，支持单题回放（NFR-7）。
        """
        options = self.recheck_options
        if not recheck.should_recheck(
                entry, options, ignore_consistency=self.recheck_all):
            return

        # 页图按需构建：只有确定要走视觉复核时才渲染，避免无谓的图片读取
        images = []
        channel = recheck.pick_channel(
            entry, has_records=bool(records), has_page_images=True)
        if channel == "vision":
            images = page_images(question, records, self.config)
            if not images:
                channel = None

        if channel is None:
            entry["recheck"] = {
                "status": "skipped",
                "reason": "没有与证据源不同的复核通道"
                          "（原通道为视觉时缺表格结构，为文本时缺页图）",
                "original_answer": entry.get("answer"),
                "original_consistency": entry.get("consistency"),
            }
            self.anomalies.record(
                anomaly_log.DISAGREEMENT_RECHECK_SKIPPED,
                "分歧题缺少差异化复核通道，未复核、保留原众数答案",
                id=question.id, file_name=entry["file_name"],
                channel=entry.get("detail_channel", ""),
                consistency=entry.get("consistency"),
            )
            return

        raw_samples = None

        if channel == "vision":
            stage = "answer_recheck_vision"
            raw_samples = self.extract.answer_vision(
                question, images, options.samples, use_cache, stage=stage)
        else:
            stage = "answer_recheck_table"
            result = self.extract.answer(
                question, records, [], options.samples, use_cache,
                stage=stage, temperature=self.final_temperature)
            raw_samples = result["samples"]

        # 复核投票用独立静默日志器：复核采样噪声不应污染正式异常统计
        outcome = voting.vote(
            raw_samples, question.answer_format, self.normalize_options,
            self.threshold, None, question.id, entry["file_name"])
        verdict = recheck.judge(
            entry.get("answer", ""), outcome.answer, question.answer_format,
            self.normalize_options)

        record = {
            "status": verdict,
            "channel": channel,
            "stage": stage,
            "original_channel": entry.get("detail_channel", ""),
            "original_answer": entry.get("answer"),
            "original_consistency": entry.get("consistency"),
            "sample": outcome.answer,
            "raw_samples": raw_samples,
        }
        if verdict == recheck.CONFIRMED:
            # 原众数被另一条通道独立确认：提高置信，答案本身不变
            entry["consistency"] = options.confirm_consistency
            record["applied"] = True
            record["rule"] = "confirmed_raise_confidence"
        else:
            record["applied"] = False
        entry["recheck"] = record

        if verdict == recheck.MISMATCH:
            self.anomalies.record(
                anomaly_log.DISAGREEMENT_UNRESOLVED,
                "复核通道给出不同答案，原众数保留并升级为可疑: %r vs %r"
                % (record["original_answer"], record["sample"]),
                id=question.id, file_name=entry["file_name"],
                channel=channel, stage=stage,
                consistency=record["original_consistency"],
            )
        elif verdict == recheck.INVALID:
            self.anomalies.record(
                anomaly_log.DISAGREEMENT_RECHECK_SKIPPED,
                "复核答案为空或无法规范化，本次复核无结论，保留原众数",
                id=question.id, file_name=entry["file_name"],
                channel=channel, stage=stage,
            )

    def _apply_rule_checks(self, question, records, entry):
        """P0 业务规则校验：只写 rule_flags 与 RuleViolation 异常，不修改答案。

        spec 8.6：规则引擎绝不替代 VLM，发现异常时仅标记可疑 Cell 坐标，
        交 P1/P2 决定是否触发复核。rule_flags 写入 solve_detail 供后续消费。
        """
        entry["rule_flags"] = []
        if not self.rules_options.enabled:
            return
        violations = rules.check(entry, question.question, records, self.rules_options)
        for violation in violations:
            entry["rule_flags"].append(violation.rule_code)
            self.anomalies.record(
                anomaly_log.RULE_VIOLATION,
                violation.message,
                id=question.id,
                file_name=entry.get("file_name", ""),
                rule_code=violation.rule_code,
                suspicious_cells=list(violation.suspicious_cells),
                detail=violation.detail,
            )

    def _dispatch(self, question, records, decision, entry, samples, use_cache):
        """按路由决策执行对应通道，结果写入 entry。"""
        channel = decision.channel

        if channel == "structure":
            self._solve_structure(question, records, entry)
            return

        if channel in ("extract_vision", "thinking_vision"):
            self._solve_vision(question, records, entry, samples, use_cache,
                               stage="answer_%s" % channel)
            return

        if channel == "extract_page_context":
            contexts = self._page_contexts(question, records)
            entry["page_context_pages"] = [record.page for record in contexts]
            if not contexts:
                self.anomalies.record(
                    anomaly_log.PAGE_CONTEXT_MISSING,
                    "页面上下文题缺少采集结果，转视觉直答",
                    id=question.id, file_name=entry["file_name"])
                self._solve_vision(question, records, entry, samples, use_cache,
                                   stage="answer_extract_page_context_vision")
                return
            result = self.extract.answer(question, records, contexts, samples,
                                         use_cache, stage="answer_extract_text")
            self._vote(question, result, entry)
            self._maybe_vision_recheck(
                question, records, entry, samples, use_cache)
            return

        if channel in ("thinking_calc", "thinking_text"):
            result = self.thinking.answer(question, records, [], samples, use_cache)
        else:
            result = self.extract.answer(question, records, [], samples,
                                         use_cache, stage="answer_extract_text")
        self._vote(question, result, entry)
        self._maybe_vision_recheck(
            question, records, entry, samples, use_cache)

    # -------------------- 数据准备 --------------------

    def _records_for(self, question, locate):
        """定位成功时只取该表；定位失败时取该文件全部表格（FR-5.6）。"""
        file_name = question.resolved_file_name or question.raw_file_name
        if locate.table_id:
            record = self.store.table_by_id(locate.table_id)
            if record is None:
                raise AnswerError(
                    "定位结果 %r 在表格库中不存在" % locate.table_id)
            return [record]
        return self.store.tables_for_file(file_name=file_name)

    def _page_contexts(self, question, records):
        if records:
            return self.store.page_contexts_for_file(records[0].file_md5)
        digest = doc_loader.file_md5(question.resolved_path)
        return self.store.page_contexts_for_file(digest)

    # -------------------- 各通道 --------------------

    def _solve_structure(self, question, records, entry):
        if not records:
            self.anomalies.record(
                anomaly_log.STRUCTURE_RECORD_INVALID,
                "structure 题没有可用表格，无法组装 JSON",
                id=question.id, file_name=entry["file_name"])
            entry.update({"answer": "", "consistency": 0.0, "samples": [""]})
            return

        record = records[0]
        entry["table_id"] = record.table_id
        try:
            recovery = parse_range(question.question)
        except RangeParseError as error:
            self.anomalies.record(
                anomaly_log.RANGE_PARSE_FAILED,
                "恢复范围解析失败，退化为整表结构: %s" % error,
                id=question.id, table_id=record.table_id)
            recovery = RecoveryRange(RangeKind.FULL)
        entry["range"] = recovery.describe()

        try:
            self._ensure_structure_cells(record, recovery)
            answer = assemble(record, recovery, self.normalize_options)
        except (StructureAssemblyError, TableDataIncomplete, TableFetchError) as error:
            self.anomalies.record(
                anomaly_log.STRUCTURE_RECORD_INVALID,
                "structure 答案组装失败: %s" % error,
                id=question.id, table_id=record.table_id)
            entry.update({"answer": "", "consistency": 0.0, "samples": [""]})
            return

        entry.update({
            "answer": answer,
            "consistency": 1.0,
            "samples": [answer],
            "normalized": [answer],
            "counts": {answer: 1},
            "tie": False,
            "invalid_samples": [],
        })

    def _ensure_structure_cells(self, record, recovery):
        """FR-6.1 第 3 步：目标行列未物化时先按 FR-3.11 补取，再组装。"""
        if record.is_complete:
            return

        rows, cols = resolve_selection(record, recovery)
        data_rows = list(range(record.header_depth, record.row_count))
        if rows is None:
            need_rows = data_rows
        else:
            need_rows = sorted(row for row in rows if row >= record.header_depth)
        # 列范围选取需要该范围在每一数据行上的取值，因此按整行取回
        if cols:
            need_rows = data_rows

        if not need_rows:
            return
        self.fetcher.fetch_rows(record, need_rows)
        record.require_cells(rows=need_rows)

    def _solve_vision(self, question, records, entry, samples, use_cache, stage):
        images = page_images(question, records, self.config)
        result = {"samples": self.extract.answer_vision(
            question, images, samples, use_cache, stage=stage),
            "channel": "vision"}
        self._vote(question, result, entry)

    def _maybe_vision_recheck(self, question, records, entry, samples, use_cache):
        """文本通道作答为空时，追加一轮视觉采样复核（防幻觉覆盖正确空答案）。

        采纳视觉答案需同时满足「答案非空」与以下任一条件：
        1) 三次采样完全一致；2) 多数一致（>=0.6）且所有采样票均非空。
        条件 2 针对「页图中确有内容、只是读数/措辞存在分歧」的漏识别题；
        一旦采样中出现空票，说明模型不排除「该项不存在」，此时回滚原空答案。
        原文本通道采样与视觉复核采样均留痕于 entry["vision_recheck"]，支持单题回放。

        设计动机：空答案分两类——陷阱题（页图确无该值，空答案正确）
        与识别漏题（文本通道丢了标题行数量等，视觉可补回）。
        “非空 + 多数一致 + 无空票”门槛确保只在视觉确有依据时覆盖，
        避免陷阱题被视觉幻觉改成错误答案。
        """
        # 仅文本通道空答案触发复核；视觉/结构/失败通道不重复处理
        if entry.get("answer", "") != "":
            return
        channel = entry.get("detail_channel", "")
        if channel not in ("text", "thinking_text", "thinking_calc"):
            return

        # 快照原文本通道结果，用于回滚与回放
        snapshot_keys = ("answer", "consistency", "samples", "normalized",
                         "counts", "tie", "invalid_samples", "detail_channel")
        before = {key: entry.get(key) for key in snapshot_keys}

        try:
            self._solve_vision(question, records, entry, samples, use_cache,
                               stage="answer_extract_empty_recheck")
        except (QwenCallError, DocLoadError, AnswerError, TableFetchError) as error:
            # 视觉复核为 best-effort：调用失败时保留原空答案，不覆盖、不阻断整批
            self.anomalies.record(
                anomaly_log.ANSWER_FAILED,
                "空答案视觉复核失败，保留原空答案: %s" % error,
                id=question.id, file_name=entry["file_name"])
            for key, value in before.items():
                entry[key] = value
            entry["vision_recheck"] = {
                "before": before, "applied": False,
                "error": "%s: %s" % (type(error).__name__, error)}
            return

        after = {key: entry.get(key) for key in snapshot_keys}
        recheck = {"before": before, "after": after}

        vision_answer = entry.get("answer", "")
        vision_consistency = entry.get("consistency")
        # 采纳视觉答案的两种情形（均要求答案非空）：
        # 1) 三次采样完全一致（原判据，最高置信）
        # 2) 多数一致（>=0.6）且所有采样票均非空——页图中确有内容，只是读数或
        #    措辞存在分歧。若采样中出现空票，说明模型不排除「该项不存在」，
        #    保守保留原空答案，避免陷阱题（如页图查无此人）被幻觉成错误值。
        normalized_votes = entry.get("normalized") or []
        has_blank_vote = any(str(vote).strip() == "" for vote in normalized_votes)
        unanimous = vision_consistency == 1.0
        majority_without_blank = (isinstance(vision_consistency, (int, float))
                                  and vision_consistency >= 0.6
                                  and not has_blank_vote)
        if vision_answer != "" and (unanimous or majority_without_blank):
            # 视觉高度确信：采用视觉结果作为最终答案
            recheck["applied"] = True
            recheck["rule"] = "unanimous" if unanimous else "majority_no_blank"
        else:
            # 视觉为空、采样分歧过大或出现空票：回滚原空答案，保留视觉尝试供回放
            for key, value in before.items():
                entry[key] = value
            recheck["applied"] = False
        entry["vision_recheck"] = recheck

    def _vote(self, question, result, entry):
        entry["detail_channel"] = result.get("channel", "")
        if result.get("prefetch"):
            entry["prefetch"] = result["prefetch"]
        if result.get("fetch"):
            entry["fetch"] = result["fetch"]
        if result.get("plans"):
            entry["plans"] = result["plans"]
        if result.get("plan_stats"):
            entry["plan_stats"] = result["plan_stats"]

        outcome = voting.vote(
            result["samples"], question.answer_format, self.normalize_options,
            self.threshold, self.anomalies, question.id, entry["file_name"])
        entry.update(outcome.to_dict())

        if not outcome.answer:
            self.anomalies.record(
                anomaly_log.EMPTY_ANSWER,
                "作答结果为空，提交时将填空字符串",
                id=question.id, file_name=entry["file_name"],
                channel=entry.get("detail_channel", ""))
