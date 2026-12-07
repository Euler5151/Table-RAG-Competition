# -*- coding: utf-8 -*-
"""FR-6.3 thinking 题作答。

两条路径按题目意图二次分流：
  计算型  answer_format=number：模型只产出取数计划（坐标 + 运算），
          由 calculator 用 Decimal 精确执行，模型不直接做算术；
  枚举/理解型  string / json_array：走 extract 的文本通道，
          这类题是「是否包含」「哪个牌号」「由哪些项组成」，不是四则运算。

计划执行失败（坐标不存在、区间值无法参与运算、除数为零）时：
先按 FR-3.11 补取所需行列并重放一次，仍失败则记 PlanResolveFailed 并转视觉直答。
这条降级路径是 spec 明确规定的，不是静默兜底。
"""

import os

from .. import anomaly_log, table_view
from ..calculator import (
    COLUMN_OPERATIONS, FORMULA_OPERATIONS,
    CalculationError, compute_column, compute_formula, convert_unit,
    detect_unit, format_value, is_numeric_text, parse_number,
)
from ..qwen_client import QwenCallError, extract_json
from ..table_fetch import TableFetchError
from . import AnswerError
from .cache import SampleCache
from .context import context_digest, payload_line, table_summaries


class PlanError(RuntimeError):
    """取数计划无法执行：结构非法、坐标缺失或引用不到表格。

    stats 记录失败前已解析的操作数与命中数，供 EV-6 统计计划坐标命中率。
    """

    def __init__(self, message, stats=None):
        super().__init__(message)
        self.stats = stats or {}


class ThinkingAnswerer:
    """thinking 题作答器。"""

    def __init__(self, config, client, fetcher, anomaly_logger=None,
                 prompt_dir=None, cache=None, extract=None):
        self.config = config
        self.client = client
        self.fetcher = fetcher
        self.anomaly_logger = anomaly_logger
        self.model = config.require("models.text")
        self.max_tokens = config.require("solve.plan_max_tokens")
        self.sample_temperature = config.require("solve.sample_temperature")
        self.prompt_version = config.prompt_version("thinking_plan")
        self.cache = cache or SampleCache(config.path("paths.response_cache"))

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        path = os.path.join(prompt_dir, "thinking_plan_%s.txt" % self.prompt_version)
        if not os.path.isfile(path):
            raise AnswerError("thinking 计划 Prompt 不存在: %s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            self.prompt = handle.read().strip()

        self.extract = extract
        self.prompt_dir = prompt_dir

    # -------------------- 主入口 --------------------

    def answer(self, question, records, page_contexts, samples, use_cache=True):
        """返回 {"samples", "channel", "plans", "fetch"}。"""
        if question.answer_format != "number":
            if self.extract is None:
                raise AnswerError(
                    "thinking 题的枚举/理解路径需要 extract 作答器，当前未注入")
            result = self.extract.answer(
                question, records, page_contexts, samples, use_cache,
                stage="answer_thinking_text")
            result["channel"] = "thinking_text"
            return result

        return self._answer_calc(question, records, samples, use_cache)

    # -------------------- 计算型 --------------------

    def _answer_calc(self, question, records, samples, use_cache):
        if not records:
            raise AnswerError(
                "题目 %d 需要取数计划，但该文件没有可用表格" % question.id)

        context = table_view.render_records(records)
        payload = payload_line(question, {"tables": table_summaries(records)})
        prompt_text = "%s\n\n%s\n\n【表格上下文】\n%s" % (self.prompt, payload, context)
        digest = context_digest(prompt_text)
        messages = [{"role": "user", "content": prompt_text}]

        plans = []
        answers = []
        fetch_notes = []
        plan_stats = []

        for index in range(samples):
            plan = self._load_plan(question, messages, index, digest, use_cache)
            plans.append(plan)
            try:
                value, stats = self._execute_plan(plan, records, fetch_notes, use_cache)
            except PlanError as error:
                error.stats = dict(error.stats, plan=plan, sample_index=index)
                self.anomaly_logger.record(
                    anomaly_log.PLAN_RESOLVE_FAILED,
                    "取数计划执行失败（补取后仍不成立）: %s" % error,
                    id=question.id,
                    file_name=question.resolved_file_name or question.raw_file_name,
                    plan=plan,
                )
                raise PlanError(
                    "题目 %d 的取数计划无法执行，转视觉直答: %s" % (question.id, error),
                    stats=error.stats)

            plan_stats.append(stats)
            answers.append(format_value(
                value, plan.get("decimals"), plan.get("suffix") or ""))

        return {
            "samples": answers,
            "channel": "thinking_calc",
            "plans": plans,
            "fetch": fetch_notes,
            "plan_stats": plan_stats,
        }

    def _load_plan(self, question, messages, index, digest, use_cache):
        """取一次采样对应的取数计划，原始响应按 FR-8.5 缓存。"""
        stage = "answer_thinking_plan"
        key = (question.id, stage, self.prompt_version, self.model, index, digest)
        cached = self.cache.load(key) if use_cache else None
        if cached is not None:
            self.client.ledger.record(
                stage=stage, model=self.model, cached=True,
                question_type=question.question_type, question_id=question.id)
            raw = cached.get("text", "")
        else:
            raw = self.client.chat(
                messages, model=self.model, stage=stage,
                temperature=self.sample_temperature, max_tokens=self.max_tokens,
                question_type=question.question_type, question_id=question.id,
            )
            self.cache.save(key, {"text": raw})

        try:
            plan = extract_json(raw)
        except QwenCallError as error:
            raise PlanError("取数计划不是合法 JSON: %s" % error,
                            {"mode": None, "operands": 0, "resolved": 0,
                             "parse_failed": True})
        if not isinstance(plan, dict):
            raise PlanError("取数计划应为 JSON 对象，实际 %r" % type(plan).__name__,
                            {"mode": None, "operands": 0, "resolved": 0,
                             "parse_failed": True})
        return plan

    # -------------------- 计划执行 --------------------

    def _record(self, records, table_id):
        for record in records:
            if record.table_id == table_id:
                return record
        raise PlanError("计划引用的 table_id=%r 不在候选表格中" % (table_id,))

    @staticmethod
    def _cell_text(record, row, col):
        """按坐标取单元格文本；合并区域内的坐标返回该合并单元格的文本。"""
        for cell in record.cells:
            if cell.row <= row < cell.row + cell.rowspan and \
                    cell.col <= col < cell.col + cell.colspan:
                return cell.text
        return None

    def _ensure_row(self, record, row, fetch_notes, use_cache):
        """确保目标行已物化：未取回时按 FR-3.11 补取（FR-6.3 的补取重放）。"""
        if record.is_complete or record.has_rows([row]):
            return
        try:
            self.fetcher.fetch_rows(record, [row], use_cache=use_cache)
        except TableFetchError as error:
            raise PlanError("补取行 %d 失败: %s" % (row, error))
        fetch_notes.append({"table_id": record.table_id, "rows": [row],
                            "reason": "计划引用的行尚未物化"})

    def _column_values(self, record, col, fetch_notes, use_cache, keep_text=False):
        """取整列数据行的文本值。

        列式运算（计数/条件筛选/极值）必须基于整列数据（FR-6.3），
        不能只取计划里点名的几行。非数值单元格（—、余量）默认由调用方过滤；
        keep_text=True 时保留原始文本，供文本列等值计数使用。
        """
        if col is None or col < 0 or col >= record.col_count:
            raise PlanError("计划引用的列 %r 越界（col_count=%d）"
                            % (col, record.col_count))

        rows = list(range(record.header_depth, record.row_count))
        if not rows:
            raise PlanError("表格 %s 没有数据行" % record.table_id)
        if not record.has_rows(rows):
            try:
                self.fetcher.fetch_rows(record, rows, cols=[col], use_cache=use_cache)
            except TableFetchError as error:
                raise PlanError(
                    "整列取数失败（col=%d）: %s" % (col, error))
            fetch_notes.append({"table_id": record.table_id, "rows": rows,
                                "cols": [col], "reason": "列式运算需要整列数据"})

        values = []
        seen = set()
        for cell in record.cells:
            if cell.col <= col < cell.col + cell.colspan and \
                    record.header_depth <= cell.row < record.row_count:
                position = (cell.row, cell.col)
                if position in seen:
                    continue
                seen.add(position)
                values.append(cell.text)

        # 统计文本列（如国别）时不能丢弃非数值单元格，否则计数恒为 0
        if keep_text:
            return values

        numeric = []
        skipped = []
        for text in values:
            try:
                parse_number(text)
            except CalculationError:
                skipped.append(text)
                continue
            numeric.append(text)
        if skipped:
            fetch_notes.append({"table_id": record.table_id, "col": col,
                                "skipped_non_numeric": len(skipped)})
        return numeric

    @staticmethod
    def _resolve_mode(plan):
        """容错解析计划的 mode 与 operation，返回 (mode, operation, 实际写法)。

        v1 Prompt 要求 mode 取 formula / column、运算名放在 operation，但实测
        模型会把运算名直接写进 mode（如 {"mode":"count","column":{...}}、
        {"mode":"difference","operands":[...]}），或省略 mode 只给 operation。
        这类计划本身信息完整，仅字段错位，因此按计划结构回推真实模式并把
        运算名归位到 operation；结构无法判定时 mode 返回 None，由调用方报错。
        """
        raw_mode = plan.get("mode")
        operation = plan.get("operation")
        operands = plan.get("operands")
        column = plan.get("column")
        has_operands = isinstance(operands, list) and bool(operands)
        has_column = isinstance(column, dict)

        if raw_mode in ("unsupported", "formula", "column"):
            return raw_mode, operation, raw_mode

        # mode 缺失或为空：按 operands / column 的存在与否回推
        if raw_mode is None or raw_mode == "":
            if has_operands:
                return "formula", operation, raw_mode
            if has_column:
                return "column", operation, raw_mode
            return None, operation, raw_mode

        if isinstance(raw_mode, str):
            name = raw_mode.strip().lower()
            # 运算名写进 mode：优先按与该运算匹配的容器确定模式
            if name in COLUMN_OPERATIONS and has_column:
                return "column", operation or name, raw_mode
            if name in FORMULA_OPERATIONS and has_operands:
                return "formula", operation or name, raw_mode
            if has_operands:
                return "formula", operation or name, raw_mode
            if has_column:
                return "column", operation or name, raw_mode
        return None, operation, raw_mode

    def _execute_plan(self, plan, records, fetch_notes, use_cache):
        """执行取数计划，返回 (未格式化的 Decimal, 统计)。

        统计用于 EV-6：operands 为计划声明的坐标数，resolved 为实际命中的坐标数。
        """
        mode, operation, raw_mode = self._resolve_mode(plan)
        stats = {"mode": mode if mode else raw_mode, "operation": operation,
                 "operands": 0, "resolved": 0}
        if mode and mode != raw_mode:
            # 留痕：该计划原本把运算名写进了 mode，已按结构纠正
            stats["mode_reported"] = raw_mode

        try:
            if mode == "unsupported":
                raise PlanError("模型声明该题无法用单个取数计划表达", stats)
            if mode == "formula":
                return self._execute_formula(
                    plan, operation, records, fetch_notes, use_cache, stats), stats
            if mode == "column":
                return self._execute_column(
                    plan, operation, records, fetch_notes, use_cache, stats), stats
            raise PlanError("未知的计划模式 %r" % (mode,), stats)
        except PlanError as error:
            if not error.stats:
                error.stats = stats
            raise
        except CalculationError as error:
            # 运算前置条件不成立（筛选后无数值、除数为零、文本非数字）
            # 与坐标不命中同等对待：记 PlanResolveFailed 后转视觉直答
            raise PlanError("取数计划计算失败: %s" % error, stats)

    def _execute_formula(self, plan, operation, records, fetch_notes, use_cache, stats):
        operands = plan.get("operands")
        if not isinstance(operands, list) or not operands:
            raise PlanError("formula 模式缺少 operands")
        stats["operands"] = len(operands)

        target_unit = plan.get("target_unit") or plan.get("unit") or ""
        values = []
        for operand in operands:
            if not isinstance(operand, dict):
                raise PlanError("operand 不是对象: %r" % (operand,))
            record = self._record(records, operand.get("table_id"))
            row = operand.get("row")
            col = operand.get("col")
            if not isinstance(row, int) or not isinstance(col, int):
                raise PlanError("operand 的 row/col 必须是整数: %r" % (operand,))
            if row < record.header_depth or row >= record.row_count:
                raise PlanError("operand 行 %d 不在数据行区间 [%d, %d)"
                                % (row, record.header_depth, record.row_count))

            self._ensure_row(record, row, fetch_notes, use_cache)
            text = self._cell_text(record, row, col)
            if text is None:
                raise PlanError("坐标 (%d, %d) 在表格 %s 中不存在"
                                % (row, col, record.table_id))
            stats["resolved"] += 1

            _numeric, unit = detect_unit(text)
            value = parse_number(_numeric)
            values.append(convert_unit(value, unit, target_unit) if target_unit else value)

        return compute_formula(operation, values)

    def _execute_column(self, plan, operation, records, fetch_notes, use_cache, stats):
        stats["operands"] = 1
        column = plan.get("column")
        if not isinstance(column, dict):
            raise PlanError("column 模式缺少 column 对象")
        filter_spec = column.get("filter")
        # 文本列的等值计数（如“属于美国的产品有多少个”）需要保留原始文本值
        keep_text = (operation == "count" and isinstance(filter_spec, dict)
                     and not is_numeric_text(filter_spec.get("value")))
        record = self._record(records, column.get("table_id"))
        values = self._column_values(record, column.get("col"), fetch_notes,
                                     use_cache, keep_text=keep_text)
        stats["resolved"] = 1
        stats["column_values"] = len(values)
        return compute_column(operation, values, filter_spec)
