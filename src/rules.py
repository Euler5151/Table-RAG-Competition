# -*- coding: utf-8 -*-
"""P0 业务规则引擎与反向校验（spec 8.6）。

纯本地、零云端调用。规则只在发现异常时产出 RuleViolation 标记（含可疑
Cell 坐标），绝不修改最终答案；答案覆盖由后续 P1/P2 消费标记后决定。

规则分两类：
  1. 答案级 check_answer：基于题目表述与已规范化答案做范围/格式校验
     - R_NUMBER_NEGATIVE   number 答案为负（亏损/减少可能合法，仅打标不否决）
     - R_PERCENTAGE_RANGE  题目问百分比但数值越出 [0, 100]
     - R_DATE_FORMAT       题目问日期但答案无法解析为配置的日期格式
  2. 表级反向校验 check_table：合计行 = 子项之和
     - R_TOTAL_MISMATCH    合计单元格与子项求和不符（定位可疑 Cell）

设计纪律（spec 8.5 / 用户规则）：
  - 不做兜底：解析失败 / 数据不完整时直接跳过该校验，不伪造通过或失败
  - 只检查已物化的数据行（is_complete 或 fetched_rows），不臆造缺失值
  - 合计校验采用三候选代数和，任一命中即视为一致：
    ① 分组代数和（上一合计行之后的子项，「其中」行跳过、「减:」行取负）
    ② 上一合计滚动汇总（上一合计值 + 分组代数和，处理嵌套财报的「合计=上一合计+后续项」）
    ③ 全表代数和（表头到当前合计行的全部非合计明细，处理「总计=全部明细之和」）
    兼容「小计=分组之和」「合计=上一合计+后续项」「总计=全部明细之和」三类财报布局
"""

import datetime
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import List, Optional, Tuple

from .normalizer import (DEFAULT_OPTIONS, NormalizeError, NormalizeOptions,
                         normalize_number_text)


@dataclass(frozen=True)
class RulesOptions:
    """规则引擎开关与阈值，全部来自 config.yaml 的 rules 段（FR-11）。"""

    enabled: bool
    total_rel_tolerance: float
    total_abs_tolerance: float
    total_row_keywords: Tuple[str, ...]
    percentage_keywords: Tuple[str, ...]
    date_question_keywords: Tuple[str, ...]
    date_formats: Tuple[str, ...]
    flag_negative_number: bool


@dataclass(frozen=True)
class RuleViolation:
    """单条规则违规。只携带证据，不携带修正动作（修正由 P1/P2 决定）。"""

    rule_code: str
    message: str
    # 可疑单元格坐标，每项 {"row": int, "col": int, "text": str, "table_id": str}
    suspicious_cells: Tuple[dict, ...] = ()
    # 规则附带的结构化上下文（如解析值、求和值），便于 P1/P2 复核
    detail: dict = field(default_factory=dict)


# ---------- 数值解析（复用 normalizer 的战斗测试过的清洗链） ----------


def parse_decimal(text, options: Optional[NormalizeOptions] = None) -> Optional[Decimal]:
    """把文本解析为 Decimal，无法解析时返回 None（不抛异常、不兜底）。

    复用 normalizer.normalize_number_text：剥说明性前缀、压缩空白、去引号、
    取等号后结果、算术表达式本地求值、去货币单位、去千分位。
    空串 / 占位符 / 非数字统一返回 None，由调用方决定是否跳过校验。
    """
    if not isinstance(text, str):
        return None
    try:
        normalized = normalize_number_text(text, options or DEFAULT_OPTIONS)
    except NormalizeError:
        # normalize_number_text 对「非数字文本」显式报错；本函数的契约是
        # 无法解析即返回 None，故在此收敛，由调用方决定是否跳过校验
        return None
    if normalized == "":
        return None
    try:
        return Decimal(normalized)
    except InvalidOperation:
        return None


# ---------- 答案级规则 ----------


def _ends_with_keyword(text, keywords) -> bool:
    """关键词作为后缀或独立出现才算命中，避免「合计」误匹配「组合计提」。

    财报合计行标签形如「合计」「小计」「流动负债合计」「负债和股东权益总计」，
    均以关键词结尾；而明细行「按组合计提坏账准备」虽含子串「合计」却不是合计行。
    先压缩空白再去尾部标点，兼容「总 计」「合计（大写）」等写法。
    """
    if not isinstance(text, str) or not text:
        return False
    t = re.sub(r"\s+", "", text).rstrip("：:()（）.。,，;；")
    return any(t.endswith(kw) for kw in keywords)


def _parseable_date(text: str, formats) -> bool:
    """判断文本能否按任一配置格式解析为日期。"""
    candidate = text.strip()
    for fmt in formats:
        try:
            datetime.datetime.strptime(candidate, fmt)
            return True
        except ValueError:
            continue
    return False


def check_answer(entry: dict, question_text: str, options: RulesOptions) -> List[RuleViolation]:
    """对单题已规范化答案做范围 / 格式校验，返回违规列表（空列表表示通过）。"""
    if not options.enabled:
        return []

    answer = entry.get("answer")
    if not isinstance(answer, str):
        answer = ""
    answer_format = entry.get("answer_format")
    value = parse_decimal(answer) if answer.strip() else None

    violations: List[RuleViolation] = []

    # R_NUMBER_NEGATIVE：number 答案为负。亏损 / 下降可能合法，故仅标记不否决
    if (options.flag_negative_number
            and value is not None
            and answer_format == "number"
            and value < 0):
        violations.append(RuleViolation(
            rule_code="R_NUMBER_NEGATIVE",
            message="number 答案为负数：%s（可能为亏损/减少，仅标记不否决）" % answer,
            detail={"value": str(value)},
        ))

    # R_PERCENTAGE_RANGE：题目问百分比，数值越出 [0, 100]
    if value is not None and any(kw in question_text for kw in options.percentage_keywords):
        if value < 0 or value > 100:
            violations.append(RuleViolation(
                rule_code="R_PERCENTAGE_RANGE",
                message="题目问百分比（命中关键词），答案 %s 越出 [0, 100]" % answer,
                detail={"value": str(value)},
            ))

    # R_DATE_FORMAT：题目问日期，答案无法解析为配置的日期格式
    # json_array / json 答案是多值或结构化（如多个日期、是否含日期字段的布尔列），
    # 不适用单日期格式校验，跳过以免误报
    if (answer.strip()
            and answer_format not in ("json_array", "json")
            and any(kw in question_text for kw in options.date_question_keywords)):
        if not _parseable_date(answer, options.date_formats):
            violations.append(RuleViolation(
                rule_code="R_DATE_FORMAT",
                message="题目问日期（命中关键词），答案 %s 无法解析为配置的日期格式"
                        % answer,
                detail={"formats": list(options.date_formats)},
            ))

    return violations


# ---------- 表级反向校验（合计 = 子项之和） ----------


def _cell_snapshot(cell, table_id: str) -> dict:
    """把可疑单元格序列化为可 JSON 化的坐标快照。"""
    return {
        "row": cell.row,
        "col": cell.col,
        "text": cell.text,
        "table_id": table_id,
    }


def _within_tolerance(total: Decimal, detail_sum: Decimal, options: RulesOptions) -> bool:
    """合计与子项和是否在容差内：abs(diff) <= max(abs_floor, rel * abs(total))。"""
    rel = Decimal(str(options.total_rel_tolerance))
    abs_floor = Decimal(str(options.total_abs_tolerance))
    diff = abs(total - detail_sum)
    threshold = max(abs_floor, rel * abs(total))
    return diff <= threshold


def check_table(record, options: RulesOptions) -> List[RuleViolation]:
    """对一张已物化的表格做合计关系反向校验，返回违规列表。

    只检查 is_complete=True 或 fetched_rows 已覆盖的数据行；任一子项行未
    物化则跳过该合计行的核验（不臆造缺失值，避免误报）。
    """
    if not options.enabled or record is None or not record.cells:
        return []

    header_depth = record.header_depth
    col_count = record.col_count
    row_labels = record.row_labels or []
    keywords = options.total_row_keywords

    # 比率 / 百分比 / 单价类列不可加总（合计行的比率是加权结果，不等于子项和），
    # 按表头命中中英文比率关键词预先排除这些列，避免误报。
    # 英文用词边界匹配，避免把 operate / corporate 等误判为 rate。
    ratio_header_re = re.compile(
        r"比例|率|占比|百分比|比重|单价|均价|人均|%"
        r"|\b(?:rate|ratio|percent|pct|avg|average|mean)\b",
        re.IGNORECASE)
    skip_cols = set()
    for c in range(col_count):
        for h in range(header_depth):
            hcell = record.cell_at(h, c)
            if hcell is not None and hcell.text and ratio_header_re.search(hcell.text):
                skip_cols.add(c)
                break

    def _row_label(r: int) -> str:
        idx = r - header_depth
        return row_labels[idx] if 0 <= idx < len(row_labels) else ""

    def _materialized(r: int) -> bool:
        if record.is_complete:
            return True
        return r in record.fetched_rows or r < header_depth

    def _is_percent_row(r: int) -> bool:
        """行 r 是否为百分比 / 比率指标行（任一单元格含 %）。"""
        for c in range(col_count):
            cell = record.cell_at(r, c)
            if cell is not None and cell.text and "%" in cell.text:
                return True
        return False

    def _is_total_row(r: int) -> bool:
        if _ends_with_keyword(_row_label(r), keywords):
            return True
        # 标签可能落在第 0 列或第 1 列（第 0 列为合并分类列时，标签在第 1 列）
        for col in range(min(2, col_count)):
            cell = record.cell_at(r, col)
            if cell is not None and _ends_with_keyword(cell.text, keywords):
                return True
        return False

    data_rows = list(range(header_depth, record.row_count))
    total_rows = [r for r in data_rows if _is_total_row(r)]
    if not total_rows:
        return []
    # 全部非合计数据行，用于「合计 = 全部明细之和」的候选
    detail_rows_all = [r for r in data_rows if not _is_total_row(r)]

    def _row_tag(r: int) -> str:
        """取行标签文本：优先 row_labels，其次第 0/1 列首个非空单元格。"""
        label = _row_label(r)
        if label:
            return label
        for col in range(min(2, col_count)):
            cell = record.cell_at(r, col)
            if cell is not None and cell.text:
                return cell.text
        return ""

    def _contribution(r: int, c: int):
        """行 r 在列 c 的代数贡献：「其中」行跳过，「减:」行取负，其余取正；非数值返回 None。"""
        tag = re.sub(r"\s+", "", _row_tag(r))
        if tag.startswith("其中"):
            return None  # 子明细，与上一行数值重复，不参与加总
        cell = record.cell_at(r, c)
        if cell is None:
            return None
        if "%" in cell.text:
            return None  # 百分比 / 比率值不参与加总
        value = parse_decimal(cell.text)
        if value is None:
            return None
        if len(tag) >= 2 and tag[0] == "减" and tag[1] in ":：":
            return -value
        return value

    def _signed_sum(rows, c: int):
        """对行集合在列 c 求代数和，返回 (Decimal, 命中项数)；无命中项返回 (None, 0)。"""
        acc = Decimal(0)
        hits = 0
        for x in rows:
            contrib = _contribution(x, c)
            if contrib is None:
                continue
            acc += contrib
            hits += 1
        return (acc, hits) if hits else (None, 0)

    violations: List[RuleViolation] = []
    last_total = header_depth - 1
    for r in total_rows:
        # 上一合计行与当前合计行之间的非合计子项（分组）
        section_rows = [x for x in data_rows
                        if last_total < x < r and not _is_total_row(x)]
        prev_total_row = last_total if last_total >= header_depth else None
        last_total = r

        # 物化校验：子项行未全部物化则对应候选不可用（不臆造缺失值，避免误报）
        section_ok = bool(section_rows) and all(_materialized(x) for x in section_rows)
        grand_rows = [x for x in detail_rows_all if x < r]
        grand_ok = bool(grand_rows) and grand_rows != section_rows and all(
            _materialized(x) for x in grand_rows)
        # 既无分组子项也无全表子项可核验（或子项未物化）：无法判断，跳过不标记
        if not section_ok and not grand_ok:
            continue

        # 候选子项过半为百分比行时，该「合计」通常是派生指标（如归母净利润 = 收入×毛利−费用），
        # 不是子项加总，无法用加总校验，跳过整行避免误报
        cand_rows = section_rows if section_ok else grand_rows
        if cand_rows:
            pct_rows = sum(1 for x in cand_rows if _is_percent_row(x))
            if pct_rows * 2 > len(cand_rows):
                continue

        for c in range(col_count):
            if c in skip_cols:
                continue
            total_cell = record.cell_at(r, c)
            if total_cell is None:
                continue
            total_value = parse_decimal(total_cell.text)
            if total_value is None:
                continue

            matched = False
            # 候选 1：分组代数和 —— 小计 = 本组子项之和（跳过其中、减项取负）
            if not matched and section_ok:
                group_sum, n = _signed_sum(section_rows, c)
                if n and _within_tolerance(total_value, group_sum, options):
                    matched = True
            # 候选 2：上一合计滚动汇总 —— 合计 = 上一合计 + 本组代数和（处理嵌套财报）
            if not matched and prev_total_row is not None and section_ok:
                prev_cell = record.cell_at(prev_total_row, c)
                prev_value = parse_decimal(prev_cell.text) if prev_cell is not None else None
                if prev_value is not None:
                    group_sum, _ = _signed_sum(section_rows, c)
                    if _within_tolerance(total_value, prev_value + group_sum, options):
                        matched = True
            # 候选 3：全表代数和 —— 总计 = 表头到当前行的全部非合计明细之和
            if not matched and grand_ok:
                grand_sum, n = _signed_sum(grand_rows, c)
                if n and _within_tolerance(total_value, grand_sum, options):
                    matched = True
            # 候选 4：合计 = 前若干个相邻子合计之和（如 负债合计 = 流动负债合计 + 长期负债合计）
            if not matched:
                acc = Decimal(0)
                cnt = 0
                for pt in reversed([t for t in total_rows if t < r]):
                    pc = record.cell_at(pt, c)
                    pv = parse_decimal(pc.text) if pc is not None else None
                    if pv is None:
                        continue
                    acc += pv
                    cnt += 1
                    if cnt >= 2 and _within_tolerance(total_value, acc, options):
                        matched = True
                        break
                    if cnt >= 3:
                        break
            if matched:
                continue

            # 各候选都未命中：合计可疑，标记合计格与分组子项格
            suspicious = [_cell_snapshot(total_cell, record.table_id)]
            detail_cells = []
            for dr in section_rows:
                cell = record.cell_at(dr, c)
                if cell is not None:
                    detail_cells.append(cell)
            suspicious.extend(_cell_snapshot(cell, record.table_id)
                              for cell in detail_cells[:50])
            violations.append(RuleViolation(
                rule_code="R_TOTAL_MISMATCH",
                message="合计行 %d 第 %d 列：合计 %s 与子项求和不符（分组 %d 项）"
                        % (r, c, total_value, len(detail_cells)),
                suspicious_cells=tuple(suspicious),
                detail={
                    "row": r,
                    "col": c,
                    "total": str(total_value),
                    "detail_count": len(detail_cells),
                    "truncated_cells": max(0, len(detail_cells) - 50),
                },
            ))

    return violations


# ---------- 组合入口 ----------


def check(entry: dict, question_text: str, records, options: RulesOptions) -> List[RuleViolation]:
    """对单题执行答案级 + 表级全部规则，返回违规列表。"""
    violations = list(check_answer(entry, question_text, options))
    for record in records or []:
        violations.extend(check_table(record, options))
    return violations
