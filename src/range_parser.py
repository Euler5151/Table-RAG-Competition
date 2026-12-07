# -*- coding: utf-8 -*-
"""structure 题恢复范围解析。

把中文题目文本解析为行集合与列集合，供 structure_assembler 按 SR-4 选取单元格。

实测 tests.xlsx 中 39 道 structure 题的表述共三类：
  整表恢复   1 道：请恢复 90.png 中的整个表格。
  表头行恢复 33 道：请恢复 X 中「表名」的表头行结构。
  显式行列   5 道：恢复一下 第一行 和 前3列的表格结构 / 恢复前2行和第一列 等

行集合与列集合各自独立扫描后取并集，因此分隔符是「和」「，」还是空格都不影响解析。
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet


class RangeKind(Enum):
    """恢复范围的三种类型。"""

    FULL = "full"
    HEADER = "header"
    EXPLICIT = "explicit"


@dataclass(frozen=True)
class RecoveryRange:
    """解析结果。

    kind 为 HEADER 时 rows / cols 均为空，实际行范围由
    TableRecord.header_depth 在组装阶段决定。
    """

    kind: RangeKind
    rows: FrozenSet[int] = frozenset()
    cols: FrozenSet[int] = frozenset()

    def describe(self):
        """返回可读的范围描述，用于日志与明细产物。"""
        if self.kind is RangeKind.FULL:
            return "整个表格"
        if self.kind is RangeKind.HEADER:
            return "表头行（层数由 header_depth 决定）"
        return "行=%s 列=%s" % (
            sorted(self.rows),
            sorted(self.cols),
        )


class RangeParseError(ValueError):
    """题目文本中识别不出任何恢复范围。"""


# 阿拉伯数字或中文数字。中文数字额外支持「两」以及含「十」的组合
_NUMBER = r"(?:[0-9]+|[零一二两三四五六七八九十]+)"

_CN_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

# 「前 N 行」表示第 0 到第 N-1 行，「第 N 行」表示第 N-1 行。列同理，靠末尾量词区分
_ROW_PATTERN_FIRST = re.compile(r"前\s*(" + _NUMBER + r")\s*行")
_ROW_PATTERN_INDEX = re.compile(r"第\s*(" + _NUMBER + r")\s*行")
_COL_PATTERN_FIRST = re.compile(r"前\s*(" + _NUMBER + r")\s*列")
_COL_PATTERN_INDEX = re.compile(r"第\s*(" + _NUMBER + r")\s*列")

_FULL_PATTERN = re.compile(r"整个表格|整张表格|完整的表格|整个表|整表|全表")
_HEADER_PATTERN = re.compile(r"表头行|表头")


def parse_chinese_number(token):
    """把阿拉伯数字或中文数字字符串转为 int。

    支持 0~99 的中文写法，包括「十」「十一」「二十」「二十三」。
    无法识别的字符抛 RangeParseError，不做猜测。
    """
    token = token.strip()
    if token.isdigit():
        return int(token)

    if "十" in token:
        left, _, right = token.partition("十")
        tens = _CN_DIGITS[left] if left else 1
        ones = _CN_DIGITS[right] if right else 0
        return tens * 10 + ones

    value = 0
    for char in token:
        if char not in _CN_DIGITS:
            raise RangeParseError("无法识别的中文数字字符: %r（来自 %r）" % (char, token))
        value = value * 10 + _CN_DIGITS[char]
    return value


def _collect(question, first_pattern, index_pattern):
    """按「前 N」与「第 N」两类表述收集序号集合，序号统一转为从 0 开始。"""
    indices = set()
    for match in first_pattern.finditer(question):
        count = parse_chinese_number(match.group(1))
        indices.update(range(count))
    for match in index_pattern.finditer(question):
        indices.add(parse_chinese_number(match.group(1)) - 1)
    return frozenset(i for i in indices if i >= 0)


def parse_range(question):
    """解析题目文本中的恢复范围。

    判定优先级为 FULL > HEADER > EXPLICIT：
      FULL   命中「整个表格」等表述，返回全部单元格
      HEADER 命中「表头行」，行范围留待组装阶段按 header_depth 展开
      EXPLICIT 扫描全部「前 N 行 / 第 N 行 / 前 N 列 / 第 N 列」并取并集

    三者都不命中时抛 RangeParseError，由调用方按 spec FR-6.1 记录
    RangeParseFailed 异常，不在本函数内静默降级。
    """
    text = question.strip()

    if _FULL_PATTERN.search(text):
        return RecoveryRange(RangeKind.FULL)

    if _HEADER_PATTERN.search(text):
        return RecoveryRange(RangeKind.HEADER)

    rows = _collect(text, _ROW_PATTERN_FIRST, _ROW_PATTERN_INDEX)
    cols = _collect(text, _COL_PATTERN_FIRST, _COL_PATTERN_INDEX)

    if not rows and not cols:
        raise RangeParseError("题目文本中未识别出任何恢复范围: %r" % question)

    return RecoveryRange(RangeKind.EXPLICIT, rows, cols)
