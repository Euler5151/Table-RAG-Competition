# -*- coding: utf-8 -*-
"""FR-6.3 thinking 题的确定性计算器。

设计要点：大模型只负责产出「取数计划」（每个数值的来源坐标与运算表达式），
算术全部由本模块用 decimal.Decimal 精确执行，避免模型算错加减乘除。
所有失败路径抛 CalculationError，由作答层显式降级并留痕，
不返回 None 或 0 这种看似合法实则错误的结果。

单位换算约定：表格里的 % 视为单位标记而非数值缩放（5.5% 就是 5.5 个百分点），
因此 UNIT_FACTORS 中 % 的系数是 1。金额单位按人民币换算。
"""

import re
import unicodedata
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext


class CalculationError(ValueError):
    """取数计划无法执行：操作数不是数字、运算未知或除数为零。"""


# 单位到「标准单位（元）」的系数。空单位表示原样
UNIT_FACTORS = {
    "": Decimal(1),
    "元": Decimal(1),
    "人民币": Decimal(1),
    "千元": Decimal("1000"),
    "万元": Decimal("10000"),
    "万": Decimal("10000"),
    "百万元": Decimal("1000000"),
    "百万": Decimal("1000000"),
    "亿元": Decimal("100000000"),
    "亿": Decimal("100000000"),
    "%": Decimal(1),
    "％": Decimal(1),
}

FORMULA_OPERATIONS = (
    "sum", "difference", "product", "ratio", "percent", "percent_change",
    "max", "min", "mean",
)

COLUMN_OPERATIONS = ("count", "sum", "max", "min", "mean", "difference")

_FILTER_OPERATORS = (">", ">=", "<", "<=", "==", "!=")

# 单位后缀，按长度降序匹配，避免「万元」被「元」抢先命中
_UNIT_SUFFIXES = sorted(
    (unit for unit in UNIT_FACTORS if unit), key=len, reverse=True)

_CURRENCY_SYMBOLS = "￥¥$€£"

# 纯数字文本：允许千分位逗号、正负号与小数部分
_NUMERIC_PATTERN = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")

# 除法结果保留的小数位，避免无限小数把后续格式化撑爆
_DIVISION_SCALE = Decimal("1e-12")


def detect_unit(text):
    """识别文本尾部单位，返回 (去掉单位后的数字文本, 单位)。

    只识别 UNIT_FACTORS 中登记的单位。没有任何单位时返回 ("原文本", "")。
    """
    cleaned = unicodedata.normalize("NFKC", text).strip()
    for unit in _UNIT_SUFFIXES:
        if cleaned.endswith(unit):
            return cleaned[: -len(unit)].strip(), unit
    return cleaned, ""


def parse_number(text):
    """把表格文本或计划里的数值解析为 Decimal，失败抛 CalculationError。

    支持千分位逗号、货币符号、正负号与小数；区间值（如 "5.5~6.75"）、
    「余量」「—」这类非数值文本直接报错，交由作答层降级。
    """
    if isinstance(text, Decimal):
        return text
    if isinstance(text, (int, float)):
        return Decimal(str(text))
    if text is None:
        raise CalculationError("数值为空，无法参与计算")

    cleaned = unicodedata.normalize("NFKC", str(text)).strip()
    for symbol in _CURRENCY_SYMBOLS:
        cleaned = cleaned.replace(symbol, "")
    cleaned, _unit = detect_unit(cleaned)
    cleaned = cleaned.replace(" ", "")

    if not _NUMERIC_PATTERN.match(cleaned):
        raise CalculationError("文本 %r 不是可参与计算的数字" % (str(text),))

    try:
        return Decimal(cleaned.replace(",", ""))
    except InvalidOperation:
        raise CalculationError("文本 %r 无法解析为 Decimal" % (str(text),))


def convert_unit(value, from_unit, target_unit):
    """把数值从 from_unit 换算到 target_unit。单位未知时抛 CalculationError。"""
    if isinstance(value, str):
        value = parse_number(value)
    if not from_unit or not target_unit or from_unit == target_unit:
        return value
    if from_unit not in UNIT_FACTORS:
        raise CalculationError("未知的源单位 %r" % (from_unit,))
    if target_unit not in UNIT_FACTORS:
        raise CalculationError("未知的目标单位 %r" % (target_unit,))
    return value * UNIT_FACTORS[from_unit] / UNIT_FACTORS[target_unit]


def _divide(numerator, denominator):
    if denominator == 0:
        raise CalculationError("除数为零，无法计算比值")
    with localcontext() as context:
        context.prec = 28
        result = numerator / denominator
    return result.quantize(_DIVISION_SCALE, rounding=ROUND_HALF_UP)


def compute_formula(operation, values):
    """按运算符对一组数值求值。values 至少 1 个，ratio/percent 类需要 2 个。"""
    if operation not in FORMULA_OPERATIONS:
        raise CalculationError("未知的运算 %r，允许值 %s" % (operation, list(FORMULA_OPERATIONS)))
    if not values:
        raise CalculationError("运算 %s 没有任何操作数" % operation)

    numbers = [parse_number(value) if not isinstance(value, Decimal) else value
               for value in values]

    if operation == "sum":
        return sum(numbers, Decimal(0))
    if operation == "difference":
        if len(numbers) < 2:
            raise CalculationError("difference 至少需要 2 个操作数")
        return numbers[0] - sum(numbers[1:], Decimal(0))
    if operation == "product":
        result = Decimal(1)
        for number in numbers:
            result *= number
        return result
    if operation == "ratio":
        if len(numbers) != 2:
            raise CalculationError("ratio 需要且仅需要 2 个操作数，实际 %d 个" % len(numbers))
        return _divide(numbers[0], numbers[1])
    if operation == "percent":
        if len(numbers) != 2:
            raise CalculationError("percent 需要且仅需要 2 个操作数，实际 %d 个" % len(numbers))
        return _divide(numbers[0], numbers[1]) * Decimal(100)
    if operation == "percent_change":
        if len(numbers) != 2:
            raise CalculationError(
                "percent_change 需要 2 个操作数（基期在前、报告期在后），实际 %d 个"
                % len(numbers))
        if numbers[0] == 0:
            raise CalculationError("基期数值为零，无法计算增长率")
        return _divide(numbers[1] - numbers[0], numbers[0]) * Decimal(100)
    if operation == "max":
        return max(numbers)
    if operation == "min":
        return min(numbers)
    return _divide(sum(numbers, Decimal(0)), Decimal(len(numbers)))


def _matches(value, filter_spec):
    """判断一个数值是否满足筛选条件。filter_spec 形如 {"op":">=","value":"1.5"}。"""
    if not filter_spec:
        return True
    operator = filter_spec.get("op")
    if operator not in _FILTER_OPERATORS:
        raise CalculationError("未知的筛选运算符 %r" % (operator,))
    threshold = parse_number(filter_spec.get("value"))

    if operator == ">":
        return value > threshold
    if operator == ">=":
        return value >= threshold
    if operator == "<":
        return value < threshold
    if operator == "<=":
        return value <= threshold
    if operator == "==":
        return value == threshold
    return value != threshold


def is_numeric_text(text):
    """判断文本能否按数值解析，供上层区分数值筛选与文本筛选。"""
    try:
        parse_number(text)
        return True
    except CalculationError:
        return False


def _text_matches(text, filter_spec):
    """按文本等值判断筛选条件，仅用于 count 统计文本列。"""
    operator = filter_spec.get("op")
    if operator not in ("==", "!="):
        raise CalculationError(
            "文本筛选只支持 == 与 !=，实际 %r" % (operator,))
    target = unicodedata.normalize("NFKC", str(filter_spec.get("value"))).strip()
    actual = unicodedata.normalize("NFKC", str(text)).strip()
    if operator == "==":
        return actual == target
    return actual != target


def compute_column(operation, values, filter_spec=None):
    """对整列数值做计数/求和/极值/均值，可带数值筛选条件。"""
    if operation not in COLUMN_OPERATIONS:
        raise CalculationError(
            "列式运算只支持 %s，实际 %r" % (list(COLUMN_OPERATIONS), operation))

    # count 统计文本列取值个数是合法需求（如统计国别为“美国”的行数），
    # 此时筛选值是文本而非数字，需按字符串等值匹配；其余运算仍要求数值筛选
    if filter_spec and operation == "count" and not is_numeric_text(filter_spec.get("value")):
        matched = [value for value in values if _text_matches(value, filter_spec)]
        return Decimal(len(matched))

    # 先校验筛选阈值：数值列为空时下面的 _matches 一次都不会被调用，
    # 若不在此处解析，把文本（如行标签）当筛选值的计划会静默返回 count=0
    if filter_spec:
        parse_number(filter_spec.get("value"))

    numbers = [parse_number(value) for value in values]
    selected = [number for number in numbers if _matches(number, filter_spec)]

    if operation == "count":
        return Decimal(len(selected))
    if not selected:
        raise CalculationError(
            "筛选条件 %r 下没有任何数值，无法执行 %s" % (filter_spec, operation))
    if operation == "sum":
        return sum(selected, Decimal(0))
    if operation == "max":
        return max(selected)
    if operation == "min":
        return min(selected)
    # 列式 difference：整列最大值与最小值之差（如「该列最高值与最低值的差值」）
    if operation == "difference":
        return max(selected) - min(selected)
    return _divide(sum(selected, Decimal(0)), Decimal(len(selected)))


def _plain_text(value):
    """去掉小数尾部零且不用科学计数法表示。"""
    if value == 0:
        return "0"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def format_value(value, decimals=None, suffix=""):
    """把计算结果格式化为答案文本。

    decimals=None 时去掉尾部零（12.30 -> 12.3）；
    给了 decimals 时按四舍五入固定到该小数位（12.30 -> 12.30，保留两位）。
    """
    if not isinstance(value, Decimal):
        value = parse_number(value)

    if decimals is None:
        text = _plain_text(value)
    else:
        if decimals < 0:
            raise CalculationError("decimals 不能为负数: %r" % (decimals,))
        quantum = Decimal(1).scaleb(-int(decimals))
        text = format(value.quantize(quantum, rounding=ROUND_HALF_UP), "f")

    return "%s%s" % (text, suffix or "")
