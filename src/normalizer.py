# -*- coding: utf-8 -*-
"""答案规范化。

对应 spec 4.7 FR-7。每条规则都是 NormalizeOptions 上的独立开关（FR-7.7），
以便 spec 6.4 的判分口径探测实验可以单独翻转某一条规则后重新序列化，
而不必重新调用模型。

模块内分两组入口：
  单元格级  normalize_cell_text —— SR-7，structure 题单元格文本规范化
            dump_json           —— SR-8 / FR-7.3 / FR-7.4，固定键序的 JSON 序列化
  答案级    normalize_answer    —— FR-7.1 ~ FR-7.5，按 answer_format 分派
"""

import json
import ast
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


class NormalizeError(ValueError):
    """模型输出无法按声明的 answer_format 规范化。"""


# 带千分位逗号的数字，允许正负号、小数部分，以及逗号后因换行断裂产生的单个空白。
# PDF 单元格常把 125,000 拆成 "125,\n000"，collapse_whitespace 之后会变成 "125, 000"
_THOUSANDS_PATTERN = re.compile(r"^[+-]?\d{1,3}(?:,\s?\d{3})+(?:\.\d+)?$")

# 千分位分隔符本身，以及紧随其后的那个空白
_THOUSANDS_SEPARATOR = re.compile(r",\s?")

# 连续空白（含全角空格、制表符、换行）
_WHITESPACE_PATTERN = re.compile(r"[\s\u3000]+")

# FR-7.5 说明性前缀。三类写法分别处理：
#   1. 「根据表格，」「根据上表可知，」——以出处引出
#   2. 「答案是」「答：」「答案为」——以答案引出
#   3. 「最终答案：」「结果：」——以结果引出
# 前缀后必须出现分隔符或直接结束，避免把「答复」「答案书」这类正文误剥
_PREFIX_PATTERNS = (
    re.compile(r"^根据(?:上述|以上|该|此|本)?(?:表格|表|页图|图片|图)[^。；;，,：:]{0,10}[，,：:]\s*"),
    re.compile(r"^(?:最终答案|答案|结果)\s*(?:是|为)?\s*[：:]\s*"),
    re.compile(r"^(?:最终答案|答案)\s*(?:是|为)\s*"),
    re.compile(r"^答\s*[：:]\s*"),
)

# FR-7.1 货币符号，出现在数字前面时需要剥掉
_CURRENCY_SYMBOLS = "￥¥$€£"

# FR-7.1 单位后缀，只对整体是数字的文本生效
_UNIT_SUFFIX_PATTERN = re.compile(
    r"\s*(?:人民币|亿元|百万元|万元|千元|元|亿元|百万|万|%|％)\s*$"
)

# 整体为数字的文本（千分位逗号可选），用于判断是否可做数值规范化
_NUMERIC_TEXT_PATTERN = re.compile(r"^[+-]?(?:\d{1,3}(?:,\s?\d{3})+|\d+)(?:\.\d+)?$")

# number 答案的「无值」占位写法：模型把表格中的破折号、空白、省略号转述为答案。
# 这类答案在 number 格式下没有合法表达，按 FR-10.3 归为空字符串
_NUMBER_PLACEHOLDERS = {"", "-", "--", "—", "–", "－", "…", "...", "空",
                        "N/A", "n/a", "N.A.", "NA"}

# 「9988 - (-13777) = 23765」这类带计算过程的输出，等号后的数字即最终答案
_TRAILING_EQUALS_PATTERN = re.compile(r"=\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*$")

# 纯算术表达式的字符集与「运算符两侧带空白」的判定。
# 后者用于排除 2023-2024 这类年份区间：区间没有空格，不是算式，不能求值
_EXPRESSION_CHARS_PATTERN = re.compile(r"^[\d\s+\-*/().]+$")
_EXPRESSION_OPERATOR_PATTERN = re.compile(r"\s[-+*/]\s")

# 表达式求值允许的 AST 节点，禁止变量、函数调用等一切非算术结构
_EXPRESSION_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_EXPRESSION_UNARYOPS = (ast.UAdd, ast.USub)


@dataclass(frozen=True)
class NormalizeOptions:
    """规范化开关集合，默认全部开启即 spec 要求的最保守形式。"""

    # FR-7.1 去除数字中的千分位逗号
    strip_thousands: bool = True
    # FR-7.2 压缩连续空白为单个空格并去除首尾空白
    collapse_whitespace: bool = True
    # FR-7.4 True 输出紧凑 JSON，False 输出 indent=2 的缩进 JSON
    json_compact: bool = True
    # FR-7.3 / FR-7.4 中文是否转义为 \\uXXXX。赛题答案含大量中文，默认不转义
    json_ensure_ascii: bool = False
    # FR-7.5 剥离说明性前缀
    strip_explanatory_prefix: bool = True
    # FR-7.1 去除货币符号与单位后缀（只作用于 number 答案）
    strip_currency_units: bool = True


DEFAULT_OPTIONS = NormalizeOptions()


def strip_thousands_separators(text):
    """去除纯数字文本中的千分位逗号，非数字文本原样返回。

    赛题「答案规范」原文：数字答案去除千分位逗号，例如填写 125000，
    不要填写 125,000。官方整表示例中的单元格文本也是 "125000" 而非 "125,000"。

    只对整体匹配千分位数字格式的文本生效，避免把 "1,2" 这类
    非规范数字或 "项目,金额" 这类文本误改。
    """
    stripped = text.strip()
    if _THOUSANDS_PATTERN.match(stripped):
        return _THOUSANDS_SEPARATOR.sub("", stripped)
    return text


def collapse_whitespace(text):
    """把连续空白压缩为单个空格，并去除首尾空白。"""
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def normalize_cell_text(text, options=DEFAULT_OPTIONS):
    """规范化 structure 题输出中的单元格文本（SR-7）。

    顺序为先压缩空白再去千分位：单元格文本在 PDF 中常因换行被切成
    "125,\n000" 这类形态，先合并空白才能正确识别千分位数字。
    """
    result = text
    if options.collapse_whitespace:
        result = collapse_whitespace(result)
    if options.strip_thousands:
        result = strip_thousands_separators(result)
    return result


def dump_json(payload, options=DEFAULT_OPTIONS):
    """按 SR-8 序列化答案为 JSON 字符串。

    键序由 payload 这个 dict 的插入顺序决定，调用方负责按
    row_count / col_count / cells 以及 text / row / col / rowspan / colspan
    的顺序构造，json.dumps 不做排序。
    """
    if options.json_compact:
        return json.dumps(
            payload,
            ensure_ascii=options.json_ensure_ascii,
            separators=(",", ":"),
        )
    return json.dumps(
        payload,
        ensure_ascii=options.json_ensure_ascii,
        indent=2,
    )


# -------------------- 答案级规范化（FR-7.1 ~ FR-7.5） --------------------


def strip_explanatory_prefix(text, options=DEFAULT_OPTIONS):
    """剥离说明性前缀（FR-7.5）。

    只按正则锚定在开头，且要求前缀后带分隔符或「是/为」，
    避免把正文开头的「答复」「答案书」误剥。最多剥 3 层，
    防止「根据表格，答案是：」这类叠加前缀残留。
    """
    if not options.strip_explanatory_prefix:
        return text

    result = text.lstrip()
    for _ in range(3):
        for pattern in _PREFIX_PATTERNS:
            stripped = pattern.sub("", result, count=1)
            if stripped != result:
                result = stripped.lstrip()
                break
        else:
            break
    return result


def strip_currency_and_units(text, options=DEFAULT_OPTIONS):
    """去除货币符号与单位后缀（FR-7.1），只对整体是数字的文本生效。

    对「2023年」这类带单位但非纯数字的文本不改动：题目问年份时
    单位就是答案的一部分，剥掉反而错。
    """
    if not options.strip_currency_units:
        return text

    stripped = text.strip()
    for symbol in _CURRENCY_SYMBOLS:
        stripped = stripped.replace(symbol, "")
    stripped = stripped.strip()

    without_unit = _UNIT_SUFFIX_PATTERN.sub("", stripped).strip()
    if _NUMERIC_TEXT_PATTERN.match(without_unit.replace(" ", "")):
        return without_unit
    return stripped


def _strip_answer_quotes(text):
    """去掉数字答案外的一层成对引号。

    实测模型会把「无值」输出成 ""，也会把数值写成 "125000"。
    只剥一层且要求首尾引号成对，避免误改正文中的引号。
    """
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("\"", "'"):
        return text[1:-1].strip()
    return text


def _eval_expression_node(node):
    """对算术 AST 节点求 Decimal 值，遇到非算术结构抛 NormalizeError。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _EXPRESSION_UNARYOPS):
        value = _eval_expression_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, _EXPRESSION_BINOPS):
        left = _eval_expression_node(node.left)
        right = _eval_expression_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise NormalizeError("算术表达式除数为零")
        return left / right
    raise NormalizeError("表达式含非算术结构: %s" % type(node).__name__)


def _eval_number_expression(text):
    """对「2000 - 1956」这类纯算术表达式求值，返回数字字符串。

    仅当文本全部由数字、空白与 +-*/() 组成，且至少一个运算符两侧带空白时
    才求值；「2023-2024」这类无空格的区间不是算式，原样返回。
    求值失败（除零、语法非法）同样原样返回，让 EV-1 把问题暴露出来，
    不静默改写成空答案。
    """
    if not _EXPRESSION_CHARS_PATTERN.match(text):
        return None
    if not _EXPRESSION_OPERATOR_PATTERN.search(text):
        return None
    try:
        value = _eval_expression_node(ast.parse(text, mode="eval").body)
    except (SyntaxError, NormalizeError, InvalidOperation, ZeroDivisionError):
        return None
    # Decimal 的 str 在整数除法等场景下可能给出科学计数，统一用定点格式
    result = format(value, "f")
    if "." in result:
        result = result.rstrip("0").rstrip(".")
    return result


def normalize_number_text(text, options=DEFAULT_OPTIONS):
    """number 答案的规范化。

    处理链（保留原有各步，仅前置补齐实测暴露的缺口）：
      剥前缀 -> 压缩空白 -> 去引号 -> 无值占位判空 -> 取等号后的最终结果
      -> 纯算术表达式本地求值 -> 去货币单位 -> 去千分位 -> 数值校验

    最后一步校验结果能否解析为数字：number 题的回答若仍是整段说明文字，
    必须显式判为无法规范化，而不是把文字原样当成数字答案传给下游
    （实测会一路通过格式检查，直到提交阶段才卡死）。
    空串不校验：空答案的语义由调用方决定。
    """
    result = strip_explanatory_prefix(text, options)
    if options.collapse_whitespace:
        result = collapse_whitespace(result)

    result = _strip_answer_quotes(result.strip())
    if result in _NUMBER_PLACEHOLDERS:
        return ""

    trailing = _TRAILING_EQUALS_PATTERN.search(result)
    if trailing:
        result = trailing.group(1)
    else:
        evaluated = _eval_number_expression(result)
        if evaluated is not None:
            result = evaluated

    result = strip_currency_and_units(result, options)
    if options.strip_thousands:
        result = strip_thousands_separators(result)
    result = result.strip()

    if result:
        try:
            Decimal(result)
        except InvalidOperation:
            raise NormalizeError(
                "number 答案无法解析为数字: %r" % result[:80])
    return result


def normalize_text_answer(text, options=DEFAULT_OPTIONS):
    """string 答案的规范化：剥前缀 + 压缩空白（FR-7.2 / FR-7.5）。"""
    result = strip_explanatory_prefix(text, options)
    if options.collapse_whitespace:
        result = collapse_whitespace(result)
    return result.strip()


def _load_json_payload(text):
    """从模型输出解析 JSON。延迟导入 qwen_client，避免与 config_loader 循环依赖。"""
    from .qwen_client import QwenCallError, extract_json

    try:
        return extract_json(text)
    except QwenCallError as error:
        raise NormalizeError(str(error))


def _json_item_text(item):
    """数组元素统一转字符串：None 填空串，复合类型紧凑序列化（FR-7.3）。"""
    if item is None:
        return ""
    if isinstance(item, (dict, list)):
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))
    if isinstance(item, bool):
        return "true" if item else "false"
    return str(item).strip()


def normalize_json_array(text, options=DEFAULT_OPTIONS):
    """json_array 答案的规范化（FR-7.3）：解析 -> 元素转字符串 -> 统一序列化。"""
    payload = _load_json_payload(strip_explanatory_prefix(text, options))
    if not isinstance(payload, list):
        raise NormalizeError("答案为 json_array 但模型输出不是数组: %r" % (text[:200],))

    items = [_json_item_text(item) for item in payload]
    if options.json_compact:
        return json.dumps(items, ensure_ascii=options.json_ensure_ascii,
                          separators=(",", ":"))
    return json.dumps(items, ensure_ascii=options.json_ensure_ascii, indent=2)


def normalize_json_object(text, options=DEFAULT_OPTIONS):
    """json 答案的规范化（FR-7.4）：结构题由本地组装，这里只处理模型输出的兜底解析。"""
    payload = _load_json_payload(strip_explanatory_prefix(text, options))
    if not isinstance(payload, dict):
        raise NormalizeError("答案为 json 但模型输出不是对象: %r" % (text[:200],))
    return dump_json(payload, options)


def normalize_answer(text, answer_format, options=DEFAULT_OPTIONS):
    """按 answer_format 规范化一条候选答案（FR-7）。

    空答案原样返回空串：是否算作答失败由调用方结合题目要求判断，
    不在规范化环节吞掉信息。
    """
    if text is None:
        return ""
    if not text.strip():
        return ""

    if answer_format == "number":
        return normalize_number_text(text, options)
    if answer_format == "json_array":
        return normalize_json_array(text, options)
    if answer_format == "json":
        return normalize_json_object(text, options)
    return normalize_text_answer(text, options)
