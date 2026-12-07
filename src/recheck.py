# -*- coding: utf-8 -*-
"""P1 分歧样本交叉复核的本地判定逻辑（spec 8.6）。

本模块只回答三个问题，全部纯本地、零云端调用、可离线验证：
  1. 这道题要不要复核          —— should_recheck
  2. 复核该走哪条差异化通道    —— pick_channel
  3. 复核结论是什么            —— judge

真正的复核调用由 solver 复用 answerer 通道执行（换一次上下文来源），
本模块不持有任何客户端。

设计纪律（spec 8.5 / 8.6 与用户规则）：
  - 只对「有采样分歧且答案格式客观」的题触发，一致性 1.0 的题不做无效调用；
  - 复核通道必须换证据源：表格结构 <-> 页图像素。页面上下文只是页眉页脚与
    版面描述、不含数值，不能充当复核证据源，绝不作为复核通道；
  - 复核结论只用于「提置信」或「标记可疑」，绝不直接覆盖众数答案；
  - 规范化失败不做兜底猜测，统一归为 invalid 并留痕。
"""

import json
from dataclasses import dataclass
from typing import Tuple

from .normalizer import (DEFAULT_OPTIONS, NormalizeError, collapse_whitespace,
                         normalize_answer)
from .rules import parse_decimal

# 字符串比对时剥掉的首尾标点：同一答案常带不同的括注/句末标点
_EDGE_PUNCTUATION = " \t\r\n.,:;!?()[]{}<>（）【】「」『』\"'`、，。：；！？"

# 结论取值
CONFIRMED = "confirmed"
MISMATCH = "mismatch"
INVALID = "invalid"


@dataclass(frozen=True)
class RecheckOptions:
    """复核开关与阈值，全部来自 config.yaml 的 recheck 段（FR-11）。"""

    enabled: bool
    trigger_consistency_below: float
    formats: Tuple[str, ...]
    samples: int
    confirm_consistency: float
    max_string_chars: int


def should_recheck(entry, options, ignore_consistency=False):
    """判断该题是否触发 P1 复核。

    四个条件同时成立才触发：总开关打开、答案非空、存在采样分歧
    （consistency < 触发阈值）、答案格式在客观可比对的清单内。
    空答案交给 _maybe_vision_recheck 处理，不在这里重复动作。

    ignore_consistency=True 时跳过「采样分歧」这一条，用于对全部答案漂移
    强制仲裁：采样内部一致并不等于答案正确，高一致性题同样可能整题读错。
    """
    if not options.enabled:
        return False
    if str(entry.get("answer", "") or "").strip() == "":
        return False
    if not ignore_consistency:
        consistency = entry.get("consistency")
        if not isinstance(consistency, (int, float)):
            return False
        if consistency >= options.trigger_consistency_below:
            return False
    answer_format = entry.get("answer_format")
    if answer_format not in options.formats:
        return False
    # 长字符串只在措辞层面不同，无法用客观判据区分「同义改写」与「真错」，
    # 一律不复核，避免制造大量无意义的可疑标记
    if answer_format == "string":
        if len(str(entry.get("answer", "")).strip()) > options.max_string_chars:
            return False
    return True


def pick_channel(entry, has_records, has_page_images):
    """选出与原通道证据源不同的复核通道。

    证据源只有两种：表格结构（解析后的 Cell 文本）与页图（像素）。
      - 原通道基于页图（vision / thinking_vision / thinking_calc_vision）
        时改走表格结构通道；
      - 其余通道（text / thinking_text / thinking_calc / structure）改走页图通道。

    页面上下文（page_context）只含页眉页脚与版面描述、不含表格数值，
    把它当复核通道只会让模型凭空作答（实测 19 例中 15 例返回空、
    4 例给出无依据的猜测），故从不返回 page_context。

    两个证据源都不可用时返回 None，由调用方显式留痕，不静默放过。
    """
    channel = entry.get("detail_channel", "")
    if "vision" in channel:
        return "table" if has_records else None
    return "vision" if has_page_images else None


def _canonical(answer, answer_format, options):
    """把答案规范化成可比较的规范形态。

    number 额外按 Decimal 数值归一，使 1234.50 与 1234.5 视为同一个数
    （规范化只清洗文本，不去尾随零，直接比字符串会误判为不一致）；
    数值解析失败时退回规范化文本，不猜测等价关系。
    string 额外做「仅用于比对」的清洗：大小写折叠、去首尾标点与括号。
    实测同一答案常以「(营地结束)」「营地结束」「Nr .」「Nr」两种写法出现，
    直接比字符串会把格式差异当成答案不同。清洗只作用于判定，不改写答案。
    json 与 json_array 额外做 sort_keys 重排，避免键序不同被判成不一致
    （dump_json 本身不排序）。
    """
    normalized = normalize_answer(answer, answer_format, options)
    if answer_format == "number":
        value = parse_decimal(normalized, options)
        if value is not None:
            return "{:f}".format(value.normalize())
        return normalized
    if answer_format == "string":
        text = collapse_whitespace(normalized).casefold()
        return text.strip(_EDGE_PUNCTUATION)
    if answer_format in ("json", "json_array"):
        payload = json.loads(normalized)
        return json.dumps(payload, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"))
    return normalized


def judge(original_answer, recheck_answer, answer_format,
          options=DEFAULT_OPTIONS):
    """比对复核答案与已采纳的众数答案。

    返回 CONFIRMED（一致，可提置信）、MISMATCH（不一致，升级为可疑）
    或 INVALID（复核答案为空或无法规范化，本次复核无结论）。
    """
    if str(recheck_answer or "").strip() == "":
        return INVALID
    try:
        left = _canonical(original_answer, answer_format, options)
        right = _canonical(recheck_answer, answer_format, options)
    except (NormalizeError, ValueError):
        return INVALID
    if not left or not right:
        return INVALID
    return CONFIRMED if left == right else MISMATCH
