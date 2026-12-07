# -*- coding: utf-8 -*-
"""FR-6 题型路由。

按 question_type 分派到三条作答链路，并在链路内部做二次分流：

  structure        range_parser + structure_assembler 确定性组装（不投票）
  extract          文本通道为主；命中视觉触发条件或页面上下文题时改走其它通道
  thinking         计算型走「取数计划 + calculator」；枚举/理解型走文本通道

视觉触发条件按 FR-6.2 的四类实现其中三类：
  定位失败（含 FR-5.6 的 TableLocateFallback）、该文件无表（SurveyFailed 等）、
  parse_confidence 低于 solve.vision_fallback_confidence、题目含
  solve.vision_intent_keywords 中的颜色/图形类关键词。
第四类「单元格数明显少于文本层 token 数」需要在作答期重跑文本层抽取，
成本高于收益，暂不入路由，留作 Phase 6 的迭代项。
"""

from dataclasses import dataclass

# FR-6.4 页面上下文题的关键词依据，取自 spec 列出的实测样题表述
PAGE_CONTEXT_KEYWORDS = (
    "右上角", "左上角", "右下角", "左下角",
    "竖排", "页眉", "页脚", "页数", "标准号",
    "跨页", "续表", "同时出现", "主表", "版面",
    "文档共", "本页",
)

CHANNELS = (
    "structure",
    "extract_text",
    "extract_page_context",
    "extract_vision",
    "thinking_calc",
    "thinking_text",
    "thinking_vision",
)


@dataclass
class RouteDecision:
    """单道题的通道决策与依据。"""

    channel: str
    reason: str
    vision_reason: str = ""

    def to_dict(self):
        payload = {"channel": self.channel, "reason": self.reason}
        if self.vision_reason:
            payload["vision_reason"] = self.vision_reason
        return payload


def matched_keywords(question_text, keywords):
    """返回题目文本中命中的关键词列表。"""
    return [keyword for keyword in keywords if keyword in question_text]


def vision_reason(question, records, locate, config):
    """按 FR-6.2 判断是否应走视觉通道，返回原因，空串表示不需要。"""
    if not records:
        return "该文件没有可用表格（SurveyFailed 或文件本身无表）"
    if locate is not None and locate.fallback:
        return "表格定位失败（TableLocateFallback，FR-5.6）"

    threshold = config.require("solve.vision_fallback_confidence")
    confidence = max(record.parse_confidence for record in records)
    if confidence < threshold:
        return "解析置信度 %.2f 低于阈值 %.2f" % (confidence, threshold)

    hits = matched_keywords(
        question.question, config.require("solve.vision_intent_keywords"))
    if hits:
        return "题目涉及视觉要素 %s" % "、".join(hits)
    return ""


def route_question(question, records, locate, config):
    """返回 RouteDecision。records 为该文件全部表格，定位成功时只需其中一张。"""
    if question.question_type == "structure":
        return RouteDecision("structure", "structure 题由本地代码确定性组装（FR-6.1）")

    vision = vision_reason(question, records, locate, config)

    if question.question_type == "thinking":
        if vision:
            return RouteDecision("thinking_vision",
                                 "thinking 题缺少可靠的表格数据或涉及视觉要素", vision)
        if question.answer_format != "number":
            return RouteDecision(
                "thinking_text",
                "非数值型 thinking 题（%s）走文本理解通道" % question.answer_format)
        return RouteDecision("thinking_calc", "数值型 thinking 题走取数计划 + 精确计算（FR-6.3）")

    page_hits = matched_keywords(question.question, PAGE_CONTEXT_KEYWORDS)
    if page_hits:
        return RouteDecision(
            "extract_page_context",
            "题目命中页面上下文关键词 %s（FR-6.4）" % "、".join(page_hits), vision)
    if vision:
        return RouteDecision("extract_vision", "命中视觉触发条件", vision)
    return RouteDecision("extract_text", "表格数据可用，走文本通道（FR-6.2）")
