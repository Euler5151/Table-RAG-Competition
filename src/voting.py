# -*- coding: utf-8 -*-
"""FR-8 自一致性投票。

投票流程严格按 spec 4.8：
  FR-8.2  先做 FR-7 规范化，再按规范化后的字符串做多数表决
  FR-8.3  平票取规范化后长度最短的候选，并记 VoteTie 异常供人工复盘
  FR-8.4  记录众数占比 consistency_score，低于阈值记 LowConfidence

规范化失败的候选（例如 json_array 题输出了非法 JSON）按空串参与表决，
并逐条记 AnswerFormatViolation：既不让单条坏候选拖垮整道题，
也不把坏候选静默当成有效答案。
"""

from dataclasses import dataclass, field
from typing import Dict, List

from . import anomaly_log
from .normalizer import DEFAULT_OPTIONS, NormalizeError, normalize_answer


@dataclass
class VoteOutcome:
    """一道题的投票结果。"""

    answer: str
    consistency: float
    counts: Dict[str, int] = field(default_factory=dict)
    tie: bool = False
    samples: List[str] = field(default_factory=list)
    normalized: List[str] = field(default_factory=list)
    invalid_samples: List[int] = field(default_factory=list)

    def to_dict(self):
        return {
            "answer": self.answer,
            "consistency": round(self.consistency, 4),
            "counts": self.counts,
            "tie": self.tie,
            "samples": self.samples,
            "normalized": self.normalized,
            "invalid_samples": self.invalid_samples,
        }


def normalize_samples(samples, answer_format, options=DEFAULT_OPTIONS,
                      anomaly_logger=None, question_id=None, file_name=""):
    """把原始候选逐条规范化，返回 (规范化列表, 规范化失败的采样序号)。"""
    logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)
    normalized = []
    invalid = []

    for index, sample in enumerate(samples):
        try:
            normalized.append(normalize_answer(sample, answer_format, options))
        except NormalizeError as error:
            normalized.append("")
            invalid.append(index)
            logger.record(
                anomaly_log.ANSWER_FORMAT_VIOLATION,
                "第 %d 次采样无法按 %s 规范化: %s" % (index, answer_format, error),
                id=question_id, file_name=file_name, sample_index=index,
            )

    return normalized, invalid


def vote(samples, answer_format, options=DEFAULT_OPTIONS, threshold=0.6,
         anomaly_logger=None, question_id=None, file_name=""):
    """对多份候选答案投票，返回 VoteOutcome。"""
    logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)
    normalized, invalid = normalize_samples(
        samples, answer_format, options, logger, question_id, file_name)

    if not normalized:
        return VoteOutcome(answer="", consistency=0.0, samples=list(samples),
                           normalized=[], invalid_samples=invalid,
                           counts={})

    counts = {}
    for text in normalized:
        counts[text] = counts.get(text, 0) + 1

    top = max(counts.values())
    winners = [text for text, count in counts.items() if count == top]

    tie = len(winners) > 1
    if tie:
        # FR-8.3 平票取规范化后长度最短的候选；长度也相同时按字符串序取第一个，
        # 保证多次运行结果可复现
        selected = sorted(winners, key=lambda text: (len(text), text))[0]
        logger.record(
            anomaly_log.VOTE_TIE,
            "众数票不唯一，取最短候选 %r（并列 %r）" % (selected, winners),
            id=question_id, file_name=file_name, counts=counts,
        )
    else:
        selected = winners[0]

    consistency = top / float(len(normalized))
    if consistency < threshold:
        logger.record(
            anomaly_log.LOW_CONFIDENCE,
            "采样一致性 %.3f 低于阈值 %.2f" % (consistency, threshold),
            id=question_id, file_name=file_name, counts=counts,
        )

    return VoteOutcome(
        answer=selected,
        consistency=consistency,
        counts=counts,
        tie=tie,
        samples=list(samples),
        normalized=normalized,
        invalid_samples=invalid,
    )
