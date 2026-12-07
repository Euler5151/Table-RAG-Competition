# -*- coding: utf-8 -*-
"""FR-5 表格定位：三级定位 + 单表短路 + fallback 留痕。

第 1 级  题目内嵌表名（FR-5.4，优先于 table_hint）与 table_hint 的规范化精确匹配；
第 2 级  BM25（jieba 分词）+ 百炼 text-embedding-v4 向量混合召回，weighted / rrf
        双融合可配置，召回 initial_k 后用 gte-rerank-v2 精排到 final_k；
        精排 top1 相关性不低于 arbitrate_confidence 时直接定案，不再仲裁；
第 3 级  qwen-max 在候选标题列表中单选仲裁，输出 table_id + 置信度 + 理由。

定位失败（候选为空、仲裁置信度低于阈值、仲裁返回 NONE）记 TableLocateFallback，
并把该文件全部表格交给作答阶段作上下文（FR-5.6），不静默丢题。
每次定位的结果与置信度追加写 locate_detail.jsonl（FR-5.5）。
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

import jieba
from rank_bm25 import BM25Okapi

from . import anomaly_log
from .qwen_client import QwenCallError, extract_json
from .table_fetch import normalize_label

# 模板题的内嵌表名：请从 71.pdf 的“表1 ……”中提取 / 请恢复 77.pdf 中“……”的表头行结构
_EMBEDDED_TITLE_PATTERN = re.compile(r"[「“\"]([^」”\"]{2,80})[」”\"]")

# RRF 融合常数
_RRF_K = 60


@dataclass
class LocateResult:
    """单道题的定位结果（FR-5.1 / FR-5.5）。"""

    question_id: int
    file_name: str
    table_id: Optional[str] = None
    stage: str = ""
    confidence: float = 0.0
    candidates: List[str] = field(default_factory=list)
    fallback: bool = False
    reason: str = ""

    def to_dict(self):
        return {
            "id": self.question_id,
            "file_name": self.file_name,
            "table_id": self.table_id,
            "stage": self.stage,
            "confidence": round(self.confidence, 4),
            "candidates": self.candidates,
            "fallback": self.fallback,
            "reason": self.reason,
        }


def extract_embedded_title(question_text):
    """提取题目文本中内嵌的表名（FR-5.4），没有则返回 None。"""
    match = _EMBEDDED_TITLE_PATTERN.search(question_text or "")
    return match.group(1).strip() if match else None


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class TableRetriever:
    """三级定位器。"""

    def __init__(self, config, client, store, anomaly_logger=None, detail_path=None,
                 prompt_dir=None):
        self.config = config
        self.client = client
        self.store = store
        self.anomaly_logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)
        self.detail_path = detail_path or config.path("paths.locate_detail")

        self.hybrid_alpha = config.require("retriever.hybrid_alpha")
        self.fusion = config.require("retriever.fusion")
        self.initial_k = config.require("retriever.initial_k")
        self.final_k = config.require("retriever.final_k")
        self.arbitrate_confidence = config.require("retriever.arbitrate_confidence")
        self.text_model = config.require("models.text")
        self.prompt_version = config.prompt_version("table_locate")

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        path = os.path.join(prompt_dir, "table_locate_%s.txt" % self.prompt_version)
        if not os.path.isfile(path):
            raise QwenCallError("表格定位 Prompt 不存在: %s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            self.prompt = handle.read().strip()

        directory = os.path.dirname(self.detail_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    # -------------------- 明细（FR-5.5） --------------------

    def _write_detail(self, result):
        with open(self.detail_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

    def _finish(self, question, records, table_id, stage, confidence, candidates,
                fallback, reason):
        result = LocateResult(
            question_id=question.id,
            file_name=question.resolved_file_name or question.raw_file_name,
            table_id=table_id,
            stage=stage,
            confidence=confidence,
            candidates=candidates,
            fallback=fallback,
            reason=reason,
        )
        if fallback:
            self.anomaly_logger.record(
                anomaly_log.TABLE_LOCATE_FALLBACK,
                "定位失败，转全表上下文: %s" % reason,
                id=question.id, file_name=result.file_name,
                candidates=candidates,
            )
        self._write_detail(result)
        return result

    # -------------------- 召回与精排 --------------------

    @staticmethod
    def doc_text(record):
        """召回用的表描述：标题 + 表头叶列名 + 行标签样例。"""
        leaves = []
        for cell in sorted(record.header_cells, key=lambda c: (c.row, c.col)):
            if cell.text and cell.text not in leaves:
                leaves.append(cell.text)
        parts = [record.title or ""]
        parts.extend(leaves[:24])
        parts.extend(record.row_labels[:12])
        return " ".join(p for p in parts if p)

    def _query_text(self, question):
        query = question.question or ""
        if question.table_hint:
            query = "%s %s" % (query, question.table_hint)
        return query

    def _hybrid_recall(self, query, records):
        """BM25 + 向量混合召回，返回 [(record, score)] 降序。"""
        docs = [self.doc_text(r) for r in records]
        doc_tokens = [list(jieba.cut(d)) for d in docs]
        query_tokens = list(jieba.cut(query))

        bm25 = BM25Okapi(doc_tokens)
        bm_scores = bm25.get_scores(query_tokens)
        bm_max = max(bm_scores) if len(bm_scores) else 0.0
        bm_norm = [s / bm_max if bm_max > 0 else 0.0 for s in bm_scores]

        vectors = self.client.embed([query] + docs, stage="retrieve_embed")
        cos_scores = [_cosine(vectors[0], v) for v in vectors[1:]]

        if self.fusion == "weighted":
            alpha = self.hybrid_alpha
            scores = [alpha * c + (1 - alpha) * b
                      for c, b in zip(cos_scores, bm_norm)]
        else:
            vec_rank = sorted(range(len(docs)), key=lambda i: cos_scores[i], reverse=True)
            bm_rank = sorted(range(len(docs)), key=lambda i: bm_scores[i], reverse=True)
            scores = [0.0] * len(docs)
            for position, index in enumerate(vec_rank):
                scores[index] += 1.0 / (_RRF_K + position + 1)
            for position, index in enumerate(bm_rank):
                scores[index] += 1.0 / (_RRF_K + position + 1)

        paired = sorted(zip(records, scores), key=lambda item: item[1], reverse=True)
        return paired[:self.initial_k]

    def _rerank(self, query, recalled):
        """gte-rerank-v2 精排，返回 [(record, score)] 降序，最多 final_k 条。"""
        if not recalled:
            return []
        docs = [self.doc_text(r) for r, _ in recalled]
        results = self.client.rerank(query, docs, top_n=min(self.final_k, len(docs)),
                                     stage="retrieve_rerank")
        out = []
        for item in results:
            index = item["index"]
            if 0 <= index < len(recalled):
                out.append((recalled[index][0], float(item["relevance_score"])))
        return out

    # -------------------- 第 3 级仲裁 --------------------

    def _arbitrate(self, question, candidates):
        """qwen-max 单选仲裁，返回 (table_id 或 None, confidence, reason)。"""
        payload = {
            "question": question.question,
            "table_hint": question.table_hint or "",
            "candidates": [
                {
                    "table_id": r.table_id,
                    "title": r.title or "(无标题)",
                    "summary": self.doc_text(r)[:300],
                }
                for r in candidates
            ],
        }
        messages = [{
            "role": "user",
            "content": self.prompt + "\n\n" + json.dumps(payload, ensure_ascii=False),
        }]
        try:
            response = self.client.chat_json(
                messages, model=self.text_model, stage="table_locate",
                temperature=self.config.require("solve.final_temperature"),
            )
        except QwenCallError as error:
            return None, 0.0, "仲裁调用失败: %s" % error

        table_id = response.get("table_id") if isinstance(response, dict) else None
        confidence = response.get("confidence") if isinstance(response, dict) else None
        reason = response.get("reason", "") if isinstance(response, dict) else ""
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            return None, 0.0, "仲裁返回的 confidence=%r 非法" % (confidence,)

        valid_ids = {r.table_id for r in candidates}
        if table_id == "NONE":
            return None, confidence, "仲裁判定无相关表: %s" % reason
        if table_id not in valid_ids:
            return None, 0.0, "仲裁返回的 table_id=%r 不在候选内" % (table_id,)
        return table_id, confidence, str(reason)

    # -------------------- 主入口 --------------------

    def locate(self, question, records=None):
        """定位单道题，返回 LocateResult。records 缺省时按文件名从表格库取。"""
        file_name = question.resolved_file_name or question.raw_file_name
        if records is None:
            records = self.store.tables_for_file(file_name=file_name) if self.store else []

        if not records:
            return self._finish(question, records, None, "empty", 0.0, [], True,
                                "表格库中该文件没有任何表格")

        all_ids = [r.table_id for r in records]
        if len(records) == 1:
            return self._finish(question, records, records[0].table_id, "single",
                                1.0, all_ids, False, "单表文件直接命中（FR-5.2）")

        # 第 1 级：内嵌表名优先于 table_hint（FR-5.4）
        candidates = None
        embedded = extract_embedded_title(question.question)
        for name, stage in ((embedded, "embedded"), (question.table_hint, "hint")):
            target = normalize_label(name) if name else ""
            if not target:
                continue
            matches = [r for r in records if normalize_label(r.title) == target]
            if len(matches) == 1:
                return self._finish(question, records, matches[0].table_id, stage,
                                    1.0, all_ids, False,
                                    "第 1 级规范化精确匹配 %r" % name)
            if len(matches) > 1:
                candidates = matches
                break

        # 第 2 级：混合召回 + 精排
        if candidates is None:
            query = self._query_text(question)
            recalled = self._hybrid_recall(query, records)
            reranked = self._rerank(query, recalled)
            if reranked and reranked[0][1] >= self.arbitrate_confidence:
                return self._finish(
                    question, records, reranked[0][0].table_id, "rerank",
                    reranked[0][1], [r.table_id for r, _ in reranked], False,
                    "第 2 级精排 top1 相关性 %.3f 达到阈值" % reranked[0][1])
            candidates = [r for r, _ in reranked[:self.final_k]] or \
                [r for r, _ in recalled[:self.final_k]]

        # 第 3 级：单选仲裁
        table_id, confidence, reason = self._arbitrate(question, candidates)
        if table_id is not None and confidence >= self.arbitrate_confidence:
            return self._finish(question, records, table_id, "arbitrate", confidence,
                                [r.table_id for r in candidates], False, reason)
        return self._finish(question, records, None, "arbitrate", confidence,
                            [r.table_id for r in candidates], True,
                            "仲裁置信度 %.3f 低于阈值 %.3f: %s"
                            % (confidence, self.arbitrate_confidence, reason))
