# -*- coding: utf-8 -*-
"""作答上下文装配。

三件事：
  1. FR-6.2 取数前置：从题目文本识别表格行标签，命中后按 (页, 表) 合并触发
     第二段定向取数，同一张表上多道题共用一次调用（FR-3.12）；
  2. 规划 payload：把表格的 table_id / 维度 / 叶列名 / 行标签压成一行 JSON，
     供模型产出取数计划时引用坐标；
  3. 视觉通道的页图：优先用 TableRecord.page_image，表格库为空时按 FR-1 渲染首页。

行标签匹配做 ASCII 边界检查：表格里同时存在 TA1G 与 TA1GELI，朴素子串匹配会让
题目中的 TA1GELI 把 TA1G 也取回来，多取数会额外计费且污染上下文。
"""

import hashlib
import json
import os

from .. import doc_loader
from ..table_fetch import leaf_names


def _is_ascii_word_char(char):
    """判断是否为 ASCII 字母数字或连字符，仅这类字符构成行标签的边界。"""
    return char.isascii() and (char.isalnum() or char == "-")


def contains_label(text, label):
    """判断 label 是否作为独立片段出现在 text 中。

    中文字符不参与边界判定（「合金牌号」出现在「钛合金牌号」里应算命中），
    但 ASCII 字母数字与连字符参与判定，避免 TA1G 命中 TA1GELI。
    """
    if not text or not label:
        return False
    start = 0
    while True:
        index = text.find(label, start)
        if index < 0:
            return False
        before = text[index - 1] if index > 0 else ""
        after_index = index + len(label)
        after = text[after_index] if after_index < len(text) else ""
        if not (before and _is_ascii_word_char(before)) and \
                not (after and _is_ascii_word_char(after)):
            return True
        start = index + 1


def matched_row_labels(question_text, record):
    """返回题目文本中提到的行标签列表，保持表格中的出现顺序。"""
    matched = []
    for label in record.row_labels:
        if label and contains_label(question_text, label):
            matched.append(label)
    return matched


def prefetch_for_question(question, records, fetcher, use_cache=True):
    """按题目提到的行标签触发第二段取数，返回明细 dict。

    只对 is_complete=False 的表发起调用；已完整物化的表直接跳过（FR-3.13）。
    定位失败时 records 是该文件全部表格，这里会逐表尝试匹配标签，
    取数范围仍然受行标签约束，不会整表全量取回。
    """
    detail = {}
    for record in records:
        if record.is_complete:
            detail[record.table_id] = {"labels": [], "located": {}, "failures": [],
                                       "skipped": "is_complete"}
            continue

        labels = matched_row_labels(question.question, record)
        if not labels:
            detail[record.table_id] = {"labels": [], "located": {}, "failures": [],
                                       "skipped": "no_label_in_question"}
            continue

        located, failures, _cells = fetcher.fetch_for_labels(
            record, labels, use_cache=use_cache)
        detail[record.table_id] = {
            "labels": labels,
            "located": located,
            "failures": [{"label": label, "reason": reason} for label, reason in failures],
        }
    return detail


def table_summaries(records):
    """压缩的表格元信息，供取数计划引用坐标。"""
    return [
        {
            "table_id": record.table_id,
            "title": record.title,
            "row_count": record.row_count,
            "col_count": record.col_count,
            "header_depth": record.header_depth,
            "leaf_names": leaf_names(record),
            "row_labels": record.row_labels,
        }
        for record in records
    ]


def page_images(question, records, config):
    """视觉通道要用的页图路径列表。

    优先取 TableRecord.page_image（解析阶段已渲染并缓存），表格库为空
    （SurveyFailed 或该文件无表）时按 FR-1 重新渲染首页。
    多页文件的定位失败场景下只取第一张表所在页，避免把整份文档塞进一次调用。
    """
    paths = []
    for record in records:
        if record.page_image and os.path.exists(record.page_image):
            if record.page_image not in paths:
                paths.append(record.page_image)
    if paths:
        return paths[:1]

    if not question.resolved_path:
        return []
    pages = doc_loader.load_document(
        question.resolved_path, config, config.path("paths.page_image_cache"))
    first_tile = [page for page in pages if page.tile_index == 0]
    if not first_tile:
        return []
    return [first_tile[0].path]


def payload_line(question, extra=None):
    """作答 Prompt 的一行 JSON payload。"""
    payload = {
        "question": question.question,
        "answer_format": question.answer_format,
        "table_hint": question.table_hint or "",
    }
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def context_digest(text):
    """上下文摘要，进入采样缓存键，表格补取或 Prompt 变更后缓存自动失效。"""
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()[:12]


def row_offset_label(record, row):
    """按绝对行号取行标签，越界返回空串。"""
    offset = row - record.header_depth
    if 0 <= offset < len(record.row_labels):
        return record.row_labels[offset]
    return ""
