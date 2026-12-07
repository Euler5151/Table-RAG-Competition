# -*- coding: utf-8 -*-
"""FR-3A 页面上下文采集（独立通道）。

对应 DA-11：071/072/073.pdf 有多道题问的不是表格内容，而是 FR-3.6 要求从表格中
排除的元素——页角标准号、页边竖排表名、页眉页脚、本页主表数、是否续表、PDF 页数。
这些信息若不在独立通道里采集，就会在表格解析阶段被当作噪声丢掉。

两个关键设计：
  原始版面读取  页角/竖排/页眉页脚的方位词是相对文档原始版面说的（题面写
                「右上角」「左侧竖排」），而表格链路读的是 FR-1.6 转正后的页图。
                本通道把页图按 orientation 反向旋转回原始版面再读，使采集到的
                方位与题面直接可比；orientation 随记录留档供追溯。
  文档级本地汇总  总页数、跨页多表等信息由本地汇总各页记录得出（FR-3A.3），
                不问模型，避免幻觉与 RC-5 风险。

采集失败不阻断表格链路：记 PageContextFailed，依赖该通道的题目转视觉直答
（FR-3A.5）。
"""

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import List

from PIL import Image

from . import anomaly_log, doc_loader
from .qwen_client import QwenCallError, extract_json
from .table_header import image_to_data_uri_from_pil

# orientation 是「把原始版面转正所施加的旋转」，反向旋转即还原原始版面
_INVERSE_TRANSPOSE = {
    90: Image.ROTATE_270,
    180: Image.ROTATE_180,
    270: Image.ROTATE_90,
}


class PageContextError(RuntimeError):
    """页面上下文采集在重试后仍然失败。"""


@dataclass
class MarkedText:
    """带方位描述的文本片段。position 用于页角/页眉页脚，side 用于竖排页边文字。"""

    text: str
    position: str = ""
    side: str = ""

    def to_dict(self):
        payload = {"text": self.text}
        if self.side:
            payload["side"] = self.side
        else:
            payload["position"] = self.position
        return payload


@dataclass
class PageContextRecord:
    """一页的版面上下文，字段见 spec FR-3A.2。"""

    file_name: str
    file_md5: str
    page: int
    page_image: str
    corner_marks: List[MarkedText] = field(default_factory=list)
    vertical_texts: List[MarkedText] = field(default_factory=list)
    header_footer: List[MarkedText] = field(default_factory=list)
    main_table_count: int = 0
    has_continuation: bool = False
    layout_description: str = ""
    # 文档总页数，本地 PyMuPDF 给出，不依赖模型（FR-3A.2 / FR-3A.3）
    page_count: int = 1
    # 该页为转正施加的旋转角；0 表示页图即原始版面
    orientation: int = 0
    source: str = "vlm_page_context"

    def all_texts(self):
        """全部采集到的文本，供关键词覆盖检查（EV-12）。"""
        return [m.text for m in self.corner_marks + self.vertical_texts + self.header_footer]

    def to_dict(self):
        return {
            "file_name": self.file_name,
            "file_md5": self.file_md5,
            "page": self.page,
            "page_image": self.page_image,
            "corner_marks": [m.to_dict() for m in self.corner_marks],
            "vertical_texts": [m.to_dict() for m in self.vertical_texts],
            "header_footer": [m.to_dict() for m in self.header_footer],
            "main_table_count": self.main_table_count,
            "has_continuation": self.has_continuation,
            "layout_description": self.layout_description,
            "page_count": self.page_count,
            "orientation": self.orientation,
            "source": self.source,
        }


def summarize_document(records, page_count):
    """文档级汇总（FR-3A.3）：只对各页记录做确定性聚合，不问模型。"""
    return {
        "page_count": page_count,
        "pages_with_context": sorted(r.page for r in records),
        "main_table_total": sum(r.main_table_count for r in records),
        "has_continuation_any": any(r.has_continuation for r in records),
        "corner_mark_texts": sorted({m.text for r in records for m in r.corner_marks}),
        "vertical_text_texts": sorted({m.text for r in records for m in r.vertical_texts}),
    }


def _coerce_marks(raw, kind):
    """把模型返回的标注数组规范化为 MarkedText 列表，返回 (列表, 问题列表)。"""
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return None, ["%s 不是数组，而是 %s" % (kind, type(raw).__name__)]

    marks = []
    problems = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            problems.append("%s[%d] 不是对象，而是 %s" % (kind, index, type(item).__name__))
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            problems.append("%s[%d] 文本缺失: %r" % (kind, index, item))
            continue
        marks.append(MarkedText(
            text=text.strip(),
            position=str(item.get("position", "") or "").strip(),
            side=str(item.get("side", "") or "").strip(),
        ))
    return marks, problems


def _jsonable_payload(payload):
    """把含 MarkedText 的 payload 转为可 JSON 序列化的纯 dict，供缓存落盘。"""
    if payload is None:
        return None
    out = dict(payload)
    for key in ("corner_marks", "vertical_texts", "header_footer"):
        out[key] = [m.to_dict() for m in payload[key]]
    return out


def _normalize_payload(payload):
    """把缓存读回的纯 dict payload 还原为 MarkedText 结构（幂等）。"""
    if payload is None:
        return None
    out = dict(payload)
    for key in ("corner_marks", "vertical_texts", "header_footer"):
        marks = []
        for item in out.get(key) or []:
            if isinstance(item, MarkedText):
                marks.append(item)
            else:
                marks.append(MarkedText(
                    text=str(item.get("text", "") or ""),
                    position=str(item.get("position", "") or ""),
                    side=str(item.get("side", "") or ""),
                ))
        out[key] = marks
    return out


class PageContextCollector:
    """页面上下文采集器。"""

    def __init__(self, config, client, anomaly_logger=None, cache_dir=None,
                 prompt_dir=None):
        self.config = config
        self.client = client
        self.anomaly_logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)
        self.cache_dir = cache_dir or config.path("paths.page_context_cache")
        self.model = config.require("models.vision")
        self.prompt_version = config.prompt_version("page_context")
        self.max_tokens = config.require("page_context.max_tokens")
        self.retries = config.require("page_context.retries")
        self.retry_temperature = config.require("page_context.retry_temperature")

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        path = os.path.join(prompt_dir, "page_context_%s.txt" % self.prompt_version)
        if not os.path.isfile(path):
            raise PageContextError("页面上下文 Prompt 不存在: %s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            self.prompt = handle.read().strip()

    # -------------------- 缓存 --------------------

    def _cache_path(self, page_image):
        key = "%s|%d|%d|%s|page_context|%s|%s" % (
            page_image.file_md5, page_image.page, page_image.tile_index,
            page_image.render_key, self.model, self.prompt_version,
        )
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, "%s.json" % digest)

    def _read_cache(self, page_image):
        path = self._cache_path(page_image)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write_cache(self, page_image, payload):
        """先写临时文件再原子替换，避免序列化中途失败留下半截缓存被重放。"""
        os.makedirs(self.cache_dir, exist_ok=True)
        target = self._cache_path(page_image)
        temp = target + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temp, target)

    # -------------------- 调用 --------------------

    def _native_image(self, page_image):
        """把转正后的页图反向旋转回原始版面。

        题面的方位词（右上角、左侧竖排）是相对原始版面说的；orientation=0 时
        页图即原始版面，原样返回。
        """
        image = Image.open(page_image.path)
        image.load()
        if page_image.orientation:
            image = image.transpose(_INVERSE_TRANSPOSE[page_image.orientation])
        return image

    def _call_vision_raw(self, page_image, temperature):
        image = self._native_image(page_image)
        try:
            meta = self.client.vision(
                [{"image": image_to_data_uri_from_pil(image)}, {"text": self.prompt}],
                model=self.model,
                temperature=temperature,
                max_tokens=self.max_tokens,
                stage="page_context",
                return_meta=True,
            )
        finally:
            image.close()
        return meta["text"], meta["finish_reason"]

    def _extract_payload(self, raw_text, finish_reason):
        """提取并校验模型返回，返回 (payload 或 None, 问题列表)。"""
        truncated = "（finish_reason=length，输出被 max_tokens=%s 截断）" % self.max_tokens \
            if finish_reason == "length" else ""
        try:
            response = extract_json(raw_text)
        except QwenCallError as error:
            return None, ["JSON 解析失败%s: %s" % (truncated, error)]

        if not isinstance(response, dict):
            return None, ["返回的 JSON 顶层不是对象，而是 %s%s"
                          % (type(response).__name__, truncated)]

        problems = []
        corner_marks, p = _coerce_marks(response.get("corner_marks"), "corner_marks")
        problems.extend(p)
        vertical_texts, p = _coerce_marks(response.get("vertical_texts"), "vertical_texts")
        problems.extend(p)
        header_footer, p = _coerce_marks(response.get("header_footer"), "header_footer")
        problems.extend(p)

        count = response.get("main_table_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            problems.append("main_table_count=%r 非法" % (count,))
            count = None
        has_continuation = response.get("has_continuation")
        if not isinstance(has_continuation, bool):
            problems.append("has_continuation=%r 不是布尔" % (has_continuation,))
            has_continuation = None
        description = response.get("layout_description")
        if not isinstance(description, str):
            problems.append("layout_description=%r 不是字符串" % (description,))
            description = ""

        if corner_marks is None or vertical_texts is None or header_footer is None \
                or count is None or has_continuation is None:
            return None, problems

        return {
            "corner_marks": corner_marks,
            "vertical_texts": vertical_texts,
            "header_footer": header_footer,
            "main_table_count": count,
            "has_continuation": has_continuation,
            "layout_description": description,
        }, problems

    def _recognize(self, page_image):
        """含重试的采集过程，返回 (raw_text, payload 或 None, 问题列表)。"""
        raw_text, finish_reason = self._call_vision_raw(
            page_image, self.config.require("solve.final_temperature"))
        payload, problems = self._extract_payload(raw_text, finish_reason)

        if problems and self.retries > 0:
            print("[PageContext] %s p%d 首次采集未达标（%s），以温度 %s 重试"
                  % (page_image.file_name, page_image.page,
                     "; ".join(problems)[:110], self.retry_temperature))
            retry_text, retry_finish = self._call_vision_raw(
                page_image, self.retry_temperature)
            retry_payload, retry_problems = self._extract_payload(retry_text, retry_finish)
            if retry_payload is not None:
                raw_text, payload, problems = retry_text, retry_payload, retry_problems
            else:
                problems = problems + retry_problems

        return raw_text, payload, problems

    # -------------------- 主入口 --------------------

    def collect(self, page_image, page_count, use_cache=True):
        """采集单页上下文，返回 PageContextRecord；失败返回 None 并留痕。"""
        cached = self._read_cache(page_image) if use_cache else None
        if cached is not None:
            self.client.ledger.record(stage="page_context", model=self.model, cached=True)
            payload = cached.get("payload")
            raw_text = cached.get("raw_text", "")
            problems = cached.get("problems") or []
        else:
            raw_text, payload, problems = self._recognize(page_image)
            self._write_cache(page_image, {
                "payload": _jsonable_payload(payload),
                "raw_text": raw_text, "problems": problems,
            })

        if payload is None:
            self.anomaly_logger.record(
                anomaly_log.PAGE_CONTEXT_FAILED,
                "重试后仍无法采集页面上下文: %s" % "; ".join(problems[:3]),
                file_name=page_image.file_name, page=page_image.page,
                raw_head=raw_text[:300],
            )
            return None
        payload = _normalize_payload(payload)

        return PageContextRecord(
            file_name=page_image.file_name,
            file_md5=page_image.file_md5,
            page=page_image.page,
            page_image=page_image.path,
            corner_marks=payload["corner_marks"],
            vertical_texts=payload["vertical_texts"],
            header_footer=payload["header_footer"],
            main_table_count=payload["main_table_count"],
            has_continuation=payload["has_continuation"],
            layout_description=payload["layout_description"],
            page_count=page_count,
            orientation=page_image.orientation,
        )

    def collect_document(self, path, use_cache=True):
        """采集单个文档全部页的上下文，返回 (records, 文档级汇总)。"""
        pages = doc_loader.load_document(path, self.config,
                                         self.config.path("paths.page_image_cache"))
        page_count = len({p.page for p in pages})

        records = []
        for page_image in pages:
            record = self.collect(page_image, page_count, use_cache=use_cache)
            if record is not None:
                records.append(record)
        return records, summarize_document(records, page_count)
