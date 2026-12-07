# -*- coding: utf-8 -*-
"""FR-2 辅助文本层抽取与乱码检测。

对应 spec 4.2：
  FR-2.1  pdfplumber + PyMuPDF 双源抽取文本层与表格候选
  FR-2.2  is_text_layer_reliable() 按有效字符占比、可打印字符占比、
          乱码字符占比三项阈值判定文本层是否可用
  FR-2.3  文本层 token 集合只用于与 VLM 结果做交叉一致性比对（EV-4），
          不用于直接生成答案（RC-5，且 DA-6/DA-7 已证明其不可靠）

DA-6 的实测背景：071/072.pdf 的子集字体 CMap 损坏，pdfplumber 抽出的
是 `!$#-*,+"*)(’`、`321%+0` 这类无意义字符。这类文本层若参与交叉校验，
会把 VLM 的正确识别误判为不一致，因此必须先做可用性判定；判定不可靠时
只留档、不参与 EV-4。

本模块不做任何模型调用，也不改写 doc_loader 的页图渲染逻辑。
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import List

import pdfplumber
import pymupdf

from .doc_loader import file_md5

# 有效字符：中日韩统一表意文字、扩展 A、兼容表意文字、日文假名、韩文音节
_CJK_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x3040, 0x30FF),
    (0xAC00, 0xD7AF),
)

# 表格与财报中常见的 ASCII 标点，不计入乱码
_COMMON_PUNCTUATION = set(".,;:%()[]{}/-–—+*'\"°_&|\\")

# 常见中文标点，不计入乱码
_CJK_PUNCTUATION = set("，。、；：（）【】《》“”‘’！？·—…￥％")

# token 化规则：字母串、带千分位/小数的数字串、单个中日韩字符。
# 中日韩按单字切分是因为文本层与 VLM 都可能把词间空格吃掉或补上，
# 单字集合的交并比更稳定；字母串与数字串保持整体，避免把数字拆碎后
# 让两个完全不同的金额（125000 与 12500）产生虚假重叠。
_TOKEN_PATTERN = re.compile(
    r"[A-Za-z]+|\d+(?:[.,]\d+)*|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u3040-\u30ff\uac00-\ud7af]"
)


class TextLayerError(ValueError):
    """PDF 文本层无法抽取。"""


def _is_cjk(char):
    code = ord(char)
    return any(low <= code <= high for low, high in _CJK_RANGES)


def _is_meaningful(char):
    """有效字符：中日韩字符或 ASCII 字母数字。"""
    return _is_cjk(char) or (char.isascii() and char.isalnum())


def _is_garbled(char):
    """乱码字符：既不是有效字符，也不属于常见中英文标点与空白。"""
    if char.isspace() or _is_meaningful(char):
        return False
    if char in _COMMON_PUNCTUATION or char in _CJK_PUNCTUATION:
        return False
    return True


def tokenize(text):
    """把文本切为 token 列表（小写字母串 + 数字串 + 单个中日韩字符）。"""
    return [token.lower() for token in _TOKEN_PATTERN.findall(text or "")]


def jaccard(left, right):
    """两个 token 集合的 Jaccard 相似度；两侧都为空时视为完全一致。"""
    left = set(left)
    right = set(right)
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / float(len(union))


@dataclass
class PageText:
    """一页的双源文本抽取结果。"""

    page: int
    pdfplumber_text: str
    pymupdf_text: str
    table_count: int = 0
    table_tokens: List[str] = field(default_factory=list)

    @property
    def text(self):
        """双源合并口径：pdfplumber 为主，其抽取为空时使用 PyMuPDF。

        扫描件在 pdfplumber 下可能返回空串，而 PyMuPDF 对同一页仍可能
        抽出少量矢量文字；两者都为空即该页确实没有文本层。
        """
        return self.pdfplumber_text if self.pdfplumber_text.strip() else self.pymupdf_text

    def to_dict(self):
        return {
            "page": self.page,
            "pdfplumber_text": self.pdfplumber_text,
            "pymupdf_text": self.pymupdf_text,
            "table_count": self.table_count,
            "table_tokens": list(self.table_tokens),
        }

    @staticmethod
    def from_dict(payload):
        return PageText(
            page=int(payload["page"]),
            pdfplumber_text=payload.get("pdfplumber_text", ""),
            pymupdf_text=payload.get("pymupdf_text", ""),
            table_count=int(payload.get("table_count", 0)),
            table_tokens=list(payload.get("table_tokens", [])),
        )


@dataclass
class PdfTextLayer:
    """一份 PDF 的文本层抽取结果。"""

    file_name: str
    file_md5: str
    page_count: int
    pages: List[PageText] = field(default_factory=list)
    # 两套库报告的页数，用于暴露异常 PDF（如增量更新后页数不一致）
    pdfplumber_page_count: int = 0
    pymupdf_page_count: int = 0

    def full_text(self):
        """按页拼接全文，供可用性判定与 token 集合构建。"""
        return "\n".join(page.text for page in self.pages)

    def tokens(self):
        """全文 token 列表。"""
        return tokenize(self.full_text())

    def table_tokens(self):
        """pdfplumber 规则检出的表格候选 cell token 列表（FR-2.1）。"""
        tokens = []
        for page in self.pages:
            tokens.extend(page.table_tokens)
        return tokens

    def to_dict(self):
        return {
            "file_name": self.file_name,
            "file_md5": self.file_md5,
            "page_count": self.page_count,
            "pdfplumber_page_count": self.pdfplumber_page_count,
            "pymupdf_page_count": self.pymupdf_page_count,
            "pages": [page.to_dict() for page in self.pages],
        }

    @staticmethod
    def from_dict(payload):
        return PdfTextLayer(
            file_name=payload["file_name"],
            file_md5=payload["file_md5"],
            page_count=int(payload.get("page_count", 0)),
            pages=[PageText.from_dict(item) for item in payload.get("pages", [])],
            pdfplumber_page_count=int(payload.get("pdfplumber_page_count", 0)),
            pymupdf_page_count=int(payload.get("pymupdf_page_count", 0)),
        )


@dataclass
class TextLayerReport:
    """文本层可用性判定结果，三项占比与阈值同时留档。"""

    reliable: bool
    total_chars: int
    meaningful_ratio: float
    printable_ratio: float
    garbled_ratio: float
    thresholds: dict
    problems: List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "reliable": self.reliable,
            "total_chars": self.total_chars,
            "meaningful_ratio": round(self.meaningful_ratio, 4),
            "printable_ratio": round(self.printable_ratio, 4),
            "garbled_ratio": round(self.garbled_ratio, 4),
            "thresholds": self.thresholds,
            "problems": list(self.problems),
        }


def measure_text(text):
    """统计一段文本的字符构成，返回 (总数, 有效数, 可打印数, 乱码数)。"""
    total = 0
    meaningful = 0
    printable = 0
    garbled = 0
    for char in text or "":
        total += 1
        if _is_meaningful(char):
            meaningful += 1
        if char.isprintable() or char in "\n\t":
            printable += 1
        if _is_garbled(char):
            garbled += 1
    return total, meaningful, printable, garbled


def is_text_layer_reliable(text_layer, config):
    """判定文本层是否可用于交叉校验（FR-2.2 / DA-6）。

    阈值取自 config 的 text_layer 段：
      min_chars              少于该字符数视为无文本层（纯扫描件）
      min_meaningful_ratio   有效字符占比下限
      min_printable_ratio    可打印字符占比下限
      max_garbled_ratio      乱码字符占比上限

    实测标定（pdfplumber 全文）：
      正常财报 001/006/058/077  有效占比 0.74~0.85，乱码占比 0.000~0.006
      CMap 损坏 071/072/073     有效占比 0.15~0.22，乱码占比 0.19~0.41
    两组差距明显，阈值取在中段，不做模糊兜底。
    """
    section = config.section("text_layer")
    text = text_layer.full_text() if isinstance(text_layer, PdfTextLayer) else (
        "\n".join(page.text for page in text_layer))
    total, meaningful, printable, garbled = measure_text(text)

    problems = []
    if total < section["min_chars"]:
        problems.append(
            "文本字符数 %d 少于下限 %d（纯扫描件或无可抽取文本）"
            % (total, section["min_chars"]))

    meaningful_ratio = meaningful / float(total) if total else 0.0
    printable_ratio = printable / float(total) if total else 0.0
    garbled_ratio = garbled / float(total) if total else 0.0

    if meaningful_ratio < section["min_meaningful_ratio"]:
        problems.append(
            "有效字符占比 %.3f 低于下限 %.3f"
            % (meaningful_ratio, section["min_meaningful_ratio"]))
    if printable_ratio < section["min_printable_ratio"]:
        problems.append(
            "可打印字符占比 %.3f 低于下限 %.3f"
            % (printable_ratio, section["min_printable_ratio"]))
    if garbled_ratio > section["max_garbled_ratio"]:
        problems.append(
            "乱码字符占比 %.3f 高于上限 %.3f"
            % (garbled_ratio, section["max_garbled_ratio"]))

    return TextLayerReport(
        reliable=not problems,
        total_chars=total,
        meaningful_ratio=meaningful_ratio,
        printable_ratio=printable_ratio,
        garbled_ratio=garbled_ratio,
        thresholds={
            "min_chars": section["min_chars"],
            "min_meaningful_ratio": section["min_meaningful_ratio"],
            "min_printable_ratio": section["min_printable_ratio"],
            "max_garbled_ratio": section["max_garbled_ratio"],
        },
        problems=problems,
    )


def _extract_with_pdfplumber(path):
    """pdfplumber 抽取每页文本与规则检出的表格候选。"""
    pages = []
    with pdfplumber.open(path) as document:
        for index, page in enumerate(document.pages, start=1):
            text = page.extract_text() or ""
            tables = page.find_tables()
            table_tokens = []
            for table in tables:
                for row in table.extract():
                    for cell in row:
                        if cell:
                            table_tokens.extend(tokenize(str(cell)))
            pages.append(PageText(
                page=index,
                pdfplumber_text=text,
                pymupdf_text="",
                table_count=len(tables),
                table_tokens=table_tokens,
            ))
    return pages


def _fill_pymupdf_text(path, pages):
    """用 PyMuPDF 补齐同一批页的文本，页数与 pdfplumber 对齐到较短一侧。"""
    with pymupdf.open(path) as document:
        pymupdf_page_count = document.page_count
        for index, page in enumerate(document, start=1):
            if index > len(pages):
                break
            pages[index - 1].pymupdf_text = page.get_text("text")
    return pymupdf_page_count


def _cache_path(cache_dir, digest):
    return os.path.join(cache_dir, "%s.json" % digest)


def extract_pdf_text(path, cache_dir=None, force=False):
    """抽取一份 PDF 的文本层，返回 PdfTextLayer。

    cache_dir 命中时直接重放，重跑 eval 不重复做 pdfplumber 解析。
    抽取失败抛 TextLayerError，不静默返回空文本层——空文本层会被误判为
    「纯扫描件」而掩盖真实的解析故障。
    """
    if not os.path.isfile(path):
        raise TextLayerError("文件不存在: %s" % path)
    if os.path.splitext(path)[1].lower() != ".pdf":
        raise TextLayerError("text_layer 只处理 PDF: %s" % path)

    digest = file_md5(path)
    if cache_dir and not force:
        target = _cache_path(cache_dir, digest)
        if os.path.exists(target):
            with open(target, "r", encoding="utf-8") as handle:
                return PdfTextLayer.from_dict(json.load(handle))

    try:
        pages = _extract_with_pdfplumber(path)
        pymupdf_page_count = _fill_pymupdf_text(path, pages)
    except Exception as error:
        raise TextLayerError(
            "PDF 文本层抽取失败: %s: %s" % (type(error).__name__, error))

    layer = PdfTextLayer(
        file_name=os.path.basename(path),
        file_md5=digest,
        page_count=len(pages),
        pages=pages,
        pdfplumber_page_count=len(pages),
        pymupdf_page_count=pymupdf_page_count,
    )

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        target = _cache_path(cache_dir, digest)
        temp = target + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(layer.to_dict(), handle, ensure_ascii=False)
        os.replace(temp, target)

    return layer
