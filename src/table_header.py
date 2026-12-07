# -*- coding: utf-8 -*-
"""表头精修（FR-3.16）。

第一段在整页图上一次性读多级表头时，colspan 算术容易出错：实测 071.pdf 真实表头
为 4 层 25 叶列（主要成分 2~17、杂质·不大于 18~24、其他元素跨 23~24、第 4 层
单一/总和），正立整页调用却给出 3 层、分组跨度 15/6、末列「总和」丢失，叶名整体
左移一格。而第二段取回的数据坐标与真实 25 列布局一致，错位只发生在表头上，
会直接带偏 FR-6 按列名解析目标列。

本模块的修法是把表头带从页图上裁出来放大后单独读：
  1. 用表格横线定位表头带（首条横线到第 header_depth+2 条横线），裁出并放大 3 倍，
     使字形像素量落在百炼 2496 image_tokens 封顶之内、不被服务端降采样；
  2. 模型只输出「分层 + 叶列闭区间」的紧凑结构，不输出 HTML，colspan 由本地按区间
     差值确定，模型不再有机会写错跨度；
  3. 本地重建网格并做三类校验：每行区间不重不漏铺满 0..M-1；细分只允许发生在更宽的
     父区间内部（据此剔掉混进表头末层的数据值，实测第 4 层曾混入「余量」）；
     父区间必须等于下一行落在其内各有效子区间的并集。
校验不通过则保留第一段表头并留痕，不做猜测性修补。
"""

import base64
import html
import json
import os
from io import BytesIO

import numpy as np
from PIL import Image

from .html_table import TableCell
from .normalizer import collapse_whitespace
from .qwen_client import QwenCallError, extract_json
from .table_fetch import normalize_label

# 表格线判定：灰度低于该值视为墨迹，单行/单列墨迹占比超过该值视为表格线。
# 实测 071.pdf 正立页图在 200/0.5 下横线 39 条、竖线 26 条，与 39 行 25 列吻合
_GRAY_THRESHOLD = 200
_LINE_RATIO = 0.5
# 裁图放大倍数。3 倍后 071 表头带为 4485x360 约 1.6MP，仍在 2496 token 封顶内
_ZOOM = 3
# 表头带下缘多留的行数：真实层数可能比第一段声明的多一层（071 即 4 层对声明 3 层）
_SLACK_ROWS = 2


class HeaderRefineError(RuntimeError):
    """表头精修无法产出可用结构。"""


def image_to_data_uri_from_pil(image):
    """把内存中的 PIL 图像编码为 data URI，裁图不必落盘。"""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64,%s" % base64.b64encode(buffer.getvalue()).decode("utf-8")


def _merge_indices(indices, gap=2):
    """把相邻像素的下标合并成线段，返回线段中心列表。"""
    bands = []
    for value in indices:
        if bands and value - bands[-1][1] <= gap:
            bands[-1][1] = value
        else:
            bands.append([value, value])
    return [int((a + b) / 2) for a, b in bands]


def crop_header_band(image, header_depth, zoom=_ZOOM):
    """按表格线裁出表头带并放大，返回 PIL 图像；检测不到表格线时返回 None。

    下缘取第 header_depth + _SLACK_ROWS 条横线，多留的行由重建阶段的
    「数据行截断」与「细分规则」剔除，宁可多裁不可漏层。
    """
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    height, width = gray.shape
    dark = gray < _GRAY_THRESHOLD

    bounds_y = _merge_indices([y for y in range(height) if dark[y].mean() > _LINE_RATIO])
    need = header_depth + _SLACK_ROWS
    if len(bounds_y) < need + 1:
        return None
    top = bounds_y[0]
    bottom = bounds_y[need]

    band = dark[top:bottom]
    bounds_x = _merge_indices([x for x in range(width) if band[:, x].mean() > _LINE_RATIO])
    if len(bounds_x) < 2:
        return None

    crop = image.crop((bounds_x[0], top, bounds_x[-1], bottom))
    if crop.width < 1 or crop.height < 1:
        return None
    return crop.resize((crop.width * zoom, crop.height * zoom), Image.LANCZOS)


def _tiles_full_range(cells, leaf_count):
    """检查一行的 [start, end] 区间是否不重不漏铺满 0..leaf_count-1。"""
    expected = 0
    for start, end in cells:
        if start != expected or end < start or end >= leaf_count:
            return False
        expected = end + 1
    return expected == leaf_count


def _rebuild_header(rows):
    """把模型的分层区间结构重建为 TableCell 列表，返回 (cells, 问题列表)。

    叶列数 M 以**叶列行（最后一行）**为权威：第一段声明的 col_count 与它的表头
    网格都可能是错的（实测 071 第一段凭空多出第 26 列），而精修读出的叶列行是
    叶列的直接陈述（FR-3.9 同款原则）。上层分组行若右端越出 M-1，收敛到 M-1
    并作为修正留痕（实测裁图多带一行数据时，分组行会把右端多算一列）。

    五条规则依次执行，任一不满足即返回问题：
      数据行截断  某行出现与首列行标签同文的单元格，说明裁图带进了数据行，
                  该行及其后全部丢弃
      叶列权威    M = 叶列行区间右端 + 1，且叶列行自身必须从 0 铺满
      右端收敛    上层行最后一个区间右端越出 M-1 时收敛到 M-1，记一条修正
      铺满规则    收敛后每一行的区间必须不重不漏铺满 0..M-1
      细分规则    第 r 行的单元格必须严格位于第 r-1 行某个更宽单元格内部；
                  与父区间等宽的「子单元格」是混入的数据值或重复输出，剔除
      嵌套规则    父区间必须等于下一行落在其内各有效子区间的并集
    """
    problems = []

    kept_rows = list(rows)
    for index, row in enumerate(rows):
        texts = {normalize_label(c.get("text", "")) for c in row.get("cells", [])}
        if any(t and t in _BOUNDARY_LABELS_CURRENT for t in texts):
            kept_rows = rows[:index]
            break

    valid = []
    for r, row in enumerate(kept_rows):
        intervals = []
        for cell in row.get("cells", []):
            start = cell.get("start")
            end = cell.get("end")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            if start < 0 or end < start:
                continue
            intervals.append((start, end, str(cell.get("text", "") or "")))
        intervals.sort()
        valid.append(intervals)

    if not valid:
        return None, ["精修结果没有任何表头行"], []

    leaf_count = max(end for _s, end, _t in valid[-1]) + 1
    if leaf_count < 2:
        return None, ["叶列行推导的叶列数 %d 非法" % leaf_count], []
    if not _tiles_full_range([(s, e) for s, e, _ in valid[-1]], leaf_count):
        return None, ["叶列行区间未铺满 0~%d: %s"
                      % (leaf_count - 1, [(s, e) for s, e, _ in valid[-1]][:6])], []

    corrections = []
    for r, intervals in enumerate(valid):
        if intervals and intervals[-1][1] == leaf_count and r < len(valid) - 1:
            start, end, text = intervals[-1]
            intervals[-1] = (start, leaf_count - 1, text)
            corrections.append("第 %d 行区间 (%d,%d) 右端越出叶列数 %d，收敛到 %d（%s）"
                               % (r, start, end, leaf_count, leaf_count - 1, text))
        if not _tiles_full_range([(s, e) for s, e, _ in intervals], leaf_count):
            return None, ["第 %d 行区间未铺满 0~%d: %s"
                          % (r, leaf_count - 1, [(s, e) for s, e, _ in intervals][:6])], []

    # 细分规则：逐行剔除「延续格」与非法格。
    # 与上面任何一行区间完全相同的是 rowspan 延续格（占位重复或跨行表头），剔除；
    # 其余必须严格位于上一层某个更宽区间内部，否则是混入的数据值或错位的格
    refined = [list(valid[0])]
    seen = {(s, e) for s, e, _ in valid[0]}
    for r in range(1, len(valid)):
        parents = refined[r - 1]
        row_cells = []
        for start, end, text in valid[r]:
            if (start, end) in seen:
                continue
            parent = next((p for p in parents
                           if p[0] <= start and end <= p[1]
                           and (p[0], p[1]) != (start, end)), None)
            if parent is None:
                problems.append("第 %d 行区间 (%d,%d) 不是上一层任何区间的真细分"
                                % (r, start, end))
                return None, problems, corrections
            row_cells.append((start, end, text))
        refined.append(row_cells)
        seen.update((s, e) for s, e, _ in row_cells)

    last = len(refined) - 1
    cells = []
    for r, row_cells in enumerate(refined):
        for start, end, text in row_cells:
            # rowspan：向下延伸到第一个在其内部出现有效子单元格的行之前
            rowspan = 1
            for deeper in range(r + 1, last + 1):
                inside = [c for c in refined[deeper] if c[0] >= start and c[1] <= end]
                if inside:
                    rowspan = deeper - r
                    break
            else:
                rowspan = last + 1 - r
            cells.append(TableCell(
                text=collapse_whitespace(text), row=r, col=start,
                rowspan=rowspan, colspan=end - start + 1,
            ))

    # 嵌套规则：父区间 == 下一行有效子区间的并
    for r in range(last):
        for start, end, _text in refined[r]:
            children = [c for c in refined[r + 1] if c[0] >= start and c[1] <= end]
            if not children:
                continue
            if children[0][0] != start or children[-1][1] != end:
                problems.append("第 %d 行区间 (%d,%d) 与下一行子区间并集不符" % (r, start, end))
                return None, problems, corrections
            cursor = start
            for cstart, cend, _ in children:
                if cstart != cursor:
                    problems.append("第 %d 行区间 (%d,%d) 的子区间有空洞于 %d" % (r, start, end, cursor))
                    return None, problems, corrections
                cursor = cend + 1

    # 叶列检查：每列最深层的有效单元格即叶，文本不得为空
    leaf_text = {}
    for r in range(last, -1, -1):
        for start, end, text in refined[r]:
            for col in range(start, end + 1):
                leaf_text.setdefault(col, text)
    missing = [c for c in range(leaf_count) if not leaf_text.get(c, "").strip()]
    if missing:
        problems.append("叶列 %s 文本为空" % missing)
        return None, problems, corrections

    return cells, problems, corrections


# 当前精修任务的边界行标签，由 HeaderRefiner.refine 注入，供 _rebuild_header 截断数据行
_BOUNDARY_LABELS_CURRENT = set()


def header_cells_to_html(header_cells, header_depth):
    """把精修后的表头单元格还原为规范 HTML，供第二段 Prompt 复用。"""
    by_row = {}
    for cell in header_cells:
        by_row.setdefault(cell.row, []).append(cell)
    rows_html = []
    for r in range(header_depth):
        tds = []
        for cell in sorted(by_row.get(r, []), key=lambda c: c.col):
            attrs = ""
            if cell.rowspan > 1:
                attrs += ' rowspan="%d"' % cell.rowspan
            if cell.colspan > 1:
                attrs += ' colspan="%d"' % cell.colspan
            tds.append("<td%s>%s</td>" % (attrs, html.escape(cell.text, quote=False)))
        rows_html.append("<tr>%s</tr>" % "".join(tds))
    return "<table>%s</table>" % "".join(rows_html)


class HeaderRefiner:
    """表头精修器：裁图表头带 -> 单次视觉调用 -> 本地重建与校验。"""

    def __init__(self, config, client, anomaly_logger=None, prompt_dir=None):
        self.config = config
        self.client = client
        self.anomaly_logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)
        self.model = config.require("models.vision")
        self.prompt_version = config.prompt_version("table_header")
        self.max_tokens = config.require("table_parse.max_tokens")

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        path = os.path.join(prompt_dir, "table_header_%s.txt" % self.prompt_version)
        if not os.path.isfile(path):
            raise HeaderRefineError("表头精修 Prompt 不存在: %s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            self.prompt = handle.read().strip()

    def refine(self, page_image, record, cached_raw=None):
        """精修单张骨架表的表头。

        返回 (结果dict 或 None, 原始文本 或 None, 失败原因 或 None)。
        结果dict 含 header_cells / header_depth / col_count / html。
        leaf_count 取第一段表头网格实际撑开的列数：它是叶列的直接陈述，
        比模型汇总声明的 col_count 更可信（FR-3.9 同款原则）。
        """
        # 第一段表头网格的叶列数只作参考值：实测它可能凭空多列或少列，
        # 真正的叶列数由 _rebuild_header 从精修读出的区间推导
        hint_leaves = max((c.col + c.colspan for c in record.header_cells), default=0)
        if hint_leaves < 2:
            return None, None, "第一段表头网格列数 %d 非法，无法精修" % hint_leaves

        if cached_raw is None:
            with Image.open(page_image.path) as image:
                image.load()
                band = crop_header_band(image, record.header_depth)
            if band is None:
                return None, None, "页图 %s 检测不到表格线，无法裁出表头带" % page_image.path

            payload = "\n".join([
                "【表格】",
                "title: %s" % (record.title or "(无)"),
                "leaf_count 参考值: %d（若与图中实际叶列数不符，以图为准）" % hint_leaves,
                "数据行开头两行的首列标签（仅供识别表头下边界，不要输出）: %s"
                % ", ".join(record.row_labels[:2]) if record.row_labels else
                "数据行开头两行的首列标签（仅供识别表头下边界，不要输出）: (无)",
            ])
            meta = self.client.vision(
                [{"image": image_to_data_uri_from_pil(band)},
                 {"text": self.prompt + "\n\n" + payload}],
                model=self.model,
                temperature=self.config.require("solve.final_temperature"),
                max_tokens=self.max_tokens,
                stage="table_header",
                return_meta=True,
            )
            raw_text = meta["text"]
        else:
            raw_text = cached_raw

        try:
            response = extract_json(raw_text)
        except QwenCallError as error:
            return None, raw_text, "JSON 解析失败: %s" % error
        rows = response.get("rows") if isinstance(response, dict) else None
        if not isinstance(rows, list) or not rows:
            return None, raw_text, "返回中缺少 rows 数组: %s" % json.dumps(
                response, ensure_ascii=False)[:150]

        global _BOUNDARY_LABELS_CURRENT
        _BOUNDARY_LABELS_CURRENT = {normalize_label(t) for t in record.row_labels[:2]}
        _BOUNDARY_LABELS_CURRENT.discard("")
        try:
            cells, problems, corrections = _rebuild_header(rows)
        finally:
            _BOUNDARY_LABELS_CURRENT = set()

        if cells is None:
            return None, raw_text, "；".join(problems[:3])

        header_depth = max(c.row for c in cells) + 1
        col_count = max(c.col + c.colspan for c in cells)
        return {
            "header_cells": cells,
            "header_depth": header_depth,
            "col_count": col_count,
            "html": header_cells_to_html(cells, header_depth),
            "corrections": corrections,
        }, raw_text, None
