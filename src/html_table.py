# -*- coding: utf-8 -*-
"""表格结构模型与自洽校验。

定义赛题流水线的核心中间表示 TableCell / TableRecord，并实现 spec 4.9 中
EV-2 / EV-3 所需的结构自洽校验。

关键约束来自 spec 3.4.4：官方整表示例声明 row_count 为 4，但 cells 覆盖的
最大 row 仅为 2，说明 row_count / col_count 是独立声明的完整表格逻辑维度，
不可由 cells 反推。因此本模块的校验只做越界、重叠、覆盖三类检查，
绝不做「行列数等于 cells 推导值」的等值反推检查。
"""

from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import List, Optional

from .normalizer import collapse_whitespace


class MalformedHTMLError(ValueError):
    """模型返回的 HTML 无法解析出任何表格结构。"""


@dataclass
class ParsedTable:
    """从一段 HTML 解析出的表格网格。

    grid_row_count / grid_col_count 是由单元格跨度实际撑开的网格尺寸，
    与模型显式声明的 row_count / col_count 是两个不同的量：按 spec 3.4.4，
    声明值允许大于网格值（末行可能为空），但不允许小于网格值。
    """

    cells: List["TableCell"]
    grid_row_count: int
    grid_col_count: int


@dataclass(frozen=True)
class TableCell:
    """表格中的一个真实单元格，即合并区域的左上角。

    row / col 是单元格左上角在完整表格中的绝对坐标，从 0 开始（SR-2）。
    rowspan / colspan 是该单元格在完整表格中的真实合并跨度，不随局部恢复
    范围裁剪（SR-3）。
    """

    text: str
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    raw_text: str = ""

    def covered_positions(self):
        """返回该单元格合并区域覆盖的全部 (row, col) 坐标。"""
        return [
            (r, c)
            for r in range(self.row, self.row + self.rowspan)
            for c in range(self.col, self.col + self.colspan)
        ]


@dataclass
class TableRecord:
    """一张表格的结构化表示，字段定义见 spec 4.4。

    两段式解析（FR-3）下的惰性语义：第一段勘察后 header_cells / row_labels /
    row_count / col_count / header_depth 始终可用；cells 只有在 is_complete=True
    时才是完整的，否则仅含表头单元格加上第二段已定向取回的部分。
    任何消费方读取 cells 前必须经 require_cells() 确认数据齐备。
    """

    table_id: str
    file_name: str
    file_md5: str
    page: int
    row_count: int
    col_count: int
    cells: List[TableCell] = field(default_factory=list)
    title: str = ""
    page_image: str = ""
    html: str = ""
    markdown: str = ""
    continued_from: str = ""
    header_depth: int = 1
    source: str = "vlm_survey"
    parse_confidence: float = 0.0
    # 第一段勘察产出，始终可用
    header_cells: List[TableCell] = field(default_factory=list)
    row_labels: List[str] = field(default_factory=list)
    is_complete: bool = False
    # 第二段定向取数的进度登记（FR-3.13）
    fetched_rows: set = field(default_factory=set)
    fetched_cols: set = field(default_factory=set)
    # 页图的渲染身份（渲染参数指纹 + 旋转角），进入下游缓存键
    render_key: str = ""
    # P2 OCR-结构交叉校验结论（spec 8.6）。只记录证据与可疑 Cell，
    # 不改写任何单元格文本；空 dict 表示该表未做过交叉
    ocr_crosscheck: dict = field(default_factory=dict)

    def cell_at(self, row: int, col: int) -> Optional[TableCell]:
        """按左上角坐标查找单元格，找不到返回 None。"""
        for cell in self.cells:
            if cell.row == row and cell.col == col:
                return cell
        return None

    def has_rows(self, rows) -> bool:
        """判断给定行号是否已全部物化。"""
        if self.is_complete:
            return True
        return all(r in self.fetched_rows or r < self.header_depth for r in rows)

    def has_cols(self, cols) -> bool:
        """判断给定列号是否已全部物化。"""
        if self.is_complete:
            return True
        return all(c in self.fetched_cols for c in cols)

    def require_cells(self, rows=None, cols=None):
        """确认所需行列已物化，缺数据时抛 TableDataIncomplete。

        spec FR-4 的强制约束：is_complete=False 的表格不得被当作完整表格使用，
        否则会基于残缺数据得出「不存在」「合计为 0」这类看似合理的错误答案。
        这里选择抛异常而不是返回空值，让缺数据在调用点立刻暴露。
        """
        if self.is_complete:
            return self.cells

        missing_rows = sorted(r for r in (rows or ())
                              if r >= self.header_depth and r not in self.fetched_rows)
        missing_cols = sorted(c for c in (cols or ()) if c not in self.fetched_cols)
        if missing_rows or missing_cols:
            raise TableDataIncomplete(
                "表格 %s 未完整物化（is_complete=False），缺少行 %s、列 %s；"
                "已取回行 %s" % (self.table_id, missing_rows, missing_cols,
                                 sorted(self.fetched_rows))
            )
        return self.cells

    def merge_fetched(self, new_cells, rows=None, cols=None):
        """把第二段取回的单元格增量并入，同坐标以新值覆盖，并登记取数进度。"""
        index = {(c.row, c.col): c for c in self.cells}
        for cell in new_cells:
            index[(cell.row, cell.col)] = cell
        self.cells = [index[key] for key in sorted(index)]
        self.fetched_rows.update(rows or ())
        self.fetched_cols.update(cols or ())
        return self.cells


class TableDataIncomplete(RuntimeError):
    """请求的行列尚未由第二段取回，表格数据不完整。"""


def validate_cells(cells, row_count=None, col_count=None):
    """校验单元格集合的结构自洽性，返回问题描述列表，空列表表示自洽。

    检查项（对应 spec 4.9 EV-2 / EV-3）：
      1. rowspan / colspan 必须 >= 1
      2. row / col 必须 >= 0
      3. 合并区域不得越出 row_count / col_count 声明的边界
      4. 任意两个单元格的合并区域不得重叠
      5. 被合并覆盖的位置不得再输出单元格（SR-5）

    row_count / col_count 传 None 时跳过对应的越界检查，用于只校验
    单元格集合自身而不校验与声明维度关系的场景。

    第 4 与第 5 项由同一个占位表检测：任一坐标被两个单元格同时声明即报错，
    既覆盖区域重叠，也覆盖「左上角落在别的单元格合并范围内」的情形。
    """
    problems = []
    occupied = {}

    for index, cell in enumerate(cells):
        label = "cells[%d](text=%r,row=%d,col=%d)" % (index, cell.text, cell.row, cell.col)

        if cell.rowspan < 1:
            problems.append("%s rowspan=%d 小于 1" % (label, cell.rowspan))
        if cell.colspan < 1:
            problems.append("%s colspan=%d 小于 1" % (label, cell.colspan))
        if cell.row < 0:
            problems.append("%s row=%d 为负数" % (label, cell.row))
        if cell.col < 0:
            problems.append("%s col=%d 为负数" % (label, cell.col))

        if cell.rowspan < 1 or cell.colspan < 1 or cell.row < 0 or cell.col < 0:
            continue

        max_row = cell.row + cell.rowspan - 1
        max_col = cell.col + cell.colspan - 1
        if row_count is not None and max_row >= row_count:
            problems.append(
                "%s 行越界: row+rowspan-1=%d 超出 row_count=%d" % (label, max_row, row_count)
            )
        if col_count is not None and max_col >= col_count:
            problems.append(
                "%s 列越界: col+colspan-1=%d 超出 col_count=%d" % (label, max_col, col_count)
            )

        for position in cell.covered_positions():
            if position in occupied:
                problems.append(
                    "%s 与 cells[%d] 在坐标 %s 上冲突（区域重叠或被合并覆盖的位置重复输出）"
                    % (label, occupied[position], position)
                )
            else:
                occupied[position] = index

    return problems


def validate_record(record):
    """校验整个 TableRecord，返回问题描述列表，空列表表示自洽。"""
    problems = []
    if record.row_count < 1:
        problems.append("row_count=%d 小于 1" % record.row_count)
    if record.col_count < 1:
        problems.append("col_count=%d 小于 1" % record.col_count)
    if record.header_depth < 1:
        problems.append("header_depth=%d 小于 1" % record.header_depth)
    if record.header_depth > record.row_count:
        problems.append(
            "header_depth=%d 超出 row_count=%d" % (record.header_depth, record.row_count)
        )
    problems.extend(validate_cells(record.cells, record.row_count, record.col_count))
    return problems


# ==================== HTML 解析（FR-3.3） ====================

def _parse_span(attributes, name):
    """解析 rowspan / colspan 属性。

    属性缺失或非法时取 1，这是 HTML 规范规定的默认值，不是兜底猜测。
    """
    raw = attributes.get(name)
    if raw is None:
        return 1
    try:
        value = int(str(raw).strip())
    except ValueError:
        return 1
    return value if value >= 1 else 1


class _TableHTMLCollector(HTMLParser):
    """把 HTML 收集为 [表][行][单元格] 三层嵌套结构。

    单元格记为 (原始文本, rowspan, colspan)。用栈支持嵌套表格：
    内层表与外层表都作为独立表格进入 completed 列表，避免静默丢内容。
    """

    def __init__(self):
        HTMLParser.__init__(self, convert_charrefs=True)
        self.completed = []
        self.stack = []
        self.current_row = None
        self.cell_parts = None
        self.cell_rowspan = 1
        self.cell_colspan = 1

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "table":
            self.stack.append([])
        elif tag == "tr":
            if self.stack:
                self.current_row = []
        elif tag in ("td", "th"):
            self.cell_parts = []
            self.cell_rowspan = _parse_span(attributes, "rowspan")
            self.cell_colspan = _parse_span(attributes, "colspan")
        elif tag == "br" and self.cell_parts is not None:
            self.cell_parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag in ("td", "th"):
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            if self.cell_parts is not None and self.current_row is not None:
                self.current_row.append(
                    ("".join(self.cell_parts), self.cell_rowspan, self.cell_colspan)
                )
            self.cell_parts = None
        elif tag == "tr":
            if self.stack and self.current_row is not None:
                self.stack[-1].append(self.current_row)
            self.current_row = None
        elif tag == "table":
            if self.stack:
                self.completed.append(self.stack.pop())

    def handle_data(self, data):
        if self.cell_parts is not None:
            self.cell_parts.append(data)


def _build_grid(rows):
    """按 HTML 表格网格算法把行序列展开为带绝对坐标的 TableCell 列表。

    每行从最左侧未被上方 rowspan 占用的列开始放置单元格，放置后把该单元格
    覆盖的全部坐标登记为已占用。返回 (cells, 网格行数, 网格列数)。
    """
    occupied = set()
    cells = []

    for row_index, row in enumerate(rows):
        col = 0
        for raw_text, rowspan, colspan in row:
            while (row_index, col) in occupied:
                col += 1
            cells.append(TableCell(
                text=collapse_whitespace(raw_text),
                row=row_index,
                col=col,
                rowspan=rowspan,
                colspan=colspan,
                raw_text=raw_text,
            ))
            for covered_row in range(row_index, row_index + rowspan):
                for covered_col in range(col, col + colspan):
                    occupied.add((covered_row, covered_col))
            col += colspan

    if not occupied:
        return [], 0, 0

    grid_rows = max(r for r, _ in occupied) + 1
    grid_cols = max(c for _, c in occupied) + 1
    return cells, grid_rows, grid_cols


def parse_html_tables(html):
    """把一段 HTML 解析为 ParsedTable 列表。

    模型可能在单个 html 字段里返回多张表，这里全部拆出，不合并、不丢弃。
    解析不出任何单元格时抛 MalformedHTMLError，由调用方触发重试（FR-3.3）。
    """
    if not html or not html.strip():
        raise MalformedHTMLError("html 字段为空")

    collector = _TableHTMLCollector()
    collector.feed(html)
    collector.close()

    # 未闭合的 table 标签留在栈里，同样按已收集到的行处理
    pending = list(collector.completed)
    for table_rows in collector.stack:
        if table_rows:
            pending.append(table_rows)

    tables = []
    for table_rows in pending:
        if not table_rows:
            continue
        cells, grid_rows, grid_cols = _build_grid(table_rows)
        if not cells:
            continue
        tables.append(ParsedTable(cells=cells, grid_row_count=grid_rows,
                                  grid_col_count=grid_cols))

    if not tables:
        raise MalformedHTMLError("HTML 中未解析出任何单元格: %r" % html[:200])
    return tables


def record_from_parsed(table_id, file_name, file_md5, page, parsed, title="",
                       row_count=None, col_count=None, header_depth=1,
                       html="", page_image="", source="vlm", parse_confidence=0.0):
    """由 ParsedTable 构造 TableRecord。

    row_count / col_count 采用模型显式声明的值（FR-3.8），缺省时退回网格实际
    撑开的尺寸。声明值小于网格尺寸属于越界，交由 validate_record 报告，
    这里不做静默修正。
    """
    return TableRecord(
        table_id=table_id,
        file_name=file_name,
        file_md5=file_md5,
        page=page,
        row_count=parsed.grid_row_count if row_count is None else row_count,
        col_count=parsed.grid_col_count if col_count is None else col_count,
        cells=parsed.cells,
        title=title,
        page_image=page_image,
        html=html,
        header_depth=header_depth,
        source=source,
        parse_confidence=parse_confidence,
    )


def split_header_cells(cells, header_depth):
    """从单元格列表中挑出表头行（row < header_depth）的单元格。"""
    return [c for c in cells if c.row < header_depth]


def record_from_survey(table_id, file_name, file_md5, page, title,
                       row_count, col_count, header_depth, is_complete,
                       header_parsed, complete_parsed, row_labels,
                       header_html="", complete_html="", page_image="",
                       render_key=""):
    """由第一段勘察结果构造 TableRecord（FR-3.1 / FR-3.1a）。

    is_complete=True 时用 complete_parsed 的全量网格填充 cells；
    否则 cells 只含表头单元格，数据行留待第二段 FR-3.11 增量取回。

    row_labels 的下标 i 对应完整表格的第 header_depth + i 行，这是 Prompt
    与取数模块之间的约定；长度与 row_count - header_depth 不符时不在此处
    修正，由调用方记 DimensionCorrected 留痕。
    """
    if is_complete and complete_parsed is not None:
        cells = complete_parsed.cells
        grid_rows = complete_parsed.grid_row_count
        grid_cols = complete_parsed.grid_col_count
        html = complete_html
        source = "vlm_survey"
    elif header_parsed is not None:
        cells = list(header_parsed.cells)
        grid_rows = header_parsed.grid_row_count
        grid_cols = header_parsed.grid_col_count
        html = header_html
        source = "vlm_survey"
        is_complete = False
    else:
        raise MalformedHTMLError(
            "表格 %s 既无 complete_html 也无 header_html，无法构造骨架" % table_id
        )

    # FR-3.9：声明值允许大于网格，不允许小于。骨架模式下网格只覆盖表头，
    # 声明的整表维度必然大于它，此时以声明值为准。
    final_rows = max(row_count, grid_rows) if is_complete else row_count
    final_cols = max(col_count, grid_cols)

    return TableRecord(
        table_id=table_id,
        file_name=file_name,
        file_md5=file_md5,
        page=page,
        row_count=final_rows,
        col_count=final_cols,
        cells=cells,
        title=title,
        page_image=page_image,
        html=html,
        header_depth=header_depth,
        source=source,
        header_cells=split_header_cells(cells, header_depth),
        row_labels=list(row_labels or []),
        is_complete=is_complete,
        fetched_rows=set(range(header_depth)) if not is_complete else set(),
        render_key=render_key,
    )
