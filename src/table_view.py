# -*- coding: utf-8 -*-
"""把 TableRecord / PageContextRecord 渲染为作答 Prompt 可读的文本。

两段式解析（FR-3）下表格常是骨架：表头与 row_labels 齐全，数据行只有第二段
定向取回的部分。渲染时必须显式标注「非完整表格」与缺失位置（记为 …），
否则模型会把未取回误判成「不存在」或「合计为 0」（FR-6.2 的明确要求）。
"""


def _covered_text_map(record):
    """(row, col) -> 单元格文本，合并单元格覆盖的每个位置都填同一文本。

    覆盖位置回填是为了让 colspan/rowspan 在文本视图里可读；
    上层语义仍以 (row, col) 左上角坐标为准。
    """
    mapping = {}
    for cell in record.cells:
        for position in cell.covered_positions():
            mapping[position] = cell.text
    return mapping


def _render_header(record):
    """按表头层渲染，标注横向合并的列范围，供「上级栏目名称」类题目使用。"""
    lines = ["表头结构（层=表头行号，[a-b] 表示横向合并覆盖的列号）:"]
    layers = {}
    for cell in record.header_cells:
        layers.setdefault(cell.row, []).append(cell)
    if not layers:
        lines.append("  （表头为空）")
        return lines

    for row in sorted(layers):
        parts = []
        for cell in sorted(layers[row], key=lambda item: item.col):
            end = cell.col + cell.colspan - 1
            span = "[%d]" % cell.col if end == cell.col else "[%d-%d]" % (cell.col, end)
            text = cell.text or "(空)"
            if cell.rowspan > 1:
                text = "%s(纵跨%d行)" % (text, cell.rowspan)
            parts.append("%s%s" % (span, text))
        lines.append("  层%d: %s" % (row, " | ".join(parts)))
    return lines


def _render_row(record, row, text_map, col_count):
    """渲染一行数据，未物化的列位置填 …。"""
    cells = []
    for col in range(col_count):
        if (row, col) in text_map:
            cells.append(text_map[(row, col)])
        else:
            cells.append("…")
    label = ""
    offset = row - record.header_depth
    if 0 <= offset < len(record.row_labels):
        label = "行标签=%s " % record.row_labels[offset]
    return "  行%d %s| %s" % (row, label, " | ".join(cells))


def render_record(record):
    """渲染单张表格的文本视图。"""
    text_map = _covered_text_map(record)
    state = "完整" if record.is_complete else "骨架（仅表头与已取回行）"

    lines = [
        "【表格 table_id=%s | 页=%d | 状态=%s | 解析置信度=%.2f】"
        % (record.table_id, record.page, state, record.parse_confidence),
        "标题: %s" % (record.title or "(无标题)"),
        "维度: row_count=%d（表头占 %d 行） col_count=%d"
        % (record.row_count, record.header_depth, record.col_count),
    ]
    lines.extend(_render_header(record))

    leaf_parts = []
    for col in range(record.col_count):
        text = text_map.get((record.header_depth - 1, col), "")
        if not text:
            # 表头末层该列为空时回退到最近的非空表头文本
            for row in range(record.header_depth - 1, -1, -1):
                if text_map.get((row, col)):
                    text = text_map[(row, col)]
                    break
        leaf_parts.append("%d=%s" % (col, text or "(空)"))
    lines.append("叶列（列号=名称）: %s" % " | ".join(leaf_parts))

    if record.row_labels:
        lines.append("行标签（按数据行顺序）: %s" % " | ".join(record.row_labels))
    else:
        lines.append("行标签: （骨架未给出）")

    lines.append("数据行（行号为完整表格的绝对行号，… 表示尚未取回）:")
    data_rows = list(range(record.header_depth, record.row_count))
    if not data_rows:
        lines.append("  （无数据行）")
    for row in data_rows:
        lines.append(_render_row(record, row, text_map, record.col_count))

    if not record.is_complete:
        lines.append(
            "【注意】该表格尚未完整物化：上面只包含表头与已定向取回的数据行，"
            "… 表示该单元格未取回，不代表为空或不存在。不得据此推断「合计为 0」"
            "或「表中没有该项」。")

    return "\n".join(lines)


def render_records(records):
    """渲染一组表格，表格之间空行分隔。"""
    return "\n\n".join(render_record(record) for record in records)


def _render_marks(title, marks):
    if not marks:
        return "%s: （无）" % title
    parts = []
    for mark in marks:
        where = mark.side or mark.position or ""
        parts.append("%s=%s" % (where, mark.text) if where else mark.text)
    return "%s: %s" % (title, " | ".join(parts))


def render_page_context(record):
    """渲染一页的 PageContextRecord，供 FR-6.4 页面上下文题作答。"""
    lines = [
        "【页面上下文 page=%d | 文档总页数=%d | 本页主表数=%d | 是否续表=%s】"
        % (record.page, record.page_count, record.main_table_count,
           "是" if record.has_continuation else "否"),
        _render_marks("页角标注", record.corner_marks),
        _render_marks("竖排页边文字", record.vertical_texts),
        _render_marks("页眉页脚", record.header_footer),
        "版面描述: %s" % (record.layout_description or "(无)"),
    ]
    return "\n".join(lines)


def render_page_contexts(records):
    """渲染一组页面上下文，按页码升序。"""
    if not records:
        return ""
    ordered = sorted(records, key=lambda item: item.page)
    return "\n\n".join(render_page_context(record) for record in ordered)
