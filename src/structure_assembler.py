# -*- coding: utf-8 -*-
"""structure 题答案的确定性组装。

严格按 spec 3.4 的 SR-1 ~ SR-8 规则，从 TableRecord 裁剪出题目要求范围内的
单元格并序列化为赛题规定的 JSON。全过程不调用任何模型，因此 EV-2 由构造保证。

规则对照：
  SR-1  row_count / col_count 沿用完整表格的逻辑行列数，不按子区域裁剪
  SR-2  row / col 沿用完整表格中的绝对坐标，不重编号
  SR-3  rowspan / colspan 沿用完整表格中的真实合并跨度，不裁剪
  SR-4  选取 = 行范围内真实单元格 并上 列范围内真实单元格，按坐标去重
  SR-5  被合并覆盖的位置不输出
  SR-6  每个真实单元格只输出一次
  SR-7  text 经 normalizer.normalize_cell_text 规范化
  SR-8  键序固定为 row_count / col_count / cells，单元格为 text / row / col / rowspan / colspan
"""

from .html_table import TableCell, validate_cells
from .normalizer import DEFAULT_OPTIONS, dump_json, normalize_cell_text
from .range_parser import RangeKind


class StructureAssemblyError(ValueError):
    """组装结果未通过结构自洽校验，说明 TableRecord 本身已损坏。"""


def resolve_selection(record, recovery_range):
    """把 RecoveryRange 解析为具体的 (row_set, col_set)。

    返回的两个集合中，None 表示该方向全选。HEADER 类型的列集合为空集，
    即不做列方向选取，输出结果就是表头各行内的全部真实单元格，
    自然覆盖所有列，符合「恢复表头行结构」的语义。
    """
    if recovery_range.kind is RangeKind.FULL:
        return None, None

    if recovery_range.kind is RangeKind.HEADER:
        if record.header_depth < 1:
            raise StructureAssemblyError(
                "表格 %s 的 header_depth=%d 非法，无法解析表头行范围"
                % (record.table_id, record.header_depth)
            )
        return frozenset(range(record.header_depth)), frozenset()

    return recovery_range.rows, recovery_range.cols


def select_cells(record, recovery_range):
    """按 SR-4 选取单元格，按 SR-6 以左上角坐标去重，最后按 (row, col) 升序排列。

    行范围或列范围为空集时，该方向不贡献任何单元格；为 None 时表示全选。
    """
    rows, cols = resolve_selection(record, recovery_range)

    if rows is None and cols is None:
        selected = list(record.cells)
    else:
        selected = [
            cell
            for cell in record.cells
            if (rows is not None and cell.row in rows)
            or (cols is not None and cell.col in cols)
        ]

    unique = {}
    for cell in selected:
        unique[(cell.row, cell.col)] = cell

    return [unique[key] for key in sorted(unique)]


def build_payload(record, recovery_range, options=DEFAULT_OPTIONS):
    """构造赛题规定的 JSON 对象，键序即 SR-8 要求的顺序。"""
    cells = select_cells(record, recovery_range)

    return {
        "row_count": record.row_count,
        "col_count": record.col_count,
        "cells": [
            {
                "text": normalize_cell_text(cell.text, options),
                "row": cell.row,
                "col": cell.col,
                "rowspan": cell.rowspan,
                "colspan": cell.colspan,
            }
            for cell in cells
        ],
    }


def validate_payload(payload):
    """校验组装结果，返回问题描述列表，空列表表示自洽。

    只做越界、重叠、覆盖三类检查。按 spec 3.4.4，row_count / col_count
    允许大于 cells 覆盖的最大行列号，因此不做等值反推检查。
    """
    cells = [
        TableCell(
            text=item["text"],
            row=item["row"],
            col=item["col"],
            rowspan=item["rowspan"],
            colspan=item["colspan"],
        )
        for item in payload["cells"]
    ]
    return validate_cells(cells, payload["row_count"], payload["col_count"])


def assemble(record, recovery_range, options=DEFAULT_OPTIONS):
    """组装并序列化 structure 题答案，返回 JSON 字符串。

    校验不通过时抛 StructureAssemblyError。因为 JSON 由本地代码构造，
    校验失败只可能源于 TableRecord 本身损坏，此时不重试模型、不输出伪造内容。
    """
    payload = build_payload(record, recovery_range, options)

    problems = validate_payload(payload)
    if problems:
        raise StructureAssemblyError(
            "表格 %s 的 structure 答案未通过结构自洽校验: %s"
            % (record.table_id, "; ".join(problems))
        )

    return dump_json(payload, options)
