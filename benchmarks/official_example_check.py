# -*- coding: utf-8 -*-
"""官方示例回归校验（plan Phase 4 第 1 步，spec 6.1 阻断性验收第 7 项）。

以 spec 3.4.1 / 3.4.2 从赛题页面逐字提取的两段官方 JSON 为基准，验证
range_parser + structure_assembler 能否逐字节复现它们。

本脚本不调用任何模型、不读取赛题文件，仅额外读取 tests.xlsx 用于验证
range_parser 对全部 39 道 structure 题表述的覆盖率。

用法:
    python benchmarks/official_example_check.py
    python benchmarks/official_example_check.py --tests <tests.xlsx 路径>
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.html_table import TableCell, TableRecord, validate_cells, validate_record
from src.normalizer import NormalizeOptions
from src.range_parser import RangeKind, RangeParseError, parse_range
from src.structure_assembler import StructureAssemblyError, assemble, build_payload

# spec 3.4.1 整表恢复示例，从赛题「赛题与数据」页面 DOM 逐字符提取
OFFICIAL_FULL_EXAMPLE = """
{
  "row_count": 4,
  "col_count": 3,
  "cells": [
    {
      "text": "项目",
      "row": 0,
      "col": 0,
      "rowspan": 2,
      "colspan": 1
    },
    {
      "text": "金额",
      "row": 0,
      "col": 1,
      "rowspan": 1,
      "colspan": 2
    },
    {
      "text": "2025年",
      "row": 1,
      "col": 1,
      "rowspan": 1,
      "colspan": 1
    },
    {
      "text": "2026年",
      "row": 1,
      "col": 2,
      "rowspan": 1,
      "colspan": 1
    },
    {
      "text": "销售额",
      "row": 2,
      "col": 0,
      "rowspan": 1,
      "colspan": 1
    },
    {
      "text": "125000",
      "row": 2,
      "col": 1,
      "rowspan": 1,
      "colspan": 1
    },
    {
      "text": "138000",
      "row": 2,
      "col": 2,
      "rowspan": 1,
      "colspan": 1
    }
  ]
}
"""

# spec 3.4.2 局部恢复示例，对应题目「请恢复 file_001.pdf 中销售明细表的前 1 行和前 1 列结构。」
OFFICIAL_PARTIAL_EXAMPLE = """
{
  "row_count": 4,
  "col_count": 3,
  "cells": [
    {
      "text": "项目",
      "row": 0,
      "col": 0,
      "rowspan": 2,
      "colspan": 1
    },
    {
      "text": "金额",
      "row": 0,
      "col": 1,
      "rowspan": 1,
      "colspan": 2
    },
    {
      "text": "销售额",
      "row": 2,
      "col": 0,
      "rowspan": 1,
      "colspan": 1
    }
  ]
}
"""

PARTIAL_QUESTION = "请恢复 file_001.pdf 中销售明细表的前 1 行和前 1 列结构。"

# 实测 tests.xlsx 中 5 道显式行列题的期望解析结果，用于锁定 range_parser 语义
EXPLICIT_EXPECTATIONS = {
    1: (frozenset({0}), frozenset({0, 1, 2})),
    25: (frozenset({0}), frozenset({0})),
    32: (frozenset({0, 1}), frozenset({0})),
    43: (frozenset({0, 1}), frozenset({0})),
    51: (frozenset({0}), frozenset({0})),
}

EXPECTED_KIND_COUNTS = {
    RangeKind.HEADER: 33,
    RangeKind.FULL: 1,
    RangeKind.EXPLICIT: 5,
}

DEFAULT_TESTS_PATH = os.path.join(
    PROJECT_ROOT, "multimodal_table_recognition", "tests.xlsx"
)

RESULTS = []


def check(name, condition, detail=""):
    """记录一条检查结论。"""
    RESULTS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    line = "[%s] %s" % (mark, name)
    if detail:
        line += "  ->  " + detail
    print(line)


def canonical(payload):
    """把对象规范化为 indent=2 的 JSON 文本，用于逐字节比对。"""
    return json.dumps(payload, ensure_ascii=False, indent=2)


def key_order_signature(obj, path="$"):
    """递归提取 dict 的键出现顺序，用于验证 SR-8 的固定键序。"""
    signature = []
    if isinstance(obj, dict):
        for key in obj:
            signature.append((path, key))
            signature.extend(key_order_signature(obj[key], "%s.%s" % (path, key)))
    elif isinstance(obj, list):
        for index, item in enumerate(obj):
            signature.extend(key_order_signature(item, "%s[%d]" % (path, index)))
    return signature


def build_official_record():
    """用官方整表示例的 7 个单元格构造 TableRecord，作为后续裁剪的输入。"""
    payload = json.loads(OFFICIAL_FULL_EXAMPLE)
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
    return TableRecord(
        table_id="file_001#p1#t0",
        file_name="file_001.pdf",
        file_md5="official-example",
        page=1,
        row_count=payload["row_count"],
        col_count=payload["col_count"],
        cells=cells,
        title="销售明细表",
        header_depth=2,
    )


def compare_with_official(name, actual_text, official_text):
    """把组装结果与官方示例做三重比对：取值、键序、规范化后的字节。"""
    actual = json.loads(actual_text)
    official = json.loads(official_text)

    check(
        name + " 取值一致",
        actual == official,
        "" if actual == official else "实际=%s" % canonical(actual),
    )
    check(
        name + " 键序符合 SR-8",
        key_order_signature(actual) == key_order_signature(official),
        "实际键序=%s" % [k for _, k in key_order_signature(actual)][:8],
    )
    check(
        name + " 规范化后逐字节一致",
        canonical(actual) == canonical(official),
    )


def check_official_examples():
    """核心回归：整表恢复与局部恢复都必须复现官方 JSON。"""
    print("=" * 78)
    print("一、官方示例回归（spec 3.4.1 / 3.4.2）")
    print("=" * 78)

    record = build_official_record()

    check("构造的 TableRecord 通过 validate_record", validate_record(record) == [],
          str(validate_record(record)))

    full_answer = assemble(record, parse_range("请恢复 90.png 中的整个表格。"))
    compare_with_official("整表恢复", full_answer, OFFICIAL_FULL_EXAMPLE)

    recovery_range = parse_range(PARTIAL_QUESTION)
    check(
        "局部题解析为 EXPLICIT rows={0} cols={0}",
        recovery_range.kind is RangeKind.EXPLICIT
        and recovery_range.rows == frozenset({0})
        and recovery_range.cols == frozenset({0}),
        recovery_range.describe(),
    )

    partial_answer = assemble(record, recovery_range)
    compare_with_official("局部恢复", partial_answer, OFFICIAL_PARTIAL_EXAMPLE)

    partial = json.loads(partial_answer)
    cells_by_pos = {(c["row"], c["col"]): c for c in partial["cells"]}

    print()
    print("=" * 78)
    print("二、SR-1 ~ SR-8 逐条断言")
    print("=" * 78)

    check("SR-1 row_count 沿用完整表格", partial["row_count"] == 4,
          "实际=%s" % partial["row_count"])
    check("SR-1 col_count 沿用完整表格", partial["col_count"] == 3,
          "实际=%s" % partial["col_count"])
    check("SR-2 销售额 row 为完整表格绝对坐标 2", cells_by_pos[(2, 0)]["row"] == 2)
    check("SR-3 金额 colspan 未因「前1列」被裁剪", cells_by_pos[(0, 1)]["colspan"] == 2,
          "实际=%s" % cells_by_pos[(0, 1)]["colspan"])
    check("SR-3 项目 rowspan 保留为 2", cells_by_pos[(0, 0)]["rowspan"] == 2)
    check(
        "SR-4 选取结果为行范围与列范围的并集去重（3 条）",
        sorted(cells_by_pos) == [(0, 0), (0, 1), (2, 0)],
        "实际=%s" % sorted(cells_by_pos),
    )
    check(
        "SR-4 金额位于 col1 超出「前1列」范围，但因 row0 命中行范围而保留",
        (0, 1) in cells_by_pos,
    )
    check(
        "SR-5 被项目 rowspan 覆盖的 (1,0) 未输出",
        (1, 0) not in cells_by_pos,
    )
    check("SR-6 单元格无重复", len(partial["cells"]) == len(set(cells_by_pos)))
    check(
        "SR-7 单元格 text 均为字符串",
        all(isinstance(c["text"], str) for c in partial["cells"]),
    )
    check(
        "SR-8 顶层键序为 row_count, col_count, cells",
        list(partial) == ["row_count", "col_count", "cells"],
        str(list(partial)),
    )
    check(
        "SR-8 单元格键序为 text, row, col, rowspan, colspan",
        all(list(c) == ["text", "row", "col", "rowspan", "colspan"] for c in partial["cells"]),
    )


def check_row_count_not_derivable():
    """spec 3.4.4：row_count 大于 cells 覆盖的最大行号时不得判为不自洽。"""
    print()
    print("=" * 78)
    print("三、spec 3.4.4 官方示例自身不一致的处理")
    print("=" * 78)

    record = build_official_record()
    max_row = max(c.row for c in record.cells)

    check("官方整表示例 row_count(4) 确实大于 cells 最大 row(%d)" % max_row,
          record.row_count > max_row)
    check("validate_record 不把该情形判为问题", validate_record(record) == [],
          str(validate_record(record)))

    trimmed = TableRecord(
        table_id="t", file_name="f", file_md5="m", page=1,
        row_count=3, col_count=3, cells=record.cells, header_depth=2,
    )
    check("把 row_count 改成 3 后仍然自洽（不做等值反推）",
          validate_record(trimmed) == [])

    broken = TableRecord(
        table_id="t", file_name="f", file_md5="m", page=1,
        row_count=2, col_count=3, cells=record.cells, header_depth=2,
    )
    problems = validate_record(broken)
    check("把 row_count 改成 2 后必须报越界", len(problems) > 0, str(problems[:1]))


def check_validator_negative_cases():
    """EV-2 校验器必须能抓出重叠、越界、重复输出三类故障。"""
    print()
    print("=" * 78)
    print("四、EV-2 校验器反向用例")
    print("=" * 78)

    overlap = [
        TableCell("A", 0, 0, 2, 2),
        TableCell("B", 1, 1, 1, 1),
    ]
    check("区域重叠被抓出", len(validate_cells(overlap, 4, 4)) > 0,
          str(validate_cells(overlap, 4, 4)[:1]))

    covered = [
        TableCell("A", 0, 0, 2, 1),
        TableCell("B", 1, 0, 1, 1),
    ]
    check("被合并覆盖的位置重复输出被抓出", len(validate_cells(covered, 4, 4)) > 0,
          str(validate_cells(covered, 4, 4)[:1]))

    duplicate = [
        TableCell("A", 0, 0, 1, 1),
        TableCell("A2", 0, 0, 1, 1),
    ]
    check("同一左上角坐标重复被抓出", len(validate_cells(duplicate, 4, 4)) > 0)

    out_of_bound = [TableCell("A", 5, 0, 1, 1)]
    check("行越界被抓出", len(validate_cells(out_of_bound, 4, 4)) > 0)

    bad_span = [TableCell("A", 0, 0, 0, 1)]
    check("rowspan 小于 1 被抓出", len(validate_cells(bad_span, 4, 4)) > 0)

    negative = [TableCell("A", -1, 0, 1, 1)]
    check("负坐标被抓出", len(validate_cells(negative, 4, 4)) > 0)

    clean = [
        TableCell("A", 0, 0, 1, 2),
        TableCell("B", 1, 0, 1, 1),
        TableCell("C", 1, 1, 1, 1),
    ]
    check("合法结构不误报", validate_cells(clean, 4, 4) == [],
          str(validate_cells(clean, 4, 4)))


def check_serialization_modes():
    """紧凑与缩进两种输出模式都必须解析回同一对象，供 spec 6.4 的 P-3 探测使用。"""
    print()
    print("=" * 78)
    print("五、序列化模式开关（FR-7.4 / P-3 探测前置）")
    print("=" * 78)

    record = build_official_record()
    recovery_range = parse_range(PARTIAL_QUESTION)

    compact = assemble(record, recovery_range, NormalizeOptions(json_compact=True))
    indented = assemble(record, recovery_range, NormalizeOptions(json_compact=False))
    escaped = assemble(record, recovery_range, NormalizeOptions(json_ensure_ascii=True))

    check("紧凑模式无换行与空格", "\n" not in compact and " " not in compact, compact[:60])
    check("紧凑与缩进模式解析结果相同", json.loads(compact) == json.loads(indented))
    check("ensure_ascii 模式解析结果相同", json.loads(compact) == json.loads(escaped))
    check("ensure_ascii 模式确实转义了中文", "\\u" in escaped)


def check_thousands_normalization():
    """SR-7：单元格文本中的千分位逗号必须被去除。"""
    print()
    print("=" * 78)
    print("六、SR-7 千分位规范化")
    print("=" * 78)

    cells = [
        TableCell("125,000", 0, 0, 1, 1),
        TableCell("-1,234.50", 0, 1, 1, 1),
        TableCell("125,\n000", 1, 0, 1, 1),
        TableCell("2025年", 1, 1, 1, 1),
        TableCell("项目,金额", 2, 0, 1, 2),
    ]
    record = TableRecord(
        table_id="t", file_name="f", file_md5="m", page=1,
        row_count=3, col_count=2, cells=cells, header_depth=1,
    )
    payload = build_payload(record, parse_range("请恢复整个表格"))
    texts = [c["text"] for c in payload["cells"]]

    check("125,000 去千分位", texts[0] == "125000", texts[0])
    check("负数与小数保留、逗号去除", texts[1] == "-1234.50", texts[1])
    check("跨行断裂的千分位数字先合并空白再去逗号", texts[2] == "125000", repr(texts[2]))
    check("非数字文本 2025年 不被改动", texts[3] == "2025年", texts[3])
    check("非千分位格式的逗号不被误删", texts[4] == "项目,金额", texts[4])

    raw = build_payload(record, parse_range("请恢复整个表格"),
                        NormalizeOptions(strip_thousands=False, collapse_whitespace=False))
    check("关闭开关后保留原样", raw["cells"][0]["text"] == "125,000",
          raw["cells"][0]["text"])


def check_corpus(tests_path):
    """对 tests.xlsx 全部 structure 题验证 range_parser 覆盖率与语义正确性。"""
    print()
    print("=" * 78)
    print("七、真实题目覆盖率（%s）" % os.path.basename(tests_path))
    print("=" * 78)

    if not os.path.exists(tests_path):
        check("tests.xlsx 存在", False, "未找到 %s" % tests_path)
        return

    from openpyxl import load_workbook

    workbook = load_workbook(tests_path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    rows = list(sheet.values)
    workbook.close()

    header = list(rows[0])
    id_index = header.index("id")
    type_index = header.index("question_type")
    question_index = header.index("question")

    structure_rows = [r for r in rows[1:] if r[type_index] == "structure"]
    check("structure 题数量为 39", len(structure_rows) == 39, "实际=%d" % len(structure_rows))

    kind_counts = {}
    failures = []
    for row in structure_rows:
        question = str(row[question_index])
        try:
            parsed = parse_range(question)
        except RangeParseError as error:
            failures.append((row[id_index], question, str(error)))
            continue
        kind_counts[parsed.kind] = kind_counts.get(parsed.kind, 0) + 1

    check("全部 structure 题均可解析", not failures, str(failures[:3]))
    check(
        "题型分布为 HEADER 33 / FULL 1 / EXPLICIT 5",
        kind_counts == EXPECTED_KIND_COUNTS,
        "实际=%s" % {k.value: v for k, v in kind_counts.items()},
    )

    # openpyxl 读回的 id 是字符串（pandas 会转成 int），这里统一转 int 后再比对
    explicit_rows = {int(r[id_index]): str(r[question_index]) for r in structure_rows
                     if int(r[id_index]) in EXPLICIT_EXPECTATIONS}
    check("5 道显式行列题全部找到", len(explicit_rows) == len(EXPLICIT_EXPECTATIONS),
          "实际找到 %s" % sorted(explicit_rows))

    for question_id, expected in sorted(EXPLICIT_EXPECTATIONS.items()):
        question = explicit_rows.get(question_id)
        if question is None:
            check("id=%s 显式范围解析" % question_id, False, "题目缺失")
            continue
        parsed = parse_range(question)
        actual = (parsed.rows, parsed.cols)
        check(
            "id=%s 解析为 rows=%s cols=%s" % (question_id, sorted(expected[0]), sorted(expected[1])),
            actual == expected,
            "题目=%r 实际=%s" % (question, parsed.describe()),
        )

    header_depth_record = build_official_record()
    header_answer = json.loads(assemble(header_depth_record, parse_range("请恢复表头行结构")))
    check(
        "HEADER 范围按 header_depth=2 展开为前两行全部单元格",
        [(c["row"], c["col"]) for c in header_answer["cells"]] == [(0, 0), (0, 1), (1, 1), (1, 2)],
        str([(c["row"], c["col"]) for c in header_answer["cells"]]),
    )


def check_assembly_failure_is_raised():
    """TableRecord 损坏时必须抛异常，不得输出伪造内容。"""
    print()
    print("=" * 78)
    print("八、损坏输入的失败处理")
    print("=" * 78)

    broken = TableRecord(
        table_id="broken", file_name="f", file_md5="m", page=1,
        row_count=1, col_count=1,
        cells=[TableCell("A", 0, 0, 3, 1)],
        header_depth=1,
    )
    try:
        assemble(broken, parse_range("请恢复整个表格"))
        raised = False
        message = ""
    except StructureAssemblyError as error:
        raised = True
        message = str(error)
    check("越界的 TableRecord 抛 StructureAssemblyError", raised, message[:90])

    zero_header = TableRecord(
        table_id="zh", file_name="f", file_md5="m", page=1,
        row_count=4, col_count=3, cells=[], header_depth=0,
    )
    try:
        assemble(zero_header, parse_range("请恢复表头行结构"))
        raised = False
        message = ""
    except StructureAssemblyError as error:
        raised = True
        message = str(error)
    check("header_depth=0 抛 StructureAssemblyError", raised, message[:90])


def main():
    parser = argparse.ArgumentParser(description="官方示例回归校验")
    parser.add_argument("--tests", default=DEFAULT_TESTS_PATH, help="tests.xlsx 路径")
    args = parser.parse_args()

    check_official_examples()
    check_row_count_not_derivable()
    check_validator_negative_cases()
    check_serialization_modes()
    check_thousands_normalization()
    check_corpus(args.tests)
    check_assembly_failure_is_raised()

    total = len(RESULTS)
    failed = [name for name, ok, _ in RESULTS if not ok]

    print()
    print("=" * 78)
    print("总计 %d 项检查，通过 %d 项，失败 %d 项" % (total, total - len(failed), len(failed)))
    if failed:
        print("失败项:")
        for name in failed:
            print("  - %s" % name)
    print("=" * 78)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
