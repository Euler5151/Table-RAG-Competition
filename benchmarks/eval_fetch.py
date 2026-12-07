# -*- coding: utf-8 -*-
"""EV-10 第二段定向取数验证。

对应 spec 6.3 EV-10（第二段取数命中率）与 OQ-13（行定位精度未经实测）。

默认场景是 DA-12 的原始现场：071.pdf 的 39x25 约 975 单元格大表，第一段只出
骨架，10 道题里有 6 道需要 TA0 / TA6 / TA11 / TA14 四行的数据。本脚本走
「第一段缓存重放（零成本）-> 一次批量第二段取数」，校验：
  1. 四个行标签全部定位成功，且行号与 row_labels 下标推算值一致
  2. 只发起一次视觉取数调用（FR-3.12 按 (页, 表) 批量合并）
  3. 每个定位行都取回了单元格，且坐标全部落在请求行内（FR-3.11 绝对坐标）
  4. merge 之后 require_cells(rows=...) 不再抛 TableDataIncomplete（FR-4）
  5. validate_record 通过，维度与骨架一致（FR-3.15）
并把取回内容按表头路径逐列打印，供人工核对 681~687 六道题的答案。

用法:
    python benchmarks/eval_fetch.py
    python benchmarks/eval_fetch.py --file 073.pdf --labels TB6,TB14
    python benchmarks/eval_fetch.py --no-fetch-cache   # 强制真实调用第二段
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src import anomaly_log, doc_loader
from src.config_loader import load_config
from src.cost_ledger import CostLedger
from src.html_table import TableDataIncomplete, validate_record
from src.qwen_client import QwenClient
from src.table_fetch import TableFetcher
from src.table_survey import TableSurveyor

DEFAULT_FILE = "071.pdf"
DEFAULT_LABELS = "TA0,TA6,TA11,TA14"

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"


def column_paths(record):
    """为每一列构造表头路径文本，例如 "杂质·不大于/O"。

    只用于人工核对时的可读输出：把单元格所在列翻译回它在多级表头下的含义。
    """
    ordered = sorted(record.header_cells, key=lambda c: (c.row, c.col))
    paths = {}
    for col in range(record.col_count):
        parts = []
        for cell in ordered:
            if cell.col <= col < cell.col + cell.colspan and cell.text:
                if cell.text not in parts:
                    parts.append(cell.text)
        paths[col] = "/".join(parts) if parts else "(无表头)"
    return paths


def pick_record(records, table_option):
    """选出待验证的骨架表。第二段只对 is_complete=False 的表有意义（FR-3.11）。"""
    if table_option:
        for record in records:
            if record.table_id == table_option or record.table_id.endswith(table_option):
                return record
        raise SystemExit("未找到 table_id 匹配 %r 的表格，实际有 %s"
                         % (table_option, [r.table_id for r in records]))

    skeletons = [r for r in records if not r.is_complete]
    if not skeletons:
        raise SystemExit("该文件的表格在第一段已全量物化，无需第二段取数")
    return max(skeletons, key=lambda r: len(r.row_labels))


def print_fetched_rows(record, located, paths):
    """按行打印取回的单元格，并标出该行未被覆盖的列。"""
    by_row = {}
    for cell in record.cells:
        by_row.setdefault(cell.row, []).append(cell)

    for label in sorted(located, key=lambda k: located[k]):
        row = located[label]
        cells = sorted(by_row.get(row, []), key=lambda c: c.col)
        print("-" * 78)
        print("row=%d 标签=%s（%d 个单元格）" % (row, label, len(cells)))
        covered = set()
        for cell in cells:
            span = "" if cell.rowspan == 1 and cell.colspan == 1 else \
                "  [span %dx%d]" % (cell.rowspan, cell.colspan)
            print("  col=%-3d %-26s = %r%s"
                  % (cell.col, paths.get(cell.col, "?"), cell.text, span))
            covered.update(range(cell.col, cell.col + cell.colspan))
        missing = [c for c in range(record.col_count) if c not in covered]
        if missing:
            print("  未覆盖列: %s" % missing)


def main():
    parser = argparse.ArgumentParser(description="EV-10 第二段定向取数验证")
    parser.add_argument("--file", default=DEFAULT_FILE, help="files 目录下的文件名")
    parser.add_argument("--labels", default=DEFAULT_LABELS,
                        help="逗号分隔的目标行标签")
    parser.add_argument("--table", default="", help="指定 table_id 或其后缀")
    parser.add_argument("--cols", default="", help="逗号分隔的目标列号，缺省表示整行")
    parser.add_argument("--no-survey-cache", action="store_true",
                        help="强制重跑第一段（会产生费用）")
    parser.add_argument("--no-fetch-cache", action="store_true",
                        help="强制重跑第二段（会产生费用）")
    parser.add_argument("--no-arbitrate", action="store_true",
                        help="禁用 FR-3.14 的模型仲裁，只用规范化精确匹配")
    args = parser.parse_args()

    labels = [item.strip() for item in args.labels.split(",") if item.strip()]
    if not labels:
        raise SystemExit("--labels 不能为空")
    cols = [int(item) for item in args.cols.split(",") if item.strip()] or None

    config = load_config()
    ledger = CostLedger(detail_path=None)
    logger = anomaly_log.AnomalyLog(path=None, echo=True)
    client = QwenClient(config, ledger, logger)
    surveyor = TableSurveyor(config, client, logger)
    fetcher = TableFetcher(config, client, logger)

    source = os.path.join(config.dataset_files_dir, args.file)
    if not os.path.isfile(source):
        raise SystemExit("文件不存在: %s" % source)

    print("=" * 78)
    print("EV-10 第二段定向取数验证：%s，标签 %s" % (args.file, labels))
    print("=" * 78)

    pages = doc_loader.load_document(source, config, config.path("paths.page_image_cache"))
    records = []
    for page_image in pages:
        records.extend(surveyor.survey_page_image(
            page_image, use_cache=not args.no_survey_cache))
    if not records:
        raise SystemExit("第一段未勘察出任何表格")

    record = pick_record(records, args.table)
    skeleton_rows, skeleton_cols = record.row_count, record.col_count
    print("目标表格: %s" % record.table_id)
    print("  标题: %s" % record.title)
    print("  骨架: %dx%d header_depth=%d is_complete=%s conf=%s 表头单元格 %d 个 row_labels %d 条"
          % (record.row_count, record.col_count, record.header_depth,
             record.is_complete, record.parse_confidence,
             len(record.header_cells), len(record.row_labels)))
    print("  页图: %s" % record.page_image)
    print()

    # 期望行号独立于定位器计算：row_labels 下标 i 对应第 header_depth + i 行
    expected = {}
    for label in labels:
        if label in record.row_labels:
            expected[label] = record.header_depth + record.row_labels.index(label)

    located, failures, cells = fetcher.fetch_for_labels(
        record, labels, cols=cols,
        use_cache=not args.no_fetch_cache, arbitrate=not args.no_arbitrate)

    fetch_entries = [e for e in ledger.entries if e["stage"] == "table_fetch"]
    locate_entries = [e for e in ledger.entries if e["stage"] == "row_locate"]
    paths = column_paths(record)

    print("一、行定位（FR-3.14）")
    for label in labels:
        row = located.get(label)
        want = expected.get(label)
        if row is None:
            reason = dict(failures).get(label, "未知原因")
            print("  %-10s 未定位（%s）" % (label, reason))
        else:
            mark = "" if want == row else "  <- 与 row_labels 推算值 %s 不符" % want
            print("  %-10s row=%-3d 期望 row=%-3s%s" % (label, row, want, mark))
    hit_rate = len(located) / float(len(labels))
    print("  EV-10 行定位命中率 = %d/%d = %.1f%%（仲裁调用 %d 次）"
          % (len(located), len(labels), hit_rate * 100, len(locate_entries)))
    print()

    print("二、取数调用（FR-3.12）")
    billed = [e for e in fetch_entries if not e["cached"]]
    cached = [e for e in fetch_entries if e["cached"]]
    print("  视觉调用 %d 次（计费 %d / 缓存命中 %d）"
          % (len(fetch_entries), len(billed), len(cached)))
    for entry in fetch_entries:
        print("    model=%s input=%d output=%d image=%d 耗时=%.1fs cached=%s"
              % (entry["model"], entry["input_tokens"], entry["output_tokens"],
                 entry["image_tokens"], entry["elapsed_seconds"], entry["cached"]))
    print("  本次并入单元格 %d 个" % len(cells))
    print()

    print("三、结构断言")
    checks = []

    def check(name, ok, detail="", level=None):
        checks.append((level or (PASS if ok else FAIL), name, detail))

    check("四个行标签全部定位成功", len(located) == len(labels),
          "命中 %d/%d" % (len(located), len(labels)))
    check("定位行号与 row_labels 推算值一致", located == expected,
          "定位 %s / 推算 %s" % (located, expected))
    check("只发起一次视觉取数调用", len(fetch_entries) == 1,
          "实际 %d 次" % len(fetch_entries))

    fetched_rows = sorted({c.row for c in cells})
    check("每个定位行都取回单元格", fetched_rows == sorted(located.values()),
          "取回行 %s / 定位行 %s" % (fetched_rows, sorted(located.values())))

    outside = sorted({c.row for c in cells} - set(located.values()))
    check("单元格坐标全部落在请求行内", not outside,
          "越界行 %s" % outside if outside else "")

    try:
        record.require_cells(rows=sorted(located.values()))
        check("require_cells 不再抛 TableDataIncomplete", True,
              "fetched_rows=%s" % sorted(record.fetched_rows))
    except TableDataIncomplete as error:
        check("require_cells 不再抛 TableDataIncomplete", False, str(error))

    problems = validate_record(record)
    check("validate_record 通过", not problems, "; ".join(problems[:3]))

    same_dims = (record.row_count, record.col_count) == (skeleton_rows, skeleton_cols)
    check("维度与骨架一致", same_dims,
          "骨架 %dx%d -> 取数后 %dx%d" % (skeleton_rows, skeleton_cols,
                                          record.row_count, record.col_count),
          level=None if same_dims else WARN)

    for level, name, detail in checks:
        print("  [%s] %s%s" % (level, name, ("  " + detail) if detail else ""))
    print()

    print("四、取回内容（人工核对 681~687 六道题）")
    print_fetched_rows(record, located, paths)
    print()

    print("五、异常留痕")
    print("  %s" % logger.format_summary())
    print()
    print("成本: %s" % ledger.format_totals())

    failed = [c for c in checks if c[0] == FAIL]
    print()
    print("=" * 78)
    if failed:
        print("结论: 未通过，%d 项断言失败" % len(failed))
        return 1
    print("结论: 全部断言通过（%d 项）" % len(checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
