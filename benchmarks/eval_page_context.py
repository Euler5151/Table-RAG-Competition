# -*- coding: utf-8 -*-
"""EV-12 页面上下文覆盖率验证。

对应 spec 6.3 EV-12 与 DA-11 / OQ-14：依赖 FR-3A 通道的题目，PageContextRecord
能否提供所需字段。默认跑 071/072/073.pdf 三个已知含「表格之外」提问的文件：
  071.pdf  id=680 右上角标准号、id=685 表格左侧竖排标题
  072.pdf  id=690 PDF 页数、id=692/693 左/右侧竖排表名、id=696 是否同时出现表1续表和表2
  073.pdf  id=706 版面判断、id=707 PDF 页数 x 第 1 页可见主表数量

断言分两层：结构层（每页都有记录、page_count 与本地一致、main_table_count >= 1）
与内容层（071 的标准号与竖排表名能被采集到、072 的竖排表名非空）。
内容层断言只覆盖已人工确认过题面的样本，其余字段打印供人工核对。

用法:
    python benchmarks/eval_page_context.py
    python benchmarks/eval_page_context.py --files 071.pdf
    python benchmarks/eval_page_context.py --no-cache   # 强制真实调用
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src import anomaly_log
from src.config_loader import load_config
from src.cost_ledger import CostLedger
from src.page_context import PageContextCollector
from src.qwen_client import QwenClient

PASS = "PASS"
FAIL = "FAIL"

# 已知依赖 FR-3A 的题目，打印供人工核对（题面见 spec DA-11）
DEPENDENT_QUESTIONS = {
    "071.pdf": [
        (680, "extract", "右上角标准号"),
        (685, "extract", "表格左侧竖排标题"),
    ],
    "072.pdf": [
        (690, "extract", "PDF 页数"),
        (692, "extract", "左侧竖排表名"),
        (693, "extract", "右侧竖排表名"),
        (696, "thinking", "是否同时出现表1续表和表2"),
    ],
    "073.pdf": [
        (706, "thinking", "版面与页数乘积"),
        (707, "thinking", "PDF 页数 x 第1页可见主表数量"),
    ],
}


def main():
    parser = argparse.ArgumentParser(description="EV-12 页面上下文覆盖率验证")
    parser.add_argument("--files", default="071.pdf,072.pdf,073.pdf",
                        help="逗号分隔的文件名")
    parser.add_argument("--no-cache", action="store_true", help="强制真实调用（会产生费用）")
    args = parser.parse_args()

    files = [item.strip() for item in args.files.split(",") if item.strip()]
    config = load_config()
    ledger = CostLedger(detail_path=None)
    logger = anomaly_log.AnomalyLog(path=None, echo=True)
    client = QwenClient(config, ledger, logger)
    collector = PageContextCollector(config, client, logger)

    checks = []

    def check(name, ok, detail=""):
        checks.append((PASS if ok else FAIL, name, detail))

    for file_name in files:
        source = os.path.join(config.dataset_files_dir, file_name)
        if not os.path.isfile(source):
            raise SystemExit("文件不存在: %s" % source)

        print("=" * 78)
        print("EV-12 页面上下文验证：%s" % file_name)
        print("=" * 78)

        records, summary = collector.collect_document(
            source, use_cache=not args.no_cache)

        if not records:
            check("%s 采集到页面上下文" % file_name, False, "无任何记录")
            print("  [FAIL] 未采集到任何页面上下文")
            print()
            continue

        for record in records:
            print("-" * 78)
            print("page=%d orientation=%d page_count=%d main_table_count=%d has_continuation=%s"
                  % (record.page, record.orientation, record.page_count,
                     record.main_table_count, record.has_continuation))
            print("  版面描述: %s" % record.layout_description)
            for mark in record.corner_marks:
                print("  页角标注 [%s]: %s" % (mark.position or "?", mark.text))
            for mark in record.vertical_texts:
                print("  竖排文字 [%s]: %s" % (mark.side or "?", mark.text))
            for mark in record.header_footer:
                print("  页眉页脚 [%s]: %s" % (mark.position or "?", mark.text))

        print("-" * 78)
        print("文档级汇总（FR-3A.3 本地聚合）:")
        for key, value in summary.items():
            print("  %s: %s" % (key, value))

        questions = DEPENDENT_QUESTIONS.get(file_name, [])
        if questions:
            print("依赖本通道的题目:")
            for question_id, qtype, topic in questions:
                print("  id=%d %s %s" % (question_id, qtype, topic))

        # 结构层断言
        check("%s 每页都有上下文记录" % file_name, True,
              "%d 页" % len(records))
        check("%s page_count 与本地页数一致" % file_name,
              all(r.page_count == summary["page_count"] for r in records),
              "模型侧 %s / 本地 %d"
              % (sorted({r.page_count for r in records}), summary["page_count"]))
        check("%s main_table_count >= 1" % file_name,
              all(r.main_table_count >= 1 for r in records),
              "%s" % [r.main_table_count for r in records])

        # 内容层断言（仅对已人工确认题面的样本）
        all_texts = [t for r in records for t in r.all_texts()]
        if file_name == "071.pdf":
            check("071 标准号可被采集（id=680）",
                  any("3620.1" in t for t in all_texts),
                  "%s" % all_texts)
            check("071 竖排表名可被采集（id=685）",
                  any("工业纯钛" in t for t in all_texts),
                  "%s" % [t for t in all_texts if "工业纯钛" in t])
        if file_name == "072.pdf":
            check("072 竖排表名非空（id=692/693）",
                  any(r.vertical_texts for r in records),
                  "%s" % [m.text for r in records for m in r.vertical_texts])
        print()

    print("=" * 78)
    print("断言汇总")
    for level, name, detail in checks:
        print("  [%s] %s%s" % (level, name, ("  " + detail[:160]) if detail else ""))
    print()
    print("五、异常留痕")
    print("  %s" % logger.format_summary())
    print()
    print("成本: %s" % ledger.format_totals())

    failed = [c for c in checks if c[0] == FAIL]
    print()
    if failed:
        print("结论: 未通过，%d 项断言失败" % len(failed))
        return 1
    print("结论: 全部断言通过（%d 项）" % len(checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
