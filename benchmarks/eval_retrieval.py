# -*- coding: utf-8 -*-
"""EV-8 表格定位命中率验证。

对应 spec 6.3 EV-8 与 plan Phase 3 验收：三级定位（FR-5）在非 fallback 情况下
命中的比例，以及两级可离线判真的正确性：
  带 table_hint 的题   若该文件里恰有一张表标题与 hint 规范化相等，定位结果必须是它；
  带内嵌表名的模板题   同上，以内嵌表名为准（FR-5.4 优先于 hint）；
  010.png 的 28 道无 hint 题   必须全部解析（单表短路或召回/仲裁命中），不得 fallback。

默认跑 Phase 0 校准用的 5 个文件（survey 缓存大多已存在），并顺带验证
TableStore 的 JSONL + SQLite 双写回读一致。

用法:
    python benchmarks/eval_retrieval.py
    python benchmarks/eval_retrieval.py --files 006.pdf,010.png
    python benchmarks/eval_retrieval.py --no-cache
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src import anomaly_log, doc_loader
from src.config_loader import load_config
from src.cost_ledger import CostLedger
from src.page_context import PageContextCollector
from src.qwen_client import QwenClient
from src.question_loader import load_questions
from src.table_fetch import normalize_label
from src.table_retriever import TableRetriever, extract_embedded_title
from src.table_store import TableStore
from src.table_survey import TableSurveyor

PASS = "PASS"
FAIL = "FAIL"

DEFAULT_FILES = "001.pdf,006.pdf,010.png,071.pdf,089.png"


def main():
    parser = argparse.ArgumentParser(description="EV-8 表格定位命中率验证")
    parser.add_argument("--files", default=DEFAULT_FILES, help="逗号分隔的文件名")
    parser.add_argument("--no-cache", action="store_true", help="强制真实调用解析")
    args = parser.parse_args()

    files = [item.strip() for item in args.files.split(",") if item.strip()]
    config = load_config()
    ledger = CostLedger(detail_path=None)
    logger = anomaly_log.AnomalyLog(path=None, echo=True)
    client = QwenClient(config, ledger, logger)
    store = TableStore(
        config.path("paths.table_store_jsonl"),
        config.path("paths.table_store_db"),
        config.path("paths.page_context_jsonl"),
    )
    surveyor = TableSurveyor(config, client, logger)
    collector = PageContextCollector(config, client, logger)
    retriever = TableRetriever(config, client, store, logger)

    question_set = load_questions(config, logger)
    by_file = {}
    for question in question_set:
        name = question.resolved_file_name
        if name in files:
            by_file.setdefault(name, []).append(question)

    checks = []

    def check(name, ok, detail=""):
        checks.append((PASS if ok else FAIL, name, detail))

    stage_counts = {}
    total = 0
    fallback_ids = []
    wrong_ids = []
    # 无表文件（如 089.png，题目全为颜色/空间类）的定位失败是预期路由：
    # 转视觉直答通道，不计入 EV-8 分母（spec FR-3A / FR-6 视觉通道）
    empty_file_ids = []

    for file_name in files:
        questions = by_file.get(file_name, [])
        source = os.path.join(config.dataset_files_dir, file_name)
        print("=" * 78)
        print("EV-8 定位验证：%s（%d 道题）" % (file_name, len(questions)))
        print("=" * 78)

        pages = doc_loader.load_document(source, config,
                                         config.path("paths.page_image_cache"))
        records = []
        for page_image in pages:
            records.extend(surveyor.survey_page_image(
                page_image, use_cache=not args.no_cache))
        contexts, _summary = collector.collect_document(source, use_cache=not args.no_cache)

        store.add_tables(records)
        store.add_page_contexts(contexts)
        reloaded = store.tables_for_file(file_name=file_name)
        check("%s 表格库回读一致" % file_name,
              len(reloaded) >= len(records) and
              {r.table_id for r in records} <= {r.table_id for r in reloaded},
              "本次 %d 张 / 库中 %d 张" % (len(records), len(reloaded)))

        print("  表格 %d 张: %s" % (len(records),
                                    [r.table_id for r in records][:8]))
        if not questions:
            print("  （该文件无题目）")
            print()
            continue

        for question in questions:
            result = retriever.locate(question, records)
            stage_counts[result.stage] = stage_counts.get(result.stage, 0) + 1
            if not records:
                empty_file_ids.append(question.id)
                continue
            total += 1
            if result.fallback:
                fallback_ids.append(question.id)
                continue

            located = next((r for r in records if r.table_id == result.table_id), None)
            # 可离线判真的两级：hint 与内嵌表名的唯一规范化匹配
            expected = None
            for name in (extract_embedded_title(question.question), question.table_hint):
                target = normalize_label(name) if name else ""
                if not target:
                    continue
                matches = [r for r in records if normalize_label(r.title) == target]
                if len(matches) == 1:
                    expected = matches[0].table_id
                break
            if expected is not None and result.table_id != expected:
                wrong_ids.append((question.id, expected, result.table_id))

            print("  id=%-4d %-9s conf=%.2f -> %s%s"
                  % (question.id, result.stage, result.confidence, result.table_id,
                     "" if expected is None or expected == result.table_id
                     else "  <- 期望 %s" % expected))

        print()

    check("有表文件内无定位 fallback（EV-8）", not fallback_ids,
          "fallback ids=%s" % fallback_ids if fallback_ids else "")
    check("hint/内嵌表名唯一匹配时定位正确", not wrong_ids,
          "错误=%s" % wrong_ids if wrong_ids else "")
    check("无表文件题目全部转视觉直答（预期路由）",
          bool(empty_file_ids) is False or stage_counts.get("empty", 0) == len(empty_file_ids),
          "无表题 %d 道，stage=empty %d 次"
          % (len(empty_file_ids), stage_counts.get("empty", 0)))

    print("=" * 78)
    print("断言汇总")
    for level, name, detail in checks:
        print("  [%s] %s%s" % (level, name, ("  " + detail[:160]) if detail else ""))
    print()
    print("stage 分布: %s" % stage_counts)
    print("EV-8 定位命中率（非 fallback，不含无表文件 %d 题）= %d/%d = %.1f%%"
          % (len(empty_file_ids), total - len(fallback_ids), total,
             100.0 * (total - len(fallback_ids)) / total if total else 0.0))
    print()
    print("异常留痕: %s" % logger.format_summary())
    print("成本: %s" % ledger.format_totals())

    store.close()
    failed = [c for c in checks if c[0] == FAIL]
    print()
    if failed:
        print("结论: 未通过，%d 项断言失败" % len(failed))
        return 1
    print("结论: 全部断言通过（%d 项）" % len(checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
