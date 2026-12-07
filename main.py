# -*- coding: utf-8 -*-
"""Table-RAG-Competition CLI 入口。

子命令（spec FR-11）：
  parse    文档装载 + 表格识别 + 建表格库
  solve    题目定位 + 作答 + 投票 + 规范化
  eval     离线自检报告（EV-1 ~ EV-15）
  submit   生成并校验 submission.xlsx
  cost     成本与耗时报表
  arbitrate 按独立复核证据合并两份逐题明细

Phase 1 阶段只有 parse / cost 具备完整可运行链路；Phase 5 已接通 eval / submit，
五个子命令均有真实实现，不做静默成功。
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src import anomaly_log, arbitrate
from src.config_loader import ConfigError, load_config
from src.cost_ledger import CostLedger
from src.evaluator import Evaluator
from src.page_context import PageContextCollector
from src.qwen_client import QwenClient
from src.question_loader import QuestionLoadError, load_questions
from src.solver import Solver
from src.submission import SubmissionBuilder, SubmissionError
from src.table_store import TableStore
from src.table_survey import TableSurveyor


def _load_dotenv():
    """从项目根目录加载 .env（可选依赖，缺失时不报错）。"""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)


def _build_context(args, keep_details=False):
    """构造配置、成本记账与异常留痕三个贯穿全流程的对象。

    args.dpi 存在时覆盖 config 中的渲染 DPI，供 Phase 0 标定分辨率使用。

    cost_detail.jsonl 与 anomalies.jsonl 都是追加写，若不清空则多次运行的记录
    会累积串味，使 cost 报表与异常统计无法对应本次运行。因此每次构造上下文时
    先删除上一次的明细，保证单次运行的产物自洽。跨运行的成本对比由
    cost_report.json 的历次快照承担，不依赖明细累积。

    keep_details 为 True 时保留上一次的明细（solve --append 分批续跑用），
    此时新批次的成本与异常直接累加到同一份文件里，与明细的追加语义一致。
    """
    config = load_config(getattr(args, "config", None))
    dpi_override = getattr(args, "dpi", None)
    if dpi_override is not None:
        config.data["render"]["dpi"] = dpi_override
    output_dir = config.ensure_output_dirs()

    if not keep_details:
        for name in ("cost_detail.jsonl", "anomalies.jsonl"):
            stale = os.path.join(output_dir, name)
            if os.path.exists(stale):
                os.remove(stale)

    ledger = CostLedger(os.path.join(output_dir, "cost_detail.jsonl"))
    anomalies = anomaly_log.AnomalyLog(os.path.join(output_dir, "anomalies.jsonl"))
    return config, ledger, anomalies, output_dir


def _resolve_parse_targets(config, question_set, args):
    """确定需要解析的文件列表。

    默认只解析被题目引用的文件（DA-8：004.pdf / 009.pdf / 094.jpg 无题，跳过）；
    --parse-all 时解析 files 目录下全部文件。
    """
    if args.parse_all:
        files_dir = config.dataset_files_dir
        allowed = set(config.require("render.image_extensions")) | {".pdf"}
        targets = []
        for name in sorted(os.listdir(files_dir)):
            path = os.path.join(files_dir, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in allowed:
                targets.append(path)
        return targets

    unique = {}
    for question in question_set.questions:
        if question.resolved_path and question.resolved_path not in unique:
            unique[question.resolved_path] = question.raw_file_name
    return sorted(unique)


def cmd_parse(args):
    """parse 子命令：装载题目清单、确定解析目标、输出成本记账。"""
    config, ledger, anomalies, output_dir = _build_context(args)

    print("=" * 78)
    print("配置: %s" % config.source_path)
    print("赛题数据: %s" % config.path("paths.dataset_dir"))
    print("生成模型: vision=%s text=%s（RC-1 白名单校验已通过）"
          % (config.require("models.vision"), config.require("models.text")))
    print("=" * 78)

    question_set = load_questions(config, anomalies)
    print(question_set.format_summary())
    print()
    print(anomalies.format_summary())

    targets = _resolve_parse_targets(config, question_set, args)

    if args.files:
        wanted = set(args.files)
        targets = [t for t in targets if os.path.basename(t) in wanted]
    if args.limit is not None:
        targets = targets[:args.limit]

    print()
    print("=" * 78)
    print("待解析文件 %d 个（dpi=%d，长边 %d~%d）:"
          % (len(targets), config.require("render.dpi"),
             config.require("render.min_long_edge"), config.require("render.max_long_edge")))
    for path in targets:
        size = os.path.getsize(path)
        print("  %-14s %10d bytes" % (os.path.basename(path), size))

    if not targets:
        print("  （无匹配文件）")

    if not targets:
        report_path = os.path.join(output_dir, "cost_report.json")
        ledger.save_report(report_path)
        print()
        print("成本记账: %s" % ledger.format_totals())
        return 0

    client = QwenClient(config, ledger, anomalies)
    store = TableStore(
        config.path("paths.table_store_jsonl"),
        config.path("paths.table_store_db"),
        config.path("paths.page_context_jsonl"),
    )
    store.reset()
    surveyor = TableSurveyor(config, client, anomalies)
    collector = PageContextCollector(config, client, anomalies)
    use_cache = not args.force

    print()
    print("=" * 78)
    print("表格识别（FR-3 两段式 + FR-3.16 表头精修）与页面上下文（FR-3A）:")
    results = surveyor.survey_documents(targets, use_cache=use_cache)

    total_tables = 0
    total_contexts = 0
    for path in targets:
        records = results.get(path, [])
        store.add_tables(records)
        contexts, _summary = collector.collect_document(path, use_cache=use_cache)
        store.add_page_contexts(contexts)
        skeletons = sum(1 for r in records if not r.is_complete)
        total_tables += len(records)
        total_contexts += len(contexts)
        print("  %-14s 表 %d 张（骨架 %d）上下文 %d 页"
              % (os.path.basename(path), len(records), skeletons, len(contexts)))

    print()
    print("表格库已写出: %s" % config.path("paths.table_store_jsonl"))
    print("  表 %d 张 / 上下文 %d 页 / 文件 %d 个"
          % (total_tables, total_contexts, len(targets)))
    print()
    print(anomalies.format_summary())

    report_path = os.path.join(output_dir, "cost_report.json")
    ledger.save_report(report_path)
    print()
    print("成本记账: %s" % ledger.format_totals())
    print("报表已写出: %s" % report_path)
    return 0


def cmd_solve(args):
    """solve 子命令：定位 -> 作答 -> 投票 -> 规范化 -> 写逐题明细。"""
    append_mode = bool(getattr(args, "append", False))
    config, ledger, anomalies, output_dir = _build_context(args, keep_details=append_mode)

    question_set = load_questions(config, anomalies)

    selected = question_set.questions
    if args.types:
        wanted_types = set(args.types)
        selected = [q for q in selected if q.question_type in wanted_types]
    if args.ids:
        wanted_ids = set(args.ids)
        selected = [q for q in selected if q.id in wanted_ids]
    if args.limit is not None:
        selected = selected[:args.limit]

    counts = {}
    for question in selected:
        counts[question.question_type] = counts.get(question.question_type, 0) + 1

    print("选中题目 %d 道，题型分布 %s" % (len(selected), counts))
    print("采样次数 %d，采样温度 %s，一致性阈值 %s"
          % (args.samples or config.require("solve.samples"),
             config.require("solve.sample_temperature"),
             config.require("solve.consistency_threshold")))

    if not selected:
        return 0

    unanswerable = [q.id for q in selected if not q.answerable]
    if unanswerable:
        print("其中 %d 道因 DA-1 文件未解析而只能提交空字符串: %s"
              % (len(unanswerable), unanswerable))

    store = TableStore(
        config.path("paths.table_store_jsonl"),
        config.path("paths.table_store_db"),
        config.path("paths.page_context_jsonl"),
    )
    stats = store.file_stats()
    if not stats:
        print("[错误] 表格库为空：%s" % config.path("paths.table_store_db"))
        print("请先运行 python main.py parse 建库，再作答。")
        store.close()
        return 1

    client = QwenClient(config, ledger, anomalies)
    solver = Solver(config, client, store, anomalies)
    solver.recheck_all = bool(getattr(args, "recheck_all", False))

    print()
    print("=" * 78)
    print("作答明细写入: %s" % config.path("paths.solve_detail"))
    summary = solver.solve(selected, samples=args.samples, use_cache=not args.force,
                           reset_detail=not append_mode)
    store.close()

    print()
    print("按通道分布: %s" % summary["by_route"])
    print("按题型分布: %s" % summary["by_type"])
    if summary["consistency"]:
        average = sum(summary["consistency"]) / len(summary["consistency"])
        print("采样一致性均值: %.3f（%d 题参与统计）"
              % (average, len(summary["consistency"])))
    print("视觉通道: %d 题" % summary["vision"])
    print("空答案: %d 题 %s" % (len(summary["empty"]), summary["empty"][:20]))
    print("LowConfidence: %d 题 %s"
          % (len(summary["low_confidence"]), summary["low_confidence"][:20]))
    print()
    print(anomalies.format_summary())

    ledger.save_report(os.path.join(output_dir, "cost_report.json"))
    print()
    print("成本记账: %s" % ledger.format_totals())
    return 0


def cmd_eval(args):
    """eval 子命令：离线自检（EV-1 ~ EV-15）。

    eval 只读流水线产物，不能调用 _build_context：后者会清空 cost_detail 与
    anomalies，把待评测运行留下的成本与异常证据删掉。
    """
    config = load_config(getattr(args, "config", None))
    output_dir = config.ensure_output_dirs()
    anomalies = anomaly_log.AnomalyLog(os.path.join(output_dir, "anomalies.jsonl"))

    question_set = load_questions(config, anomalies)
    store = TableStore(
        config.path("paths.table_store_jsonl"),
        config.path("paths.table_store_db"),
        config.path("paths.page_context_jsonl"),
    )
    try:
        if not store.file_stats():
            print("[错误] 表格库为空：%s" % config.path("paths.table_store_db"))
            print("请先运行 python main.py parse 建库，再执行 eval。")
            return 1
        evaluator = Evaluator(config, store, anomalies, output_dir)
        report = evaluator.run(question_set.questions,
                               sample_vision=args.sample_vision)
    finally:
        store.close()

    report_path = args.report or os.path.join(output_dir, "eval_report.json")
    markdown_path = evaluator.write_report(report, report_path)

    print("=" * 78)
    print(evaluator.format_summary(report))
    print()
    print("报告已写出: %s" % report_path)
    print("摘要已写出: %s" % markdown_path)
    return 0


def cmd_submit(args):
    """submit 子命令：生成并校验 submission.xlsx。

    与 eval 相同，不调用 _build_context，避免清空 cost_detail 与 anomalies：
    submission_detail.jsonl 的单题 token 与异常标记正来自这两个文件。
    """
    config = load_config(getattr(args, "config", None))
    output_dir = config.ensure_output_dirs()
    anomalies = anomaly_log.AnomalyLog(os.path.join(output_dir, "anomalies.jsonl"))

    question_set = load_questions(config, anomalies)
    builder = SubmissionBuilder(config, anomalies, output_dir)

    try:
        summary = builder.build(question_set.questions, strict=args.strict,
                                out_path=args.out)
    except SubmissionError as error:
        print("[错误] %s" % error)
        return 1

    print("=" * 78)
    print("提交物已写出: %s（%d 行）" % (summary["path"], summary["rows"]))
    print("逐题明细已写出: %s" % summary["detail_path"])
    print("EV-1 提交格式合规率: %.2f%%" % (summary["ev1_rate"] * 100.0))
    print("EV-2 structure 自洽率: %.2f%%" % (summary["ev2_rate"] * 100.0))
    print("空答案: %d 题 %s"
          % (len(summary["empty_ids"]),
             summary["empty_ids"][:20]))
    print("LowConfidence: %d 题 %s"
          % (len(summary["low_confidence_ids"]),
             summary["low_confidence_ids"][:20]))

    if summary["anomalies"]:
        print("异常留痕（信息，不参与 strict 判定）: %s"
              % "，".join("%s=%d" % item for item in sorted(summary["anomalies"].items())))

    if summary["warnings"]:
        print()
        print("告警 %d 项:" % len(summary["warnings"]))
        for warning in summary["warnings"]:
            print("  - %s" % warning)

    if args.strict and summary["warnings"]:
        print()
        print("[严格模式] 存在告警，以非零码退出。")
        return 1
    return 0


def cmd_arbitrate(args):
    """arbitrate 子命令：按独立复核证据合并两份逐题明细。

    输入是「基线明细」与「候选明细」（候选由 solve --recheck-all 产生，
    带 recheck 字段）。只采纳复核确认、多次采样一致且存在真实语义差异的题，
    其余一律保留基线。不发起任何云端调用。
    """
    config = load_config(args.config)
    options = config.normalize_options()
    candidate_path = args.run or config.path("paths.solve_detail")
    out_path = args.out or config.path("paths.solve_detail")

    for path in (args.base, candidate_path):
        if not os.path.isfile(path):
            print("[错误] 明细文件不存在: %s" % path)
            return 1

    base, base_dup = arbitrate.load_detail(args.base)
    candidate, candidate_dup = arbitrate.load_detail(candidate_path)
    if base_dup or candidate_dup:
        print("[错误] 明细存在重复题号，拒绝合并：基线 %s，候选 %s"
              % (base_dup[:10], candidate_dup[:10]))
        return 1

    overrides, decisions = arbitrate.select_overrides(
        base, candidate, options, require_unanimous=not args.allow_single)
    counts = {}
    for item in decisions:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1

    print("基线 %d 题，候选 %d 题" % (len(base), len(candidate)))
    print("判定分布: %s" % "，".join(
        "%s=%d" % item for item in sorted(counts.items())))
    print("可采纳 %d 题: %s" % (len(overrides), ",".join(overrides)))

    if args.dry_run:
        print("[试运行] 未写出合并结果")
        for item in decisions:
            if item["verdict"] == "use_candidate":
                print("  id=%-5s %r -> %r"
                      % (item["id"], item["base"][:30], item["candidate"][:30]))
        return 0

    merged = arbitrate.merge(base, candidate, overrides)
    arbitrate.write_detail(out_path, merged)
    print("合并明细已写出: %s（%d 行）" % (out_path, len(merged)))
    print("下一步: python main.py submit")
    return 0


def cmd_cost(args):
    """cost 子命令：读取已落盘的记账明细并输出分组报表。"""
    config = load_config(args.config)
    output_dir = config.path("paths.output_dir")
    detail_path = os.path.join(output_dir, "cost_detail.jsonl")

    if not os.path.exists(detail_path):
        print("尚无记账明细: %s" % detail_path)
        return 0

    ledger = CostLedger()
    loaded = ledger.load_detail(detail_path)
    print("已载入 %d 条记账明细: %s" % (loaded, detail_path))
    print()
    group_by = tuple(args.group_by.split(",")) if args.group_by else ("stage", "model")
    report_path = os.path.join(output_dir, "cost_report.json")
    report = ledger.save_report(report_path, group_by=group_by)

    print("合计: %s" % ledger.format_totals())
    print()
    print("按 %s 分组:" % "/".join(group_by))
    header = "%-16s %-22s %8s %12s %12s %12s %10s"
    print(header % ("stage", "model", "calls", "input_tok", "output_tok", "total_tok", "seconds"))
    for row in report.get("by_custom", report["by_stage_model"]):
        print(header % (
            str(row.get(group_by[0], ""))[:16],
            str(row.get(group_by[1], ""))[:22] if len(group_by) > 1 else "",
            row["billed_calls"], row["input_tokens"], row["output_tokens"],
            row["total_tokens"], round(row["elapsed_seconds"], 1),
        ))
    print()
    print("报表已写出: %s" % report_path)
    return 0


def _int_list(text):
    """把逗号分隔的整数列表参数解析为 list[int]。"""
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _str_list(text):
    """把逗号分隔的字符串参数解析为 list[str]。"""
    return [part.strip() for part in text.split(",") if part.strip()]


def main():
    _load_dotenv()

    parser = argparse.ArgumentParser(
        description="大模型复杂表格识别与内容理解 - 赛题流水线",
    )
    parser.add_argument("--config", default=None, help="配置文件路径，默认项目根目录 config.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_cmd = subparsers.add_parser("parse", help="文档装载 + 表格识别 + 建表格库")
    parse_cmd.add_argument("--files", type=_str_list, default=None, help="仅解析指定文件名，逗号分隔")
    parse_cmd.add_argument("--dpi", type=int, default=None, help="覆盖 config 中的渲染 DPI")
    parse_cmd.add_argument("--limit", type=int, default=None, help="最多解析前 N 个文件")
    parse_cmd.add_argument("--parse-all", action="store_true", help="解析 files 目录全部文件（含无题文件）")
    parse_cmd.add_argument("--force", action="store_true", help="忽略缓存强制重新解析")
    parse_cmd.set_defaults(func=cmd_parse)

    solve_cmd = subparsers.add_parser("solve", help="题目定位 + 作答 + 投票 + 规范化")
    solve_cmd.add_argument("--ids", type=_int_list, default=None, help="仅作答指定题目 id，逗号分隔")
    solve_cmd.add_argument("--types", type=_str_list, default=None,
                           help="仅作答指定题型，取值 structure/extract/thinking，逗号分隔")
    solve_cmd.add_argument("--samples", type=int, default=None, help="覆盖自一致性采样次数")
    solve_cmd.add_argument("--limit", type=int, default=None, help="最多作答前 N 道题")
    solve_cmd.add_argument("--force", action="store_true", help="忽略缓存强制重算")
    # 分批续跑：默认每次运行先清空逐题明细、成本与异常留痕，保证单次产物自洽；
    # 908 题需分批时用 --append，把各批结果累加到同一份明细里，免去手工合并
    solve_cmd.add_argument("--append", action="store_true",
                           help="追加模式：不清空明细/成本/异常，用于分批续跑")
    # 强制交叉复核：忽略「采样内部是否有分歧」，对全部客观格式题都用另一
    # 证据源复核一次。用于排查高一致性但整题读错的答案漂移
    solve_cmd.add_argument("--recheck-all", action="store_true",
                           help="对全部客观格式题强制交叉复核（忽略一致性门槛）")
    solve_cmd.set_defaults(func=cmd_solve)

    eval_cmd = subparsers.add_parser("eval", help="离线自检报告 EV-1 ~ EV-15")
    eval_cmd.add_argument("--sample-vision", type=int, default=0,
                          help="抽取 N 道题跑视觉通道以计算 EV-7 双通道一致率")
    eval_cmd.add_argument("--report", default=None, help="报告输出路径")
    eval_cmd.set_defaults(func=cmd_eval)

    submit_cmd = subparsers.add_parser("submit", help="生成并校验 submission.xlsx")
    submit_cmd.add_argument("--out", default=None, help="输出路径，默认 data/output/submission.xlsx")
    submit_cmd.add_argument("--strict", action="store_true", help="任何告警都以非零码退出")
    submit_cmd.set_defaults(func=cmd_submit)

    cost_cmd = subparsers.add_parser("cost", help="成本与耗时报表")
    cost_cmd.add_argument("--group-by", default="stage,model",
                          help="分组维度，逗号分隔，可选 stage/model/question_type")
    cost_cmd.set_defaults(func=cmd_cost)

    arbitrate_cmd = subparsers.add_parser(
        "arbitrate", help="按独立复核证据合并两份逐题明细")
    arbitrate_cmd.add_argument("--base", required=True,
                               help="基线明细路径（被保留的一方）")
    arbitrate_cmd.add_argument("--run", default=None,
                               help="候选明细路径，默认 paths.solve_detail")
    arbitrate_cmd.add_argument("--out", default=None,
                               help="合并结果路径，默认覆盖 paths.solve_detail")
    arbitrate_cmd.add_argument("--allow-single", action="store_true",
                               help="允许复核仅单次采样就采纳（默认要求多次一致）")
    arbitrate_cmd.add_argument("--dry-run", action="store_true",
                               help="只打印判定，不写出合并结果")
    arbitrate_cmd.set_defaults(func=cmd_arbitrate)

    args = parser.parse_args()

    try:
        return args.func(args)
    except (ConfigError, QuestionLoadError) as error:
        print("[错误] %s" % error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
