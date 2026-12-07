# -*- coding: utf-8 -*-
"""Phase 0 基线校准。

对应 plan Phase 0 的第 1~3 项：
  一、分辨率探测  标定 image_tokens 与长边的关系，找出百炼视觉模型的实际输入上限，
                  据此确定 render.max_long_edge 与切块阈值。
  二、表格勘察试跑 对 5 个代表性难点文件各跑一次真实 table_survey，采集 token、
                  耗时、识别出的表数与结构置信度。
  三、全量外推    按实测单页成本外推 88 个唯一文件 / 约 110 页的总预算。

产出 data/output/phase0_calibration.md。

用法:
    python benchmarks/calibrate_phase0.py                 # 两个阶段都跑
    python benchmarks/calibrate_phase0.py --stage resolution
    python benchmarks/calibrate_phase0.py --stage parse
"""

import argparse
import json
import os
import platform
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import dashscope
import pymupdf
from PIL import Image

from src import anomaly_log, doc_loader
from src.config_loader import load_config
from src.cost_ledger import CostLedger
from src.html_table import validate_record
from src.qwen_client import QwenCallError, QwenClient, image_to_data_uri
from src.table_survey import TableSurveyor

# plan Phase 0 指定的 5 个代表性难点文件
CALIBRATION_FILES = [
    ("001.pdf", "文本层完好、pdfplumber 抽取正确的简单表"),
    ("006.pdf", "多级表头 + 每页 4 张表 + 局部结构恢复"),
    ("071.pdf", "文本层乱码（子集字体 CMap 损坏），纯 VLM 依赖"),
    ("010.png", "日程卡片式弱边框表，28 题且无 table_hint"),
    ("089.png", "视觉专属题（红色方块计数）"),
]

# 分辨率探测用最大的图，实测 2501x3334 = 8.34MP
RESOLUTION_PROBE_FILE = "057.jpg"
RESOLUTION_LONG_EDGES = [1024, 1536, 2048, 2560, 3334]

TRIVIAL_PROMPT = "回答两个字：收到"


def prepare_at_long_edge(source_path, target_long_edge, out_path):
    """把图片缩放到指定长边并存为 PNG，返回 (宽, 高)。"""
    with Image.open(source_path) as image:
        image.load()
        rgb = doc_loader.to_rgb(image)
    width, height = rgb.size
    scale = target_long_edge / float(max(width, height))
    if scale < 1.0:
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        rgb = rgb.resize(new_size, Image.LANCZOS)
    temp_dir = os.path.dirname(out_path)
    if temp_dir:
        os.makedirs(temp_dir, exist_ok=True)
    rgb.save(out_path, format="PNG")
    return rgb.size


def last_entry(ledger):
    entries = ledger.entries
    return entries[-1] if entries else None


def run_resolution_probe(config, client, ledger, files_dir, work_dir):
    """标定 image_tokens 与长边的关系，并确认超大图是否被接受。"""
    source = os.path.join(files_dir, RESOLUTION_PROBE_FILE)
    print("=" * 78)
    print("一、分辨率 / image_tokens 探测（%s）" % RESOLUTION_PROBE_FILE)
    print("=" * 78)

    with Image.open(source) as image:
        original_size = image.size
    print("原始尺寸: %dx%d（%.2f MP）" % (
        original_size[0], original_size[1],
        original_size[0] * original_size[1] / 1e6))
    print()

    rows = []
    header = "%-10s %-12s %-10s %-12s %10s %10s %8s"
    print(header % ("长边", "实际尺寸", "像素量", "结果", "image_tok", "input_tok", "耗时s"))

    for edge in RESOLUTION_LONG_EDGES:
        out_path = os.path.join(work_dir, "probe_%d.png" % edge)
        width, height = prepare_at_long_edge(source, edge, out_path)
        try:
            client.vision(
                [{"image": image_to_data_uri(out_path)}, {"text": TRIVIAL_PROMPT}],
                max_tokens=4, stage="resolution_probe",
            )
            entry = last_entry(ledger)
            status = "接受"
            image_tokens = entry["image_tokens"]
            input_tokens = entry["input_tokens"]
            elapsed = entry["elapsed_seconds"]
        except QwenCallError as error:
            status = "拒绝"
            image_tokens = input_tokens = 0
            elapsed = 0.0
            print("    失败原因: %s" % str(error)[:120])

        pixels = width * height
        print(header % (edge, "%dx%d" % (width, height), "%.2fMP" % (pixels / 1e6),
                        status, image_tokens, input_tokens, round(elapsed, 2)))
        rows.append({
            "target_long_edge": edge, "width": width, "height": height,
            "pixels": pixels, "accepted": status == "接受",
            "image_tokens": image_tokens, "input_tokens": input_tokens,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_megapixel": round(image_tokens / (pixels / 1e6), 1) if pixels else 0,
        })
        sys.stdout.flush()

    accepted = [r for r in rows if r["accepted"]]
    print()
    if accepted:
        widest = max(accepted, key=lambda r: r["pixels"])
        print("可接受的最大输入: %dx%d（%.2f MP，%d image_tokens）" % (
            widest["width"], widest["height"], widest["pixels"] / 1e6, widest["image_tokens"]))
        rates = [r["tokens_per_megapixel"] for r in accepted if r["tokens_per_megapixel"]]
        if rates:
            print("image_tokens 密度: %.0f ~ %.0f token/MP，均值 %.0f" % (
                min(rates), max(rates), sum(rates) / len(rates)))
        cap = max(r["image_tokens"] for r in accepted)
        print("image_tokens 封顶值: %d（≈ %.2f MP，按 32x32 像素/token 折算）" % (
            cap, cap * 1024 / 1e6))
    else:
        cap = None
        print("所有探测尺寸均被拒绝，需检查模型名或账号权限")

    # 用真实 doc_loader 流水线（含 max_pixels 预算）再验一次，确认压在封顶之下
    print()
    print("按当前 render 配置归一化后的实际页图：")
    pages = doc_loader.load_document(source, config, config.path("paths.page_image_cache"))
    normalized_rows = []
    for page_image in pages:
        client.vision(
            [{"image": image_to_data_uri(page_image.path)}, {"text": TRIVIAL_PROMPT}],
            max_tokens=4, stage="resolution_probe",
        )
        entry = last_entry(ledger)
        print("  %s -> image_tokens=%d input_tokens=%d" % (
            page_image.describe(), entry["image_tokens"], entry["input_tokens"]))
        normalized_rows.append({
            "size": "%dx%d" % (page_image.width, page_image.height),
            "pixels": page_image.pixels,
            "image_tokens": entry["image_tokens"],
        })

    budget = config.require("render.max_pixels")
    over = [r for r in normalized_rows if r["pixels"] > budget]
    print("render.max_pixels=%d，超预算页图 %d 张" % (budget, len(over)))

    return {"source_file": RESOLUTION_PROBE_FILE,
            "original_size": list(original_size), "rows": rows,
            "normalized_rows": normalized_rows,
            "image_token_cap": cap if accepted else None,
            "over_budget": len(over)}


def run_parse_probe(config, client, ledger, anomalies, files_dir):
    """对 5 个校准文件跑真实表格识别。"""
    print()
    print("=" * 78)
    print("二、表格勘察试跑（5 个代表性难点文件）")
    print("=" * 78)

    surveyor = TableSurveyor(config, client, anomalies)
    results = []

    for file_name, reason in CALIBRATION_FILES:
        path = os.path.join(files_dir, file_name)
        if not os.path.isfile(path):
            print("[跳过] %s 不存在" % file_name)
            results.append({"file_name": file_name, "reason": reason, "missing": True})
            continue

        print()
        print("-" * 78)
        print("%s  —— %s" % (file_name, reason))
        print("-" * 78)

        pages = doc_loader.load_document(path, config, config.path("paths.page_image_cache"))
        stats = doc_loader.summarize(pages)
        print("页图 %d 张（切块 %d），长边 %d~%d，像素 %s~%s" % (
            stats["page_images"], stats["tiled"], stats["long_edge_min"],
            stats["long_edge_max"], stats["pixels_min"], stats["pixels_max"]))
        for page_image in pages:
            print("  %s" % page_image.describe())

        calls_before = len(ledger.entries)
        started = time.monotonic()
        records = []
        errors = []
        for page_image in pages:
            try:
                records.extend(surveyor.survey_page_image(page_image, use_cache=False))
            except (QwenCallError, RuntimeError) as error:
                errors.append("%s: %s" % (type(error).__name__, str(error)[:150]))
        wall = time.monotonic() - started

        new_entries = ledger.entries[calls_before:]
        billed = [e for e in new_entries if not e["cached"]]
        tokens_in = sum(e["input_tokens"] for e in billed)
        tokens_out = sum(e["output_tokens"] for e in billed)
        image_tokens = sum(e["image_tokens"] for e in billed)

        complete = sum(1 for r in records if r.is_complete)
        print("勘察出表格 %d 张（全量物化 %d / 骨架 %d），调用 %d 次，耗时 %.1fs"
              % (len(records), complete, len(records) - complete, len(billed), wall))
        print("input %d（图像 %d）/ output %d token" % (tokens_in, image_tokens, tokens_out))

        for record in records:
            problems = validate_record(record)
            print("  %-20s %3dx%-3d hd=%d %s cells=%3d hdr=%2d labels=%2d conf=%.2f %r%s" % (
                record.table_id, record.row_count, record.col_count, record.header_depth,
                "完整" if record.is_complete else "骨架",
                len(record.cells), len(record.header_cells), len(record.row_labels),
                record.parse_confidence, record.title[:22],
                "" if not problems else "  结构问题:%d" % len(problems)))
        for error in errors:
            print("  [失败] %s" % error)

        results.append({
            "file_name": file_name, "reason": reason, "missing": False,
            "page_images": stats, "tables": len(records),
            "complete_tables": complete,
            "skeleton_tables": len(records) - complete,
            "calls": len(billed), "wall_seconds": round(wall, 2),
            "input_tokens": tokens_in, "image_tokens": image_tokens,
            "output_tokens": tokens_out,
            "records": [{
                "table_id": r.table_id, "row_count": r.row_count,
                "col_count": r.col_count, "header_depth": r.header_depth,
                "cells": len(r.cells), "header_cells": len(r.header_cells),
                "row_labels": len(r.row_labels), "is_complete": r.is_complete,
                "title": r.title,
                "parse_confidence": r.parse_confidence,
                "continued_from": r.continued_from,
                "problems": validate_record(r),
            } for r in records],
            "errors": errors,
        })
        sys.stdout.flush()

    return results


def count_corpus_pages(config):
    """统计全部被题目引用的文件的页数与唯一内容数，为外推提供真实分母。

    只做本地统计，不调用任何模型。PDF 用 pymupdf 读页数，图片按 1 页计。
    唯一内容数按 MD5 去重，对应 DA-3（010.png 与 056.png 内容相同）。
    """
    from src.question_loader import build_file_index, load_questions

    questions = load_questions(config, anomaly_log.AnomalyLog(path=None, echo=False))
    paths = sorted({q.resolved_path for q in questions if q.resolved_path})

    unique_md5 = set()
    total_pages = 0
    per_file = []
    for path in paths:
        digest = doc_loader.file_md5(path)
        is_duplicate = digest in unique_md5
        unique_md5.add(digest)
        if os.path.splitext(path)[1].lower() == ".pdf":
            with pymupdf.open(path) as document:
                pages = document.page_count
        else:
            pages = 1
        if not is_duplicate:
            total_pages += pages
        per_file.append({"file": os.path.basename(path), "pages": pages,
                         "duplicate_of_content": is_duplicate})

    return {
        "referenced_files": len(paths),
        "unique_contents": len(unique_md5),
        "billable_pages": total_pages,
        "per_file": per_file,
    }


def extrapolate(parse_results, corpus):
    """按实测单页成本外推全量 parse 阶段的预算。"""
    measured_pages = 0
    measured_input = 0
    measured_output = 0
    measured_image = 0
    measured_seconds = 0.0
    measured_tables = 0

    for item in parse_results:
        if item.get("missing"):
            continue
        measured_pages += item["page_images"]["page_images"]
        measured_input += item["input_tokens"]
        measured_output += item["output_tokens"]
        measured_image += item["image_tokens"]
        measured_seconds += item["wall_seconds"]
        measured_tables += item["tables"]

    if measured_pages == 0 or not corpus:
        return None

    total_pages = corpus["billable_pages"]
    concurrency = max(1, corpus.get("concurrency", 1))
    per_page = {
        "input_tokens": measured_input / measured_pages,
        "output_tokens": measured_output / measured_pages,
        "image_tokens": measured_image / measured_pages,
        "seconds": measured_seconds / measured_pages,
        "tables": measured_tables / measured_pages,
    }
    return {
        "measured_pages": measured_pages,
        "per_page": {k: round(v, 1) for k, v in per_page.items()},
        "projected_pages": total_pages,
        "projected_input_tokens": int(per_page["input_tokens"] * total_pages),
        "projected_output_tokens": int(per_page["output_tokens"] * total_pages),
        "projected_image_tokens": int(per_page["image_tokens"] * total_pages),
        "projected_tables": int(per_page["tables"] * total_pages),
        "projected_seconds_serial": round(per_page["seconds"] * total_pages, 1),
        "projected_seconds_concurrent": round(
            per_page["seconds"] * total_pages / concurrency, 1),
        "concurrency": concurrency,
        "referenced_files": corpus["referenced_files"],
        "unique_contents": corpus["unique_contents"],
    }


def write_report(report_path, resolution, parse_results, projection, totals_text, config):
    """写出 Markdown 校准报告。"""
    lines = []
    lines.append("# Phase 0 基线校准报告")
    lines.append("")
    lines.append("生成方式：`python benchmarks/calibrate_phase0.py`")
    lines.append("")
    lines.append("## 环境")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    lines.append("| dashscope SDK | %s |" % getattr(dashscope, "__version__", "未知"))
    lines.append("| Python | %s |" % platform.python_version())
    lines.append("| 视觉模型 | %s |" % config.require("models.vision"))
    lines.append("| 文本模型 | %s |" % config.require("models.text"))
    lines.append("| 渲染 DPI | %d |" % config.require("render.dpi"))
    lines.append("| 长边区间 | %d ~ %d |" % (
        config.require("render.min_long_edge"), config.require("render.max_long_edge")))
    lines.append("| 切块长宽比阈值 | %s |" % config.require("render.tile_aspect_threshold"))
    lines.append("| table_parse max_tokens | %s |" % config.get("table_parse.max_tokens"))
    lines.append("| 自适应全量物化阈值 | %s 单元格 |"
                 % config.get("table_parse.full_materialize_cells"))
    lines.append("")

    lines.append("## 一、分辨率与 image_tokens")
    lines.append("")
    if resolution:
        lines.append("探测文件 `%s`，原始尺寸 %dx%d（%.2f MP）。" % (
            resolution["source_file"], resolution["original_size"][0],
            resolution["original_size"][1],
            resolution["original_size"][0] * resolution["original_size"][1] / 1e6))
        lines.append("")
        lines.append("| 目标长边 | 实际尺寸 | 像素量 | 是否接受 | image_tokens | input_tokens | 耗时s | token/MP |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in resolution["rows"]:
            lines.append("| %d | %dx%d | %.2fMP | %s | %d | %d | %.2f | %.0f |" % (
                row["target_long_edge"], row["width"], row["height"],
                row["pixels"] / 1e6, "是" if row["accepted"] else "否",
                row["image_tokens"], row["input_tokens"],
                row["elapsed_seconds"], row["tokens_per_megapixel"]))
        lines.append("")
        if resolution.get("image_token_cap"):
            lines.append("实测 image_tokens 封顶 **%d**，按 32x32 像素折 1 token 反推约 **%.2f MP**。"
                         % (resolution["image_token_cap"],
                            resolution["image_token_cap"] * 1024 / 1e6))
            lines.append("")
        if resolution.get("normalized_rows"):
            lines.append("按当前 `render` 配置（含 `max_pixels=%d`）归一化后的实际页图："
                         % config.require("render.max_pixels"))
            lines.append("")
            lines.append("| 尺寸 | 像素量 | image_tokens |")
            lines.append("| --- | --- | --- |")
            for row in resolution["normalized_rows"]:
                lines.append("| %s | %.2fMP | %d |" % (
                    row["size"], row["pixels"] / 1e6, row["image_tokens"]))
            lines.append("")
            lines.append("超像素预算的页图：%d 张" % resolution.get("over_budget", 0))
            lines.append("")
    else:
        lines.append("本次未运行分辨率探测。")
        lines.append("")

    lines.append("## 二、5 个校准文件的表格勘察")
    lines.append("")
    lines.append("| 文件 | 难点 | 页图 | 表格数 | 完整/骨架 | 调用 | input | 图像 | output | 耗时s |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for item in parse_results:
        if item.get("missing"):
            lines.append("| %s | %s | 文件缺失 | - | - | - | - | - | - | - |"
                         % (item["file_name"], item["reason"]))
            continue
        lines.append("| %s | %s | %d | %d | %d/%d | %d | %d | %d | %d | %.1f |" % (
            item["file_name"], item["reason"], item["page_images"]["page_images"],
            item["tables"], item.get("complete_tables", 0), item.get("skeleton_tables", 0),
            item["calls"], item["input_tokens"],
            item["image_tokens"], item["output_tokens"], item["wall_seconds"]))
    lines.append("")

    lines.append("### 勘察出的表格骨架明细")
    lines.append("")
    for item in parse_results:
        if item.get("missing") or not item.get("records"):
            continue
        lines.append("`%s`" % item["file_name"])
        lines.append("")
        lines.append("| table_id | 行x列 | hd | 模式 | cells | 表头格 | 行标签 | 置信度 | 标题 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for record in item["records"]:
            lines.append("| %s | %dx%d | %d | %s | %d | %d | %d | %.2f | %s |" % (
                record["table_id"], record["row_count"], record["col_count"],
                record["header_depth"],
                "完整" if record.get("is_complete") else "骨架",
                record["cells"], record.get("header_cells", 0),
                record.get("row_labels", 0), record["parse_confidence"],
                record["title"].replace("|", "/") or "(无)"))
        lines.append("")
        if item.get("errors"):
            lines.append("失败记录：")
            for error in item["errors"]:
                lines.append("- %s" % error)
            lines.append("")

    lines.append("## 三、语料规模与全量外推")
    lines.append("")
    if projection:
        lines.append("被题目引用 %d 个文件，按内容 MD5 去重后 %d 个，需计费解析 **%d 页**。"
                     "实测 %d 页后外推：" % (
                         projection["referenced_files"], projection["unique_contents"],
                         projection["projected_pages"], projection["measured_pages"]))
        lines.append("")
        lines.append("| 项 | 单页均值 | 全量外推 |")
        lines.append("| --- | --- | --- |")
        per = projection["per_page"]
        lines.append("| input_tokens | %.0f | %d |" % (
            per["input_tokens"], projection["projected_input_tokens"]))
        lines.append("| 其中 image_tokens | %.0f | %d |" % (
            per["image_tokens"], projection["projected_image_tokens"]))
        lines.append("| output_tokens | %.0f | %d |" % (
            per["output_tokens"], projection["projected_output_tokens"]))
        lines.append("| 识别表格数 | %.1f | %d |" % (
            per["tables"], projection["projected_tables"]))
        lines.append("| 串行耗时 | %.1fs | %.0fs（%.1f 分钟） |" % (
            per["seconds"], projection["projected_seconds_serial"],
            projection["projected_seconds_serial"] / 60))
        lines.append("| 并发 %d 耗时 | - | %.0fs（%.1f 分钟） |" % (
            projection["concurrency"], projection["projected_seconds_concurrent"],
            projection["projected_seconds_concurrent"] / 60))
        lines.append("")
    else:
        lines.append("无可用实测数据，未外推。")
        lines.append("")

    lines.append("## 四、本次校准总成本")
    lines.append("")
    lines.append("```")
    lines.append(totals_text)
    lines.append("```")
    lines.append("")

    lines.append("## 五、关键结论")
    lines.append("")
    lines.append("### 5.1 可用模型名与 plan 原设计不一致（已修正 config.yaml）")
    lines.append("")
    lines.append("实测当前 DASHSCOPE_API_KEY 下的可用性：")
    lines.append("")
    lines.append("| 用途 | plan 原定 | 实测结果 | 实际采用 |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| 视觉主模型 | qwen-vl-max | Model not exist | **qwen3-vl-plus** |")
    lines.append("| 视觉备选 | - | qwen-vl-plus 不存在；qwen-vl-max-latest / qwen2.5-vl-* 未开通 | qwen-vl-ocr（可用，OCR 专用） |")
    lines.append("| 文本模型 | qwen-max | 可用 | qwen-max |")
    lines.append("| Embedding | text-embedding-v4 | 可用 | text-embedding-v4 |")
    lines.append("| Rerank | gte-rerank | **未开通** | **gte-rerank-v2** |")
    lines.append("")
    lines.append("RC-1 合规性不受影响：qwen3-vl-plus / qwen-vl-ocr / qwen-max 均为 Qwen 系列；"
                 "text-embedding-v4 与 gte-rerank-v2 属百炼云端服务，落在 RC-3 允许范围内。")
    lines.append("")

    lines.append("### 5.2 image_tokens 与分辨率的关系（决定渲染参数）")
    lines.append("")
    lines.append("- image_tokens 按 **32x32 像素 = 1 token** 线性折算，实测 0.79MP→770、1.77MP→1730，"
                 "换算密度稳定在约 978 token/MP。")
    lines.append("- **硬封顶 2496 token（约 2.56MP）**。长边 2048 / 2560 / 3334 三档 token 完全相同，"
                 "说明超出封顶后由服务端自行降采样：token 照付满额，细节却丢失，且降采样质量不可控。")
    lines.append("- 结论：必须由本项目主动把像素量压到封顶以下。已新增 `render.max_pixels=2500000`，"
                 "实测 057.jpg 归一到 1369x1826（2.50MP）→ 2453 token，超预算页图 0 张。")
    lines.append("- 原 `max_long_edge=2048` 单独使用是不够的：3:4 页面在 2048 长边下为 3.15MP，已越过封顶。")
    lines.append("")

    lines.append("### 5.3 超大表格输出退化（阻断性发现）")
    lines.append("")
    lines.append("071.pdf 的「表1 工业纯钛化学成分」约 32x27 ≈ 800+ 单元格，识别失败。"
                 "在 max_tokens = 2048 / 8192 / 16384 / 32768 四档下分别测试：")
    lines.append("")
    lines.append("| max_tokens | finish_reason | output_tokens | JSON 可解析 |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| 2048 | length | 2048 | 否 |")
    lines.append("| 8192 | **stop** | 1392 | 否 |")
    lines.append("| 16384 | **stop** | 3239 | 否 |")
    lines.append("| 32768 | **stop** | 584 | 否 |")
    lines.append("")
    lines.append("**关键判断：这不是 max_tokens 截断。** 8192 及以上三档的 finish_reason 都是 stop，"
                 "即模型自行停止，且输出长度在 584~3239 之间剧烈波动、声明的行列数也在 "
                 "32x27 / 25x24 / 32x25 之间跳变。输出尾部是长串重复的 `<td>—</td>`，"
                 "属于典型的重复退化。")
    lines.append("")
    lines.append("对照可用样本：单页 44 单元格（output 599）、单页 50 单元格（output 428~1432）、"
                 "两页合计 217 单元格（output 3461）均正常。**经验安全区间约为单页 300 单元格以内 / "
                 "output 4000 token 以内**，超过即有退化风险。")
    lines.append("")
    lines.append("提高 max_tokens 无效，必须改变策略。候选方案见 5.5。")
    lines.append("")

    lines.append("### 5.4 存在「表格之外」的提问，纯表格解析无法覆盖")
    lines.append("")
    lines.append("逐题核查 071/072/073.pdf 的 30 道题，发现相当一部分问的不是表格内容：")
    lines.append("")
    lines.append("| id | 问题 | 需要的信息 |")
    lines.append("| --- | --- | --- |")
    lines.append("| 680 | 右上角标准号 | 页眉/页角标注，被 FR-3.6 明确排除 |")
    lines.append("| 685 | 表格左侧竖排标题 | 竖排页边文字，非表格单元格 |")
    lines.append("| 690 | PDF 页数 | 文档元信息 |")
    lines.append("| 692 / 693 | 第1页左侧/右侧竖排表名 | 竖排页边文字 |")
    lines.append("| 696 | 是否同时出现表1续表和表2 | 版面级判断 |")
    lines.append("| 706 | 是否跨页展示同一标准中的多个表格 | 版面级判断 |")
    lines.append("| 707 | 该 PDF 的页数与第1页可见主表数量的乘积 | 文档元信息 + 版面计数 |")
    lines.append("")
    lines.append("粗估这类题在 908 道中占数十道量级，需要在 Phase 2 增加一路"
                 "**页面上下文采集**（页眉页脚、竖排文字、标准号、页数、版面结构描述），"
                 "与表格解析并列，而不是被 FR-3.6 一律丢弃。")
    lines.append("")

    lines.append("### 5.5 待决策：大表与页面上下文的处理方案")
    lines.append("")
    lines.append("071.pdf 的 10 道题实际需要的是：表头行（2 题）、TA0/TA6/TA11/TA14 四个特定牌号行（6 题）、"
                 "页面角落信息（2 题）。**没有任何一题需要完整的 800 单元格。** 072/073.pdf 同理。")
    lines.append("")
    lines.append("因此有三个候选方向：")
    lines.append("")
    lines.append("1. **行带切块物化**：把大表页图横向切成若干条带分别识别再拼接。保留「先全量物化」的现有设计，"
                 "但需要解决条带间的表头继承与行拼接，且对 800 单元格表仍要付出 3~4 倍调用成本。")
    lines.append("2. **两段式按需解析（推荐）**：第一段只取表格清单（标题、行列数、header_depth、表头 HTML）"
                 "与页面上下文，输出量小、稳定；第二段在作答时按题目所需的具体行/列做定向视觉查询。"
                 "既绕开退化，又大幅降低 output token。代价是 spec FR-3/FR-4 的「一次物化整表」假设需要改写，"
                 "且 extract/thinking 的视觉调用次数上升。")
    lines.append("3. **混合**：中小表（≤300 单元格）走全量物化，大表走两段式。实现复杂度最高，"
                 "但成本与鲁棒性最优。")
    lines.append("")
    lines.append("此项需在进入 Phase 2 完整实现前决定。")
    lines.append("")

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return report_path


def rebuild_report_from_raw(config, raw_path, report_path):
    """从已落盘的 phase0_raw.json 重建 Markdown 报告，不产生任何模型调用。

    报告排版或结论文字调整后不必重新花 token 跑校准。
    """
    with open(raw_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    ledger = CostLedger()
    detail = os.path.join(config.path("paths.output_dir"), "phase0_cost_detail.jsonl")
    if os.path.exists(detail):
        ledger.load_detail(detail)
    else:
        print("提示: 未找到 %s，成本段落将显示为空" % detail)

    write_report(report_path, raw.get("resolution"), raw.get("parse") or [],
                 raw.get("projection"), ledger.format_totals(), config)
    return report_path


def main():
    arg_parser = argparse.ArgumentParser(description="Phase 0 基线校准")
    arg_parser.add_argument("--stage", choices=["resolution", "parse", "all"],
                            default="all", help="选择运行阶段")
    arg_parser.add_argument("--report", default=None, help="报告输出路径")
    arg_parser.add_argument("--report-only", action="store_true",
                            help="只从 phase0_raw.json 重建报告，不调用模型")
    args = arg_parser.parse_args()

    config = load_config()
    output_dir = config.ensure_output_dirs()
    default_report = os.path.join(output_dir, "phase0_calibration.md")

    if args.report_only:
        raw_path = os.path.join(output_dir, "phase0_raw.json")
        if not os.path.exists(raw_path):
            print("找不到 %s，无法只重建报告" % raw_path)
            return 1
        written = rebuild_report_from_raw(config, raw_path, args.report or default_report)
        print("报告已重建（零模型调用）: %s" % written)
        return 0

    ledger = CostLedger(os.path.join(output_dir, "phase0_cost_detail.jsonl"))
    anomalies = anomaly_log.AnomalyLog(os.path.join(output_dir, "phase0_anomalies.jsonl"))
    client = QwenClient(config, ledger, anomalies)
    files_dir = config.dataset_files_dir

    print("视觉模型: %s" % config.require("models.vision"))
    print("文本模型: %s" % config.require("models.text"))
    print("数据目录: %s" % files_dir)

    resolution = None
    parse_results = []

    print()
    print("=" * 78)
    print("零、语料规模统计（本地，无模型调用）")
    print("=" * 78)
    corpus = count_corpus_pages(config)
    corpus["concurrency"] = config.require("runtime.concurrency")
    print("被题目引用的文件: %d 个" % corpus["referenced_files"])
    print("按内容 MD5 去重后: %d 个（DA-3 重复内容 %d 个）" % (
        corpus["unique_contents"], corpus["referenced_files"] - corpus["unique_contents"]))
    print("需计费解析的页数: %d 页" % corpus["billable_pages"])

    if args.stage in ("resolution", "all"):
        work_dir = os.path.join(config.path("paths.cache_dir"), "phase0_probe")
        resolution = run_resolution_probe(config, client, ledger, files_dir, work_dir)

    if args.stage in ("parse", "all"):
        parse_results = run_parse_probe(config, client, ledger, anomalies, files_dir)

    projection = extrapolate(parse_results, corpus)

    # 只跑单个 stage 时，用上一次 raw 里的另一段结果补齐，避免报告缺章节
    raw_path = os.path.join(output_dir, "phase0_raw.json")
    if os.path.exists(raw_path):
        with open(raw_path, "r", encoding="utf-8") as handle:
            previous = json.load(handle)
        if resolution is None:
            resolution = previous.get("resolution")
        if not parse_results:
            parse_results = previous.get("parse") or []
            projection = extrapolate(parse_results, corpus)

    print()
    print("=" * 78)
    print("校准总成本")
    print("=" * 78)
    print(ledger.format_totals())
    for row in ledger.summary(("stage", "model")):
        print("  %-18s %-18s 计费%d次 input=%d(图像%d) output=%d %.1fs" % (
            row["stage"], row["model"], row["billed_calls"], row["input_tokens"],
            row["image_tokens"], row["output_tokens"], row["elapsed_seconds"]))

    if projection:
        print()
        print("全量外推（%d 页 / %d 个唯一文件）:" % (
            projection["projected_pages"], projection["unique_contents"]))
        print("  input≈%d token（图像≈%d）, output≈%d token, 表格≈%d 张" % (
            projection["projected_input_tokens"], projection["projected_image_tokens"],
            projection["projected_output_tokens"], projection["projected_tables"]))
        print("  串行≈%.0fs（%.1f 分钟），并发 %d ≈%.0fs（%.1f 分钟）" % (
            projection["projected_seconds_serial"],
            projection["projected_seconds_serial"] / 60,
            projection["concurrency"],
            projection["projected_seconds_concurrent"],
            projection["projected_seconds_concurrent"] / 60))

    report_path = args.report or os.path.join(output_dir, "phase0_calibration.md")
    written = write_report(report_path, resolution, parse_results, projection,
                           ledger.format_totals(), config)
    print()
    print("报告已写出: %s" % written)

    with open(raw_path, "w", encoding="utf-8") as handle:
        json.dump({"resolution": resolution, "parse": parse_results,
                   "projection": projection, "totals": ledger.totals()},
                  handle, ensure_ascii=False, indent=2)
    print("原始数据: %s" % raw_path)
    print("异常留痕: %s" % anomalies.format_summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
