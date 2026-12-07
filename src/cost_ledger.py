# -*- coding: utf-8 -*-
"""成本与耗时记账。

对应 spec FR-9 EV-9 与 plan Phase 1 第 3 项：按 (阶段, 模型, 题型) 维度累计
input/output token、调用次数与墙钟耗时，逐条落盘 JSONL 并支持分组汇总。

记账对象只做累加与落盘，不参与任何业务判断。
"""

import json
import os
import threading
import time
from collections import defaultdict


class CostLedger:
    """线程安全的成本记账器。

    record() 供 qwen_client 在每次云端调用返回后写入一条明细；
    summary() 按指定维度聚合；save_report() 写出 JSON 报表。
    """

    def __init__(self, detail_path=None):
        self.detail_path = detail_path
        self._lock = threading.Lock()
        self._entries = []
        self._started_at = time.time()

    def record(self, stage, model, input_tokens=0, output_tokens=0, image_tokens=0,
               elapsed=0.0, question_type="", question_id=None, cached=False):
        """记录一次调用。cached=True 表示命中缓存、未产生实际计费。

        image_tokens 是 input_tokens 的子集，单列出来是因为视觉调用的成本
        几乎完全由图像分辨率决定，需要单独观测其与长边的关系。
        """
        entry = {
            "timestamp": round(time.time(), 3),
            "stage": stage,
            "model": model,
            "question_type": question_type,
            "question_id": question_id,
            "input_tokens": int(input_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "image_tokens": int(image_tokens or 0),
            "elapsed_seconds": round(float(elapsed or 0.0), 3),
            "cached": bool(cached),
        }
        with self._lock:
            self._entries.append(entry)
            if self.detail_path:
                os.makedirs(os.path.dirname(self.detail_path), exist_ok=True)
                with open(self.detail_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    @property
    def entries(self):
        with self._lock:
            return list(self._entries)

    def load_detail(self, detail_path):
        """从 JSONL 明细文件重新载入历史记录，返回载入条数。

        供 cost 子命令在不重新跑流水线的情况下出报表。
        """
        loaded = 0
        with open(detail_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                with self._lock:
                    self._entries.append(json.loads(line))
                loaded += 1
        return loaded

    def totals(self):
        """全量合计。"""
        with self._lock:
            entries = list(self._entries)
        billed = [e for e in entries if not e["cached"]]
        return {
            "calls": len(entries),
            "billed_calls": len(billed),
            "cached_calls": len(entries) - len(billed),
            "input_tokens": sum(e["input_tokens"] for e in billed),
            "output_tokens": sum(e["output_tokens"] for e in billed),
            "image_tokens": sum(e.get("image_tokens", 0) for e in billed),
            "total_tokens": sum(e["input_tokens"] + e["output_tokens"] for e in billed),
            "elapsed_seconds": round(sum(e["elapsed_seconds"] for e in billed), 3),
            "wall_clock_seconds": round(time.time() - self._started_at, 3),
        }

    def summary(self, group_by=("stage", "model")):
        """按维度分组聚合，返回按 total_tokens 降序排列的列表。"""
        with self._lock:
            entries = list(self._entries)

        buckets = defaultdict(lambda: {
            "calls": 0, "billed_calls": 0, "input_tokens": 0,
            "output_tokens": 0, "image_tokens": 0, "total_tokens": 0,
            "elapsed_seconds": 0.0,
        })
        for entry in entries:
            key = tuple(entry.get(field, "") for field in group_by)
            bucket = buckets[key]
            bucket["calls"] += 1
            if entry["cached"]:
                continue
            bucket["billed_calls"] += 1
            bucket["input_tokens"] += entry["input_tokens"]
            bucket["output_tokens"] += entry["output_tokens"]
            bucket["image_tokens"] += entry.get("image_tokens", 0)
            bucket["total_tokens"] += entry["input_tokens"] + entry["output_tokens"]
            bucket["elapsed_seconds"] = round(
                bucket["elapsed_seconds"] + entry["elapsed_seconds"], 3
            )

        rows = []
        for key, bucket in buckets.items():
            row = dict(zip(group_by, key))
            row.update(bucket)
            rows.append(row)
        rows.sort(key=lambda r: r["total_tokens"], reverse=True)
        return rows

    def save_report(self, report_path, group_by=("stage", "model")):
        """写出 JSON 报表，返回报表 dict。"""
        report = {
            "totals": self.totals(),
            "by_stage_model": self.summary(("stage", "model")),
            "by_question_type": self.summary(("question_type",)),
        }
        if group_by != ("stage", "model"):
            report["by_custom"] = self.summary(group_by)

        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        return report

    def format_totals(self):
        """返回可直接打印的合计文本。"""
        totals = self.totals()
        return (
            "调用 %d 次（计费 %d / 缓存命中 %d），"
            "输入 %d token（其中图像 %d），输出 %d token，合计 %d token，"
            "累计耗时 %.1fs，墙钟 %.1fs"
            % (
                totals["calls"], totals["billed_calls"], totals["cached_calls"],
                totals["input_tokens"], totals["image_tokens"], totals["output_tokens"],
                totals["total_tokens"], totals["elapsed_seconds"],
                totals["wall_clock_seconds"],
            )
        )
