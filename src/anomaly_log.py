# -*- coding: utf-8 -*-
"""异常留痕。

对应 spec 3.5：所有数据缺陷修复与流程降级都必须写入 anomalies.jsonl 并在
日志中告警。留痕的目的是让每一次「与预期输入不符」的处理都可追溯，
而不是把问题静默吞掉。

异常码取自 spec 各章节的显式命名，新增码必须先在 spec 中登记。
"""

import json
import os
import threading
import time

# spec 3.5 数据缺陷
UNRESOLVED_FILE = "UnresolvedFile"
DIRTY_QUESTION_TYPE = "DirtyQuestionType"
MISSING_ANSWER_FORMAT = "MissingAnswerFormat"
DUPLICATE_FILE_KEY = "DuplicateFileKey"

# spec 4.3 表格识别
MALFORMED_TABLE = "MalformedTable"
NON_TABLE_BLOCK = "NonTableBlock"
DIMENSION_CORRECTED = "DimensionCorrected"
SURVEY_FAILED = "SurveyFailed"
ROW_LOCATE_FAILED = "RowLocateFailed"
TABLE_DATA_INCOMPLETE = "TableDataIncomplete"

# spec 4.3A 页面上下文
PAGE_CONTEXT_FAILED = "PageContextFailed"
PAGE_CONTEXT_MISSING = "PageContextMissing"

# spec 4.5 表格定位
TABLE_LOCATE_FALLBACK = "TableLocateFallback"

# spec 4.6 作答
RANGE_PARSE_FAILED = "RangeParseFailed"
STRUCTURE_RECORD_INVALID = "StructureRecordInvalid"
PLAN_RESOLVE_FAILED = "PlanResolveFailed"
ANSWER_FORMAT_VIOLATION = "AnswerFormatViolation"
EMPTY_ANSWER = "EmptyAnswer"
ANSWER_FAILED = "AnswerFailed"

# spec 4.8 投票
VOTE_TIE = "VoteTie"
LOW_CONFIDENCE = "LowConfidence"

# spec 8.6 P0 业务规则引擎（只标记可疑 Cell，不覆盖答案）
RULE_VIOLATION = "RuleViolation"

# spec 8.6 P1 分歧样本交叉复核（只提置信或标可疑，不覆盖答案）
DISAGREEMENT_RECHECK_SKIPPED = "DisagreementRecheckSkipped"
DISAGREEMENT_UNRESOLVED = "DisagreementUnresolved"

# spec 8.6 P2 OCR-结构交叉校验（只标可疑 Cell，不覆盖答案）
OCR_CROSSCHECK_FAILED = "OcrCrosscheckFailed"
OCR_CELL_MISMATCH = "OcrCellMismatch"

# 运行期告警
TEXT_LAYER_UNRELIABLE = "TextLayerUnreliable"
CLOUD_CALL_FAILED = "CloudCallFailed"


class AnomalyLog:
    """线程安全的异常留痕器，逐条追加写入 JSONL。"""

    def __init__(self, path, echo=True):
        self.path = path
        self.echo = echo
        self._lock = threading.Lock()
        self._entries = []
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def record(self, code, message, **fields):
        """记录一条异常。fields 用于附带 id / file_name / table_id 等上下文。"""
        entry = {
            "timestamp": round(time.time(), 3),
            "code": code,
            "message": message,
        }
        entry.update(fields)

        with self._lock:
            self._entries.append(entry)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

        if self.echo:
            context = " ".join("%s=%s" % (k, v) for k, v in fields.items())
            print("[异常] %s: %s%s" % (code, message, ("  " + context) if context else ""))
        return entry

    @property
    def entries(self):
        with self._lock:
            return list(self._entries)

    def count_by_code(self):
        """按异常码统计条数。"""
        counts = {}
        for entry in self.entries:
            counts[entry["code"]] = counts.get(entry["code"], 0) + 1
        return counts

    def format_summary(self):
        """返回可直接打印的汇总文本。"""
        counts = self.count_by_code()
        if not counts:
            return "无异常留痕"
        return "异常留痕 %d 条：" % sum(counts.values()) + "，".join(
            "%s=%d" % (code, count) for code, count in sorted(counts.items())
        )


def read_counts(path):
    """回读已落盘的 anomalies.jsonl 并按异常码计数。

    eval / submit 都是独立进程，AnomalyLog 内存中的 entries 只包含本进程
    新记录的异常；报告与 --strict 告警需要的是整次流水线的全量留痕，
    因此必须回读文件，不能只看内存。
    """
    counts = {}
    if not path or not os.path.exists(path):
        return counts

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            code = entry.get("code")
            if code:
                counts[code] = counts.get(code, 0) + 1
    return counts

