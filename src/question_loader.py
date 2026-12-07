# -*- coding: utf-8 -*-
"""题目清单装载与数据缺陷修复。

对应 plan Phase 1 第 4 项，落实 spec 3.5 的三条数据缺陷：
  DA-1  file_name 与实际文件名前导零不一致（实测影响 21 题）
  DA-2  question_type 列存在脏值（实测 id=63）
  DA-9  openpyxl 读回的 id 是字符串，pandas 读回是 int，必须显式转 int

读取一律走 openpyxl 而不走 pandas，避免依赖 pandas 的类型推断（DA-9）。
所有修复与失败都通过 AnomalyLog 留痕，不做静默兜底。
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

from openpyxl import load_workbook

from . import anomaly_log

QUESTION_TYPES = ("structure", "extract", "thinking")
ANSWER_FORMATS = ("string", "number", "json", "json_array")

REQUIRED_COLUMNS = ("id", "file_name", "question_type", "question")


class QuestionLoadError(ValueError):
    """题目清单结构非法，无法装载。"""


@dataclass
class Question:
    """一道题的规范化表示。"""

    id: int
    raw_file_name: str
    resolved_path: Optional[str]
    question_type: str
    question: str
    answer_format: str
    table_hint: str = ""
    raw_question_type: str = ""
    row_index: int = -1
    flags: List[str] = field(default_factory=list)

    @property
    def resolved_file_name(self):
        """规范化映射后的真实文件名，未解析成功时返回 None。"""
        if not self.resolved_path:
            return None
        return os.path.basename(self.resolved_path)

    @property
    def answerable(self):
        """文件是否成功定位。未定位的题目按 spec DA-1 只能提交空字符串。"""
        return self.resolved_path is not None


def _cell_text(value):
    """把单元格值转为去首尾空白的字符串，None 转为空串。"""
    if value is None:
        return ""
    return str(value).strip()


def _file_key(file_name):
    """构造文件名归一化键：(去前导零的 stem, 小写扩展名)。

    DA-1 的实测形态是 tests.xlsx 写 58.pdf / 0060.pdf，而 files/ 下实际是
    058.pdf / 060.pdf。去掉前导零后两者都归一到 ("58", ".pdf") / ("60", ".pdf")。
    """
    stem, ext = os.path.splitext(file_name.strip())
    normalized_stem = stem.lstrip("0")
    if not normalized_stem:
        raise QuestionLoadError("文件名 %r 的 stem 全为零，无法归一化" % file_name)
    return normalized_stem, ext.lower()


def build_file_index(files_dir, anomaly_logger=None):
    """扫描 files 目录，建立归一化键到绝对路径的索引。

    同一归一化键对应多个真实文件时（例如同时存在 58.pdf 与 058.pdf）无法判定
    该用哪一个，记录 DuplicateFileKey 异常并保留字典序靠前的那个，
    使问题可见而不是随机选择。
    """
    if not os.path.isdir(files_dir):
        raise QuestionLoadError("赛题 files 目录不存在: %s" % files_dir)

    index = {}
    for name in sorted(os.listdir(files_dir)):
        path = os.path.join(files_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            key = _file_key(name)
        except QuestionLoadError:
            continue
        if key in index:
            if anomaly_logger:
                anomaly_logger.record(
                    anomaly_log.DUPLICATE_FILE_KEY,
                    "归一化键 %s 同时对应 %s 与 %s，保留字典序靠前者"
                    % (key, os.path.basename(index[key]), name),
                    files_dir=files_dir,
                )
            continue
        index[key] = path
    return index


def _resolve_path(raw_file_name, files_dir, file_index, anomaly_logger, question_id):
    """按 DA-1 规则把清单中的 file_name 映射到真实路径。

    先按原名直接匹配，命中则无需重映射；否则用归一化键回查索引。
    返回 (路径或 None, 是否发生了重映射)。
    """
    direct = os.path.join(files_dir, raw_file_name)
    if os.path.isfile(direct):
        return direct, False

    try:
        key = _file_key(raw_file_name)
    except QuestionLoadError as error:
        anomaly_logger.record(
            anomaly_log.UNRESOLVED_FILE,
            str(error),
            id=question_id,
            file_name=raw_file_name,
        )
        return None, True

    path = file_index.get(key)
    if path is None:
        anomaly_logger.record(
            anomaly_log.UNRESOLVED_FILE,
            "file_name=%r 在 files 目录中找不到对应文件（归一化键 %s）" % (raw_file_name, key),
            id=question_id,
            file_name=raw_file_name,
        )
        return None, True

    remapped = os.path.basename(path) != raw_file_name
    return path, remapped


def _resolve_question_type(raw_type, answer_format, anomaly_logger, question_id, question_text):
    """按 DA-2 规则校验并修复 question_type。"""
    if raw_type in QUESTION_TYPES:
        return raw_type, False

    if answer_format == "json":
        inferred = "structure"
    elif answer_format in ("string", "number", "json_array"):
        inferred = "extract"
    else:
        anomaly_logger.record(
            anomaly_log.DIRTY_QUESTION_TYPE,
            "question_type=%r 非法且 answer_format=%r 也无法推断题型，标记为 extract"
            % (raw_type, answer_format),
            id=question_id,
            question=question_text,
        )
        return "extract", True

    anomaly_logger.record(
        anomaly_log.DIRTY_QUESTION_TYPE,
        "question_type=%r 不在枚举 %s 内，按 answer_format=%r 判定为 %s"
        % (raw_type, list(QUESTION_TYPES), answer_format, inferred),
        id=question_id,
        question=question_text,
    )
    return inferred, True


def _resolve_answer_format(raw_format, question_type, anomaly_logger, question_id):
    """answer_format 在赛题中为选填，缺失时按题型判定并留痕。"""
    if raw_format in ANSWER_FORMATS:
        return raw_format, False

    inferred = "json" if question_type == "structure" else "string"
    anomaly_logger.record(
        anomaly_log.MISSING_ANSWER_FORMAT,
        "answer_format=%r 不在枚举 %s 内，按 question_type=%s 判定为 %s"
        % (raw_format, list(ANSWER_FORMATS), question_type, inferred),
        id=question_id,
    )
    return inferred, True


@dataclass
class QuestionSet:
    """装载结果与统计。"""

    questions: List[Question]
    remapped_ids: List[int]
    unresolved_ids: List[int]
    repaired_type_ids: List[int]
    referenced_files: int
    index_size: int

    def __len__(self):
        return len(self.questions)

    def __iter__(self):
        return iter(self.questions)

    def __getitem__(self, index):
        return self.questions[index]

    def by_type(self):
        counts = {}
        for question in self.questions:
            counts[question.question_type] = counts.get(question.question_type, 0) + 1
        return counts

    def by_answer_format(self):
        counts = {}
        for question in self.questions:
            counts[question.answer_format] = counts.get(question.answer_format, 0) + 1
        return counts

    def by_file(self):
        counts = {}
        for question in self.questions:
            key = question.resolved_file_name or ("<未解析:%s>" % question.raw_file_name)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def format_summary(self):
        lines = [
            "题目总数: %d" % len(self.questions),
            "题型分布: %s" % self.by_type(),
            "答案格式分布: %s" % self.by_answer_format(),
            "涉及真实文件数: %d（files 目录索引 %d 条）" % (self.referenced_files, self.index_size),
            "DA-1 文件名重映射: %d 题 %s" % (len(self.remapped_ids), self.remapped_ids),
            "DA-1 无法解析: %d 题 %s" % (len(self.unresolved_ids), self.unresolved_ids),
            "DA-2 题型修复: %d 题 %s" % (len(self.repaired_type_ids), self.repaired_type_ids),
        ]
        return "\n".join(lines)


def load_questions(config, anomaly_logger=None):
    """装载 tests.xlsx，返回 QuestionSet。

    config 为 config_loader.Config 实例；anomaly_logger 缺省时构造一个
    只打印不落盘的实例，便于单模块调用。
    """
    questions_path = config.questions_path
    if not os.path.isfile(questions_path):
        raise QuestionLoadError("题目清单不存在: %s" % questions_path)

    if anomaly_logger is None:
        anomaly_logger = anomaly_log.AnomalyLog(path=None)

    files_dir = config.dataset_files_dir
    file_index = build_file_index(files_dir, anomaly_logger)

    workbook = load_workbook(questions_path, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        rows = list(sheet.values)
    finally:
        workbook.close()

    if not rows:
        raise QuestionLoadError("题目清单为空: %s" % questions_path)

    header = [_cell_text(name) for name in rows[0]]
    for column in REQUIRED_COLUMNS:
        if column not in header:
            raise QuestionLoadError("题目清单缺少必填列 %r，实际表头 %s" % (column, header))

    column_index = {name: index for index, name in enumerate(header)}

    def pick(row, column):
        index = column_index.get(column)
        if index is None or index >= len(row):
            return ""
        return _cell_text(row[index])

    questions = []
    remapped_ids = []
    unresolved_ids = []
    repaired_type_ids = []
    seen_ids = set()

    for offset, row in enumerate(rows[1:]):
        if row is None or all(value is None or _cell_text(value) == "" for value in row):
            continue

        raw_id = pick(row, "id")
        if not raw_id:
            raise QuestionLoadError("第 %d 行缺少 id" % (offset + 2))

        # DA-9：openpyxl 读回的 id 是字符串，必须显式转 int
        try:
            question_id = int(str(raw_id).strip())
        except ValueError:
            raise QuestionLoadError("第 %d 行 id=%r 无法转为整数" % (offset + 2, raw_id))

        if question_id in seen_ids:
            raise QuestionLoadError("id=%d 重复出现，违反赛题「不得重复提交同一个 id」" % question_id)
        seen_ids.add(question_id)

        raw_file_name = pick(row, "file_name")
        raw_question_type = pick(row, "question_type")
        question_text = pick(row, "question")
        table_hint = pick(row, "table_hint")
        raw_answer_format = pick(row, "answer_format")

        if not question_text:
            raise QuestionLoadError("id=%d 的 question 为空" % question_id)

        flags = []

        answer_format, format_repaired = _resolve_answer_format(
            raw_answer_format, raw_question_type if raw_question_type in QUESTION_TYPES
            else "extract", anomaly_logger, question_id,
        )
        if format_repaired:
            flags.append("answer_format_repaired")

        question_type, type_repaired = _resolve_question_type(
            raw_question_type, answer_format, anomaly_logger, question_id, question_text,
        )
        if type_repaired:
            flags.append("question_type_repaired")
            repaired_type_ids.append(question_id)

        # answer_format 修复时用的是原始 question_type，题型确定后需按 structure 复核一次
        if question_type == "structure" and answer_format != "json":
            anomaly_logger.record(
                anomaly_log.MISSING_ANSWER_FORMAT,
                "id=%d 题型为 structure 但 answer_format=%r，按赛题规范改为 json"
                % (question_id, answer_format),
                id=question_id,
            )
            answer_format = "json"
            flags.append("answer_format_coerced_to_json")

        resolved_path, remapped = _resolve_path(
            raw_file_name, files_dir, file_index, anomaly_logger, question_id,
        )
        if resolved_path is None:
            unresolved_ids.append(question_id)
            flags.append("unresolved_file")
        elif remapped:
            remapped_ids.append(question_id)
            flags.append("file_name_remapped")

        questions.append(Question(
            id=question_id,
            raw_file_name=raw_file_name,
            resolved_path=resolved_path,
            question_type=question_type,
            question=question_text,
            answer_format=answer_format,
            table_hint=table_hint,
            raw_question_type=raw_question_type,
            row_index=offset + 2,
            flags=flags,
        ))

    if not questions:
        raise QuestionLoadError("题目清单中没有任何有效题目: %s" % questions_path)

    questions.sort(key=lambda q: q.id)
    referenced = {q.resolved_path for q in questions if q.resolved_path}

    return QuestionSet(
        questions=questions,
        remapped_ids=remapped_ids,
        unresolved_ids=unresolved_ids,
        repaired_type_ids=repaired_type_ids,
        referenced_files=len(referenced),
        index_size=len(file_index),
    )
