# -*- coding: utf-8 -*-
"""第二段：表格定向取数（FR-3.11 ~ FR-3.15）。

只对第一段判定为 is_complete=False 的骨架表触发。输入是页图 + 该表骨架
（header_html + 带行号的 row_labels）+ 一批目标行号，输出是这些行的单元格，
每个单元格带完整表格中的绝对坐标与真实合并跨度。

按 (页, 表) 批量合并（FR-3.12）：同一张表上多道题所需的行合并为一次调用。
实测 071.pdf 的 10 道题只需 TA0/TA6/TA11/TA14 四行 + 表头，一次调用即可覆盖，
而不必物化 39x25 约 975 个单元格（DA-12 的退化区）。

行定位（FR-3.14）优先用规范化精确匹配，匹配不到才把全部 row_labels 交给
文本模型做单选仲裁；仲裁仍失败记 RowLocateFailed，由调用方转视觉直答通道。
"""

import hashlib
import json
import os
import re
import unicodedata

from . import anomaly_log, ocr_crosscheck
from .html_table import TableCell, validate_record
from .normalizer import collapse_whitespace
from .qwen_client import QwenCallError, extract_json, image_to_data_uri

# 行标签规范化时要抹掉的差异：空白与中英标点。抹掉标点是必要的，
# 实测骨架标签里同时存在 "TA1GEL1"（模型把 TA1G-EL1 的连字符吃掉）与
# "TA1G-1" 两种形态，只压空白无法互相对齐。
_LABEL_NOISE_PATTERN = re.compile(
    r"[\s\u3000·・．.。,，、;；:：!！?？\-—_–~～'\"“”‘’()（）\[\]【】/\\|*+#]+"
)


class TableFetchError(RuntimeError):
    """定向取数在重试后仍然失败。"""


def normalize_label(text):
    """把行标签规范化为可比对的形式：NFKC 全半角归一 -> 去空白与标点 -> 大写。"""
    folded = unicodedata.normalize("NFKC", str(text if text is not None else ""))
    return _LABEL_NOISE_PATTERN.sub("", folded).upper()


def leaf_names(record):
    """按列号给出叶列名（该列最深层非空表头单元格文本），供取数 Prompt 编号引用。

    v2 取数不再让模型自报列号：宽表上自报绝对列号实测会整体错位一格，
    改为模型按叶列顺序输出 values、列号由本地按位置确定。
    """
    names = [""] * record.col_count
    for cell in sorted(record.header_cells, key=lambda c: (c.row, c.col)):
        if not cell.text:
            continue
        for col in range(cell.col, min(cell.col + cell.colspan, record.col_count)):
            names[col] = cell.text
    return names


def label_row_map(record):
    """构造 {行标签原文: 完整表格中的绝对行号}。

    约定来自 record_from_survey：row_labels 的下标 i 对应第 header_depth + i 行。
    同一标签重复出现时保留全部行号，交由调用方判定歧义。
    """
    mapping = {}
    for index, label in enumerate(record.row_labels):
        mapping.setdefault(label, []).append(record.header_depth + index)
    return mapping


def _coerce_index(value):
    """把模型返回的坐标转为 >= 0 的整数，非法时返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return None


def _coerce_span(value):
    """把模型返回的合并跨度转为 >= 1 的整数。

    字段缺失时取 1，这是 HTML 表格模型规定的默认跨度，不是猜测；
    填了非法值则返回 None，由调用方丢弃该单元格。
    """
    if value is None:
        return 1
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit() and int(text) >= 1:
            return int(text)
    return None


class TableFetcher:
    """第二段定向取数器。"""

    def __init__(self, config, client, anomaly_logger=None, cache_dir=None,
                 prompt_dir=None):
        self.config = config
        self.client = client
        self.anomaly_logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)
        self.cache_dir = cache_dir or config.path("paths.fetch_cache")
        self.model = config.require("models.vision")
        self.text_model = config.require("models.text")
        self.prompt_version = config.prompt_version("table_fetch")
        self.locate_prompt_version = config.prompt_version("row_locate")
        self.survey_prompt_version = config.prompt_version("table_survey")
        # 表头精修会改写 record.html，而 html 是取数 Prompt 的输入，必须进缓存键
        self.header_prompt_version = config.prompt_version("table_header")
        self.max_tokens = config.require("table_parse.fetch_max_tokens")
        self.retries = config.require("table_parse.retries")
        self.retry_temperature = config.require("table_parse.retry_temperature")
        # P2 OCR 交叉校验（spec 8.6）。Prompt 只在开关打开时加载：
        # 关闭 OCR 交叉时不应因为缺少 Prompt 文件而让 parse / solve 直接失败
        self.ocr_model = config.require("models.vision_ocr")
        self.ocr_options = config.ocr_options()
        self.ocr_prompt_version = config.prompt_version("ocr_extract")

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        self.prompt = self._load_prompt(prompt_dir, "table_fetch", self.prompt_version)
        self.locate_prompt = self._load_prompt(
            prompt_dir, "row_locate", self.locate_prompt_version)
        self.ocr_prompt = ""
        if self.ocr_options.enabled:
            self.ocr_prompt = self._load_prompt(
                prompt_dir, "ocr_extract", self.ocr_prompt_version)

    @staticmethod
    def _load_prompt(prompt_dir, name, version):
        path = os.path.join(prompt_dir, "%s_%s.txt" % (name, version))
        if not os.path.isfile(path):
            raise TableFetchError("Prompt 不存在: %s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read().strip()

    # -------------------- 行定位（FR-3.14） --------------------

    def locate_row_by_label(self, record, label):
        """按规范化精确匹配定位单个行标签。

        返回 (行号或 None, 失败原因或 None)。重复标签属于歧义而非命中，
        与「匹配不到」一样交给仲裁处理。
        """
        target = normalize_label(label)
        if not target:
            return None, "目标标签规范化后为空"

        hits = []
        for index, candidate in enumerate(record.row_labels):
            if normalize_label(candidate) == target:
                hits.append(record.header_depth + index)

        if len(hits) == 1:
            return hits[0], None
        if not hits:
            return None, "规范化后在 %d 条 row_labels 中无匹配" % len(record.row_labels)
        return None, "规范化后有 %d 条 row_labels 完全相同（行 %s），无法唯一确定" % (
            len(hits), hits)

    def locate_rows_by_labels(self, record, labels):
        """批量定位行标签，返回 ({标签: 行号}, [(标签, 失败原因)])。"""
        located = {}
        failures = []
        for label in labels:
            row, reason = self.locate_row_by_label(record, label)
            if row is None:
                failures.append((label, reason))
            else:
                located[label] = row
        return located, failures

    def arbitrate_rows(self, record, targets):
        """把定位失败的标签交给文本模型单选仲裁，返回 ({标签: 行号}, [(标签, 原因)])。

        仲裁只允许在 labels 下标里单选（FR-3.14），下标越界或标签缺失都算失败，
        不按下标就近取值。
        """
        targets = list(targets)
        if not targets:
            return {}, []
        if not record.row_labels:
            return {}, [(t, "骨架未给出 row_labels，无仲裁依据") for t in targets]

        header_texts = [c.text for c in record.header_cells if c.text]
        payload = "\n".join([
            "【表格】",
            "title: %s" % (record.title or "(无)"),
            "header_depth: %d" % record.header_depth,
            "表头单元格文本: %s" % json.dumps(header_texts, ensure_ascii=False),
            "labels: %s" % json.dumps(record.row_labels, ensure_ascii=False),
            "targets: %s" % json.dumps(targets, ensure_ascii=False),
        ])
        messages = [{"role": "user", "content": self.locate_prompt + "\n\n" + payload}]

        try:
            response = self.client.chat_json(
                messages, model=self.text_model, stage="row_locate",
                temperature=self.config.require("solve.final_temperature"),
            )
        except QwenCallError as error:
            return {}, [(t, "仲裁调用失败: %s" % error) for t in targets]

        matches = response.get("matches") if isinstance(response, dict) else None
        if not isinstance(matches, list):
            return {}, [(t, "仲裁返回中缺少 matches 数组: %s"
                         % json.dumps(response, ensure_ascii=False)[:150]) for t in targets]

        by_target = {}
        for item in matches:
            if not isinstance(item, dict):
                continue
            key = str(item.get("target", "")).strip()
            index = item.get("index")
            if isinstance(index, bool):
                continue
            try:
                index = int(index)
            except (TypeError, ValueError):
                continue
            if key and key not in by_target:
                by_target[key] = (index, str(item.get("reason", "") or ""))

        located = {}
        failures = []
        label_count = len(record.row_labels)
        for target in targets:
            hit = by_target.get(target) or by_target.get(target.strip())
            if hit is None:
                failures.append((target, "仲裁结果中缺少该标签"))
                continue
            index, reason = hit
            if index < 0:
                failures.append((target, "仲裁判定无匹配行（index=%d，理由: %s）" % (index, reason)))
                continue
            if index >= label_count:
                failures.append((target, "仲裁返回下标 %d 越界（labels 共 %d 条）"
                                         % (index, label_count)))
                continue
            located[target] = record.header_depth + index
        return located, failures

    def fetch_for_labels(self, record, labels, cols=None, use_cache=True, arbitrate=True):
        """按行标签取数：定位 -> （必要时仲裁）-> 批量取回。

        返回 (located, failures, cells)。located 为 {标签: 行号}，failures 为
        [(标签, 原因)] 并已逐条记 RowLocateFailed；cells 为本次取回并并入
        record 的单元格。定位全失败时不发起视觉调用。
        """
        located, failures = self.locate_rows_by_labels(record, list(labels))
        if failures and arbitrate:
            arbitrated, still_failed = self.arbitrate_rows(
                record, [label for label, _ in failures])
            located.update(arbitrated)
            failures = still_failed

        for label, reason in failures:
            self.anomaly_logger.record(
                anomaly_log.ROW_LOCATE_FAILED,
                "行标签 %r 定位失败: %s" % (label, reason),
                table_id=record.table_id, file_name=record.file_name,
                page=record.page, label=label,
            )

        if not located:
            return located, failures, []

        cells = self.fetch_rows(record, sorted(set(located.values())), cols=cols,
                                use_cache=use_cache)
        return located, failures, cells

    # -------------------- 缓存（FR-3.13） --------------------

    def _cache_path(self, record, rows, cols):
        """缓存键 = (文件MD5, 页号, table_id, 目标行集合, 目标列集合, 模型, Prompt版本, max_tokens)。

        骨架本身是第一段的产物，因此第一段的 Prompt 版本也要进键：
        勘察 Prompt 变更后 header_html 与 row_labels 可能变化，旧取数结果不可复用。
        max_tokens 同样进键：输出被截断时缓存里存的是失败结果，调大上限后必须重跑。
        """
        # record.html 是取数 Prompt 的输入，表头精修会改写它；只靠 Prompt 版本
        # 无法感知这种变化，故把 html 摘要也进键，避免旧表头上的取数结果被重放
        key = "%s|%d|%s|%s|%s|%s|%s|%s|%s|%s|%s|%d" % (
            record.file_md5, record.page, record.table_id, record.render_key,
            ",".join(str(r) for r in rows),
            ",".join(str(c) for c in cols) if cols else "-",
            self.model, self.prompt_version, self.survey_prompt_version,
            self.header_prompt_version,
            hashlib.md5(record.html.encode("utf-8")).hexdigest()[:8],
            self.max_tokens,
        )
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, "%s.json" % digest)

    def _read_cache(self, record, rows, cols):
        path = self._cache_path(record, rows, cols)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write_cache(self, record, rows, cols, payload):
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self._cache_path(record, rows, cols), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    # -------------------- 调用 --------------------

    def _check_requested_rows(self, record, rows):
        """请求行必须落在数据行区间内，越界属于调用方错误，直接抛异常。"""
        for row in rows:
            if row < record.header_depth:
                raise TableFetchError(
                    "请求行 %d 落在表头区间内（header_depth=%d），表头已由第一段给出"
                    % (row, record.header_depth))
            if row >= record.row_count:
                raise TableFetchError(
                    "请求行 %d 越界：表格 %s 声明 row_count=%d"
                    % (row, record.table_id, record.row_count))

    def _check_requested_cols(self, record, cols):
        for col in cols:
            if col < 0 or col >= record.col_count:
                raise TableFetchError(
                    "请求列 %d 越界：表格 %s 声明 col_count=%d"
                    % (col, record.table_id, record.col_count))

    def _build_payload(self, record, rows, cols):
        """拼装随页图一起发给视觉模型的骨架与请求范围。"""
        lines = [
            "【表格骨架】",
            "title: %s" % (record.title or "(无)"),
            "header_depth: %d" % record.header_depth,
            "row_count: %d" % record.row_count,
            "col_count: %d" % record.col_count,
            "叶列清单（编号即列号）: %s"
            % json.dumps(leaf_names(record), ensure_ascii=False),
            "表头 HTML:",
            record.html,
            "",
            "【请求行】行号为完整表格中的绝对行号，从 0 开始；数据行自第 %d 行起" % record.header_depth,
        ]
        for row in rows:
            offset = row - record.header_depth
            if 0 <= offset < len(record.row_labels):
                lines.append("row=%d 首列标签=%s"
                             % (row, json.dumps(record.row_labels[offset], ensure_ascii=False)))
            else:
                # 骨架的 row_labels 短于数据行数时不猜标签，只给出序号定位依据
                lines.append("row=%d 首列标签在骨架中缺失，请按数据行顺序定位"
                             "（该行是第 %d 个数据行）" % (row, offset + 1))
        lines.append("")
        lines.append("requested_rows: %s" % json.dumps(list(rows)))
        lines.append("requested_cols: %s" % (
            json.dumps(list(cols)) if cols else "null（表示输出请求行的全部列）"))
        return "\n".join(lines)

    def _call_vision_raw(self, record, payload, temperature):
        """调用视觉模型，返回 (原始文本, finish_reason)。

        保留原始文本与 finish_reason 是为了让失败可诊断：length 是被 max_tokens
        截断（该调小请求范围），stop 是模型自行停止（DA-12 的退化形态）。
        """
        if not record.page_image or not os.path.isfile(record.page_image):
            raise TableFetchError(
                "表格 %s 的页图不存在: %r，无法定向取数" % (record.table_id, record.page_image))

        contents = [
            {"image": image_to_data_uri(record.page_image)},
            {"text": self.prompt + "\n\n" + payload},
        ]
        meta = self.client.vision(
            contents,
            model=self.model,
            temperature=temperature,
            max_tokens=self.max_tokens,
            stage="table_fetch",
            return_meta=True,
        )
        return meta["text"], meta["finish_reason"]

    def _extract_rows(self, raw_text, finish_reason):
        """从原始文本中提取 rows / spans，返回 (rows 或 None, spans 列表, 失败原因或 None)。"""
        truncated = "（finish_reason=length，输出被 max_tokens=%s 截断）" % self.max_tokens \
            if finish_reason == "length" else ""
        try:
            response = extract_json(raw_text)
        except QwenCallError as error:
            return None, [], "JSON 解析失败%s: %s" % (truncated, error)

        if not isinstance(response, dict):
            return None, [], "返回的 JSON 顶层不是对象，而是 %s%s" % (
                type(response).__name__, truncated)

        rows = response.get("rows")
        if not isinstance(rows, list):
            return None, [], "返回的 JSON 中缺少 rows 数组%s: %s" % (
                truncated, json.dumps(response, ensure_ascii=False)[:150])

        spans = response.get("spans") or []
        if not isinstance(spans, list):
            return None, [], "spans 字段不是数组，而是 %s%s" % (
                type(spans).__name__, truncated)
        return rows, spans, None

    def _recognize(self, record, rows, cols):
        """含重试的取数过程，返回 (raw_text, payload 或 None, error 或 None)。

        payload 为 {"rows": [...], "spans": [...]}。重试触发条件是阻断性问题：
        JSON 解析不出、rows 缺失、或一行都没返回。
        """
        payload = self._build_payload(record, rows, cols)
        raw_text, finish_reason = self._call_vision_raw(
            record, payload, self.config.require("solve.final_temperature"))
        raw_rows, raw_spans, error = self._extract_rows(raw_text, finish_reason)
        if raw_rows is not None and not raw_rows:
            error = "rows 为空数组，请求的 %d 行一行都没返回%s" % (
                len(rows), "（finish_reason=length）" if finish_reason == "length" else "")
            raw_rows = None

        if error and self.retries > 0:
            print("[TableFetch] %s 首次取数未达标（%s），以温度 %s 重试"
                  % (record.table_id, error[:110], self.retry_temperature))
            retry_text, retry_finish = self._call_vision_raw(
                record, payload, self.retry_temperature)
            retry_rows, retry_spans, retry_error = self._extract_rows(retry_text, retry_finish)
            if retry_rows is not None and not retry_rows:
                retry_error = "rows 为空数组，请求的 %d 行一行都没返回" % len(rows)
                retry_rows = None
            if retry_rows is not None:
                raw_text, raw_rows, raw_spans, error = retry_text, retry_rows, retry_spans, retry_error
            else:
                error = "%s ｜ 重试同样失败: %s" % (error, retry_error)

        if raw_rows is None:
            return raw_text, None, error
        return raw_text, {"rows": raw_rows, "spans": raw_spans}, error

    # -------------------- 单元格构造与校验（FR-3.15） --------------------

    def _build_cells(self, record, raw_rows, raw_spans, rows, cols):
        """把模型按叶列顺序返回的 values 校验为 TableCell 列表。

        返回 (accepted, dropped, corrections, row_count, col_count)。

        列号不由模型给出，而由 values 的位置确定，因此宽表上不会再出现
        「整体错位一格」这类坐标幻觉；剩下的校验是：
          行号不在请求集合内、values 长度与 col_count 不符 -> 整行丢弃并留痕
          spans 声明的跨度越出声明维度 -> 按 FR-3.9 扩大维度并留痕
          与已有单元格区域重叠         -> 该格丢弃并留痕
        """
        accepted = []
        dropped = []
        corrections = []
        row_count = record.row_count
        col_count = record.col_count

        spans_by_row = {}
        for index, item in enumerate(raw_spans or []):
            if not isinstance(item, dict):
                dropped.append("spans[%d] 不是对象，而是 %s" % (index, type(item).__name__))
                continue
            row = _coerce_index(item.get("row"))
            col = _coerce_index(item.get("col"))
            rowspan = _coerce_span(item.get("rowspan"))
            colspan = _coerce_span(item.get("colspan"))
            if row is None or col is None or rowspan is None or colspan is None:
                dropped.append("spans[%d] 字段非法: %r" % (index, item))
                continue
            spans_by_row.setdefault(row, {})[col] = (rowspan, colspan)

        occupied = set()
        for cell in record.cells:
            occupied.update(cell.covered_positions())

        for index, item in enumerate(raw_rows or []):
            label = "rows[%d]" % index
            if not isinstance(item, dict):
                dropped.append("%s 不是对象，而是 %s" % (label, type(item).__name__))
                continue
            row = _coerce_index(item.get("row"))
            if row is None:
                dropped.append("%s 行号非法: %r" % (label, item.get("row")))
                continue
            if row not in rows:
                dropped.append("%s 行号 %d 不在请求行 %s 内" % (label, row, sorted(rows)))
                continue
            values = item.get("values")
            if not isinstance(values, list):
                dropped.append("%s values 不是数组" % label)
                continue
            if len(values) > col_count:
                dropped.append("%s values 长度 %d 超过 col_count=%d，整行丢弃"
                               % (label, len(values), col_count))
                continue
            if len(values) < col_count:
                # 模型经常省略尾部的连续空单元格，实测 002#p2#t0 每行少返回
                # 最后一个空串，导致 19 行被整行丢弃；指定列取数时模型同样
                # 返回整行而不是只返回请求列，因此两种情形都按位置补齐
                corrections.append(
                    "%s values 长度 %d 少于 col_count=%d，尾部补 %d 个空单元格"
                    % (label, len(values), col_count, col_count - len(values)))
                values = list(values) + [""] * (col_count - len(values))

            spans = spans_by_row.get(row, {})
            col = 0
            while col < col_count:
                rowspan, colspan = spans.get(col, (1, 1))
                if cols is not None and col not in cols:
                    # 只取指定列时其余列不物化，但仍按跨度推进以保持对齐
                    col += colspan
                    continue
                if row + rowspan > row_count:
                    corrections.append(
                        "%s col=%d 的 row+rowspan=%d 超出声明 row_count=%d，以 spans 为准"
                        % (label, col, row + rowspan, row_count))
                    row_count = row + rowspan
                if col + colspan > col_count:
                    corrections.append(
                        "%s col=%d 的 col+colspan=%d 超出声明 col_count=%d，收敛到表宽"
                        % (label, col, col + colspan, col_count))
                    colspan = col_count - col

                positions = [(r, c)
                             for r in range(row, row + rowspan)
                             for c in range(col, col + colspan)]
                conflict = [p for p in positions if p in occupied]
                if conflict:
                    dropped.append("%s col=%d 与已接受的单元格在坐标 %s 上重叠"
                                   % (label, col, conflict[:3]))
                    col += colspan
                    continue

                occupied.update(positions)
                raw_value = values[col]
                text = collapse_whitespace(str(raw_value if raw_value is not None else ""))
                accepted.append(TableCell(
                    text=text, row=row, col=col, rowspan=rowspan, colspan=colspan,
                    raw_text=str(raw_value if raw_value is not None else ""),
                ))
                col += colspan

        return accepted, dropped, corrections, row_count, col_count

    # -------------------- OCR 交叉校验（P2，spec 8.6） --------------------

    def _ocr_cache_path(self, record):
        """OCR 文本按「页」缓存：同一页图与同一模型/Prompt 只调一次。

        OCR 输入是整页图，与请求哪些行无关，因此缓存键不含 rows/cols，
        同表多条取数请求可复用同一份 OCR 文本。
        """
        key = "%s|%d|%s|%s|%s|%d" % (
            record.file_md5, record.page, record.render_key,
            self.ocr_model, self.ocr_prompt_version, self.ocr_options.max_tokens)
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, "ocr_%s.json" % digest)

    def _read_ocr_text(self, record):
        path = self._ocr_cache_path(record)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle).get("text", "")

    def _write_ocr_text(self, record, text):
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self._ocr_cache_path(record), "w", encoding="utf-8") as handle:
            json.dump({"text": text}, handle, ensure_ascii=False, indent=2)

    def run_ocr_crosscheck(self, record, rows, cols=None, use_cache=True):
        """对本次取回范围做 OCR-结构交叉校验，结论写入 record.ocr_crosscheck。

        OCR 调用失败或结论无法判定时只留痕、不改写取数结果：取数是主流程，
        交叉是附加旁证，失败必须显式暴露但不能反过来阻断已成功的取数。
        结论本身只标记可疑 Cell，任何单元格文本都不会被本方法修改。
        """
        if not self.ocr_options.enabled:
            return None

        rows = sorted(set(rows))
        ocr_text = self._read_ocr_text(record) if use_cache else None
        if ocr_text is None:
            if not record.page_image or not os.path.isfile(record.page_image):
                self.anomaly_logger.record(
                    anomaly_log.OCR_CROSSCHECK_FAILED,
                    "页图不存在，无法执行 OCR 交叉校验",
                    table_id=record.table_id, file_name=record.file_name,
                    page=record.page)
                record.ocr_crosscheck = {
                    "checked": False,
                    "skipped": "页图不存在: %r" % record.page_image,
                    "rows": rows,
                }
                return record.ocr_crosscheck
            try:
                ocr_text = self.client.ocr(
                    record.page_image, self.ocr_prompt,
                    max_tokens=self.ocr_options.max_tokens,
                    stage="ocr_crosscheck",
                    question_type="", question_id=None)
            except QwenCallError as error:
                self.anomaly_logger.record(
                    anomaly_log.OCR_CROSSCHECK_FAILED,
                    "OCR 调用失败，跳过交叉校验: %s" % error,
                    table_id=record.table_id, file_name=record.file_name,
                    page=record.page)
                record.ocr_crosscheck = {
                    "checked": False,
                    "skipped": "OCR 调用失败: %s" % error,
                    "rows": rows,
                }
                return record.ocr_crosscheck
            self._write_ocr_text(record, ocr_text)
        else:
            self.client.ledger.record(
                stage="ocr_crosscheck", model=self.ocr_model, cached=True)

        result = ocr_crosscheck.crosscheck(
            record, ocr_text, rows, cols, self.ocr_options)
        payload = result.to_dict()
        record.ocr_crosscheck = payload

        if not result.checked:
            self.anomaly_logger.record(
                anomaly_log.OCR_CROSSCHECK_FAILED,
                "交叉校验未成立，不下结论: %s" % result.skipped,
                table_id=record.table_id, file_name=record.file_name,
                page=record.page, rows=rows)
            return payload

        if not result.consistent:
            self.anomaly_logger.record(
                anomaly_log.OCR_CELL_MISMATCH,
                "结构侧数值在 OCR 文本中缺失 %d 个，召回率 %.3f 低于阈值 %.2f"
                % (len(result.missing_in_ocr), result.recall,
                   1.0 - self.ocr_options.mismatch_ratio),
                table_id=record.table_id, file_name=record.file_name,
                page=record.page, rows=rows,
                recall=result.recall,
                missing_in_ocr=list(result.missing_in_ocr),
                extra_in_ocr=list(result.extra_in_ocr),
                suspicious_cells=[dict(item) for item in result.suspicious_cells],
            )
        return payload

    # -------------------- 主入口 --------------------

    def fetch_rows(self, record, rows, cols=None, use_cache=True):
        """按绝对行号批量取回单元格并增量并入 record，返回本次取回的单元格列表。

        is_complete=True 的表第一段已全量物化，不再取数；已取回的行也跳过，
        避免重复计费（FR-3.13）。取数失败抛 TableFetchError，不返回残缺结果。
        """
        if record.is_complete:
            return record.cells

        requested = sorted({int(r) for r in rows})
        if not requested:
            return []
        self._check_requested_rows(record, requested)

        requested_cols = None
        if cols:
            requested_cols = sorted({int(c) for c in cols})
            self._check_requested_cols(record, requested_cols)

        pending = [r for r in requested if r not in record.fetched_rows]
        if not pending:
            return []

        cached = self._read_cache(record, pending, requested_cols) if use_cache else None
        if cached is not None:
            self.client.ledger.record(stage="table_fetch", model=self.model, cached=True)
            payload = cached.get("payload")
            raw_text = cached.get("raw_text", "")
            error = cached.get("error")
        else:
            raw_text, payload, error = self._recognize(record, pending, requested_cols)
            self._write_cache(record, pending, requested_cols, {
                "payload": payload, "raw_text": raw_text, "error": error,
            })

        if payload is None:
            self.anomaly_logger.record(
                anomaly_log.TABLE_DATA_INCOMPLETE,
                "重试后仍无法取回单元格: %s" % error,
                table_id=record.table_id, file_name=record.file_name,
                page=record.page, rows=pending, raw_head=raw_text[:300],
            )
            raise TableFetchError("表格 %s 行 %s 取数失败: %s"
                                  % (record.table_id, pending, error))

        accepted, dropped, corrections, row_count, col_count = self._build_cells(
            record, payload.get("rows"), payload.get("spans"), set(pending),
            set(requested_cols) if requested_cols is not None else None)

        for message in dropped:
            self.anomaly_logger.record(
                anomaly_log.MALFORMED_TABLE,
                "定向取数丢弃单元格: %s" % message,
                table_id=record.table_id, rows=pending,
            )
        if corrections:
            self.anomaly_logger.record(
                anomaly_log.DIMENSION_CORRECTED,
                "；".join(corrections),
                table_id=record.table_id,
                final="%dx%d" % (row_count, col_count),
            )

        filled_rows = sorted({c.row for c in accepted})
        empty_rows = [r for r in pending if r not in filled_rows]
        if empty_rows:
            # 未返回单元格的行不登记进 fetched_rows，require_cells 会继续抛
            # TableDataIncomplete，缺数据在调用点暴露而不是被当成空值
            self.anomaly_logger.record(
                anomaly_log.TABLE_DATA_INCOMPLETE,
                "请求的 %d 行中有 %d 行未返回任何单元格: %s"
                % (len(pending), len(empty_rows), empty_rows),
                table_id=record.table_id, rows=empty_rows,
            )
        if not accepted:
            raise TableFetchError(
                "表格 %s 行 %s 未取回任何合法单元格（丢弃 %d 条）"
                % (record.table_id, pending, len(dropped)))

        record.row_count = row_count
        record.col_count = col_count
        # 按整行取数时全部列都拿到了，登记全部列号；指定列时只登记这些列
        target_cols = requested_cols if requested_cols is not None \
            else set(range(record.col_count))
        record.merge_fetched(accepted, rows=filled_rows, cols=target_cols)

        problems = validate_record(record)
        if problems:
            self.anomaly_logger.record(
                anomaly_log.MALFORMED_TABLE,
                "并入取数结果后结构自洽校验未通过: %s" % "; ".join(problems[:3]),
                table_id=record.table_id, rows=filled_rows,
            )

        # P2：对本次取回范围做 OCR 旁证。放在取数成功之后，只标记不改写
        self.run_ocr_crosscheck(record, filled_rows, requested_cols, use_cache)
        return accepted
