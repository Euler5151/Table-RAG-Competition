# -*- coding: utf-8 -*-
"""第一段：表格骨架勘察（FR-3.1 ~ FR-3.10）。

对每张页图调用一次 Qwen 视觉模型，产出该页全部表格的骨架：标题、逻辑行列数、
表头层数、表头 HTML、首列行标签；对单元格数不超过阈值的中小表，同一次调用里
直接全量物化（FR-3.1a），从而跳过第二段。

改造自 Phase 0 的单段实现 table_parser.py。改为骨架化的原因是 DA-12：
071.pdf 的 32x27 约 800 单元格表在 max_tokens=8192/16384/32768 三档下
finish_reason 均为 stop（模型自行停止而非被截断），提高上限无效；而该文件
10 道题实际只需表头与 4 个特定牌号行。骨架化把单次输出量压到很小，
从根上避开退化。
"""

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

from . import anomaly_log, doc_loader
from .html_table import (MalformedHTMLError, parse_html_tables, record_from_survey,
                         validate_record)
from .qwen_client import QwenCallError, extract_json, image_to_data_uri
from .table_header import HeaderRefiner

# FR-3.4 跨页续表的标题线索
_CONTINUATION_PATTERN = re.compile(r"续|（续）|\(续\)|continued|cont\.|con't", re.IGNORECASE)

# FR-3.6 单位与页码类噪声文本
_UNIT_TOKENS = {
    "元", "万元", "百万元", "亿元", "千元", "%", "％", "单位", "单位：元",
    "页", "第页", "-", "—", "/", "N/A", "NA",
}
_PAGE_NUMBER_PATTERN = re.compile(r"^\d{1,4}$")


class TableSurveyError(RuntimeError):
    """表格勘察在重试后仍然失败。"""


def _is_non_table(row_count, col_count, texts):
    """按 FR-3.6 判定是否为页眉页脚页码等非表格块。

    「文本全为页码」这条规则必须限定在单行块上：089.png 是一张纯数字的
    混淆矩阵，若不限定会把它当成页码条误删。多行多列的纯数字块是合法表格。
    """
    if row_count < 2 and col_count < 2:
        return True, "行列数均小于 2"

    meaningful = [t for t in texts if t]
    if not meaningful:
        return True, "全部单元格为空"

    if row_count == 1:
        if all(_PAGE_NUMBER_PATTERN.match(t) or t in _UNIT_TOKENS for t in meaningful):
            return True, "单行块且文本全为页码或单位"
    return False, ""


def compute_survey_confidence(record, problems):
    """给出 parse_confidence，供 FR-6.2 判断是否回退视觉通道。

    结构不自洽直接为 0。已全量物化的表沿用「声明维度超出网格越多越不可信」的
    递减规则；骨架表不适用该规则（cells 本来就只有表头，row_count 必然大于网格），
    改看骨架自身是否齐备：行标签数量必须与声明的数据行数一致，否则第二段的
    行定位会错位。
    """
    if problems:
        return 0.0

    confidence = 1.0
    if record.is_complete:
        grid_rows = max(c.row + c.rowspan - 1 for c in record.cells) + 1
        grid_cols = max(c.col + c.colspan - 1 for c in record.cells) + 1
        confidence -= min(0.3, 0.1 * max(0, record.row_count - grid_rows))
        confidence -= min(0.3, 0.1 * max(0, record.col_count - grid_cols))
        # 完整物化时 cells 是权威数据，行标签只作冗余信息，其数量不符不扣分；
        # 实测 006.pdf 八张完整表里有六张标签数与声明行数不符，若照扣会把
        # 本来可用的表压成低置信度，误导 FR-6.2 的视觉回退判定。
    else:
        expected_labels = max(0, record.row_count - record.header_depth)
        if expected_labels and len(record.row_labels) != expected_labels:
            confidence -= 0.3
        if not record.header_cells:
            confidence -= 0.3
    return round(max(0.0, confidence), 3)


def _coerce_positive_int(value):
    """把模型返回的维度值转为正整数，非法时返回 None 交由调用方显式处理。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 1:
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit() and int(text) >= 1:
            return int(text)
    return None


def _first_row_signature(record):
    """取第一行单元格文本拼成的签名，用于跨页续表判定。"""
    return "|".join(c.text for c in record.cells if c.row == 0)


class TableSurveyor:
    """第一段勘察器。"""

    def __init__(self, config, client, anomaly_logger=None, cache_dir=None,
                 prompt_dir=None):
        self.config = config
        self.client = client
        self.anomaly_logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)
        self.cache_dir = cache_dir or config.path("paths.table_cache")
        self.model = config.require("models.vision")
        self.prompt_version = config.prompt_version("table_survey")
        self.header_prompt_version = config.prompt_version("table_header")
        self.max_tokens = config.require("table_parse.max_tokens")
        self.retries = config.require("table_parse.retries")
        self.retry_temperature = config.require("table_parse.retry_temperature")
        self.full_materialize_cells = config.require("table_parse.full_materialize_cells")

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        prompt_path = os.path.join(prompt_dir, "table_survey_%s.txt" % self.prompt_version)
        if not os.path.isfile(prompt_path):
            raise TableSurveyError("表格勘察 Prompt 不存在: %s" % prompt_path)
        with open(prompt_path, "r", encoding="utf-8") as handle:
            self.prompt = handle.read().strip()

        # FR-3.16 表头精修器，只服务骨架表
        self.header_refiner = HeaderRefiner(config, client, self.anomaly_logger, prompt_dir)

    # -------------------- 缓存 --------------------

    def _cache_path(self, page_image):
        # render_key 进键：旋转策略等渲染变更会换页图内容而不换页号，
        # 不带它会把旧页图上的勘察结果重放到新页图上。
        # 表头精修 Prompt 版本也进键：精修结果随缓存一起重放，Prompt 变了必须重跑
        key = "%s|%d|%d|%s|survey|%s|%s|%s" % (
            page_image.file_md5, page_image.page, page_image.tile_index,
            page_image.render_key, self.model, self.prompt_version,
            self.header_prompt_version,
        )
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, "%s.json" % digest)

    def _read_cache(self, page_image):
        path = self._cache_path(page_image)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write_cache(self, page_image, payload):
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(self._cache_path(page_image), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    # -------------------- 调用 --------------------

    def _call_vision_raw(self, page_image, temperature):
        """调用视觉模型，返回 (原始文本, finish_reason)。

        保留原始文本是为了让 JSON 解析失败可诊断：截断、多余前后缀、围栏包裹
        这三种故障的修法完全不同。finish_reason 为 length 才是被 max_tokens
        截断，为 stop 则是模型自行停止（DA-12 的退化形态）。
        """
        contents = [
            {"image": image_to_data_uri(page_image.path)},
            {"text": self.prompt},
        ]
        meta = self.client.vision(
            contents,
            model=self.model,
            temperature=temperature,
            max_tokens=self.max_tokens,
            stage="table_survey",
            return_meta=True,
        )
        return meta["text"], meta["finish_reason"]

    def _extract_tables(self, raw_text, finish_reason=None):
        """从原始文本中提取 tables 列表，返回 (列表或 None, 失败原因或 None)。"""
        truncated = "（finish_reason=length，输出被 max_tokens=%s 截断）" % self.max_tokens \
            if finish_reason == "length" else ""
        try:
            response = extract_json(raw_text)
        except QwenCallError as error:
            return None, "JSON 解析失败%s: %s" % (truncated, error)

        if not isinstance(response, dict):
            return None, "返回的 JSON 顶层不是对象，而是 %s%s" % (
                type(response).__name__, truncated)

        tables = response.get("tables")
        if tables is None:
            return None, "返回的 JSON 中缺少 tables 字段%s: %s" % (
                truncated, json.dumps(response, ensure_ascii=False)[:150])
        if not isinstance(tables, list):
            return None, "tables 字段不是数组，而是 %s%s" % (
                type(tables).__name__, truncated)
        return tables, None

    def _recognize(self, page_image):
        """含 FR-3.3 重试的勘察过程，返回 (raw_text, tables 或 None, error 或 None)。

        重试触发条件是「阻断性问题」：JSON 解析不出来，或结构自洽校验未通过。
        维度改写、行标签数量不符这类轻微修正不触发重试——实测单页重试要多花
        约 3000 input + 1500 output token 与 30~60s，必须区分这两类。
        """
        raw_text, finish_reason = self._call_vision_raw(
            page_image, self.config.require("solve.final_temperature"))
        tables, error = self._extract_tables(raw_text, finish_reason)
        if tables is not None:
            _, problems = self._build_records(page_image, tables, log=False)
            if problems:
                error = "; ".join(problems[:3])

        if error and self.retries > 0:
            print("[TableSurvey] %s p%d 首次勘察未达标（%s），按 FR-3.3 以温度 %s 重试"
                  % (page_image.file_name, page_image.page, error[:110],
                     self.retry_temperature))
            retry_text, retry_finish = self._call_vision_raw(
                page_image, self.retry_temperature)
            retry_tables, retry_error = self._extract_tables(retry_text, retry_finish)
            if retry_tables is not None:
                _, retry_problems = self._build_records(page_image, retry_tables, log=False)
                if retry_problems:
                    retry_error = "; ".join(retry_problems[:3])
            # 重试只要能解析出 tables 就采用，即使仍有结构问题，也比完全拿不到强
            if retry_tables is not None:
                raw_text, tables, error = retry_text, retry_tables, retry_error
            else:
                error = "%s ｜ 重试同样失败: %s" % (error, retry_error)

        return raw_text, tables, error

    def survey_page_image(self, page_image, use_cache=True):
        """勘察单张页图中的全部表格，返回 TableRecord 列表。"""
        cached = self._read_cache(page_image) if use_cache else None
        if cached is not None:
            self.client.ledger.record(stage="table_survey", model=self.model, cached=True)
            tables = cached.get("tables")
            error = cached.get("error")
            raw_text = cached.get("raw_text", "")
        else:
            raw_text, tables, error = self._recognize(page_image)

        if tables is None:
            if cached is None:
                self._write_cache(page_image, {
                    "tables": tables, "raw_text": raw_text, "error": error,
                })
            self.anomaly_logger.record(
                anomaly_log.SURVEY_FAILED,
                "重试后仍无法解析出 tables: %s" % error,
                file_name=page_image.file_name, page=page_image.page,
                raw_head=raw_text[:300], raw_length=len(raw_text),
            )
            return []

        # 阻断性问题由本轮 _build_records 重新计算并逐表留痕。不使用缓存里的
        # error 字段来判定：那是写入缓存当时的代码版本给出的结论，规则变更后
        # 会变成过期信息，重放时造成重复且失真的告警。
        records, _ = self._build_records(page_image, tables, log=True)

        # FR-3.16 表头精修：只服务骨架表，原始响应随 survey 缓存一起重放
        header_raws = dict((cached or {}).get("header_refine") or {})
        records, header_raws = self._refine_headers(page_image, records, header_raws)

        if cached is None:
            self._write_cache(page_image, {
                "tables": tables, "raw_text": raw_text, "error": error,
                "header_refine": header_raws,
            })
        return records

    def _refine_headers(self, page_image, records, cached_raws):
        """FR-3.16：对骨架表逐张精修表头，返回 (records, 精修原始文本映射)。

        精修成功时整组替换 header_cells / html / header_depth / col_count，
        并按「行标签是数据行数的直接陈述」重算 row_count（FR-3.9 同款原则）；
        失败时保留第一段表头并留痕，不做猜测性修补。
        """
        raws = dict(cached_raws or {})
        for record in records:
            if record.is_complete:
                continue

            result, raw_text, error = self.header_refiner.refine(
                page_image, record, cached_raw=raws.get(record.table_id))
            if raw_text is not None:
                raws[record.table_id] = raw_text
            if result is None:
                self.anomaly_logger.record(
                    anomaly_log.MALFORMED_TABLE,
                    "表头精修失败，保留第一段表头: %s" % error,
                    table_id=record.table_id, title=record.title,
                )
                continue

            before = (record.header_depth, record.col_count, record.row_count)
            record.header_cells = result["header_cells"]
            record.cells = list(result["header_cells"])
            record.html = result["html"]
            record.header_depth = result["header_depth"]
            record.col_count = result["col_count"]
            implied = record.header_depth + len(record.row_labels)
            if implied > record.row_count:
                record.row_count = implied
            record.fetched_rows = set(range(record.header_depth))
            record.parse_confidence = compute_survey_confidence(
                record, validate_record(record))

            after = (record.header_depth, record.col_count, record.row_count)
            notes = []
            if before != after:
                notes.append("表头精修改写维度: header_depth %d->%d, col_count %d->%d, row_count %d->%d"
                             % (before[0], after[0], before[1], after[1], before[2], after[2]))
            notes.extend(result.get("corrections") or [])
            if notes:
                self.anomaly_logger.record(
                    anomaly_log.DIMENSION_CORRECTED,
                    "；".join(notes),
                    table_id=record.table_id, title=record.title,
                )
        return records, raws

    def _build_records(self, page_image, raw_tables, log=True):
        """把模型返回的表格骨架列表转成 TableRecord 列表。

        返回 (records, problems)。problems 非空表示存在阻断性结构问题，调用方
        据此决定是否按 FR-3.3 重试。log=False 时只收集不落盘，避免重试过程中
        把同一问题重复写进 anomalies.jsonl。
        """
        records = []
        problems = []
        file_stem = os.path.splitext(page_image.file_name)[0]

        for index, item in enumerate(raw_tables):
            if not isinstance(item, dict):
                problems.append("tables[%d] 不是对象，而是 %s" % (index, type(item).__name__))
                continue

            table_id = "%s#p%d#t%d" % (file_stem, page_image.page, index)
            try:
                record, blocking, corrections = self._make_record(page_image, table_id, item)
            except MalformedHTMLError as error:
                problems.append("%s HTML 解析失败: %s" % (table_id, error))
                continue

            if record is None:
                problems.append("%s %s" % (table_id, blocking))
                continue

            non_table, reason = _is_non_table(
                record.row_count, record.col_count,
                [c.text for c in record.cells] + list(record.row_labels))
            if non_table:
                if log:
                    self.anomaly_logger.record(
                        anomaly_log.NON_TABLE_BLOCK,
                        "剔除非表格块（%s）" % reason,
                        table_id=record.table_id, title=record.title,
                    )
                continue

            if log and corrections:
                self.anomaly_logger.record(
                    anomaly_log.DIMENSION_CORRECTED,
                    "；".join(corrections),
                    table_id=record.table_id, title=record.title,
                    final="%dx%d header_depth=%d is_complete=%s"
                          % (record.row_count, record.col_count,
                             record.header_depth, record.is_complete),
                )

            if blocking:
                problems.append("%s %s" % (record.table_id, blocking))
                if log:
                    self.anomaly_logger.record(
                        anomaly_log.MALFORMED_TABLE,
                        blocking,
                        table_id=record.table_id, title=record.title,
                        parse_confidence=record.parse_confidence,
                    )
            records.append(record)

        self._mark_continuations(records)
        return records, problems

    def _make_record(self, page_image, table_id, item):
        """构造单个 TableRecord，返回 (record, 阻断性问题, 轻微修正说明列表)。"""
        title = str(item.get("title", "") or "").strip()
        header_html = str(item.get("header_html", "") or "")
        complete_html = str(item.get("complete_html", "") or "")
        row_labels = item.get("row_labels") or []
        if not isinstance(row_labels, list):
            row_labels = [str(row_labels)]
        row_labels = [str(x) for x in row_labels]

        corrections = []

        declared_rows = _coerce_positive_int(item.get("row_count"))
        declared_cols = _coerce_positive_int(item.get("col_count"))
        if declared_rows is None or declared_cols is None:
            return None, ("声明的 row_count=%r / col_count=%r 非法，无法确定表格维度"
                          % (item.get("row_count"), item.get("col_count"))), corrections

        header_depth = _coerce_positive_int(item.get("header_depth"))
        if header_depth is None:
            header_depth = 1
            corrections.append("声明 header_depth=%r 非法，改用 1" % (item.get("header_depth"),))
        if header_depth > declared_rows:
            corrections.append("声明 header_depth=%d 超出 row_count=%d，收敛到 row_count"
                               % (header_depth, declared_rows))
            header_depth = declared_rows

        # FR-3.1a 一致性：模型自称的 is_complete 必须与「行列乘积是否超阈值」相符
        declared_complete = bool(item.get("is_complete"))
        cell_estimate = declared_rows * declared_cols
        expect_complete = cell_estimate <= self.full_materialize_cells
        if declared_complete != expect_complete:
            corrections.append(
                "声明 is_complete=%s 与单元格估算 %d（阈值 %d）不符，以估算为准"
                % (declared_complete, cell_estimate, self.full_materialize_cells))
        is_complete = expect_complete

        complete_parsed = None
        if is_complete:
            if not complete_html.strip():
                corrections.append("单元格估算 %d 未超阈值但 complete_html 为空，"
                                   "降级为骨架模式" % cell_estimate)
                is_complete = False
            else:
                parsed_list = parse_html_tables(complete_html)
                complete_parsed = parsed_list[0]
                if len(parsed_list) > 1:
                    corrections.append("complete_html 内含 %d 张表，只取第一张"
                                       % len(parsed_list))

        header_parsed = None
        if header_html.strip():
            header_parsed = parse_html_tables(header_html)[0]
        elif not is_complete:
            return None, "骨架模式下 header_html 为空，第二段将无行定位依据", corrections

        if is_complete and complete_parsed is not None:
            # FR-3.9：声明值不得小于 HTML 网格实际撑开的尺寸
            if declared_rows < complete_parsed.grid_row_count:
                corrections.append("声明 row_count=%d 小于 HTML 网格实际行数 %d，以网格为准"
                                   % (declared_rows, complete_parsed.grid_row_count))
            if declared_cols < complete_parsed.grid_col_count:
                corrections.append("声明 col_count=%d 小于 HTML 网格实际列数 %d，以网格为准"
                                   % (declared_cols, complete_parsed.grid_col_count))
        else:
            # 骨架模式下没有全量 HTML 可对照，row_labels 是行数的直接陈述：
            # 下标 i 对应第 header_depth + i 行，因此 header_depth + len(row_labels)
            # 就是数据行撑开的总行数。实测 071.pdf 声明 32 行而给出 35 条标签，
            # 4 + 35 = 39，与早前单段全量物化得到的 39 行网格完全吻合，
            # 说明标签比那个汇总数字更可信。沿用 FR-3.9 的「直接陈述优先」原则。
            implied_rows = header_depth + len(row_labels)
            if implied_rows > declared_rows:
                corrections.append(
                    "声明 row_count=%d 小于 row_labels 暗示的行数 %d（header_depth %d + 标签 %d），"
                    "以标签为准" % (declared_rows, implied_rows, header_depth, len(row_labels)))
                declared_rows = implied_rows

        record = record_from_survey(
            table_id=table_id,
            file_name=page_image.file_name,
            file_md5=page_image.file_md5,
            page=page_image.page,
            title=title,
            row_count=declared_rows,
            col_count=declared_cols,
            header_depth=header_depth,
            is_complete=is_complete,
            header_parsed=header_parsed,
            complete_parsed=complete_parsed,
            row_labels=row_labels,
            header_html=header_html,
            complete_html=complete_html,
            page_image=page_image.path,
            render_key=page_image.render_key,
        )

        expected_labels = max(0, record.row_count - record.header_depth)
        if expected_labels and len(record.row_labels) != expected_labels:
            corrections.append(
                "row_labels 长度 %d 与数据行数 %d（row_count %d - header_depth %d）不符"
                % (len(record.row_labels), expected_labels,
                   record.row_count, record.header_depth))

        problems = validate_record(record)
        record.parse_confidence = compute_survey_confidence(record, problems)

        blocking = None
        if problems:
            blocking = "结构自洽校验未通过: %s" % "; ".join(problems[:3])
        return record, blocking, corrections

    def _mark_continuations(self, records):
        """按 FR-3.4 标记跨页续表，只做标记不做物理合并。"""
        previous_last = None
        for record in records:
            if previous_last is not None and record.page == previous_last.page + 1:
                if _CONTINUATION_PATTERN.search(record.title or ""):
                    record.continued_from = previous_last.table_id
                elif (
                    record.col_count == previous_last.col_count
                    and _first_row_signature(record) == _first_row_signature(previous_last)
                    and _first_row_signature(record)
                ):
                    record.continued_from = previous_last.table_id
            previous_last = record

    # -------------------- 文档级入口 --------------------

    def survey_document(self, path, use_cache=True):
        """装载单个文档并勘察其中全部表格（串行）。"""
        pages = doc_loader.load_document(path, self.config,
                                         self.config.path("paths.page_image_cache"))
        records = []
        for page_image in pages:
            records.extend(self.survey_page_image(page_image, use_cache=use_cache))
        return records

    def survey_documents(self, paths, use_cache=True, max_workers=None):
        """并发勘察多个文档，返回 {路径: [TableRecord]}。

        实际并发度由 qwen_client 内的 semaphore 与令牌桶兜住，这里的线程池
        只负责把串行等待变成并行等待。实测 96 页串行需 52.6 分钟、并发 4 约
        13.1 分钟，因此文档层必须并发。
        """
        workers = max_workers or self.config.require("runtime.concurrency")
        results = {}

        def work(path):
            pages = doc_loader.load_document(
                path, self.config, self.config.path("paths.page_image_cache"))
            return path, pages

        # 先并发完成本地渲染（无 API 调用），再并发提交云端勘察
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rendered = list(pool.map(work, paths))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            for path, pages in rendered:
                for page_image in pages:
                    futures[pool.submit(self.survey_page_image, page_image, use_cache)] = \
                        (path, page_image)
                results.setdefault(path, [])
            for future, (path, _page_image) in futures.items():
                results[path].extend(future.result())

        for path in results:
            results[path].sort(key=lambda r: (r.page, r.table_id))
            self._mark_continuations(results[path])
        return results
