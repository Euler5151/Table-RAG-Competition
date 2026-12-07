# -*- coding: utf-8 -*-
"""FR-4 表格库：JSONL + SQLite 双写与检索。

JSONL 是人工检查与 diff 的主产物，每行一条完整 TableRecord / PageContextRecord；
SQLite 只存检索需要的列（table_id / file_name / file_md5 / page / title）加一个
payload JSON 列，供按 file_md5 / title / table_id 快速取回，避免全量扫描 JSONL。

惰性语义（spec 4.4）在落盘时同样保留：is_complete=False 的记录只存已物化的
cells（表头 + 第二段已取回部分）与 fetched_rows / fetched_cols，读回后
require_cells() 仍会对未物化的行列抛 TableDataIncomplete。
"""

import json
import os
import sqlite3
from typing import List, Optional

from .html_table import TableCell, TableRecord
from .page_context import MarkedText, PageContextRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tables (
    table_id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    file_md5 TEXT NOT NULL,
    page INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    row_count INTEGER NOT NULL,
    col_count INTEGER NOT NULL,
    header_depth INTEGER NOT NULL,
    is_complete INTEGER NOT NULL,
    parse_confidence REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tables_file_md5 ON tables (file_md5);
CREATE INDEX IF NOT EXISTS idx_tables_file_name ON tables (file_name);
CREATE INDEX IF NOT EXISTS idx_tables_title ON tables (title);

CREATE TABLE IF NOT EXISTS page_contexts (
    file_md5 TEXT NOT NULL,
    page INTEGER NOT NULL,
    file_name TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (file_md5, page)
);
"""


def table_to_dict(record):
    """TableRecord -> 可 JSON 序列化的 dict（固定键序，便于 diff）。"""
    return {
        "table_id": record.table_id,
        "file_name": record.file_name,
        "file_md5": record.file_md5,
        "page": record.page,
        "row_count": record.row_count,
        "col_count": record.col_count,
        "cells": [
            {"text": c.text, "row": c.row, "col": c.col,
             "rowspan": c.rowspan, "colspan": c.colspan, "raw_text": c.raw_text}
            for c in record.cells
        ],
        "title": record.title,
        "page_image": record.page_image,
        "html": record.html,
        "markdown": record.markdown,
        "continued_from": record.continued_from,
        "header_depth": record.header_depth,
        "source": record.source,
        "parse_confidence": record.parse_confidence,
        "header_cells": [
            {"text": c.text, "row": c.row, "col": c.col,
             "rowspan": c.rowspan, "colspan": c.colspan, "raw_text": c.raw_text}
            for c in record.header_cells
        ],
        "row_labels": list(record.row_labels),
        "is_complete": record.is_complete,
        "fetched_rows": sorted(record.fetched_rows),
        "fetched_cols": sorted(record.fetched_cols),
        "render_key": record.render_key,
    }


def table_from_dict(payload):
    """dict -> TableRecord。"""
    def cells(key):
        return [
            TableCell(
                text=item.get("text", ""),
                row=int(item["row"]), col=int(item["col"]),
                rowspan=int(item.get("rowspan", 1)), colspan=int(item.get("colspan", 1)),
                raw_text=item.get("raw_text", ""),
            )
            for item in payload.get(key, [])
        ]

    return TableRecord(
        table_id=payload["table_id"],
        file_name=payload["file_name"],
        file_md5=payload["file_md5"],
        page=int(payload["page"]),
        row_count=int(payload["row_count"]),
        col_count=int(payload["col_count"]),
        cells=cells("cells"),
        title=payload.get("title", ""),
        page_image=payload.get("page_image", ""),
        html=payload.get("html", ""),
        markdown=payload.get("markdown", ""),
        continued_from=payload.get("continued_from", ""),
        header_depth=int(payload.get("header_depth", 1)),
        source=payload.get("source", "vlm_survey"),
        parse_confidence=float(payload.get("parse_confidence", 0.0)),
        header_cells=cells("header_cells"),
        row_labels=list(payload.get("row_labels", [])),
        is_complete=bool(payload.get("is_complete", False)),
        fetched_rows=set(payload.get("fetched_rows", [])),
        fetched_cols=set(payload.get("fetched_cols", [])),
        render_key=payload.get("render_key", ""),
    )


def page_context_to_dict(record):
    return record.to_dict()


def page_context_from_dict(payload):
    def marks(key, side=False):
        return [
            MarkedText(
                text=item.get("text", ""),
                position="" if side else item.get("position", ""),
                side=item.get("side", "") if side else "",
            )
            for item in payload.get(key, [])
        ]

    return PageContextRecord(
        file_name=payload["file_name"],
        file_md5=payload["file_md5"],
        page=int(payload["page"]),
        page_image=payload.get("page_image", ""),
        corner_marks=marks("corner_marks"),
        vertical_texts=marks("vertical_texts", side=True),
        header_footer=marks("header_footer"),
        main_table_count=int(payload.get("main_table_count", 0)),
        has_continuation=bool(payload.get("has_continuation", False)),
        layout_description=payload.get("layout_description", ""),
        page_count=int(payload.get("page_count", 1)),
        orientation=int(payload.get("orientation", 0)),
        source=payload.get("source", "vlm_page_context"),
    )


class TableStore:
    """表格库读写器。jsonl 追加写、sqlite upsert；reset 清空两者。"""

    def __init__(self, jsonl_path, db_path, page_context_jsonl=None):
        self.jsonl_path = jsonl_path
        self.db_path = db_path
        self.page_context_jsonl = page_context_jsonl
        for path in (jsonl_path, db_path):
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
        if page_context_jsonl:
            directory = os.path.dirname(page_context_jsonl)
            if directory:
                os.makedirs(directory, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def reset(self):
        """清空双写产物，供一次 parse 运行从头建库。"""
        self._conn.executescript("DELETE FROM tables; DELETE FROM page_contexts;")
        self._conn.commit()
        for path in (self.jsonl_path, self.page_context_jsonl):
            if path and os.path.exists(path):
                os.remove(path)

    # -------------------- 写 --------------------

    def add_tables(self, records):
        """追加一批 TableRecord 到 JSONL 并 upsert 到 SQLite。"""
        if not records:
            return
        with open(self.jsonl_path, "a", encoding="utf-8") as handle:
            for record in records:
                payload = table_to_dict(record)
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._conn.execute(
                    """INSERT INTO tables (table_id, file_name, file_md5, page, title,
                         row_count, col_count, header_depth, is_complete,
                         parse_confidence, payload)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(table_id) DO UPDATE SET
                         file_name=excluded.file_name, file_md5=excluded.file_md5,
                         page=excluded.page, title=excluded.title,
                         row_count=excluded.row_count, col_count=excluded.col_count,
                         header_depth=excluded.header_depth,
                         is_complete=excluded.is_complete,
                         parse_confidence=excluded.parse_confidence,
                         payload=excluded.payload""",
                    (record.table_id, record.file_name, record.file_md5, record.page,
                     record.title, record.row_count, record.col_count,
                     record.header_depth, 1 if record.is_complete else 0,
                     record.parse_confidence, json.dumps(payload, ensure_ascii=False)),
                )
        self._conn.commit()

    def add_page_contexts(self, records):
        if not records:
            return
        if self.page_context_jsonl:
            with open(self.page_context_jsonl, "a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(page_context_to_dict(record),
                                            ensure_ascii=False) + "\n")
        for record in records:
            payload = page_context_to_dict(record)
            self._conn.execute(
                """INSERT INTO page_contexts (file_md5, page, file_name, payload)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(file_md5, page) DO UPDATE SET
                     file_name=excluded.file_name, payload=excluded.payload""",
                (record.file_md5, record.page, record.file_name,
                 json.dumps(payload, ensure_ascii=False)),
            )
        self._conn.commit()

    # -------------------- 读 --------------------

    def tables_for_file(self, file_name=None, file_md5=None):
        """按文件名或内容 MD5 取回该文件全部表格，按 (page, table_id) 排序。"""
        if file_md5 is not None:
            rows = self._conn.execute(
                "SELECT payload FROM tables WHERE file_md5 = ? ORDER BY page, table_id",
                (file_md5,),
            ).fetchall()
        elif file_name is not None:
            rows = self._conn.execute(
                "SELECT payload FROM tables WHERE file_name = ? ORDER BY page, table_id",
                (file_name,),
            ).fetchall()
        else:
            raise ValueError("tables_for_file 需要 file_name 或 file_md5 之一")
        return [table_from_dict(json.loads(row[0])) for row in rows]

    def table_by_id(self, table_id) -> Optional[TableRecord]:
        row = self._conn.execute(
            "SELECT payload FROM tables WHERE table_id = ?", (table_id,),
        ).fetchone()
        return table_from_dict(json.loads(row[0])) if row else None

    def tables_by_title(self, title):
        rows = self._conn.execute(
            "SELECT payload FROM tables WHERE title = ? ORDER BY page, table_id",
            (title,),
        ).fetchall()
        return [table_from_dict(json.loads(row[0])) for row in rows]

    def all_tables(self) -> List[TableRecord]:
        rows = self._conn.execute(
            "SELECT payload FROM tables ORDER BY file_name, page, table_id",
        ).fetchall()
        return [table_from_dict(json.loads(row[0])) for row in rows]

    def file_stats(self):
        """每个文件的表数，供 FR-5.2 单表短路判断。"""
        rows = self._conn.execute(
            "SELECT file_name, COUNT(*) FROM tables GROUP BY file_name",
        ).fetchall()
        return {name: count for name, count in rows}

    def page_context(self, file_md5, page) -> Optional[PageContextRecord]:
        row = self._conn.execute(
            "SELECT payload FROM page_contexts WHERE file_md5 = ? AND page = ?",
            (file_md5, page),
        ).fetchone()
        return page_context_from_dict(json.loads(row[0])) if row else None

    def page_contexts_for_file(self, file_md5) -> List[PageContextRecord]:
        rows = self._conn.execute(
            "SELECT payload FROM page_contexts WHERE file_md5 = ? ORDER BY page",
            (file_md5,),
        ).fetchall()
        return [page_context_from_dict(json.loads(row[0])) for row in rows]
