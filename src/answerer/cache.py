# -*- coding: utf-8 -*-
"""FR-8.5 采样响应缓存。

同一 (题目 id, 通道, Prompt 版本, 模型, 采样序号, 上下文摘要) 的原始响应落盘，
重跑投票或只翻转规范化开关时不重复计费。缓存键包含上下文摘要，表格补取或
Prompt 变更后不会重放到旧答案。
"""

import hashlib
import json
import os


class SampleCache:
    """按内容摘要存取单次模型响应。"""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _path(self, key_parts):
        key = "|".join(str(part) for part in key_parts)
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, "%s.json" % digest), key

    def load(self, key_parts):
        """命中返回缓存 payload（dict），未命中返回 None。"""
        path, _key = self._path(key_parts)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def save(self, key_parts, payload):
        """原子写缓存，避免中断留下半截 JSON。"""
        path, key = self._path(key_parts)
        payload = dict(payload)
        payload["_key"] = key
        temp = path + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temp, path)
