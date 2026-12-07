# -*- coding: utf-8 -*-
"""配置装载与校验。

对应 spec FR-11：全部模型名、Prompt 版本号、阈值、路径、采样次数、并发度
集中在 config.yaml，本模块负责装载、键位校验、相对路径解析与派生对象构造。

校验遵循 RC-1 / RC-3：生成式模型名必须命中 qwen 前缀白名单，
embedding 与 rerank 模型名必须落在百炼云端服务的显式清单内。
校验失败一律抛 ConfigError，不做默认值兜底。
"""

import os

import yaml

from .normalizer import NormalizeOptions
from .ocr_crosscheck import OcrCrosscheckOptions
from .question_loader import ANSWER_FORMATS
from .recheck import RecheckOptions
from .rules import RulesOptions

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")


class ConfigError(ValueError):
    """配置缺失、类型错误或违反赛题硬性约束。"""


# 必填键位及其期望类型。嵌套键用点号表示
REQUIRED_KEYS = {
    "models.vision": str,
    "models.text": str,
    "models.text_api": str,
    "models.text_enable_thinking": bool,
    "models.header_depth": str,
    "models.embedding": str,
    "models.rerank": str,
    "models.generation_prefixes": list,
    "models.embedding_allowlist": list,
    "models.rerank_allowlist": list,
    "paths.dataset_dir": str,
    "paths.files_subdir": str,
    "paths.questions_file": str,
    "paths.prompts_dir": str,
    "paths.cache_dir": str,
    "paths.page_image_cache": str,
    "paths.table_cache": str,
    "paths.fetch_cache": str,
    "paths.page_context_cache": str,
    "paths.text_layer_cache": str,
    "paths.response_cache": str,
    "paths.output_dir": str,
    "paths.table_store_jsonl": str,
    "paths.table_store_db": str,
    "paths.page_context_jsonl": str,
    "paths.locate_detail": str,
    "paths.solve_detail": str,
    "runtime.concurrency": int,
    "runtime.qps": (int, float),
    "runtime.burst": int,
    "runtime.timeout": (int, float),
    "runtime.max_retries": int,
    "runtime.backoff_base": (int, float),
    "runtime.backoff_max": (int, float),
    "runtime.retry_status_codes": list,
    "render.dpi": int,
    "render.min_long_edge": int,
    "render.max_long_edge": int,
    "render.max_pixels": int,
    "render.tile_aspect_threshold": (int, float),
    "render.tile_overlap_ratio": (int, float),
    "render.image_extensions": list,
    "solve.samples": int,
    "solve.sample_temperature": (int, float),
    "solve.final_temperature": (int, float),
    "solve.consistency_threshold": (int, float),
    "solve.vision_fallback_confidence": (int, float),
    "solve.vision_intent_keywords": list,
    "solve.answer_max_tokens": int,
    "solve.plan_max_tokens": int,
    "normalize.strip_thousands": bool,
    "normalize.collapse_whitespace": bool,
    "normalize.json_compact": bool,
    "normalize.json_ensure_ascii": bool,
    "normalize.strip_explanatory_prefix": bool,
    "normalize.strip_currency_units": bool,
    "structure.header_depth_tie_policy": str,
    "retriever.hybrid_alpha": (int, float),
    "retriever.fusion": str,
    "retriever.initial_k": int,
    "retriever.final_k": int,
    "retriever.arbitrate_confidence": (int, float),
    "retriever.embedding_batch_size": int,
    "prompt_versions.table_survey": str,
    "prompt_versions.table_fetch": str,
    "prompt_versions.row_locate": str,
    "prompt_versions.table_header": str,
    "prompt_versions.page_context": str,
    "prompt_versions.table_locate": str,
    "prompt_versions.extract_text": str,
    "prompt_versions.extract_vision": str,
    "prompt_versions.thinking_plan": str,
    "table_parse.max_tokens": int,
    "table_parse.retries": int,
    "table_parse.full_materialize_cells": int,
    "table_parse.fetch_max_tokens": int,
    "page_context.max_tokens": int,
    "page_context.retries": int,
    "text_layer.min_chars": int,
    "text_layer.min_meaningful_ratio": (int, float),
    "text_layer.min_printable_ratio": (int, float),
    "text_layer.max_garbled_ratio": (int, float),
    # spec 8.6 P0 业务规则引擎
    "rules.enabled": bool,
    "rules.total_rel_tolerance": (int, float),
    "rules.total_abs_tolerance": (int, float),
    "rules.total_row_keywords": list,
    "rules.percentage_keywords": list,
    "rules.date_question_keywords": list,
    "rules.date_formats": list,
    "rules.flag_negative_number": bool,
    # spec 8.6 P1 分歧样本交叉复核
    "recheck.enabled": bool,
    "recheck.trigger_consistency_below": (int, float),
    "recheck.formats": list,
    "recheck.samples": int,
    "recheck.confirm_consistency": (int, float),
    "recheck.max_string_chars": int,
    # spec 8.6 P2 OCR-结构交叉校验
    "models.vision_ocr": str,
    "ocr_crosscheck.enabled": bool,
    "ocr_crosscheck.max_tokens": int,
    "ocr_crosscheck.min_tokens": int,
    "ocr_crosscheck.mismatch_ratio": (int, float),
    "prompt_versions.ocr_extract": str,
}

# 需要按项目根目录解析为绝对路径的键
PATH_KEYS = (
    "paths.dataset_dir",
    "paths.prompts_dir",
    "paths.cache_dir",
    "paths.page_image_cache",
    "paths.table_cache",
    "paths.response_cache",
    "paths.output_dir",
    "paths.text_layer_cache",
)


def _lookup(data, dotted_key):
    """按点号路径取值，缺失时抛 ConfigError。"""
    node = data
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError("config.yaml 缺少必填键: %s" % dotted_key)
        node = node[part]
    return node


def _resolve_path(raw_path):
    """把相对路径按项目根目录解析为绝对路径并规范化分隔符。"""
    if os.path.isabs(raw_path):
        return os.path.normpath(raw_path)
    return os.path.normpath(os.path.join(PROJECT_ROOT, raw_path))


def _validate_types(data):
    """校验必填键存在且类型正确。bool 是 int 的子类，需单独排除。"""
    for dotted_key, expected in REQUIRED_KEYS.items():
        value = _lookup(data, dotted_key)
        if isinstance(expected, tuple):
            ok = isinstance(value, expected) and not isinstance(value, bool)
        elif expected is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = isinstance(value, expected)
        if not ok:
            raise ConfigError(
                "配置键 %s 类型错误: 期望 %s，实际 %s（%r）"
                % (dotted_key, expected, type(value).__name__, value)
            )


def _validate_model_whitelist(data):
    """RC-1 / RC-3 模型白名单校验。"""
    prefixes = tuple(_lookup(data, "models.generation_prefixes"))
    if not prefixes:
        raise ConfigError("models.generation_prefixes 不得为空，否则无法执行 RC-1 校验")

    for key in ("models.vision", "models.text", "models.header_depth",
                "models.vision_ocr"):
        model = _lookup(data, key)
        if not model.startswith(prefixes):
            raise ConfigError(
                "违反 RC-1：%s=%r 未命中 Qwen 前缀白名单 %s" % (key, model, list(prefixes))
            )

    text_api = _lookup(data, "models.text_api")
    if text_api not in ("dashscope", "compatible"):
        raise ConfigError(
            "models.text_api 只能是 dashscope 或 compatible，实际 %r" % (text_api,))

    embedding = _lookup(data, "models.embedding")
    if embedding not in _lookup(data, "models.embedding_allowlist"):
        raise ConfigError("违反 RC-3：models.embedding=%r 不在百炼允许清单内" % embedding)

    rerank = _lookup(data, "models.rerank")
    if rerank not in _lookup(data, "models.rerank_allowlist"):
        raise ConfigError("违反 RC-3：models.rerank=%r 不在百炼允许清单内" % rerank)


def _validate_ranges(data):
    """数值范围与取值域校验。"""
    checks = (
        ("runtime.concurrency", lambda v: v >= 1, "必须 >= 1"),
        ("runtime.qps", lambda v: v > 0, "必须 > 0"),
        ("runtime.burst", lambda v: v >= 1, "必须 >= 1"),
        ("runtime.timeout", lambda v: v > 0, "必须 > 0"),
        ("runtime.max_retries", lambda v: v >= 0, "必须 >= 0"),
        ("render.dpi", lambda v: 50 <= v <= 1200, "必须在 50~1200 之间"),
        ("render.min_long_edge", lambda v: v >= 1, "必须 >= 1"),
        # 百炼视觉模型 image_tokens 上限 2496，按 32x32 像素折 1 token 即 2555904 px
        ("render.max_pixels", lambda v: 1 <= v <= 2555904, "必须在 1~2555904（2496 token 封顶）之间"),
        ("render.tile_overlap_ratio", lambda v: 0 <= v < 0.5, "必须在 [0, 0.5) 之间"),
        ("solve.samples", lambda v: v >= 1, "必须 >= 1"),
        ("solve.sample_temperature", lambda v: v > 0, "FR-8.1 要求采样温度 > 0"),
        ("solve.consistency_threshold", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("solve.vision_fallback_confidence", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("retriever.hybrid_alpha", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("retriever.arbitrate_confidence", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        # 百炼单次上限 25，见 spec FR-12.3
        ("retriever.embedding_batch_size", lambda v: 1 <= v <= 16, "必须在 1~16 之间"),
        # DA-12：单页约 300 单元格以上 qwen3-vl-plus 输出退化风险显著上升
        ("table_parse.full_materialize_cells", lambda v: 1 <= v <= 300,
         "必须在 1~300 之间，超过 300 会进入 DA-12 的退化高风险区"),
        ("table_parse.max_tokens", lambda v: v >= 1, "必须 >= 1"),
        ("table_parse.fetch_max_tokens", lambda v: v >= 1, "必须 >= 1"),
        ("table_parse.retries", lambda v: v >= 0, "必须 >= 0"),
        ("page_context.max_tokens", lambda v: v >= 1, "必须 >= 1"),
        ("page_context.retries", lambda v: v >= 0, "必须 >= 0"),
        ("text_layer.min_chars", lambda v: v >= 0, "必须 >= 0"),
        ("text_layer.min_meaningful_ratio", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("text_layer.min_printable_ratio", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("text_layer.max_garbled_ratio", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("rules.total_rel_tolerance", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("rules.total_abs_tolerance", lambda v: v >= 0, "必须 >= 0"),
        ("recheck.trigger_consistency_below", lambda v: 0 < v <= 1,
         "必须在 (0, 1] 之间"),
        ("recheck.samples", lambda v: v >= 1, "必须 >= 1"),
        ("recheck.confirm_consistency", lambda v: 0 <= v <= 1, "必须在 [0, 1] 之间"),
        ("recheck.max_string_chars", lambda v: v >= 1, "必须 >= 1"),
        ("ocr_crosscheck.max_tokens", lambda v: v >= 1, "必须 >= 1"),
        ("ocr_crosscheck.min_tokens", lambda v: v >= 1, "必须 >= 1"),
        ("ocr_crosscheck.mismatch_ratio", lambda v: 0 <= v < 1, "必须在 [0, 1) 之间"),
    )
    for dotted_key, predicate, message in checks:
        value = _lookup(data, dotted_key)
        if not predicate(value):
            raise ConfigError("配置键 %s=%r 非法：%s" % (dotted_key, value, message))

    if _lookup(data, "render.min_long_edge") > _lookup(data, "render.max_long_edge"):
        raise ConfigError("render.min_long_edge 不得大于 render.max_long_edge")

    if _lookup(data, "retriever.fusion") not in ("weighted", "rrf"):
        raise ConfigError("retriever.fusion 只能是 weighted 或 rrf")

    if _lookup(data, "structure.header_depth_tie_policy") not in ("smaller", "larger"):
        raise ConfigError("structure.header_depth_tie_policy 只能是 smaller 或 larger")

    extensions = _lookup(data, "render.image_extensions")
    if ".webp" not in extensions:
        raise ConfigError("违反 DA-5：render.image_extensions 必须包含 .webp")
    for ext in extensions:
        if not ext.startswith("."):
            raise ConfigError("render.image_extensions 中的 %r 必须以点号开头" % ext)

    override = data["structure"].get("header_depth_override")
    if override is not None and (not isinstance(override, int) or override < 1):
        raise ConfigError("structure.header_depth_override 必须是 >= 1 的整数或 null")

    # rules 段：关键词与日期格式列表不得为空，且元素必须是非空字符串；
    # 空列表会让对应规则静默失效，违反「不兜底」纪律，故在校验阶段直接拦截
    for key in ("rules.total_row_keywords", "rules.percentage_keywords",
                "rules.date_question_keywords", "rules.date_formats"):
        items = _lookup(data, key)
        if not items:
            raise ConfigError("配置键 %s 不得为空列表" % key)
        if not all(isinstance(item, str) and item for item in items):
            raise ConfigError("配置键 %s 的元素必须是非空字符串" % key)

    # recheck 段：格式清单必须非空且落在合法 answer_format 内，
    # 拼错的格式会让复核对全部题目静默失效，故在校验阶段拦截
    formats = _lookup(data, "recheck.formats")
    if not formats:
        raise ConfigError("配置键 recheck.formats 不得为空列表")
    for item in formats:
        if item not in ANSWER_FORMATS:
            raise ConfigError(
                "配置键 recheck.formats 含非法答案格式 %r，合法取值 %s"
                % (item, list(ANSWER_FORMATS)))

    # 提级后的置信不得低于触发阈值，否则「提置信」实际是降置信
    trigger = _lookup(data, "recheck.trigger_consistency_below")
    confirm = _lookup(data, "recheck.confirm_consistency")
    if confirm < trigger:
        raise ConfigError(
            "recheck.confirm_consistency=%r 不得低于 recheck.trigger_consistency_below=%r"
            % (confirm, trigger))


class Config:
    """配置访问对象。"""

    def __init__(self, data, source_path):
        self._data = data
        self.source_path = source_path

    @property
    def data(self):
        return self._data

    def section(self, name):
        """取整个配置段，返回 dict。"""
        value = self._data.get(name)
        if not isinstance(value, dict):
            raise ConfigError("配置段 %s 缺失或不是映射" % name)
        return value

    def get(self, dotted_key, default=None):
        """按点号路径取值，缺失时返回 default。"""
        node = self._data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted_key):
        """按点号路径取值，缺失时抛 ConfigError。"""
        return _lookup(self._data, dotted_key)

    def path(self, dotted_key):
        """取路径类配置，返回已解析的绝对路径。"""
        return _resolve_path(self.require(dotted_key))

    @property
    def dataset_files_dir(self):
        """赛题 files 目录的绝对路径。"""
        return os.path.join(self.path("paths.dataset_dir"), self.require("paths.files_subdir"))

    @property
    def questions_path(self):
        """tests.xlsx 的绝对路径。"""
        return os.path.join(self.path("paths.dataset_dir"), self.require("paths.questions_file"))

    def prompt_version(self, name):
        """取 Prompt 版本号，用于缓存键与产物追溯（FR-12.4）。"""
        versions = self.section("prompt_versions")
        if name not in versions:
            raise ConfigError("prompt_versions 中未定义 %s" % name)
        return versions[name]

    def normalize_options(self):
        """构造 normalizer.NormalizeOptions，开关值直接来自配置（FR-7.7）。"""
        section = self.section("normalize")
        return NormalizeOptions(
            strip_thousands=section["strip_thousands"],
            collapse_whitespace=section["collapse_whitespace"],
            json_compact=section["json_compact"],
            json_ensure_ascii=section["json_ensure_ascii"],
            strip_explanatory_prefix=section["strip_explanatory_prefix"],
            strip_currency_units=section["strip_currency_units"],
        )

    def rules_options(self):
        """构造 rules.RulesOptions，值直接来自配置（spec 8.6 P0）。"""
        section = self.section("rules")
        return RulesOptions(
            enabled=section["enabled"],
            total_rel_tolerance=section["total_rel_tolerance"],
            total_abs_tolerance=section["total_abs_tolerance"],
            total_row_keywords=tuple(section["total_row_keywords"]),
            percentage_keywords=tuple(section["percentage_keywords"]),
            date_question_keywords=tuple(section["date_question_keywords"]),
            date_formats=tuple(section["date_formats"]),
            flag_negative_number=section["flag_negative_number"],
        )

    def recheck_options(self):
        """构造 recheck.RecheckOptions，值直接来自配置（spec 8.6 P1）。"""
        section = self.section("recheck")
        return RecheckOptions(
            enabled=section["enabled"],
            trigger_consistency_below=section["trigger_consistency_below"],
            formats=tuple(section["formats"]),
            samples=section["samples"],
            confirm_consistency=section["confirm_consistency"],
            max_string_chars=section["max_string_chars"],
        )

    def ocr_options(self):
        """构造 ocr_crosscheck.OcrCrosscheckOptions（spec 8.6 P2）。"""
        section = self.section("ocr_crosscheck")
        return OcrCrosscheckOptions(
            enabled=section["enabled"],
            max_tokens=section["max_tokens"],
            min_tokens=section["min_tokens"],
            mismatch_ratio=section["mismatch_ratio"],
        )

    def ensure_output_dirs(self):
        """创建缓存与产物目录，返回 output 目录绝对路径。"""
        for key in (
            "paths.cache_dir",
            "paths.page_image_cache",
            "paths.table_cache",
            "paths.fetch_cache",
            "paths.page_context_cache",
            "paths.response_cache",
            "paths.output_dir",
            "paths.text_layer_cache",
        ):
            os.makedirs(self.path(key), exist_ok=True)
        return self.path("paths.output_dir")


def load_config(path=None):
    """装载并校验配置，返回 Config 对象。"""
    config_path = os.path.abspath(path) if path else DEFAULT_CONFIG_PATH
    if not os.path.exists(config_path):
        raise ConfigError("配置文件不存在: %s" % config_path)

    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ConfigError("配置文件顶层必须是映射: %s" % config_path)

    _validate_types(data)
    _validate_model_whitelist(data)
    _validate_ranges(data)

    return Config(data, config_path)
