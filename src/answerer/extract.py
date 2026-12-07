# -*- coding: utf-8 -*-
"""FR-6.2 extract 题作答（文本通道）。

流程：
  1. 取数前置：从题目文本识别行标签，触发第二段定向取回（FR-3.12 合并同表多题）；
  2. 渲染上下文：表格文本视图 + 页面上下文文本（FR-6.4 的方位题复用同一通道）；
  3. 按 FR-8.1 采样 N 次，原始响应逐条缓存（FR-8.5），交给 voting 做规范化后表决。

视觉回退不在这里判断：由 question_router 依据定位结果、解析置信度与视觉关键词决定。
"""

import os

from .. import table_view
from . import AnswerError
from .cache import SampleCache
from .context import context_digest, payload_line, prefetch_for_question
from .vision import VisionDirectAnswerer


class ExtractAnswerer:
    """extract 题的文本通道作答器。"""

    def __init__(self, config, client, fetcher, anomaly_logger=None,
                 prompt_dir=None, cache=None, vision=None):
        self.config = config
        self.client = client
        self.fetcher = fetcher
        self.anomaly_logger = anomaly_logger
        self.model = config.require("models.text")
        self.max_tokens = config.require("solve.answer_max_tokens")
        self.sample_temperature = config.require("solve.sample_temperature")
        self.prompt_version = config.prompt_version("extract_text")
        self.cache = cache or SampleCache(config.path("paths.response_cache"))

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        path = os.path.join(prompt_dir, "extract_text_%s.txt" % self.prompt_version)
        if not os.path.isfile(path):
            raise AnswerError("extract 文本 Prompt 不存在: %s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            self.prompt = handle.read().strip()

        self.vision = vision or VisionDirectAnswerer(
            config, client, anomaly_logger, prompt_dir=prompt_dir, cache=self.cache)

    def build_context(self, records, page_contexts):
        """拼装表格与页面上下文文本块。"""
        sections = []
        if records:
            sections.append("【表格上下文】\n" + table_view.render_records(records))
        else:
            sections.append("【表格上下文】\n（该文件没有可用的表格识别结果）")
        page_text = table_view.render_page_contexts(page_contexts)
        if page_text:
            sections.append("【页面上下文】\n" + page_text)
        return "\n\n".join(sections)

    def answer(self, question, records, page_contexts, samples, use_cache=True,
               stage="answer_extract_text", temperature=None):
        """返回 {"samples", "channel", "prefetch", "context_chars"}。

        temperature 供 P1 复核复用：复核只需要一份确定性读数，
        用 solve.final_temperature 避免再次引入采样噪声。
        """
        prefetch = prefetch_for_question(question, records, self.fetcher, use_cache)
        context = self.build_context(records, page_contexts)
        prompt_text = "%s\n\n%s\n\n%s" % (
            self.prompt, payload_line(question), context)
        digest = context_digest(prompt_text)
        messages = [{"role": "user", "content": prompt_text}]
        sample_temperature = (self.sample_temperature
                              if temperature is None else temperature)

        results = []
        for index in range(samples):
            key = (question.id, stage, self.prompt_version, self.model,
                   index, digest)
            cached = self.cache.load(key) if use_cache else None
            if cached is not None:
                self.client.ledger.record(
                    stage=stage, model=self.model, cached=True,
                    question_type=question.question_type, question_id=question.id)
                results.append(cached.get("text", ""))
                continue

            text = self.client.chat(
                messages, model=self.model, stage=stage,
                temperature=sample_temperature, max_tokens=self.max_tokens,
                question_type=question.question_type, question_id=question.id,
            )
            self.cache.save(key, {"text": text})
            results.append(text)

        return {
            "samples": results,
            "channel": "text",
            "prefetch": prefetch,
            "context_chars": len(context),
        }

    def answer_vision(self, question, image_paths, samples, use_cache=True,
                      stage="answer_extract_vision"):
        """视觉回退通道，直接委托 VisionDirectAnswerer。"""
        return self.vision.answer(question, image_paths, samples, use_cache, stage)
