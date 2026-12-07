# -*- coding: utf-8 -*-
"""FR-6.2 视觉直答通道。

触发场景（由 question_router 判定）：表格定位失败、SurveyFailed、
parse_confidence 低于阈值、题目涉及颜色/图形类视觉要素、页面上下文缺失。
本通道把页图与题目一起交给视觉模型，同样按 FR-8.1 采样 N 次参与投票。
"""

import os

from ..qwen_client import image_to_data_uri
from . import AnswerError
from .cache import SampleCache
from .context import context_digest, payload_line


class VisionDirectAnswerer:
    """页图直答器，extract / thinking 的视觉回退共用。"""

    def __init__(self, config, client, anomaly_logger=None, prompt_dir=None,
                 cache=None):
        self.config = config
        self.client = client
        self.anomaly_logger = anomaly_logger
        self.model = config.require("models.vision")
        self.max_tokens = config.require("solve.answer_max_tokens")
        self.sample_temperature = config.require("solve.sample_temperature")
        self.prompt_version = config.prompt_version("extract_vision")
        self.cache = cache or SampleCache(config.path("paths.response_cache"))

        prompt_dir = prompt_dir or config.path("paths.prompts_dir")
        path = os.path.join(prompt_dir, "extract_vision_%s.txt" % self.prompt_version)
        if not os.path.isfile(path):
            raise AnswerError("视觉作答 Prompt 不存在: %s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            self.prompt = handle.read().strip()

    def answer(self, question, image_paths, samples=1, use_cache=True,
               stage="answer_vision"):
        """对题目采样作答，返回原始回答文本列表（未规范化、未投票）。"""
        if not image_paths:
            raise AnswerError(
                "题目 %d 需要视觉通道，但该文件没有可用页图" % question.id)

        prompt_text = "%s\n\n%s" % (self.prompt, payload_line(question))
        digest = context_digest("%s|%s" % (prompt_text, "|".join(image_paths)))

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

            contents = [{"image": image_to_data_uri(path)} for path in image_paths]
            contents.append({"text": prompt_text})
            text = self.client.vision(
                contents, model=self.model, stage=stage,
                temperature=self.sample_temperature, max_tokens=self.max_tokens,
                question_type=question.question_type, question_id=question.id,
            )
            self.cache.save(key, {"text": text})
            results.append(text)

        return results
