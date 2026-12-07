# -*- coding: utf-8 -*-
"""DashScope（阿里云百炼）统一客户端。

对应 plan Phase 1 第 2 项与 spec FR-12：
  RC-1  生成式调用的模型名必须命中 Qwen 前缀白名单，否则直接抛错
  RC-3  embedding / rerank 只能使用百炼云端服务模型
  FR-12.1  超时、令牌桶限流、指数退避重试；重试耗尽抛明确异常，不静默返回空值
  FR-12.3  并发度与批量上限受控
  FR-9 EV-9  每次调用写入 CostLedger

本模块是全项目唯一的模型出口，任何其他模块不得直接 import dashscope。
"""

import base64
import json
import mimetypes
import os
import re
import threading
import time

import dashscope
import requests
from http import HTTPStatus

from . import anomaly_log
from .config_loader import ConfigError

# 百炼 OpenAI 兼容接口的文本对话端点。百炼 SDK 1.27.7 的端点映射表不含
# qwen3.8-max 等新模型名，用 SDK 调用会返回 url error，因此新模型改走本端点。
_COMPATIBLE_CHAT_URL = (
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")

# 图片扩展名到 MIME 子类型的映射。jpg 需归一化为 jpeg，webp 见 DA-5
_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class QwenCallError(RuntimeError):
    """云端调用在重试耗尽后仍然失败。"""


class ModelNotAllowedError(ConfigError):
    """模型名未通过 RC-1 / RC-3 白名单校验。"""


class TokenBucket:
    """线程安全令牌桶，用于把调用速率压到百炼 QPS 限制以内。"""

    def __init__(self, rate_per_second, capacity):
        self.rate = float(rate_per_second)
        self.capacity = float(capacity)
        self._tokens = float(capacity)
        self._updated_at = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens=1.0, timeout=None):
        """阻塞直到取到令牌。timeout 到期仍未取到则抛 QwenCallError。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity, self._tokens + (now - self._updated_at) * self.rate)
                self._updated_at = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                wait = (tokens - self._tokens) / self.rate
            if deadline is not None and time.monotonic() + wait > deadline:
                raise QwenCallError("令牌桶等待超时，限流速率 %s/s 容量 %s" % (self.rate, self.capacity))
            time.sleep(min(wait, 0.5))


def image_to_data_uri(image_path):
    """把本地图片读为 data URI，供多模态接口传入。"""
    ext = os.path.splitext(image_path)[1].lower()
    mime = _IMAGE_MIME.get(ext)
    if mime is None:
        guessed = mimetypes.guess_type(image_path)[0]
        if not guessed:
            raise QwenCallError("不支持的图片格式: %s" % image_path)
        mime = guessed
    with open(image_path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("utf-8")
    return "data:%s;base64,%s" % (mime, encoded)


def extract_json(text):
    """从模型输出中提取第一个完整的 JSON 对象或数组。

    依次尝试：整体解析 -> 剥离 ```json 代码围栏 -> 括号配平截取。
    三种方式都失败时抛 QwenCallError，不返回 None 或空对象。
    """
    candidate = text.strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    fence = _JSON_FENCE.search(candidate)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = candidate.find(opener)
        if start < 0:
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(candidate)):
            char = candidate[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    snippet = candidate[start:index + 1]
                    try:
                        return json.loads(snippet)
                    except json.JSONDecodeError:
                        break

    raise QwenCallError("无法从模型输出中解析出 JSON: %r" % text[:200])


class QwenClient:
    """百炼云端模型客户端。"""

    def __init__(self, config, ledger, anomaly_logger=None):
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise QwenCallError("需要设置 DASHSCOPE_API_KEY 环境变量")
        dashscope.api_key = api_key

        self.config = config
        self.api_key = api_key
        self.ledger = ledger
        self.anomaly_logger = anomaly_logger or anomaly_log.AnomalyLog(path=None)

        runtime = config.section("runtime")
        self.timeout = runtime["timeout"]
        self.max_retries = runtime["max_retries"]
        self.backoff_base = runtime["backoff_base"]
        self.backoff_max = runtime["backoff_max"]
        self.retry_status_codes = set(runtime["retry_status_codes"])

        models_section = config.section("models")
        # 文本侧调用通道：dashscope 走 SDK 原生调用，compatible 走 OpenAI 兼容 HTTP。
        # qwen3.8-max 等新模型名不在 SDK 端点映射表内，必须用 compatible 通道
        self.text_api = models_section.get("text_api", "dashscope")
        # 思考型文本模型默认关闭思考：思考 token 会挤占作答的 max_tokens 预算，
        # 导致正文被截断；本项目题型以查表取数为主，不需要深度推理
        self.text_enable_thinking = models_section.get("text_enable_thinking", False)

        self._bucket = TokenBucket(runtime["qps"], runtime["burst"])
        self._semaphore = threading.Semaphore(runtime["concurrency"])
        self._generation_prefixes = tuple(config.require("models.generation_prefixes"))
        self._embedding_allowlist = set(config.require("models.embedding_allowlist"))
        self._rerank_allowlist = set(config.require("models.rerank_allowlist"))
        self._embedding_batch_size = config.require("retriever.embedding_batch_size")

    # -------------------- 白名单校验 --------------------

    def check_generation_model(self, model):
        """RC-1：生成式模型必须是 Qwen 系列。"""
        if not model.startswith(self._generation_prefixes):
            raise ModelNotAllowedError(
                "违反 RC-1：模型 %r 未命中 Qwen 前缀白名单 %s" % (model, list(self._generation_prefixes))
            )
        return model

    def check_embedding_model(self, model=None):
        """RC-3：embedding 模型必须在百炼允许清单内。"""
        model = model or self.config.require("models.embedding")
        if model not in self._embedding_allowlist:
            raise ModelNotAllowedError("违反 RC-3：embedding 模型 %r 不在允许清单内" % model)
        return model

    def check_rerank_model(self, model=None):
        """RC-3：rerank 模型必须在百炼允许清单内。"""
        model = model or self.config.require("models.rerank")
        if model not in self._rerank_allowlist:
            raise ModelNotAllowedError("违反 RC-3：rerank 模型 %r 不在允许清单内" % model)
        return model

    def resolve_model(self, model=None, role="text"):
        """按角色取默认模型并做白名单校验。role 可为 text / vision / vision_ocr / header_depth。"""
        if role not in ("text", "vision", "vision_ocr", "header_depth"):
            raise ConfigError("未知的模型角色: %r" % role)
        resolved = model or self.config.require("models.%s" % role)
        return self.check_generation_model(resolved)

    # -------------------- 重试与记账 --------------------

    def _should_retry(self, status_code):
        return status_code in self.retry_status_codes or status_code >= 500

    def _backoff_delay(self, attempt):
        return min(self.backoff_max, self.backoff_base ** attempt)

    def _invoke(self, call, stage, model_name, question_type, question_id, **kwargs):
        """执行一次云端调用，含限流、并发闸、退避重试与成本记账。

        model_name 仅用于日志与记账；真正传给 SDK 的 model 参数在 kwargs 里，
        两者不能同名，否则 Python 会报 multiple values for argument。
        """
        last_error = None
        for attempt in range(self.max_retries + 1):
            self._bucket.acquire(timeout=self.timeout)
            started = time.monotonic()
            with self._semaphore:
                response = call(**kwargs)
            elapsed = time.monotonic() - started

            status_code = getattr(response, "status_code", None)
            if status_code == HTTPStatus.OK:
                usage = getattr(response, "usage", None) or {}
                if hasattr(usage, "get"):
                    input_tokens = usage.get("input_tokens", 0)
                    output_tokens = usage.get("output_tokens", 0)
                    image_tokens = usage.get("image_tokens", 0)
                else:
                    input_tokens = getattr(usage, "input_tokens", 0)
                    output_tokens = getattr(usage, "output_tokens", 0)
                    image_tokens = getattr(usage, "image_tokens", 0)
                self.ledger.record(
                    stage=stage, model=model_name, input_tokens=input_tokens,
                    output_tokens=output_tokens, image_tokens=image_tokens,
                    elapsed=elapsed, question_type=question_type,
                    question_id=question_id,
                )
                return response

            code = getattr(response, "code", "")
            message = getattr(response, "message", "")
            last_error = "status=%s code=%s message=%s" % (status_code, code, message)

            if status_code is not None and self._should_retry(status_code) and attempt < self.max_retries:
                delay = self._backoff_delay(attempt)
                print("[QwenClient] %s 第 %d 次重试，等待 %.1fs：%s" % (stage, attempt + 1, delay, last_error))
                time.sleep(delay)
                continue
            break

        self.anomaly_logger.record(
            anomaly_log.CLOUD_CALL_FAILED,
            "重试 %d 次后仍失败：%s" % (self.max_retries, last_error),
            stage=stage, model=model_name, question_id=question_id,
        )
        raise QwenCallError("%s 调用失败（model=%s）：%s" % (stage, model_name, last_error))

    def _invoke_openai(self, payload, stage, model_name, question_type, question_id):
        """走 OpenAI 兼容 HTTP 端点执行一次文本调用，返回解析后的响应 dict。

        与 _invoke 的区别仅在传输层：SDK 的端点映射表不含 qwen3.8-max 等新模型名，
        用它调用会报 url error。限流、并发闸、退避重试与成本记账逻辑保持一致。
        """
        headers = {
            "Authorization": "Bearer %s" % self.api_key,
            "Content-Type": "application/json",
        }

        last_error = None
        for attempt in range(self.max_retries + 1):
            self._bucket.acquire(timeout=self.timeout)
            started = time.monotonic()
            try:
                with self._semaphore:
                    response = requests.post(
                        _COMPATIBLE_CHAT_URL, headers=headers, json=payload,
                        timeout=self.timeout)
            except requests.exceptions.RequestException as error:
                # 传输层故障（超时、连接被拒、DNS 解析失败）拿不到状态码，
                # 必须与 429/5xx 一样按指数退避重试；否则一次网络抖动会让
                # 整批题目直接落到「未预期异常」分支变成空答案
                elapsed = time.monotonic() - started
                last_error = "transport=%s: %s" % (type(error).__name__, error)
                if attempt < self.max_retries:
                    delay = self._backoff_delay(attempt)
                    print("[QwenClient] %s 第 %d 次重试（传输层），等待 %.1fs：%s"
                          % (stage, attempt + 1, delay, last_error))
                    time.sleep(delay)
                    continue
                break
            elapsed = time.monotonic() - started

            if response.status_code == HTTPStatus.OK:
                data = response.json()
                usage = data.get("usage") or {}
                self.ledger.record(
                    stage=stage, model=model_name,
                    input_tokens=usage.get("prompt_tokens", 0),
                    output_tokens=usage.get("completion_tokens", 0),
                    image_tokens=0, elapsed=elapsed,
                    question_type=question_type, question_id=question_id,
                )
                return data

            last_error = "status=%s body=%s" % (
                response.status_code, response.text[:300])
            if self._should_retry(response.status_code) and attempt < self.max_retries:
                delay = self._backoff_delay(attempt)
                print("[QwenClient] %s 第 %d 次重试，等待 %.1fs：%s"
                      % (stage, attempt + 1, delay, last_error))
                time.sleep(delay)
                continue
            break

        self.anomaly_logger.record(
            anomaly_log.CLOUD_CALL_FAILED,
            "重试 %d 次后仍失败：%s" % (self.max_retries, last_error),
            stage=stage, model=model_name, question_id=question_id,
        )
        raise QwenCallError("%s 调用失败（model=%s）：%s" % (stage, model_name, last_error))

    def _chat_compatible(self, model, messages, temperature, max_tokens, tools,
                         stage, question_type, question_id, enable_thinking=None):
        """OpenAI 兼容通道的文本生成，返回回答文本或 tools 结构。"""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if enable_thinking is None:
            enable_thinking = self.text_enable_thinking
        payload["enable_thinking"] = bool(enable_thinking)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        data = self._invoke_openai(
            payload, stage, model, question_type, question_id)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise QwenCallError(
                "%s 返回结构异常：%s" % (stage, str(data)[:300]))

        if tools:
            return {"content": message.get("content") or "",
                    "tool_calls": message.get("tool_calls") or []}
        return message.get("content") or ""

    # -------------------- 生成式调用 --------------------

    def chat(self, messages, model=None, temperature=None, max_tokens=None,
             stage="chat", question_type="", question_id=None, tools=None,
             enable_thinking=None):
        """纯文本生成，返回回答文本。

        按 models.text_api 选择传输层：compatible 走 OpenAI 兼容 HTTP 端点，
        其余走 SDK。enable_thinking 仅对思考型模型生效，None 表示用配置默认值。
        """
        resolved = self.resolve_model(model, "text")
        if temperature is None:
            temperature = self.config.require("solve.final_temperature")

        if self.text_api == "compatible":
            return self._chat_compatible(
                resolved, messages, temperature, max_tokens, tools,
                stage, question_type, question_id, enable_thinking)

        kwargs = {
            "model": resolved,
            "messages": messages,
            "result_format": "message",
            "temperature": temperature,
            "timeout": self.timeout,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self._invoke(
            dashscope.Generation.call, stage, resolved, question_type, question_id, **kwargs
        )
        choice = response.output.choices[0]
        if tools:
            return {"content": choice.message.content or "", "tool_calls": choice.message.tool_calls or []}
        return choice.message.content or ""

    def vision(self, contents, model=None, temperature=None, max_tokens=None,
               stage="vision", question_type="", question_id=None, return_meta=False):
        """多模态生成。contents 为 [{"image": data_uri}, {"text": ...}] 形式的内容列表。

        return_meta=True 时返回 {"text", "finish_reason", "usage"}。finish_reason
        是判断输出是否被 max_tokens 截断的唯一依据：截断与模型自行停止的修法
        完全不同，只靠文本无法区分。
        """
        resolved = self.resolve_model(model, "vision")
        if temperature is None:
            temperature = self.config.require("solve.final_temperature")

        # 视觉侧同样支持 OpenAI 兼容通道：qwen3.8-max 等思考型模型不在
        # DashScope SDK 的端点映射表内（会报 url error），但实测支持图像输入。
        # contents 为 [{"image": data_uri}, {"text": ...}]，此处转换为 OpenAI
        # 多模态消息格式后走兼容端点。
        if self.text_api == "compatible":
            return self._vision_compatible(
                resolved, contents, temperature, max_tokens,
                stage, question_type, question_id, return_meta)

        kwargs = {
            "model": resolved,
            "messages": [{"role": "user", "content": contents}],
            "temperature": temperature,
            "timeout": self.timeout,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        response = self._invoke(
            dashscope.MultiModalConversation.call, stage, resolved,
            question_type, question_id, **kwargs
        )
        choice = response.output.choices[0]
        content = choice.message.content
        if isinstance(content, list):
            text = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        else:
            text = content or ""

        if not return_meta:
            return text

        usage = getattr(response, "usage", None) or {}
        return {
            "text": text,
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": dict(usage) if hasattr(usage, "keys") else {},
        }

    def _vision_compatible(self, model, contents, temperature, max_tokens,
                           stage, question_type, question_id, return_meta):
        """OpenAI 兼容通道的多模态生成。

        把 DashScope 风格的 contents（[{"image": data_uri}, {"text": ...}]）
        转换为 OpenAI 兼容的多模态消息 content 列表；图像以 data URI 内联。
        """
        parts = []
        for item in contents:
            if isinstance(item, dict) and item.get("image"):
                parts.append({"type": "image_url",
                              "image_url": {"url": item["image"]}})
            elif isinstance(item, dict) and "text" in item:
                parts.append({"type": "text", "text": item["text"]})
        messages = [{"role": "user", "content": parts}]

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            "enable_thinking": bool(self.text_enable_thinking),
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        data = self._invoke_openai(
            payload, stage, model, question_type, question_id)
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise QwenCallError(
                "%s 返回结构异常：%s" % (stage, str(data)[:300]))

        text = message.get("content") or ""
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text
                           if isinstance(part, dict))

        if not return_meta:
            return text

        usage = data.get("usage") or {}
        return {
            "text": text,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
        }

    def vision_with_image(self, image_path, prompt, **kwargs):
        """传入本地图片路径与提示词的便捷封装。"""
        contents = [
            {"image": image_to_data_uri(image_path)},
            {"text": prompt},
        ]
        return self.vision(contents, **kwargs)

    def ocr(self, image_path, prompt, model=None, max_tokens=None,
            stage="ocr_crosscheck", question_type="", question_id=None):
        """OCR 通道：qwen-vl-ocr 出带版面的纯文本，供 P2 与结构结果交叉。

        与 vision 的区别：
          - 模型固定取 models.vision_ocr，独立于表格识别主模型；
          - 只做文字识别、不要求结构，故不返回 JSON；
          - 走 DashScope SDK 原生通道（qwen-vl-ocr 在该端点的映射表内，
            且其 ocr_options 能力只在 SDK 侧暴露）。
        输出是纯文本；解析与比对全部在 ocr_crosscheck 本地完成。
        """
        resolved = self.resolve_model(model, "vision_ocr")
        if not image_path:
            raise QwenCallError("OCR 通道需要页图路径，实际为空")

        contents = [
            {"image": image_to_data_uri(image_path)},
            {"text": prompt},
        ]
        kwargs = {
            "model": resolved,
            "messages": [{"role": "user", "content": contents}],
            "temperature": self.config.require("solve.final_temperature"),
            "timeout": self.timeout,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        response = self._invoke(
            dashscope.MultiModalConversation.call, stage, resolved,
            question_type, question_id, **kwargs
        )
        choice = response.output.choices[0]
        content = choice.message.content
        if isinstance(content, list):
            return "".join(part.get("text", "") for part in content
                           if isinstance(part, dict))
        return content or ""

    def chat_json(self, messages, **kwargs):
        """文本生成并强制解析为 JSON 对象。"""
        return extract_json(self.chat(messages, **kwargs))

    def vision_json(self, contents, **kwargs):
        """多模态生成并强制解析为 JSON 对象。"""
        return extract_json(self.vision(contents, **kwargs))

    # -------------------- 向量与精排 --------------------

    def embed(self, texts, model=None, stage="embed"):
        """批量文本向量化。按 FR-12.3 分批，单批不超过配置的 16 条。"""
        resolved = self.check_embedding_model(model)
        if not texts:
            return []

        vectors = []
        for start in range(0, len(texts), self._embedding_batch_size):
            batch = texts[start:start + self._embedding_batch_size]
            response = self._invoke(
                dashscope.TextEmbedding.call, stage, resolved, "", None,
                model=resolved, input=batch, timeout=self.timeout,
            )
            embeddings = response.output["embeddings"]
            # 接口按 text_index 返回，需按其排序后再拼接，避免批次内乱序
            for item in sorted(embeddings, key=lambda e: e["text_index"]):
                vectors.append(item["embedding"])

        if len(vectors) != len(texts):
            raise QwenCallError(
                "Embedding 返回数量不符：期望 %d，实际 %d" % (len(texts), len(vectors))
            )
        return vectors

    def rerank(self, query, documents, top_n=None, model=None, stage="rerank"):
        """精排，返回 [{index, relevance_score}] 按分数降序。"""
        resolved = self.check_rerank_model(model)
        if not documents:
            return []
        top_n = top_n or len(documents)

        response = self._invoke(
            dashscope.TextReRank.call, stage, resolved, "", None,
            model=resolved, query=query, documents=documents,
            top_n=top_n, return_documents=False, timeout=self.timeout,
        )
        results = response.output["results"]
        return sorted(
            ({"index": item["index"], "relevance_score": item["relevance_score"]} for item in results),
            key=lambda item: item["relevance_score"],
            reverse=True,
        )
