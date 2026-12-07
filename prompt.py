# -*- coding: utf-8 -*-
"""VLM 直接解题基线脚本。

思路（与现有正式流水线解耦，用于快速验证与对照）：
  阶段一  用视觉模型把每个文件的每一页表格识别为 JSON，按页缓存；
  阶段二  用文字模型在上述 JSON 识别结果的基础上回答题目。

约定：
  - 模型全部来自百炼平台，配置写在文件顶部常量里，便于更换；
  - 支持 --ids 传多个题目 id，用于手动验证具体题目；
  - 不做静默兜底：页面读不出内容或调用失败时直接抛出异常并退出。

用法：
  python prompt.py                     # 全部题目
  python prompt.py --ids 2,3,16        # 只跑指定题目
  python prompt.py --ids 16 --force    # 忽略缓存重读页面
"""

import argparse
import base64
import hashlib
import json
import os
import re
import sys

import pymupdf
import requests
from dotenv import load_dotenv
from openpyxl import load_workbook
from PIL import Image

# ============= 常量配置（按需修改） =============

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 从项目根目录的 .env 载入密钥，必须在读取 DASHSCOPE_API_KEY 之前执行
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# 密钥从环境变量读取，不写死在文件里
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")

CHAT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
# 阶段一读页的视觉模型；qwen3.8-max 已验证支持图像输入
VISION_MODEL = "qwen3.8-max"
# 阶段二作答的文字模型
TEXT_MODEL = "qwen3.8-max"
# 关闭思考：避免思维链 token 挤占正文输出预算
ENABLE_THINKING = False
TEMPERATURE = 0.0
TIMEOUT = 300

DATASET_DIR = os.path.join(PROJECT_ROOT, "multimodal_table_recognition")
FILES_DIR = os.path.join(DATASET_DIR, "files")
QUESTIONS_FILE = os.path.join(DATASET_DIR, "tests.xlsx")
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "cache", "prompt_pages")
OUTPUT_FILE = os.path.join(PROJECT_ROOT, "data", "output", "prompt_results.jsonl")

# 页图渲染与像素上限，与正式流水线保持一致，避免超出模型 image_tokens 封顶
RENDER_DPI = 200
MAX_PIXELS = 2500000
READ_MAX_TOKENS = 4096
ANSWER_MAX_TOKENS = 2048

READ_PROMPT = (
    "把这一页的表格识别为 JSON。严格按下面的结构输出，不要输出解释、不要加代码围栏：\n"
    "{\n"
    '  "page_title": "页面标题或表名，没有则留空",\n'
    '  "tables": [\n'
    "    {\n"
    '      "table_title": "表格名称，没有则留空",\n'
    '      "header": [["表头第一列", "表头第二列"]],\n'
    '      "rows": [["数据行第一列", "数据行第二列"]]\n'
    "    }\n"
    "  ],\n"
    '  "notes": "表格以外的正文、页眉页脚、批注等文字"\n'
    "}\n"
    "要求：\n"
    "1. header 与 rows 中每一行的列数必须一致，合并单元格按内容重复填充；\n"
    "2. 数字原样照抄为字符串，不要添加千分位、不要改写单位；\n"
    "3. 空单元格用空字符串 \"\"，绝对不要填 0 或占位符；\n"
    "4. 页面若为左右两栏排版，拆成两个 table，先左后右；\n"
    "5. 只输出 JSON，不要任何额外文字。"
)

ANSWER_PROMPT = (
    "你是表格问答助手。下面给出题目与相关页面的完整内容，请只根据这些内容作答。\n"
    "输出要求：\n"
    "1. 只输出答案本身，不要解释、不要加引号、不要写单位说明；\n"
    "2. 答案格式为 number 时只输出数字，不要千分位；\n"
    "3. 答案格式为 json 时输出 JSON 对象，json_array 时输出 JSON 数组；\n"
    "4. json_array 必须按题目中项目出现的顺序逐个给出，不要遗漏、不要重排；\n"
    "5. 某个字段在页面内容中为空或缺失时，json_array 对应位置输出空字符串，"
    "number 输出空内容，绝对不要用 0 代替；\n"
    "6. 内容中确实找不到答案时输出空内容。"
)

# 特殊题 id 的定制指令：key 为题目 id，value 为追加到作答提示词末尾的额外要求。
# 用途一：个别题目需要特殊化处理时，在此按 id 补充约束；
# 用途二：把典型题固定下来，配合 --model 做多模型对比分析。
# 示例（按需取消注释并改成实际要求）：
#   5: "本题为资产负债表，只取「上期金额」列，按题目给出的项目顺序逐个给出数值。",
SPECIAL_INSTRUCTIONS = {}


# ============= 模型调用 =============


def _require_api_key():
    """校验密钥，缺失时直接报错，不静默降级。"""
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("需要设置环境变量 DASHSCOPE_API_KEY")
    return DASHSCOPE_API_KEY


def chat(messages, max_tokens, model):
    """调用百炼 OpenAI 兼容接口，返回 (回答文本, usage)。"""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "enable_thinking": ENABLE_THINKING,
    }
    response = requests.post(
        CHAT_URL,
        headers={
            "Authorization": "Bearer %s" % _require_api_key(),
            "Content-Type": "application/json",
        },
        json=body,
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        raise RuntimeError("调用失败 status=%s body=%s"
                           % (response.status_code, response.text[:300]))

    data = response.json()
    message = data["choices"][0]["message"]
    return (message.get("content") or "").strip(), data.get("usage") or {}


def _image_data_uri(image_path):
    """把本地图片读为 data URI。"""
    with open(image_path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    return "data:image/png;base64," + encoded


# ============= 页图渲染 =============


def _file_digest(path):
    """按文件内容计算 md5，作为缓存目录名，避免同名不同文件冲突。"""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_image(image, target):
    """按像素上限等比缩放后保存为 PNG。"""
    width, height = image.size
    if width * height > MAX_PIXELS:
        scale = (MAX_PIXELS / float(width * height)) ** 0.5
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.LANCZOS)
    image.save(target, format="PNG")


def render_pages(file_path, force=False):
    """渲染文件的全部页面，返回 (缓存目录, 页列表)。页列表元素含 page 与 image。"""
    digest = _file_digest(file_path)
    # 缓存按视觉模型分目录：不同模型读页结果不同，不能串用同一份缓存
    output_dir = os.path.join(CACHE_DIR, VISION_MODEL.replace("/", "_"), digest)
    os.makedirs(output_dir, exist_ok=True)

    extension = os.path.splitext(file_path)[1].lower()
    pages = []

    if extension == ".pdf":
        document = pymupdf.open(file_path)
        try:
            for index in range(document.page_count):
                target = os.path.join(output_dir, "p%03d.png" % (index + 1))
                if force or not os.path.isfile(target):
                    page = document.load_page(index)
                    pixmap = page.get_pixmap(dpi=RENDER_DPI)
                    image = Image.frombytes(
                        "RGB", (pixmap.width, pixmap.height), pixmap.samples)
                    _save_image(image, target)
                pages.append({"page": index + 1, "image": target})
        finally:
            document.close()
    else:
        target = os.path.join(output_dir, "p001.png")
        if force or not os.path.isfile(target):
            image = Image.open(file_path).convert("RGB")
            _save_image(image, target)
        pages.append({"page": 1, "image": target})

    return output_dir, pages


# ============= 阶段一：读页 =============


def _parse_json(text):
    """把模型输出解析为 JSON 对象，容忍外层代码围栏。解析失败直接抛错。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise RuntimeError("读页结果不是合法 JSON: %s；原文前 300 字: %r"
                           % (error, text[:300]))


def read_page(image_path):
    """用视觉模型把一页的表格识别为 JSON。"""
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": _image_data_uri(image_path)}},
            {"type": "text", "text": READ_PROMPT},
        ],
    }]
    text, _usage = chat(messages, READ_MAX_TOKENS, VISION_MODEL)
    return _parse_json(text)


def read_file(file_path, force=False):
    """读一个文件的全部页面，返回 [(页码, 页面JSON)]。页面识别结果按页缓存。"""
    output_dir, pages = render_pages(file_path, force=force)
    contents = []
    for page in pages:
        json_path = os.path.join(output_dir, "p%03d.json" % page["page"])
        if not force and os.path.isfile(json_path):
            with open(json_path, encoding="utf-8") as handle:
                data = json.load(handle)
        else:
            data = read_page(page["image"])
            with open(json_path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=1)
        contents.append((page["page"], data))
    return contents


# ============= 题目装载 =============


def _cell_text(value):
    if value is None:
        return ""
    return str(value).strip()


def load_questions(path=QUESTIONS_FILE):
    """读取 tests.xlsx，返回题目字典列表。"""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        rows = list(sheet.values)
    finally:
        workbook.close()

    header = [_cell_text(name) for name in rows[0]]
    index = {name: position for position, name in enumerate(header)}
    for column in ("id", "file_name", "question_type", "question"):
        if column not in index:
            raise RuntimeError("题目清单缺少必填列 %r，实际表头 %s" % (column, header))

    questions = []
    for row in rows[1:]:
        if row is None or all(_cell_text(value) == "" for value in row):
            continue
        questions.append({
            "id": int(_cell_text(row[index["id"]])),
            "file_name": _cell_text(row[index["file_name"]]),
            "question_type": _cell_text(row[index["question_type"]]),
            "question": _cell_text(row[index["question"]]),
            "answer_format": _cell_text(row[index["answer_format"]])
            if "answer_format" in index and index["answer_format"] < len(row) else "",
        })
    questions.sort(key=lambda item: item["id"])
    return questions


def resolve_file(raw_name):
    """把题目里的文件名映射到真实文件，兼容前导零不一致。"""
    direct = os.path.join(FILES_DIR, raw_name)
    if os.path.isfile(direct):
        return direct

    stem, extension = os.path.splitext(raw_name)
    wanted = stem.lstrip("0").lower() + extension.lower()
    for name in sorted(os.listdir(FILES_DIR)):
        candidate_stem, candidate_ext = os.path.splitext(name)
        if candidate_stem.lstrip("0").lower() + candidate_ext.lower() == wanted:
            return os.path.join(FILES_DIR, name)
    raise FileNotFoundError("找不到题目引用的文件: %s" % raw_name)


# ============= 阶段二：作答 =============


def answer_question(question, page_contents):
    """把题目与页面 JSON 识别结果交给文字模型作答。"""
    context = "\n\n".join(
        "【第 %d 页识别结果】\n%s" % (page, json.dumps(data, ensure_ascii=False, indent=1))
        for page, data in page_contents)
    prompt = (ANSWER_PROMPT
              + "\n\n【题目】%s\n【答案格式】%s\n\n【页面识别结果】\n%s"
              % (question["question"], question["answer_format"] or "string", context))

    # 命中特殊题 id 时追加定制指令，便于个别题目特殊化处理
    extra = SPECIAL_INSTRUCTIONS.get(question["id"])
    if extra:
        prompt += "\n\n【本题额外要求】\n" + extra

    answer, usage = chat([{"role": "user", "content": prompt}],
                         ANSWER_MAX_TOKENS, TEXT_MODEL)
    return answer, usage


# ============= 主流程 =============


def main():
    global VISION_MODEL, TEXT_MODEL

    parser = argparse.ArgumentParser(description="VLM 直接解题基线脚本")
    parser.add_argument("--ids", default="", help="只跑指定题目 id，逗号分隔")
    parser.add_argument("--limit", type=int, default=None, help="最多跑前 N 道题")
    parser.add_argument("--force", action="store_true", help="忽略页面缓存重新读图")
    parser.add_argument("--model", default="",
                        help="同时覆盖视觉模型与文字模型，用于多模型对比")
    parser.add_argument("--vision-model", default="",
                        help="只覆盖阶段一读页的视觉模型")
    parser.add_argument("--text-model", default="",
                        help="只覆盖阶段二作答的文字模型")
    args = parser.parse_args()

    if args.model:
        VISION_MODEL = args.model
        TEXT_MODEL = args.model
    if args.vision_model:
        VISION_MODEL = args.vision_model
    if args.text_model:
        TEXT_MODEL = args.text_model

    wanted_ids = []
    if args.ids:
        wanted_ids = [int(part.strip()) for part in args.ids.split(",") if part.strip()]

    questions = load_questions()
    if wanted_ids:
        wanted = set(wanted_ids)
        questions = [item for item in questions if item["id"] in wanted]
    if args.limit is not None:
        questions = questions[:args.limit]

    if not questions:
        print("没有匹配的题目")
        return 0

    # 输出文件名带视觉模型与文字模型，避免不同组合的结果互相覆盖，便于直接比对
    output_path = os.path.join(
        os.path.dirname(OUTPUT_FILE),
        "prompt_results_%s_%s.jsonl" % (
            VISION_MODEL.replace("/", "_"), TEXT_MODEL.replace("/", "_")))

    print("视觉模型: %s | 文字模型: %s" % (VISION_MODEL, TEXT_MODEL))
    print("待答题目: %d 道" % len(questions))
    if SPECIAL_INSTRUCTIONS:
        print("特殊题定制: %s" % sorted(SPECIAL_INSTRUCTIONS))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results = []

    for question in questions:
        file_path = resolve_file(question["file_name"])
        page_contents = read_file(file_path, force=args.force)
        answer, usage = answer_question(question, page_contents)

        results.append({
            "id": question["id"],
            "vision_model": VISION_MODEL,
            "text_model": TEXT_MODEL,
            "file_name": os.path.basename(file_path),
            "question_type": question["question_type"],
            "answer_format": question["answer_format"],
            "question": question["question"],
            "pages": len(page_contents),
            "special": question["id"] in SPECIAL_INSTRUCTIONS,
            "answer": answer,
            "usage": usage,
        })
        print("id=%-4d pages=%d 答案=%r" % (
            question["id"], len(page_contents), answer[:120]))

    # 覆盖写出，保证每次运行结果自洽
    with open(output_path, "w", encoding="utf-8") as handle:
        for item in results:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n结果已写出: %s（%d 行）" % (output_path, len(results)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
