# Table-RAG-Competition

面向复杂表格问答的端到端流水线：把 PDF / 图片中的表格识别成结构化数据，定位题目相关行，取数作答，并用多路交叉校验压低幻觉。

所有模型能力走阿里云百炼云端接口，本地不做推理（不依赖 torch / transformers / FlagEmbedding）。

## 项目定位与核心优势

四个项目里唯一面向「复杂表格」的一环：输入是 PDF / 图片里的跨页表、合并单元格、多层表头，输出是可提交的精确答案。难点不在语义理解，而在「坐标对不对、数字读没读错」。

| 优势 | 具体做法与实测 |
|------|----------------|
| **表格结构还原** | VLM 识别 + 跨页表格拼接 + 表头层级判定 + 结构自洽校验；骨架表与需补取的行分离，避免把整表塞进上下文 |
| **行级按需取数** | 先用表格骨架做行定位，再只补取题目相关行，成本与上下文长度都可控 |
| **三通道作答** | 文本（表格结构）、视觉（页图直答）、thinking（取数计划 + 本地计算）；通道由定位结果与题目类型决定，而不是单一路径硬跑 |
| **交叉校验只标记不覆盖** | P0 业务规则反向校验（合计 = 子项和、百分比区间、日期格式）、P1 分歧复核（表格结构 ↔ 页图像素互证）、P2 OCR 交叉（qwen-vl-ocr 独立出纯文本对齐数值）。三者都只写标记与可疑坐标，绝不直接改答案 |
| **独立证据仲裁** | 用另一证据源的复核结论在两份作答结果间做选择，并要求多次采样一致、存在真实语义差异。在同一 908 题评测集上，叠加 P0/P1/P2 与仲裁后提交得分由 **61.9 → 68.4（+6.5）** |
| **全链路离线自检** | EV-1 ~ EV-15 覆盖解析、检索页上下文、文本层交叉、作答、提交、规则、复核、OCR 交叉；除 EV-7 需显式 `--sample-vision` 调用视觉通道外，其余均不产生云端调用 |
| **可追溯与可回滚** | 每次改动前快照 `solve_detail`，异常统一落 `anomalies.jsonl`，逐题保留采样、投票、复核、规则标记，支持单题回放 |

**在四个项目中的定位**：它是唯一处理「结构化表格精度」的项目；通用检索能力可复用 LocalRAG-Pro 的思路，多模态能力与 Multimodal-RAG 互补，但表格里的合并单元格、跨页、数值对齐必须单独解决。

### 能力清单

- **表格识别**：VLM 识别 + 跨页表格拼接 + 表头层级判定 + 结构自洽校验
- **定位取数**：表格骨架 → 行定位 → 按需补取，避免整表塞进上下文
- **多通道作答**：文本（表格结构）、视觉（页图直答）、thinking（取数计划 + 本地计算）
- **自一致性投票**：多次采样后按规范化结果投票，平票取最短候选并留痕
- **答案规范化**：number / string / json / json_array 四类格式，非法结果显式判错
- **交叉校验（只标记不覆盖答案）**
  - P0 业务规则反向校验：合计 = 子项和、百分比区间、日期格式、负数标记
  - P1 分歧复核：用另一证据源（表格结构 ↔ 页图像素）复核，一致则提置信，不一致则标可疑
  - P2 OCR 交叉：qwen-vl-ocr 独立出纯文本，与结构侧数值做召回比对
- **离线自检 EV-1 ~ EV-15**：除 EV-7 需显式采样视觉通道外，不调用云端即可评估解析、检索、作答、提交各环节质量
- **分歧仲裁**：模型或参数变更后，用独立复核证据在两份结果间做选择，而非全盘替换

## 目录结构

```
Table-RAG-Competition/
├── main.py                  CLI 入口（parse / solve / eval / submit / cost / arbitrate）
├── prompt.py                VLM 直接解题基线脚本（用于对照）
├── config.yaml              模型、Prompt 版本、阈值、路径、采样等统一配置
├── src/
│   ├── doc_loader.py        文档装载与页图渲染
│   ├── html_table.py        表格数据结构与自洽校验
│   ├── table_survey.py      表格摸底识别
│   ├── table_fetch.py       行级补取 + P2 OCR 交叉
│   ├── table_retriever.py   表格检索与定位
│   ├── solver.py            作答主流程与各通道
│   ├── voting.py            自一致性投票
│   ├── normalizer.py        答案规范化
│   ├── rules.py             P0 业务规则反向校验
│   ├── recheck.py           P1 分歧复核判定
│   ├── ocr_crosscheck.py    P2 OCR-结构交叉
│   ├── arbitrate.py         分歧仲裁合并
│   ├── evaluator.py         EV-1 ~ EV-15 离线自检
│   └── submission.py        提交物生成与校验
├── prompts/                 Prompt 模板（带版本号）
├── benchmarks/              阶段校准与离线评测脚本
├── spec.md                  需求与验收标准
└── plan.md                  实施计划
```

## 环境要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows / Linux / macOS；本文命令示例以 Windows PowerShell 为主 |
| Python | 3.9+，开发与验证环境为 3.13 |
| 本地推理 | 不需要 GPU，也不安装 torch / transformers / FlagEmbedding / sentence-transformers；所有模型能力走云端接口 |
| API Key | 必须设置 `DASHSCOPE_API_KEY`，仅从环境变量读取，不落盘、不写入 `config.yaml` |
| 账号模型权限 | 需已开通 `qwen3.8-max`（视觉 + 文本）、`qwen-vl-ocr`、`text-embedding-v4`、`gte-rerank-v2` |
| 网络 | 可访问 `https://dashscope.aliyuncs.com`，SDK 调用与 compatible-mode HTTP 两条通道都要通 |
| 磁盘 | 赛题原始数据约 18 MB；全量 908 题的解析缓存与输出实测约 81 MB（cache 63 MB + output 18 MB），建议预留 500 MB |
| 数据 | `multimodal_table_recognition/` 下的赛题数据需自行获取，见下方「数据准备」 |

### 安装依赖

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

依赖清单见 `requirements.txt`，主要包括 DashScope SDK、OpenAI 兼容客户端、PyMuPDF / pdfplumber、Pillow、openpyxl / pandas、FAISS、jieba / rank-bm25 等。

### 配置密钥

密钥只从环境变量读取（不落盘、不写入 `config.yaml`）：

```bash
# Windows PowerShell
$env:DASHSCOPE_API_KEY="your_dashscope_api_key"

# Linux / macOS
export DASHSCOPE_API_KEY="your_dashscope_api_key"
```

也可以复制 `.env.example` 为 `.env` 后填写，项目启动时会自动加载；`.env` 已在 `.gitignore` 中，不会提交。

### 依赖自检

```bash
python -c "import dashscope, openai, pymupdf, pdfplumber, PIL, openpyxl, pandas, faiss, jieba, rank_bm25; print('deps ok')"
```

全部依赖可导入即环境就绪；`eval` 离线自检与 `parse` / `solve` 的用法见下方「使用」，其中 `parse` / `solve` 需要网络与有效 Key，首次运行前请先完成「数据准备」。

## 数据准备

赛题原始数据不随仓库发布，请自行获取后放到：

```
multimodal_table_recognition/
├── files/                 待识别的 PDF / JPG / PNG / WEBP
├── tests.xlsx             题目清单
└── submit-template.xlsx   提交模板
```

路径可通过 `config.yaml` 的 `paths.dataset_dir` / `paths.files_subdir` / `paths.questions_file` 调整。

## 使用

```bash
# 1. 文档装载 + 表格识别 + 建表格库
python main.py parse

# 2. 题目定位 + 作答 + 投票 + 规范化
python main.py solve
python main.py solve --ids 1,2,3 --limit 10        # 只跑指定题
python main.py solve --types extract,thinking       # 只跑指定题型
python main.py solve --force                        # 忽略响应缓存重算
python main.py solve --append                       # 分批续跑，不清空已有明细

# 3. 离线自检（EV-1 ~ EV-15；EV-7 默认跳过，需显式 --sample-vision 采样视觉通道）
python main.py eval

# 4. 生成提交物并校验
python main.py submit
python main.py submit --strict                      # 有告警即非零退出

# 5. 成本与耗时报表
python main.py cost
python main.py cost --group-by stage,model

# 6. 失败重跑与分歧仲裁
python main.py solve --ids <题号> --recheck-all     # 对全部客观格式题强制交叉复核
python main.py arbitrate --base <基线明细> --dry-run  # 先看判定分布
python main.py arbitrate --base <基线明细>            # 合并并写出
```

产物默认写入 `data/output/`：

| 文件 | 说明 |
|---|---|
| `submission.xlsx` | 提交物（两列：id、answer） |
| `solve_detail.jsonl` | 逐题明细，含采样、投票、复核、规则标记 |
| `tables.jsonl` | 表格库（JSONL，便于人工检查） |
| `tables.sqlite3` | 表格库（SQLite，供检索） |
| `anomalies.jsonl` | 异常留痕 |
| `eval_report.md` / `eval_report.json` | 离线自检报告 |

## 配置要点

所有参数集中在 `config.yaml`，主要分段：

- `models`：识别 / 文本 / OCR / 向量 / 精排模型名，附 RC-1、RC-3 白名单校验
- `prompt_versions`：各 Prompt 的版本号，变更 Prompt 时同步递增
- `solve`：采样次数、采样温度、一致性阈值
- `recheck`：分歧复核开关、触发阈值、采样次数、字符串长度上限
- `rules`：合计容差、合计行关键词、百分比与日期关键词、日期格式
- `ocr_crosscheck`：OCR 交叉开关、token 下限、召回缺口阈值
- `paths`：数据、缓存、输出路径

## 设计纪律

1. **不静默兜底**：解析失败、格式非法、调用失败都显式记录异常并暴露，不用默认值掩盖
2. **交叉校验只标记**：P0 / P1 / P2 均只写标记与可疑坐标，不直接覆盖答案；覆盖权在有独立证据的仲裁环节
3. **可离线复现**：评测与仲裁均为纯本地逻辑，零云端调用
4. **不做本地推理**：模型能力全部走云端接口

## 许可

[MIT](LICENSE)
