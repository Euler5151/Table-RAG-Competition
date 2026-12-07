# 大模型复杂表格识别与内容理解 - 实施计划（Plan）

配套文档：`spec.md`（需求规格）。本文档状态：待评审，评审通过前不进入实现。

---

## 1. 已确认的技术决策

| 决策项 | 结论 | 依据 |
| --- | --- | --- |
| 项目位置 | 新建 `d:\M\AI\RAG\Table-RAG-Competition`，与已有三个项目平级、互不依赖 | 项目记忆硬约束：三个已有项目须保持独立可运行；用户规则：不修改已完成的功能 |
| 模型档位 | 精度优先，**全链路所有生成式环节统一 `qwen3.8-max`**（视觉读页 / 文本推理 / 表头判定 / 视觉兜底）；OCR 交叉比对备选 `qwen-vl-ocr`（已在 config 配置，P2 接入）；关键题 3 次采样投票 | 得分 = 正确题数 / 908 × 100，无题型加权；一次做对的收益远大于省 token。Phase 0 实测原计划的 `qwen-vl-max` 本账号返回 Model not exist；后统一收敛到 `qwen3.8-max`，并由 OpenAI 兼容端点调用（SDK 端点映射表不含该模型名） |
| 精排模型 | `gte-rerank-v2` | 原计划的 `gte-rerank` 实测未开通；RC-2/RC-3 禁止本地私有模型，已有项目的 `LocalReranker`（bge-reranker-large）不可用 |
| 向量模型 | `text-embedding-v4` | 实测可用 |
| 页图像素预算 | `render.max_pixels = 2500000`，配合长边区间 1024~2048 | Phase 0 实测：image_tokens 按 32x32 像素折 1 token，硬封顶 2496（约 2.56MP）。超过封顶后服务端自行降采样，token 照付满额而细节丢失，必须由本项目主动压制 |
| 解析主路径 | VLM 为主，文本层为辅 | 实测 pdfplumber：071/072.pdf 文本层乱码、058.pdf 检出 0 表、077.pdf 过检出 58 表、006/007/008.pdf 表头切碎；规则路径在本题数据上不可靠 |
| 解析结构 | **两段式按需解析（方案 B）**。第一段 `table_survey` 每页一次调用，产出表格骨架（标题/行列数/header_depth/表头 HTML/首列行标签）+ 页面上下文；对 ≤300 单元格的中小表自适应直接全量物化。第二段 `table_fetch` 仅对大表按需触发，按 (页,表) 批量取回题目实际需要的行列 | Phase 0 实测 DA-12：071.pdf 的 32×27≈800 单元格表在 max_tokens=8192/16384/32768 三档下 `finish_reason` 均为 `stop`（非截断），输出长度与声明维度剧烈跳变，提高上限无效。而该文件 10 道题实际只需表头 + 4 个特定牌号行 |
| 页面上下文 | **独立采集通道**（FR-3A），单独 Prompt、单独调用、单独缓存，产出 `PageContextRecord` | Phase 0 逐题核查发现 id=680/685/690/692/693/696/706/707 等问的是页角标准号、竖排表名、PDF 页数、版面结构，均被原 FR-3.6 排除。代价是每页多一次视觉调用（约 +24 万 input token），已登记为 OQ-14 待实测复核 |
| 中间表示 | HTML（含 rowspan/colspan）→ `TableRecord` / `TableCell` | Markdown 无法表达合并单元格与多级表头，而 structure 题必须输出合并语义 |
| structure 作答方式 | **不让模型生成 JSON**。模型只负责识别表格与判定 `header_depth`，裁剪/去重/序列化/校验全部由本地 Python 按 SR-1~SR-8 确定性完成 | OQ-1 已由官方示例关闭：所有坐标与行列数均以完整表格为基准，`TableRecord` 已持有全部所需信息，本地组装可使 EV-2 由构造保证为 100% |
| 算术执行 | Qwen 出「取数计划」，Python `decimal.Decimal` 执行运算 | 216 道 thinking 题含大量加总/求差/比例；大模型直接算术错误率高，且赛题明确允许「数值校验模块」 |
| 向量与精排 | 百炼 `text-embedding-v4` + `gte-rerank` | RC-2/RC-3 禁止本地私有模型，已有项目的 `LocalReranker`（bge-reranker-large）不可用 |
| 判分口径确认方式 | 提交探测实验（P-0 ~ P-5），每次只翻转一个规范化开关 | OQ-2 文档途径已穷尽：信息页无定义、6 个论坛帖零官方回复；提交额度为每日 5 次按天重置，赛季内可用额度在百次量级，足以支撑成批探测 |

---

## 2. 目标目录结构

```
Table-RAG-Competition/
├── main.py                      CLI 入口：parse / solve / eval / submit / cost
├── config.yaml                  全部可调参数（模型名、Prompt 版本、阈值、路径、并发、DPI）
├── requirements.txt             精简依赖，不含 torch / transformers
├── .env.example                 DASHSCOPE_API_KEY 模板
├── spec.md                      需求规格（已产出）
├── plan.md                      本文档
├── prompts/
│   ├── table_survey_v1.txt      第一段：页图 → 表格骨架清单（表头 HTML + 首列行标签 + 维度）
│   ├── table_fetch_v2.txt       第二段：骨架 + 编号叶列 + 目标行 → 按叶列顺序的 values
│   ├── table_header_v1.txt      表头精修：裁图表头带 → 分层叶列闭区间（FR-3.16）
│   ├── page_context_v1.txt      页面上下文：页角标注 / 竖排文字 / 页眉页脚 / 版面结构
│   ├── table_locate_v1.txt      候选表标题单选仲裁
│   ├── row_locate_v1.txt        row_labels 中定位目标行（FR-3.14）
│   ├── extract_text_v1.txt      文本通道抽取
│   ├── extract_vision_v1.txt    视觉通道抽取
│   └── thinking_plan_v1.txt     取数计划（含单元格坐标与目标列）
├── src/
│   ├── config_loader.py         配置装载与校验（已实现）
│   ├── qwen_client.py           DashScope 统一封装：白名单校验 / 限流 / 退避重试 / JSON 提取 / 成本记账（已实现）
│   ├── cost_ledger.py           token（含 image_tokens）与耗时记账，落盘 JSONL（已实现）
│   ├── anomaly_log.py           异常码常量 + JSONL 留痕（已实现）
│   ├── doc_loader.py            FR-1 文件装载、页图渲染、长边与像素预算归一、切块、旋转页转正、MD5 缓存（已实现）
│   ├── text_layer.py            FR-2 pdfplumber/PyMuPDF 辅助抽取 + 乱码检测
│   ├── html_table.py            TableCell / TableRecord 模型 + HTML→网格解析 + 结构校验（已实现，网格解析部分待接骨架）
│   ├── table_survey.py          FR-3.1~3.10 第一段：表格骨架勘察
│   ├── table_fetch.py           FR-3.11~3.15 第二段：定向批量取数与增量并入（v2 按位置定列）
│   ├── table_header.py          FR-3.16 表头精修：裁图放大单读 + 本地网格重建校验
│   ├── page_context.py          FR-3A 页面上下文采集通道 + 文档级本地汇总
│   ├── table_store.py           FR-4 表格库 JSONL + SQLite 双写与检索（已实现）
│   ├── table_retriever.py       FR-5 三级表格定位（内嵌表名/hint → 混合召回精排 → Qwen 仲裁）（已实现）
│   ├── question_loader.py       tests.xlsx 装载 + DA-1/DA-2/DA-9 修复 + 异常留痕（已实现）
│   ├── question_router.py       FR-6 题型分流（structure / extract / thinking / 页面上下文）（已实现）
│   ├── range_parser.py          中文恢复范围解析：第一行 / 前3列 / 整个表格 / 表头行（已实现）
│   ├── structure_assembler.py   SR-1~SR-8 的确定性裁剪、去重、序列化与自校验（已实现）
│   ├── answerer/
│   │   ├── context.py           取数前置（行标签匹配）、计划 payload、页图选择（已实现）
│   │   ├── cache.py             FR-8.5 采样响应缓存，键含上下文摘要（已实现）
│   │   ├── vision.py            FR-6.2 视觉直答通道，extract / thinking 共用（已实现）
│   │   ├── extract.py           FR-6.2（取数前置 + 文本通道 + 页面上下文）（已实现）
│   │   └── thinking.py          FR-6.3（计划-执行，枚举型转文本通道）（已实现）
│   ├── table_view.py            TableRecord / PageContextRecord 的作答文本视图（已实现）
│   ├── solver.py                FR-6/7/8 编排：定位 -> 路由 -> 作答 -> 投票 -> solve_detail（已实现）
│   ├── calculator.py            Decimal 精确算术 + 单位换算（已实现）
│   ├── normalizer.py            FR-7 答案规范化，每条规则为独立配置开关（FR-7.7）（已实现）
│   ├── voting.py                FR-8 自一致性投票（已实现）
│   ├── probe_builder.py         6.4 判分口径探测：按开关组合重新序列化出探测版 submission，不调模型
│   ├── evaluator.py             FR-9 EV-1 ~ EV-12 离线自检
│   └── submission.py            FR-10 产物生成 + 阻断性校验
├── benchmarks/
│   ├── eval_pipeline.py         一键跑全部 EV 指标并出 Markdown 摘要
│   ├── cost_report.py           按题型/文件/阶段分组的成本报表
│   ├── calibrate_phase0.py      Phase 0 校准（已实现）：分辨率/成本基线 + 语料规模 + 全量外推，支持 --report-only 零成本重建报告
│   └── official_example_check.py  以 spec 3.4 两段官方 JSON 为基准的回归校验（已实现，阻断性验收第 7 项）
└── data/
    ├── cache/
    │   ├── page_images/         页图缓存（键含 MD5 + 渲染参数指纹）
    │   ├── tables/              第一段勘察缓存（含原始模型文本，便于诊断截断/围栏/前后缀）
    │   ├── fetch/               第二段定向取数缓存（键含目标集合哈希）
    │   ├── page_context/        页面上下文缓存
    │   └── responses/           单题原始响应缓存
    └── output/
        ├── tables.jsonl         表格库（含 is_complete / header_cells / row_labels / fetched_rows）
        ├── tables.sqlite        表格库索引
        ├── page_contexts.jsonl  页面上下文记录
        ├── solve_detail.jsonl   每题明细
        ├── anomalies.jsonl      全部数据与流程异常留痕
        ├── eval_report.json     自检报告
        ├── cost_report.json     成本报表
        ├── phase0_calibration.md  Phase 0 校准报告（已产出）
        ├── score_history.md     提交得分回填
        └── submission.xlsx      最终提交物
```

赛题原始数据位于 `Table-RAG-Competition\multimodal_table_recognition`，本项目以只读方式访问，路径通过 `config.yaml` 的 `paths.dataset_dir` 指定（相对项目根目录解析）。

---

## 3. 端到端数据流

```
tests.xlsx ──> question_loader ──> 规范化题目清单（DA-1 文件名映射 / DA-2 题型修复 / DA-9 id 转 int）
                                          |
files/* ──> doc_loader ──> 页图缓存（长边 + 像素预算归一，MD5 去重）
                 |                              |
                 |                    +---------+---------+
                 |                    |                   |
                 |          第一段 table_survey    FR-3A page_context
                 |          (qwen3.8-max)        (qwen3.8-max，独立通道)
                 |                    |                   |
                 |            表格骨架 + 自适应全量物化   PageContextRecord
                 |                    |                   |
                 |              html_table 解析 + 结构校验 + 维度协调(FR-3.9)
                 |                    |                   |
            text_layer(辅助/校验)     |                   |
                 |                    v                   v
                 +----------> table_store <--------- page_contexts.jsonl
                                    |
        规范化题目清单 ──> table_retriever ──> 命中 table_id
                                    |
                     question_router ──┬── structure ──> range_parser ──> structure_assembler
                                       ├── extract   ──> extract.py
                                       ├── thinking  ──> thinking.py ──> calculator.py
                                       └── 页面上下文 ──> extract.py（附 PageContextRecord 文本）
                                    |
                    （is_complete=False 时）第二段 table_fetch
                    按 (页,表) 批量取回目标行列 ──> 增量并入 TableRecord.cells
                                    |
                             normalizer ──> voting(N 次采样) ──> solve_detail.jsonl
                                    |
                             submission ──> 阻断性校验 ──> submission.xlsx
                                    |
                             evaluator ──> EV-1 ~ EV-12 ──> eval_report.json
```

三条成本控制主线：

1. **第一段每页只调一次并缓存**，且中小表（≤300 单元格）在这一次里就全量物化，第二段完全跳过。
2. **第二段按 (页, 表) 批量合并**，同一张表上多道题共用一次调用。实测 071.pdf 的 10 道题合并后只需 1 次第二段调用，而全量物化要输出 800 单元格并会退化失败。
3. **作答阶段默认走纯文本通道**（`qwen3.8-max` + 已物化的表格 Markdown），仅在 FR-6.2 列出的情形才回传页图。这样 908 题 × N 次采样的大头落在纯文本调用上。

---

## 4. 从已有三个项目复用的组件

复用方式为「拷贝后改造」，不产生跨项目 import（NFR-1）。

| 来源 | 组件 | 复用方式 | 改造点 |
| --- | --- | --- | --- |
| Multimodal-RAG | `multimodal_embeddings.py` 中 `dashscope.MultiModalConversation.call` 与 base64 data-URI 传图姿势 | 直接改造进 `qwen_client.py` | 增加超时/退避重试/成本记账；扩展名白名单补 `.webp`；`temperature` 可配置以支持采样投票 |
| Multimodal-RAG | `main.py` 的 DashScope `Generation.call(result_format='message', temperature=0)` 封装 | 拷贝 | 温度改为可配置 |
| Multimodal-RAG | `benchmarks/eval_media.py` 的「离线评估 + 阈值扫描」范式 | 借鉴结构 | 指标换成 EV-1 ~ EV-9 |
| Multimodal-RAG | `config.yaml` 单文件配置约定、`.env.example`、argparse 子命令骨架 | 直接沿用 | 键位按本项目重设计 |
| LocalRAG-Pro | `query_rewriter.py`（Qwen 原生、零外部依赖） | 拷贝可选启用 | 用于将「那些项」「插值」等口语/错别字题目改写为规范问法，提升定位与抽取命中率；默认关闭，A/B 后决定 |
| LocalRAG-Pro | `retriever.py` 的 `HybridRetriever`（jieba + BM25Okapi + 向量加权/RRF 融合） | 拷贝改造 | 向量侧改百炼 `text-embedding-v4`；把 `TextHybridRetriever` 中 O(k×n) 的 idx 映射双循环改为预建 dict |
| LocalRAG-Pro | `benchmarks/eval_retrieval.py` 的 Hit@k / MRR 指标与 jsonl 标注格式 | 借鉴 | 用于 EV-8 表格定位命中率 |
| LocalRAG-Pro | `page_tracker.py` 的字符级页码映射 + 空白规范化回退三级匹配 | 借鉴思路 | 改造为「题目文本 → 表格标题」的规范化匹配（FR-5.3 第 1 级） |
| Enterprise-RAG-Platform | `src/agent/llm.py` 的 OpenAI SDK 指向 DashScope 兼容模式 `base_url` | 拷贝 | 作为 function-calling 通道，用于取数计划的结构化输出（`thinking_plan_v1`） |
| Enterprise-RAG-Platform | `src/agent/agent.py:129-157` 的 tool_calls 消息构造修复（先 append 完整 assistant 消息再逐个 append tool 结果） | 直接沿用结论 | 若引入多轮工具调用必须遵守，避免兼容模式格式错误 |
| Enterprise-RAG-Platform | `src/localrag/retriever.py:303-314` 的 Embedding 批量上限 16 实现 | 直接沿用 | 百炼单次上限 25，取 16 留余量 |
| Enterprise-RAG-Platform | `src/pipeline.py:90 serialize_table_with_llm()`（Markdown 表格 → 自然语言） | 改造 | 反向使用：把 `TableRecord` 序列化为紧凑 Markdown 供纯文本模型消费 |
| Enterprise-RAG-Platform | `src/agent/engines/database.py` 的只读 SQL 守卫（`PRAGMA query_only` + SELECT/WITH 静态校验） | 借鉴 | 用于 `tables.sqlite` 的只读查询封装，防止流水线误写 |

明确不复用：

- `LocalReranker`（本地 bge-reranker-large）、BGE-M3、GTE-Qwen2 本地权重 —— 违反 RC-2。
- 微软 GraphRAG 全链路 —— 见 spec 第 9 章。
- LocalRAG-Pro 的 PyPDF2 纯文本摄取 —— DA-6/DA-7 已证明对本题数据不可靠。
- Enterprise-RAG-Platform 的 MinerU 分支 —— 其不提供字符级页码，且属本地重依赖（本地模型推理违反 RC-2）。注意仅排除本地部署形态：MinerU.net 等云端 API 仅调用问题不大，边界见 spec 8.4。

---

## 5. 分阶段任务

### Phase 0：基线校准（已完成）

OQ-1 已通过官方 JSON 示例逐字确认并关闭（结论固化在 spec 3.4 的 SR-1 ~ SR-8）。本阶段实测结论已全部回填到第 6 章，产物见 `data/output/phase0_calibration.md` 与 `phase0_raw.json`，复现命令：

```
python benchmarks/calibrate_phase0.py                # 完整校准（产生模型调用）
python benchmarks/calibrate_phase0.py --report-only  # 仅从 phase0_raw.json 重建报告，零成本
```

已完成的四项：

1. 模型可用性实测：`qwen-vl-max` / `qwen-vl-plus` 在本账号不存在，`qwen-vl-max-latest` / `qwen2.5-vl-*` / `gte-rerank` 未开通。Phase 0 起先用 `qwen3-vl-plus` + `gte-rerank-v2`，**后续全链路统一收敛为 `qwen3.8-max`**（SDK 端点映射表不含该模型名，改用 OpenAI 兼容端点调用），`config.yaml` 与第 1 章决策表同步更新。
2. 分辨率标定：image_tokens 按 32×32 像素折 1 token，硬封顶 2496（约 2.56MP）。新增 `render.max_pixels=2500000`，实测无页图超预算。
3. 成本与耗时基线：96 页全量识别约 327k input + 142k output token，并发 4 下约 13.1 分钟。见 6.2。
4. 5 个校准文件试跑：001.pdf / 006.pdf / 010.png / 089.png 全部识别成功且结构自洽；071.pdf 失败，定位为大表输出退化，见 6.5 问题一。

未完成的一项：

- OQ-2a（排行榜取最高分还是最后一次）需报名后在赛题页确认，本地无法取得。在此之前按「取最后一次」的保守假设执行，探测实验预留回滚额度。

### Phase 1：基础设施（已完成）

已交付 `config.yaml`、`config_loader.py`、`qwen_client.py`、`cost_ledger.py`、`anomaly_log.py`、`question_loader.py`、`requirements.txt`、`.env.example`、`main.py`（五子命令骨架）。

验收实测结果：`python main.py parse --limit 1` 退出码 0 并输出成本记账；908 题全部装载；DA-1 的 21 题（id 549~569）全部映射到真实文件、无法解析 0 题；DA-2 的 id=63 按 `answer_format=json_array` 判为 extract 并留痕；DA-9 的 id 全部显式转 int。71 项基础设施验证全通过。

超出原计划的补充：`cost_ledger` 单列 `image_tokens`（视觉成本的主要构成）；`qwen_client.vision` 支持 `return_meta` 回传 `finish_reason`（区分截断与模型自行停止的唯一依据）；`config_loader` 把 RC-1/RC-3 白名单、DA-5 的 webp 要求、FR-12.3 的 embedding 批量上限都做成装载期硬校验。

### Phase 2：两段式表格解析与页面上下文

按 OQ-9（方案 B）与 OQ-12（独立通道）的决策重构，原「一次物化整表」的单段设计作废。

1. `doc_loader.py`：FR-1 全部条目。**已完成**，含 RGBA 白底合成、P 模式转换、webp 支持、DPI 渲染、长边归一、`max_pixels` 像素预算、行带切块、MD5 缓存（落实 DA-3/DA-4/DA-5）。33 项离线自检通过。**Phase 2 补 FR-1.6 旋转页转正**（DA-13）：按 PDF 文本行方向向量判定并转正，旋转角进页图缓存文件名与 `render_key`；实测 071.pdf 页 1 的 1521/1530 个 span 方向为 (0,-1)，转正后第二段取数与人工放大核对一致。
2. `html_table.py`：`TableCell`/`TableRecord` 模型、HTML→网格解析、结构校验。**模型与校验已完成**（含官方示例回归），待补骨架专用入口（`header_html` → `header_cells`、`row_labels` 提取）与 Markdown 视图生成。
3. `table_survey.py`：FR-3.1~3.10 第一段。新 Prompt `table_survey_v1.txt`，输出表格骨架清单 + 自适应全量物化（`full_materialize_cells` 阈值默认 300）。由现有 `table_parser.py` 改造而来，保留已验证的维度协调（FR-3.9）、`NonTableBlock` 收紧规则、缓存与原始文本落盘、阻断性/轻微问题分流。
4. `table_fetch.py`：FR-3.11~3.15 第二段。**已完成**。Prompt `table_fetch_v2.txt`：模型按编号叶列顺序输出每行 `values`（长度须等于 col_count），列号由本地按位置确定——v1 让模型自报绝对列号，实测 25 列宽表整体错位一格；合并跨度用可选 `spans` 声明。按 (页, 表) 批量取回目标行，增量并入 `cells` 并登记 `fetched_rows`/`fetched_cols`；含 `row_labels` 规范化精确匹配与 `row_locate_v1.txt` 仲裁（FR-3.14）；values 长度不符整行丢弃留痕、跨度越界按 FR-3.9 收敛/扩维留痕（FR-3.15）。`benchmarks/eval_fetch.py` 度量 EV-10：071.pdf 的 TA0/TA6/TA11/TA14 一次调用取回 4 行 100 格，定位 4/4，8 项断言全过；v2 单次成本 input 3499（图像 2480）/ output 444 / 10.9s。**Phase 4 全量作答暴露 v2 的整列取数缺口**：`requested_cols` 只请求部分列时模型只回该列，`values` 长度与 `col_count` 不符导致整行丢弃（44 行只取回 25 行）。已新增 `table_fetch_v3.txt` 明确「values 仍须给满 `col_count`」，并把 `prompt_versions.table_fetch` 升到 v3；取数缓存键含 Prompt 版本，旧结果自动失效。
4a. `table_header.py`：FR-3.16 表头精修。**已完成**。表格线裁表头带放大 3 倍单读，本地按「数据行截断 / 叶列行权威 / 铺满 / 细分 / 嵌套」重建网格；071.pdf 由 3 层 26 列修正为 4 层 25 列（OQ-16 收口），精修原始响应随 survey 缓存重放。
5. `page_context.py`：FR-3A 独立通道。**已完成**。新 Prompt `page_context_v1.txt`，产出 `PageContextRecord`；页图按 orientation 反向旋转回原始版面再读，使「右上角/左侧竖排」等方位词与题面直接可比；文档级信息（总页数、跨页多表）由本地汇总，不问模型（FR-3A.3）；缓存原子写。`benchmarks/eval_page_context.py` 度量 EV-12：071/072/073 共 5 页 12 项断言全过，680/685/690/692/693/696/706/707 所需字段全部可取。
6. `text_layer.py`：FR-2 双源抽取 + `is_text_layer_reliable()` 乱码检测（落实 DA-6）。
7. `table_store.py`：JSONL + SQLite 双写与按 `file_md5`/`title`/`table_id` 检索；落实 `require_cells()` 惰性完整性约束，缺数据抛 `TableDataIncomplete` 而非返回空值。
8. **并发化**：`qwen_client` 已有 semaphore（并发 4）与令牌桶，但当前 `parse_document` 是串行循环。96 页串行需 52.6 分钟、并发 4 仅需 13.1 分钟，Phase 2 必须在文档层引入并发。

验收：88 个唯一内容 / 96 页全部完成第一段勘察；EV-3 结构自洽率 ≥ 98%；EV-11 骨架完整率 ≥ 95%；**071.pdf 必须产出可用骨架**（表头 HTML + 32 条 row_labels）且第二段能取回 TA0/TA6/TA11/TA14 四行（EV-10）；`058.pdf`（弱边框，规则路径检出 0 表）能产出非空骨架；`071.pdf` 的 cells 文本不含乱码字符；FR-3A 能在 071/072.pdf 上取到「右上角标准号」与「竖排表名」（EV-12）。

### Phase 3：表格定位

1. `table_store.py`：FR-4 表格库。**已完成**。JSONL（人工检查/diff）+ SQLite（检索列 + payload JSON）双写，`TableRecord` / `PageContextRecord` 全字段往返；接口含 `reset / add_tables / add_page_contexts / tables_for_file / table_by_id / tables_by_title / all_tables / file_stats / page_context(s)`。
2. `table_retriever.py`：FR-5 三级定位。**已完成**。
   - 第 1 级：题目内嵌表名（FR-5.4，优先于 hint）与 `table_hint` 的规范化精确匹配（复用 `table_fetch.normalize_label`）；
   - 第 2 级：BM25（jieba）+ `text-embedding-v4` 向量混合召回（weighted / rrf 可配置）取 `initial_k`，`gte-rerank-v2` 精排到 `final_k`；精排 top1 相关性 ≥ `arbitrate_confidence` 时直接定案；
   - 第 3 级：`qwen3.8-max` 按 `table_locate_v1.txt` 在候选标题列表中单选仲裁，输出 `table_id` + 理由 + 置信度；
   - 定位结果与置信度逐题追加 `locate_detail.jsonl`（FR-5.5）。
3. 单表文件短路（FR-5.2）与 `TableLocateFallback` 全表上下文兜底（FR-5.6）已实现；无表文件（089.png）的定位失败属**预期路由**到视觉直答通道，不计入 EV-8 分母。
4. `main.py parse` 接入真实链路：`survey_documents`（文档级并发）+ FR-3.16 表头精修 + FR-3A 页面上下文 + 建库。

验收（子集 001/006/010/071/089 实测，`benchmarks/eval_retrieval.py`，8 项断言全过）：EV-8 = 68/68 = 100%（目标 ≥ 95%）；stage 分布 single 42 / arbitrate 20 / rerank 6 / empty 10；010.png 的 28 道无 hint 题全部单表短路命中；006.pdf 八张表的多表题全部经精排或仲裁命中，且与 hint/内嵌表名唯一匹配离线判真一致。全量 908 题的 EV-8 待全量 parse 后复测。

### Phase 4：三条作答链路

1. `benchmarks/official_example_check.py`：**本阶段第一步，先于任何 answerer 编码**。把 spec 3.4.1 的整表 7 个单元格硬编码为构造输入，跑 `range_parser` + `structure_assembler`，要求逐字节复现 3.4.1（整表）与 3.4.2（前 1 行和前 1 列）两段官方 JSON。这一步不调用任何模型，是 SR-1 ~ SR-8 落地正确性的唯一硬证据，也是阻断性验收第 7 项。**已完成**，53 项检查全过。
2. `range_parser.py`：中文恢复范围解析，输出 `(row_set, col_set)` 或 `FULL`。支持「第一行」「前3列」「前两行」「第一列」「整个表格」「表头行」及中文数字/阿拉伯数字混写。「表头行」映射为 `{0 .. header_depth-1}`。**已完成**。
3. `structure_assembler.py`：按 SR-4 做并集选取与去重，按 SR-1/SR-2/SR-3 直接沿用完整表格的 `row_count`/`col_count` 与绝对坐标及真实合并跨度（不裁剪、不重编号），按 SR-5 断言被覆盖位置未输出，按 SR-7 规范化 `text`，按 SR-8 固定键序序列化。**不重试模型、不输出伪造内容**，`TableRecord` 损坏时抛 `StructureRecordInvalid`。**已完成**。
4. `solver.py` 的 structure 分支：FR-6.1 串起 2 与 3；目标行列未物化时先按 FR-3.11 补取再组装（`_ensure_structure_cells`）。原计划的 `answerer/structure.py` 未单独建文件——structure 链路没有模型调用、没有采样与投票，单独开一个 answerer 类只增加一层转发，直接落在 `solver._solve_structure` 更直观。**`header_depth` 不再单独投票**：它在解析阶段已由 FR-3.7 与 FR-3.16 精修确定（OQ-16），再表决会与解析结果冲突，spec FR-8.2 已同步修订。
5. `answerer/extract.py` + `answerer/context.py` + `table_view.py`：FR-6.2 文本通道 + 取数前置。行标签匹配带 ASCII 边界检查（避免 `TA1G` 误命中 `TA1GELI`），命中后整行取回；`table_view` 把骨架表渲染成带绝对行号、叶列号、表头层结构与「… 表示未取回」提示的文本视图，满足 FR-6.2 对残缺上下文的显式标注要求。**已完成**。
6. `answerer/thinking.py` + `calculator.py`：FR-6.3 两段式。取数计划用严格 JSON Prompt（`thinking_plan_v1.txt`），与 `table_locate` 等既有阶段保持同一解析路径；`Decimal` 精确算术，支持 sum / difference / product / ratio / percent / percent_change / max / min / mean 与列式 count / sum / max / min / mean + 数值筛选；单位换算覆盖元 / 千元 / 万元 / 百万元 / 亿元，`%` 按单位标记处理（不做 0.01 缩放）。计划执行失败先补取重放一次，仍失败记 `PlanResolveFailed` 转视觉直答。**与原计划的差异**：未使用 function calling——既有各阶段统一走「Prompt 内 JSON 契约 + `extract_json` 落盘」，多开一条 tool_calls 路径会引入第二种失败形态，收益不足。
7. `normalizer.py`：FR-7 全部条目，每条规则实现为独立配置开关（FR-7.7），新增 `normalize_answer` 答案级入口、`strip_explanatory_prefix`、`strip_currency_units` 两个开关；规范化前后值都进 `solve_detail.jsonl`（FR-7.6）。**已完成**。
8. `voting.py`：FR-8 全部条目，含平票取最短、`VoteTie`、`consistency_score`、`LowConfidence`；单条采样规范化失败记 `AnswerFormatViolation` 并以空串参与表决，不静默丢弃。**已完成**。
9. `question_router.py`：FR-6 分流，含 FR-6.4 页面上下文关键词与 FR-6.2 三类视觉触发条件；第四类「单元格数明显少于文本层 token 数」需在作答期重跑文本层，成本高于收益，留作 Phase 6 迭代项。**已完成**。
10. `main.py solve` 接通真实链路：定位 -> 路由 -> 采样作答 -> 投票 -> 规范化 -> 逐题写 `solve_detail.jsonl`。**已完成**。

验收（`python main.py solve --ids 25,679,680,681,682,683,684,685,686,687,688,859,860`，实跑 13 题）：

- structure 2 题：id=25 返回 `row_count=11 / col_count=3 / 12 cells`（第一行 + 第一列并集），id=679 返回 4 层表头 29 cells、`row_count=39 / col_count=25`；`official_example_check.py` 复跑 53/53。
- extract 4 题 + thinking_text 2 题 + 页面上下文 2 题：681 返回 TA0 杂质 `["0.15","0.10","0.03","0.015","0.15"]`（顺序与题目字段一致），682/683/684 返回单元格原文，686「TA0 的 Fe 与 O 上限之和」经计划 + Decimal 得 `0.3`（计划引用 row=4 / col=18,22，补取一次后重放），687 返回「不含」，688 返回跨列上级栏目「杂质,不大于」，680/685 分别返回标准号与竖排表名。
- 视觉通道 2 题（089.png 无表文件）：859 红块计数返回 `{"count":7}`，860 返回红色合并块编号 `1`，均 3/3 一致。
- 13 题采样一致性均值 1.000，LowConfidence 0 题，空答案 0 题；成本 9 次计费调用 / 9356 token（其余 33 次命中缓存）。

全量 908 题的 EV-5 / EV-6 实跑记录（2026-12-03）：

- `parse` 全量成功：89 个文件 / 141 张表 / 97 页上下文，519k token，墙钟 962s。
- `solve` 全量跑到 id≈334 时百炼账户欠费（`Arrearage`），此后 574 题的云端调用全部失败；`solve` 的单题护栏按预期留痕（`AnswerFailed=542`）并继续写完 908 行明细，未再中断。因此以下指标只在 **id<=333 的 333 题有效区间**成立：
  - **EV-5 采样一致性均值 0.9379**（目标 ≥0.75，达标）：276 题 3/3 一致、52 题落在 0.6~0.75、5 题 <0.6（id=59/88/98/238/248，均为 `VoteTie` 或口径歧义）；按题型为 extract 0.9474 / structure 1.0000 / thinking 0.9054。
  - **EV-6 取数计划坐标命中 128/150 = 85.3%**（目标 ≥0.90，未达标）：计划 JSON 可解析率 100%。14 例执行失败分四类：模型把运算名填进 `mode`（`count`/`difference`）、`operand` 行号落在表头区间、目标单元格是非数值文本（课程表/时间表被误判为计算题）、筛选条件无匹配。这四类都是 Prompt 契约问题，留作 Phase 6 换 `thinking_plan_v2` 收口。
- 成本：1467 次调用 / 1.48M token（图像 134k），其中欠费后仍有 169 次命中缓存。充值后重跑只需补算未缓存部分。

### Phase 5：评测、提交与全量运行

1. `evaluator.py` + `benchmarks/eval_pipeline.py`：EV-1 ~ EV-9 全量实现，输出 `eval_report.json` 与 Markdown 摘要。EV-2 按 3.4.4 的修正规则实现，只做越界/重叠/覆盖检查，不做 `row_count` 与 cells 的等值反推。
2. `submission.py`：FR-10，含阻断性校验与 `--strict` 模式。
3. `benchmarks/cost_report.py`：成本报表与 `cost` 子命令。
4. 小样本试跑（10 文件）→ 全量 `parse` → 全量 `solve` → `eval` → `submit --strict`。
5. 复核 `LowConfidence` 清单，针对性调 Prompt 版本号后重跑受影响题目（缓存机制保证只补算变更部分）。

验收：spec 第 6.1 节全部阻断性项通过；第 6.2 节质量性指标达标；`submission.xlsx` 908 行齐全。

### Phase 5.5：判分口径探测（OQ-2 收口）

首次基线提交得到 S0 后执行，对应 spec 6.4。

1. `probe_builder.py`：从 `solve_detail.jsonl` 读取已产出的原始答案，按指定的规范化开关组合**只做重新序列化**，产出探测版 `submission_probe_P{n}.xlsx`。全程不调用模型，零 token 成本，单次生成秒级完成。
2. 按 P-1（千分位）→ P-2（空白）→ P-3（JSON 键序与缩进）顺序提交，每次记录 ΔS 到 `score_history.md`。
3. P-4（数组顺序反转）与 P-5（数值加 0.5 偏移）作为方法学对照，用于确认「ΔS 可被观测」，仅在 P-1~P-3 结论明确后执行。
4. 每次探测当日预留至少 1 次额度，用于在排行榜规则未明（OQ-2a）时回滚到已知最优版本。
5. 结论回填 `normalizer.py` 的默认开关值，并在 spec 6.4 表格补写判读结果。

验收：至少 P-1、P-2、P-3 三项得到明确判读；`normalizer.py` 默认配置更新为实测最优组合。

### Phase 6：提交后迭代

1. 按题型拆分失分：structure / extract / thinking 哪一类拉低总分，针对性提升 Prompt 版本或扩大视觉通道覆盖面。
2. structure 题若整类失分，优先复查 `header_depth` 判定（33 道模板题共用此逻辑，一处错误影响 33 题），而非复查 JSON 组装（组装已由官方示例回归保证）。
3. 用 EV-5 识别疑似歧义题（多次采样答案高度分散），对应 OQ-8；这类题目不投入过度调优。
4. 每轮迭代只改一个变量，用缓存机制控制成本。每日 5 次额度按「1 次迭代提交 + 1 次回滚预留 + 3 次机动」分配。

### Phase 7：按问题分层的后续优化（对应 spec 第 8 章）

> 基线：56.7000 分（约 515/908 题）；**当前已至 S2 61.9 分**（`solve_detail.S2_61.9.jsonl`，空答案仅 1 题）。失分题先按「看错字 / 放错格 / 理解错字段」归入唯一层级，每层每次只改一个变量，改前快照 solve_detail，改后用对应指标验证。下一轮优化落地清单见 Phase 7.1（对应 spec 8.6）。
> `prompt.py` 为独立对照基线（视觉模型把表格识别为 JSON → 文字模型基于 JSON 作答），支持 `--ids` 跑典型题、`--model` / `--vision-model` / `--text-model` 切换做多模型对比，结果按模型分文件落盘。

| 层级 | 任务 | 工具 / 机制 | 验证指标 |
| --- | --- | --- | --- |
| 输出层 | P-1 判分口径探测（千分位 / 空串 / % 三组开关各提交一次） | normalize 开关翻转 | 提交得分变化（OQ-2 收口） |
| 输出层 | 已完成：空答案视觉复核（非空 + 三次一致才覆盖，陷阱题 id 315 保持空） | solver._maybe_vision_recheck | 空答案数从 12 下降，且不误覆盖 |
| 结构层 | 修复 table_survey 标题行右侧数量/单位被丢弃（id 134 类；locate fallback 57 题集中于采购单 014~018） | 改 table_survey 骨架解析，只重解析受影响文件 | EV-4 numeric_recall；fallback 题数下降 |
| 结构层 | 评估云端解析服务对结构层的收益：百炼文档智能解析（OQ-5 书面确认后）或 MinerU.net API；仅调用云端 API、不本地跑模型 | 云端 API 调用 + cost 记账 | 与 table_survey 的结构差异率（EV-4 对照） |
| 数据/推理层 | 反向校验：合计关系本地校验（小计 = 子项之和），不等时定位差异行触发局部重识别 | calculator + PIL 裁剪 + 2x/4x 放大二次识别 | LowConfidence 数下降 |
| 数据/推理层 | 已完成：文本列等值计数补齐（id 3 由 4 修正为 6，表格数据核对确认） | compute_column keep_text | id 3 类 thinking 题不再退化视觉 |
| OCR 层 | qwen-vl-ocr 对数值类题 / 低置信题二次确认 | 视觉备选通道 | 数值题答案变化率（应低，否则有真错误） |
| OCR 层 | 多通道交叉验证：qwen-vl-ocr OCR 通道与 qwen3.8-max 结构通道比对（受统一模型硬约束，不混用文本模型档位）→ 见 Phase 7.1 P2 | 新增 qwen_vl_ocr 调用 + cost 记账 | EV-15 OCR-结构交叉一致率 |
| 语义层 | 11 道 LowConfidence 题逐题归因；仅对可归因 Prompt 的做 Few-shot 调优，歧义题（OQ-8）不调优 | prompts/ 版本号递增 | 一致性均值提升 |
| 图像层 | 质量路由：cv2 倾斜估计（\|skew\|>1° 纠正）+ 百炼四方向旋转小调用（仅图片） | cv2 + OQ-15 小调用缓存 | 旋转/倾斜件的识别一致性 |
| 图像层 | 小字体复杂表升 300 DPI 实测 | 渲染参数 | 对照 200 DPI 的答案差异与 token 成本 |

每日 5 次提交额度沿用「1 次迭代提交 + 1 次回滚预留 + 3 次机动」分配；多模型对比先用 prompt.py 跑典型题，确认方向后再进正式流水线。

### Phase 7.1：下一轮优化落地清单（P0–P4，对应 spec 8.6）

> 在 S2 61.9 分基础上迭代。画像：908 题空答案仅 1 题，`consistency < 1.0` 的约 74 题（extract 41 / thinking 33）当前仅多数票接受、未触发复核。顺序原则：纯本地零调用项优先，新增调用 / 重跑全量项靠后；每次只改一层一个变量，改前快照 solve_detail，改后用对应候选 EV + 提交得分双向验证，不升即回滚。

| 优先级 | 编号 | 对应层级 | 落地动作 | 新增 / 改动模块 | 验证指标 | 是否需重跑全量 |
| --- | --- | --- | --- | --- | --- | --- |
| P0 | 业务规则引擎 + 反向校验 | 数据/推理层 | 新增本地规则：number 范围（数量 > 0、百分比 0~100）、日期格式 `yyyy-MM-dd`、单位白名单、合计关系（小计 = 子项之和、行/列合计一致）；规则不替代 VLM，只在异常时定位可疑 Cell 坐标并标记，交 P1/P2 触发重识别 | 新增 `src/rules.py`；在 solver 作答末端接入；异常入 `anomalies.jsonl` | EV-13 规则校验通过率（候选） | 否（纯本地，可离线增量验证） |
| P1 | 分歧样本触发交叉复核 | 输出层 | `consistency < 1.0` 且 `answer_format ∈ {number, json}` 时，触发一次差异化复核（换 page_context 通道 / 裁剪相关行放大重读 / qwen-vl-ocr 比对）；与原众数一致则接受并提置信，不一致升级为可疑交 P0/P2 | 改 `src/solver.py` 投票后段；复用 `src/answerer/` 通道 | EV-14 分歧复核命中率（候选）；EV-5 一致性分布 | 否（仅覆盖分歧题，增量调用） |
| P2 | OCR / Structure 双链路 + qwen-vl-ocr 交叉 | OCR 层 + 结构层 | 对关键字段（金额/日期/百分比/编号）用 qwen-vl-ocr 出带坐标纯文本，与 VLM 结构输出对应 Cell 比对；不一致标记可疑 Cell，触发 P0/P3 局部重识别 | 改 `src/qwen_client.py` 增加 ocr 通道；新增 `src/ocr_crosscheck.py`；接入 `src/table_fetch.py` 后段 | EV-15 OCR-结构交叉一致率（候选） | 是（新增调用，需重跑全量） |
| P3 | 表格区域裁剪 + 区域内提分辨率 | 图像层 + OCR 层 | 用表格线 / 骨架坐标裁出表格区域，区域内放大到 ≤ 2.5MP 像素预算上限再送 VLM 识别 / 取数 | 改 `src/doc_loader.py` / `src/table_fetch.py` 增加区域裁剪与放大 | EV-4 numeric_recall 对照；image_tokens 成本 | 是（动 parse 链路，需重跑全量） |
| P4 | 图像质量评分路由 | 图像层（证据门控） | 先证图像层失分占比；再建 Image Quality Score（分辨率/模糊/旋转/倾斜/对比度/阴影/透视），按评分路由：自动旋转 / 倾斜纠正（\|skew\| > 1°）/ 低分辨率放大默认执行；仅低对比度触发 CLAHE；二值化 / 去噪 / AI 超分默认不启用，确需时保留原图做双路比对 | 改 `src/doc_loader.py`；新增 `src/image_quality.py`（PIL/cv2 本地确定性） | 图像质量分布与失分相关性 | 是，且未证实前不得启用 |

落地顺序：P0 → P1 → P2 → P3 → P4。P4 设证据门，未用 EV 证明图像层失分占比前不启用任何图像层新处理。不越层修复（spec 8.5）。

---

## 6. 成本与性能预算（Phase 0 实测已回填）

### 6.1 语料规模（实测，非估算）

| 项 | 值 |
| --- | --- |
| `tests.xlsx` 题目数 | 908 |
| 被题目引用的文件数 | 89 |
| 按内容 MD5 去重后 | 88（DA-3：`010.png` 与 `056.png` 内容相同） |
| 需计费解析的页数 | **96 页**（原估 110 页偏高） |

### 6.2 表格识别阶段（单段全量物化的实测基线）

`qwen3-vl-plus`，DPI 200，`max_pixels=2500000`，实测 6 页后按单页均值外推到 96 页。**注意这是改为两段式之前的测量**，output 侧偏高（大表退化前会吐出上千 token 的残缺 HTML），两段式落地后需重测：

| 指标 | 单页均值 | 96 页外推 |
| --- | --- | --- |
| input_tokens | 3411 | 327,440 |
| 其中 image_tokens | 2615 | 251,056 |
| output_tokens | 1483 | 142,400 |
| 识别表格数 | 1.8 | 176 |
| 串行耗时 | 32.9s | 3155s（52.6 分钟） |
| 并发 4 耗时 | - | **789s（13.1 分钟）** |

单页 image_tokens 稳定在约 2450~2480（贴近 2496 封顶），说明 `max_pixels` 设置得当：既用满了可用分辨率，又没有落入服务端不可控降采样。**input 侧的成本主要由图像决定，与解析策略无关**，因此上表的 input 外推对两段式仍然有效。

### 6.2a 两段式改造后的实测成本（已重测，取代上表的 output 侧）

第一段 `table_survey` 在同样 6 页上重测的结果：

| 指标 | 单段全量物化（旧） | 两段式骨架（新） |
| --- | --- | --- |
| input_tokens / 页 | 3411 | 3173 |
| 其中 image_tokens / 页 | 2615 | 2202 |
| output_tokens / 页 | 1483 | **1101** |
| 串行耗时 / 页 | 32.9s | 22.9s |
| 96 页串行 | 52.6 分钟 | **36.6 分钟** |
| 96 页并发 4 | 13.1 分钟 | **9.2 分钟** |
| 96 页 output 外推 | 142,400 | **105,680** |

关键验证：071.pdf 从「两次调用仍失败、output 2980」变为「一次调用成功、output 603」，产出 39×25 骨架（28 个表头单元格 + 35 条行标签，置信度 1.00），其中行标签含 TA0/TA6/TA11/TA14，足以支撑第二段定向取数。

样本中 11 张表有 10 张走自适应全量物化、1 张（071.pdf）走骨架，说明 300 单元格阈值把绝大多数表留在了单次调用内，第二段只会在少数大表上触发。

页面上下文独立通道（FR-3A）实测成本：071/072/073 共 5 页 5 次调用，input 14590（其中图像 12400）/ output 717 / 19.7s，即约 2918 input（2480 图像）+ 143 output 每页；外推 96 页约 +280k input / +14k output，与 6.2a 的估算同量级，见 OQ-14 权衡说明。第二段 `table_fetch` 实测成本（071.pdf，正立页图，一次调用取 4 行 × 25 列 = 100 格，v2 按位置定列）：input 3499（其中图像 2480）/ output 444 / 10.9s。即第二段单次成本与第一段同量级（页图占 input 的 71%），批量合并（FR-3.12）是控制成本的关键。

### 6.3 其余阶段预算

| 阶段 | 调用规模 | 模型 | 备注 |
| --- | --- | --- | --- |
| 页图渲染 | 88 个唯一文件，96 页 | 无（本地） | 仅 CPU 与磁盘 |
| 表格定位仲裁 | 多表文件题目，估约 300 题 × 1 次 | qwen3.8-max | 单表文件短路不计费 |
| structure 作答 | 39 题 | 无（本地组装） | JSON 由 `structure_assembler` 按 SR-1~SR-8 确定性生成，零 token；`header_depth` 随表格识别一次产出 |
| extract 作答 | 653 题 × 3 采样，文本通道为主 | qwen3.8-max | 约 1959 次文本调用；视觉兜底比例待 Phase 4 实测 |
| thinking 取数计划 | 216 题 × 3 采样 | qwen3.8-max（function calling） | 约 648 次 |
| thinking 算术执行 | 216 题 | 无（本地 Decimal） | 零成本 |
| 判分口径探测 | P-1 ~ P-5 各 908 题重新序列化 | 无（本地） | 零 token，只消耗提交额度 |
| Embedding | 表格标题与题目向量化，约 1100 条 | text-embedding-v4 | 批量 16 条/次，约 70 次 |
| Rerank | 多表定位候选，约 300 次 | gte-rerank-v2 | 候选数 ≤ 10 |

### 6.4 两个影响预算的实现要求

1. **`parse_document` 目前是串行的**。`qwen_client` 已有并发闸（semaphore=4），但 Phase 2 完整实现必须在文档层引入并发，否则 96 页要跑 52.6 分钟而非 13.1 分钟。
2. **重试成本很高**。FR-3.3 的一次重试等于整页重跑（实测 071.pdf 单页重试多花约 3000 input + 1500 output token，多耗 30~60s）。因此 `table_parser` 已把「维度改写」这类轻微修正与「结构校验未通过」这类阻断性问题分开，只有后者触发重试。

structure 题改为本地组装后，视觉调用总量从原估约 117 次降为 0，是 OQ-1 收口带来的直接成本收益。

---

## 6.5 Phase 0 校准暴露的两个设计问题（已决策）

### 问题一：超大表格输出退化（阻断性）→ 已选方案 B

071.pdf 的「表1 工业纯钛化学成分」约 32×27 ≈ 800+ 单元格，识别失败。在四档 max_tokens 下实测：

| max_tokens | finish_reason | output_tokens | JSON 可解析 |
| --- | --- | --- | --- |
| 2048 | length | 2048 | 否 |
| 8192 | **stop** | 1392 | 否 |
| 16384 | **stop** | 3239 | 否 |
| 32768 | **stop** | 584 | 否 |

**不是 max_tokens 截断**：8192 及以上三档 finish_reason 均为 stop，模型自行停止；输出长度在 584~3239 间剧烈波动，声明的行列数在 32×27 / 25×24 / 32×25 间跳变，输出尾部是长串重复的 `<td>—</td>`，属典型重复退化。提高 max_tokens 无效。

对照可用样本：单页 44 单元格（output 599）、50 单元格（output 428~1432）、两页合计 217 单元格（output 3461）均正常。**经验安全区间约为单页 300 单元格 / output 4000 token 以内。**

关键观察：071.pdf 的 10 道题实际需要的是表头行（2 题）、TA0/TA6/TA11/TA14 四个特定牌号行（6 题）、页面角落信息（2 题）——**没有任何一题需要完整的 800 单元格**。072/073.pdf 同理。

三个候选方向与决策结果（**已选 B**）：

| 方案 | 做法 | 代价 | 决策 |
| --- | --- | --- | --- |
| A 行带切块物化 | 大表页图横向切条带分别识别再拼接 | 保留现有「全量物化」设计，但需解决条带间表头继承与行拼接；800 单元格表仍要付 3~4 倍调用成本 | 未采用 |
| **B 两段式按需解析** | 第一段只取表格骨架（标题/行列数/header_depth/表头 HTML/首列行标签），并对 ≤300 单元格的中小表自适应全量物化；第二段按题目所需行列做定向批量取数 | 需改写 spec FR-3/FR-4 的「一次物化整表」假设（已改写）；extract/thinking 的视觉调用次数上升 | **已采用**，落地为 FR-3.1~3.15 |
| C 混合 | 中小表全量物化，大表走两段式，两条独立解析路径 | 成本与鲁棒性最优，但要维护两条路径与分流判定 | 未单独采用，但其核心收益已被 B 的 FR-3.1a 自适应物化吸收——B 用同一条代码路径实现了「小表全量、大表骨架」 |

方案 B 的附带收益：39 道 structure 题中的 33 道「表头行结构」仅凭第一段的 `header_cells` 即可作答，**完全不需要第二段**。

### 问题二：存在「表格之外」的提问 → 已选独立采集通道

逐题核查 071/072/073.pdf 的 30 道题，发现相当一部分问的不是表格内容，而是被 FR-3.6 明确要求排除的元素：

| id | 问题 | 需要的信息 |
| --- | --- | --- |
| 680 | 右上角标准号 | 页角标注 |
| 685 | 表格左侧竖排标题 | 竖排页边文字 |
| 690 | PDF 页数 | 文档元信息 |
| 692 / 693 | 第1页左侧/右侧竖排表名 | 竖排页边文字 |
| 696 / 706 | 是否同时出现表1续表和表2 / 是否跨页展示多个表格 | 版面级判断 |
| 707 | 该 PDF 的页数与第1页可见主表数量的乘积 | 文档元信息 + 版面计数 |

决策：新增一路**独立的页面上下文采集通道**（FR-3A），单独 Prompt、单独调用、单独缓存，产出 `PageContextRecord`（页角标注、竖排页边文字、页眉页脚、本页主表数、是否续表、版面描述）；文档级信息（总页数、是否跨页多表）由本地汇总各页记录得出，不问模型，以规避 RC-5 与幻觉。FR-3.6 的「排除页眉页脚」收窄为「不得当作表格单元格」，不再等于丢弃。

粗估这类题在 908 道中占数十道量级。代价是每页多一次视觉调用、需重发同一张页图，96 页约增 251k input token（见 6.2a）。该性价比登记为 OQ-14，Phase 2 实测后再决定是否合并进第一段。

---

## 7. 风险与对策

| 编号 | 风险 | 影响 | 对策 |
| --- | --- | --- | --- |
| R-1 | structure 题的行列数与坐标语义判断错误，39 题全错 | 直接损失约 4.3 分 | **已消除**。OQ-1 由官方两段 JSON 示例逐字确认并固化为 SR-1 ~ SR-8（spec 3.4）；Phase 4 第一步即以官方示例做逐字节回归，且 JSON 由本地代码组装而非模型生成 |
| R-1b | 「表头行」层数判定错误，33 道模板题同时失分 | 损失约 3.6 分，是 structure 题剩余的最大单点风险 | `header_depth` 随第一段勘察一次产出（FR-3.7）并经 FR-8.2 多次采样投票；众数不唯一时取较小值；Phase 6 第 2 条把它列为 structure 失分时的首要排查项。Phase 0 实测 006.pdf 的 6 张多级表头表全部正确给出 `header_depth=3` |
| R-2 | 判分口径未知（OQ-2），本地一致性高但线上得分低 | 迭代方向误判，可能损失数十分 | 规范化最保守形式为默认；`normalizer.py` 每条规则做成独立开关；Phase 5.5 用 P-1~P-5 成批探测实验收口，ΔS 判读后回填默认配置 |
| R-3 | 提交额度分配不当，探测实验挤占迭代空间 | 迭代变慢 | 额度已确认为每日 5 次按天重置（非总量 5 次），赛季内百次量级；按「1 次迭代 + 1 次回滚预留 + 3 次机动」分配；排行榜取值规则未明（OQ-2a）前一律预留回滚额度 |
| R-4 | VLM 对弱边框/无框表格漏识别或幻觉 | extract/thinking 大面积失分 | EV-4 文本层交叉一致率监控；EV-3 结构自洽校验；`parse_confidence` 低于阈值时强制走视觉通道并提高采样次数。Phase 0 已验证：010.png 卡片式布局在 Prompt 显式纳入「日程表/看板/卡片式布局」后成功识别为 12×7 表；089.png 纯数字矩阵在收紧 `NonTableBlock` 规则后不再被误删 |
| R-4b | **超大表格输出退化**（Phase 0 新发现，阻断性） | 071/072/073.pdf 等大表文件的题目全部失分 | **已通过方案 B 消解**。实测确认不是 max_tokens 截断而是模型自行停止（`finish_reason=stop`），提高上限无效；改为两段式后第一段只出骨架、输出量小，第二段按 (页,表) 批量定向取数。安全阈值固化为 `table_parse.full_materialize_cells=300`。剩余风险转为 R-4d |
| R-4c | **表格之外的提问无法覆盖**（Phase 0 新发现） | 数十道题失分（标准号、竖排表名、PDF 页数、版面判断） | **已通过 FR-3A 独立通道消解**。FR-3.6 的排除范围收窄为「不得当作表格单元格」；文档级信息由本地汇总得出以规避幻觉。剩余风险为 OQ-14 的成本性价比 |
| R-4d | 第二段行定位失败（`row_labels` 匹配不到目标行） | 大表上的 extract/thinking 题退化为视觉直答，成本上升且准确率下降 | FR-3.14 两级定位（规范化精确匹配 → Qwen 单选仲裁）；失败记 `RowLocateFailed` 并转视觉直答，不静默丢题；用 EV-10 度量，首批验证样本为 071.pdf 的 TA0/TA6/TA11/TA14 与 073.pdf 的 TB6/TB14 |
| R-4e | 两段式引入「用残缺数据作答」的新风险 | 模型基于部分行列推断出「不存在」「合计为 0」等错误结论，比直接失败更隐蔽 | FR-4 的 `require_cells()` 强制惰性完整性检查，缺数据抛 `TableDataIncomplete` 而非返回空值；FR-6.2 要求把部分表格的上下文显式标注为「非完整表格」；FR-6.3 的排序/筛选/计数类运算必须整列取回，不得只用计划点名的几行 |
| R-5 | 超大图（8.3MP）超出模型输入上限或被压缩到不可读 | 057.jpg、084/085.png、087.png 等失分 | **已消解**。Phase 0 实测 8.34MP 原图被接受但 image_tokens 封顶在 2496，说明服务端会自行降采样；已新增 `render.max_pixels=2500000` 主动压到封顶以下，由本项目用 LANCZOS 控制降采样质量，实测超预算页图 0 张 |
| R-6 | 多级表头 rowspan/colspan 还原错误 | structure 题失分、extract 题定位错列 | HTML 作为中间表示；结构校验强制「被覆盖位置不输出」；对 006/007/067.pdf 等多级表头文件做专项复核 |
| R-7 | 跨页表格（072/073.pdf「（续）」）拼接错误 | structure 题 id=689/699 失分 | FR-3.4 只标记 `continued_from` 不物理合并，由 `range_parser` 按题目决定使用范围 |
| R-8 | 大模型算术错误 | 216 道 thinking 题失分 | 两段式：取数计划 + Python `Decimal` 执行；EV-6 监控坐标命中率；`PlanResolveFailed` 留痕 |
| R-9 | 单位/量纲错误（百万元 vs 元） | 数值题答案数量级错误 | 取数计划强制记录单位；`calculator.py` 统一换算到题目要求单位 |
| R-10 | API 限流或超时导致部分题目缺失 | 提交不完整 → EV-1 不通过 | 令牌桶 + 指数退避 + 分阶段缓存续跑；`submit` 前强制检查 908 题全覆盖 |
| R-11 | 成本超预算 | 无法完成多轮迭代 | `cost` 子命令实时报表；`--limit` 小样本先行；缓存键覆盖页图/表格/单题响应三级 |
| R-12 | 中文乱码（用户规则 3） | 产物不可用 | 源码与产物统一 UTF-8；JSON `ensure_ascii=False`；xlsx 用 openpyxl；每个 Phase 验收包含中文显示检查 |
| R-13 | 误改已有三个项目（用户规则 1、NFR-2） | 破坏已完成功能 | 新项目零跨项目 import；实现期不触碰三个已有目录；复用一律拷贝改造 |
| R-14 | 隐藏测试集与本地清单不一致（OQ-6） | 本地调优失效 | 流水线以 `tests.xlsx` 为唯一题目来源，对新增清单零改造可用；不硬编码任何题目 id 或文件名模式（RC-5） |
| R-15 | 合规风险：误用非 Qwen 模型或本地模型 | 成绩无效 | `qwen_client.py` 模型名白名单强校验，非 `qwen*` 前缀直接抛错；`requirements.txt` 不含 torch/transformers，从依赖层面杜绝本地推理 |

---

## 8. 实现顺序与依赖关系

```
Phase 0（成本与分辨率校准）
   |
Phase 1（config / qwen_client / cost / question_loader / CLI 骨架）
   |
   +---> Phase 2（doc_loader / text_layer / html_table / table_parser / table_store）
   |        |
   |        +---> Phase 3（table_retriever）
   |                 |
   +-----------------+---> Phase 4（official_example_check → range_parser / structure_assembler
                              |        / 三条 answerer / calculator / normalizer / voting）
                              |
                              +---> Phase 5（evaluator / submission / cost_report / 全量运行）
                                       |
                                       +---> Phase 5.5（判分口径探测 P-1 ~ P-5，需 S0 基线）
                                                |
                                                +---> Phase 6（提交后迭代）
```

依赖说明：

- Phase 2 → Phase 3 → Phase 4 为强依赖，不可并行。
- Phase 4 第 1 步（`official_example_check.py`）**不依赖 Phase 0~3**，只依赖 `range_parser` 与 `structure_assembler` 两个纯本地模块，可以在项目一开始就独立完成并验收。这是整个计划中唯一能在零模型调用、零数据依赖下闭环验证的部分，建议最先做，用来提前锁定 SR-1 ~ SR-8 的实现正确性。
- Phase 4 内部三条 answerer 链路相互独立，可并行开发。
- Phase 5.5 依赖首次真实提交得到的 S0，无法提前。

---

## 9. 交付物清单

| 交付物 | 路径 |
| --- | --- |
| 需求规格 | `spec.md`（已产出，含 3.4 官方 JSON 契约与 SR-1~SR-8） |
| 实施计划 | `plan.md`（本文档） |
| 可运行流水线 | `main.py` + `src/` + `prompts/` + `config.yaml` |
| 官方示例回归 | `benchmarks/official_example_check.py`（阻断性验收第 7 项） |
| 评测与成本报表 | `benchmarks/` + `data/output/eval_report.json` + `cost_report.json` |
| 最终提交物 | `data/output/submission.xlsx` + `submission_detail.jsonl` |
| 探测版提交物 | `data/output/submission_probe_P{1..5}.xlsx` |
| 异常与得分留痕 | `data/output/anomalies.jsonl` + `score_history.md`（含每次探测的 ΔS 判读） |

按用户规则，不额外编写单元测试脚本，也不额外产出项目说明 md；`benchmarks/` 下的脚本属赛题刚需的效果评测、成本核算与契约回归工具，与已有三个项目保留 benchmark 脚本的惯例一致。

---

## 10. 评审检查点

OQ-1、OQ-2、OQ-9（大表策略）、OQ-12（页面上下文）均已收口，结论分别落在 spec 3.4/7.1、6.4/7.2、FR-3.1~3.15、FR-3A。进入 Phase 2 完整实现前需确认：

1. **两段式的自适应物化阈值**：`table_parse.full_materialize_cells` 默认 300，取自 Phase 0 实测的安全区间上界。阈值调高会减少第二段调用但增加退化风险，调低则相反。是否接受 300 作为起点，Phase 2 实测后再调。
2. **页面上下文独立通道的成本**（OQ-14）：每页多一次视觉调用、重发页图，96 页约增 251k input token，换取数十道题（约 3~4 分）。是否接受先按独立通道实现、待 Phase 2 出真实数字后再决定是否合并进第一段。
3. 是否认可「structure 题 JSON 由本地代码确定性组装、模型只判定 `header_depth`」这一改法（Phase 4 第 1 步已实现并用官方示例逐字节验证通过，53 项检查全过）。它把 39 题的 JSON 合法性风险降为零，但把风险集中到 `header_depth` 单点（R-1b，影响 33 题）。
4. 是否认可用 Phase 5.5 的成批提交探测来收口 OQ-2。代价是每次探测都会产生一个非最优得分记录，在排行榜取值规则（OQ-2a）未明前有拉低榜面成绩的风险。
5. 是否接受「不引入百炼文档智能解析」（OQ-5）的保守合规策略。
6. 采样次数默认值 3 是否合适，或对 thinking / `header_depth` 提高到 5。
7. 项目名 `Table-RAG-Competition` 是否沿用。
