# arXiv 论文推荐与算法总结系统设计文档

## 1. 背景与目标

本项目目标是构建一个面向个人科研阅读的自动化论文发现、理解与推荐系统。用户输入关键词后，系统从 arXiv 获取候选论文，结合用户历史阅读偏好筛选高价值论文，下载原始 PDF，解析正文内容，生成结构化算法总结文档，并支持围绕论文、近期阅读和个人兴趣方向进行对话问答。

系统不是一个单纯的 RAG 应用，而是一个由论文发现、内容理解、个人兴趣建模和推荐排序组成的长期运行服务。

核心目标：

- 自动根据关键词、类别、时间窗口检索 arXiv 论文。
- 对标题、摘要、类别和历史偏好进行多阶段相关性排序。
- 只下载高价值候选论文，保存原始 PDF、解析文本、结构化总结和索引数据。
- 生成适合长期积累和复盘的算法设计总结文档。
- 支持按单篇论文、论文集合和近期阅读历史进行对话问答。
- 根据显式反馈和隐式行为更新用户兴趣画像，用于下一轮推荐。

非目标：

- 第一版不构建全量 arXiv 镜像。
- 第一版不依赖复杂 Agent 自主决策完整流程。
- 第一版不追求完美解析公式、图表和引用网络。
- 第一版不训练专属推荐模型，优先使用规则、embedding、reranker 和 LLM 组合。

## 2. 总体架构

推荐采用单机优先、服务化可扩展的架构：

```text
User / Scheduler
    |
    v
Query Planner
    |
    v
arXiv Searcher  ---> Paper Metadata Store
    |
    v
Candidate Ranker
    |
    v
Download Manager ---> PDF Object Store
    |
    v
PDF Parser ---> Parsed Document Store
    |
    v
Summary Generator ---> Markdown Summary Store
    |
    v
Chunk Indexer ---> Vector Store
    |
    v
Chat / Review / Interest Profiler
```

系统分为两类索引：

- 论文级索引：标题、摘要、作者、arXiv ID、类别、发布时间、总结、评分、用户反馈。
- 内容级索引：正文 chunk、章节、算法段落、实验段落、页码、向量 embedding。

这样可以同时支持“找新论文”“问某篇论文”“总结最近阅读方向”“根据偏好推荐下一批论文”。

## 3. 技术选型

推荐技术栈：

| 模块 | 推荐技术 | 说明 |
| --- | --- | --- |
| 后端服务 | FastAPI | 提供检索、任务、问答、反馈 API |
| 工作流编排 | LangGraph | 适合长任务、状态流转、失败重试、恢复执行 |
| RAG 与索引 | LlamaIndex | 管理文档切分、metadata、retriever、query engine |
| arXiv 获取 | arxiv.py + arXiv API | 初版按关键词检索；后续可接 OAI-PMH 做批量元数据 |
| PDF 解析初版 | PyMuPDF | 快、轻、依赖少，适合 MVP |
| PDF 解析增强 | Marker / MinerU / Docling | 用于复杂论文结构、表格、图和公式增强解析 |
| 向量数据库 | Qdrant | 支持 metadata filter、hybrid search 和本地部署 |
| 元数据数据库 | PostgreSQL | 存论文、任务、总结、行为、兴趣画像 |
| MVP 数据库 | SQLite | 单机快速启动可选 |
| Embedding | BGE-M3 / Qwen Embedding / OpenAI embedding | 本地优先用 BGE-M3；快速云端可用 OpenAI 同类服务 |
| Reranker | bge-reranker-v2-m3 / Qwen Reranker | 对候选 top N 进行精排 |
| LLM | Qwen / DeepSeek / GPT 类 API | 用于相关性判断、总结、问答、兴趣画像更新 |
| 前端 | Streamlit | MVP 快速验证；后续可升级为 Next.js |
| 原文件存储 | 本地文件系统 / MinIO | PDF 不进入向量库，只存路径和 hash |

LangChain 可以作为工具生态和模型调用层使用，但不建议让 LangChain Agent 负责完整主流程。主流程应由 LangGraph 的确定性节点控制。

PageIndex 不建议作为第一版核心依赖。它更适合重点论文的单篇深度问答，可在第二或第三阶段作为增强索引接入。

## 4. 核心模块设计

### 4.1 Query Planner

职责：

- 接收用户关键词、arXiv 类别、时间窗口、最大候选数。
- 合并用户兴趣画像中的正向关键词和负向关键词。
- 生成 arXiv 检索 query。

输入示例：

```json
{
  "keywords": ["retrieval augmented generation", "long-term memory"],
  "categories": ["cs.IR", "cs.AI"],
  "days": 14,
  "max_results": 100
}
```

输出：

- arXiv API 查询表达式。
- 本次推荐任务的 query context。

### 4.2 arXiv Searcher

职责：

- 调用 arxiv.py 获取论文元数据。
- 保存 arXiv ID、标题、摘要、作者、分类、发布时间、更新时间、PDF URL。
- 对已存在论文做去重。

约束：

- 尊重 arXiv API 访问频率限制。
- 搜索 API 只用于增量和按需检索。
- 如果后续要做大规模本地库，应接入 OAI-PMH 同步元数据。

### 4.3 Candidate Ranker

候选论文排序采用多阶段策略。

第一阶段：关键词与元数据粗排。

```text
metadata_score =
  keyword_score(title, abstract, categories)
  + recency_score(published_at)
  - seen_penalty(arxiv_id)
```

第二阶段：embedding 语义召回。

```text
semantic_score =
  similarity(query_embedding, abstract_embedding)
```

第三阶段：兴趣画像匹配。

```text
interest_score =
  similarity(user_interest_embedding, abstract_embedding)
  + tag_match_score(preferred_methods, preferred_tasks)
  - negative_tag_score(negative_keywords)
```

第四阶段：LLM 轻量判断是否值得下载。

LLM 输出结构化结果：

```json
{
  "is_relevant": true,
  "should_download": true,
  "matched_interests": ["RAG", "reranking", "long-term memory"],
  "novelty": 4,
  "engineering_value": 5,
  "theory_value": 3,
  "reason": "论文关注长期记忆检索，与用户近期关注方向高度相关。"
}
```

最终排序公式可配置：

```text
final_score =
  0.35 * query_relevance
  + 0.30 * user_interest_similarity
  + 0.15 * recency
  + 0.10 * novelty
  + 0.10 * diversity
  - already_seen_penalty
```

只对 top N 下载 PDF，避免浪费网络、存储和 LLM token。

### 4.4 Download Manager

职责：

- 下载 PDF。
- 计算 sha256。
- 按 arXiv ID 或年月目录保存。
- 更新论文状态。

建议路径：

```text
data/
  papers/
    pdf/
      2026/
        05/
          2505.12345.pdf
    parsed/
      2505.12345.json
    summaries/
      2505.12345.md
```

状态机：

```text
discovered -> ranked -> downloading -> downloaded -> parsing -> parsed
-> summarizing -> summarized -> indexed -> ready
```

失败状态：

```text
download_failed
parse_failed
summarize_failed
index_failed
```

失败应记录错误信息和重试次数。

### 4.5 PDF Parser

第一版使用 PyMuPDF：

- 提取页级文本。
- 保留 page number。
- 基于标题规则粗略识别章节。

解析输出：

```json
{
  "arxiv_id": "2505.12345",
  "pages": [
    {
      "page": 1,
      "text": "...",
      "blocks": []
    }
  ],
  "sections": [
    {
      "title": "Method",
      "page_start": 3,
      "page_end": 6,
      "text": "..."
    }
  ]
}
```

后续增强 parser 应以相同接口接入：

```python
class PaperParser:
    def parse(self, pdf_path: str) -> ParsedPaper:
        ...
```

这样可以从 PyMuPDF 平滑切换到 Marker、MinerU、Docling 或 GROBID。

### 4.6 Summary Generator

职责：

- 根据摘要、正文、章节和用户兴趣画像生成结构化 Markdown 总结。
- 重点抽取算法设计、模型结构、训练目标、实验设置、创新点、局限性和可复现性。
- 生成面向用户偏好的“对我可能有价值的点”。

每篇论文保存一个 Markdown 文件，同时将关键字段写入数据库，方便推荐和检索。

总结模板：

```markdown
# Paper Title

## 1. 基本信息

- arXiv ID:
- Authors:
- Categories:
- Published:
- Link:

## 2. 论文解决的问题

## 3. 核心算法设计

## 4. 模型/系统架构

## 5. 训练目标 / 损失函数 / 优化方式

## 6. 数据集与实验设置

## 7. 主要结果

## 8. 相比已有方法的创新点

## 9. 局限性

## 10. 对我可能有价值的点

## 11. 可复现性判断

## 12. 关键词标签
```

### 4.7 Chunk Indexer

职责：

- 将解析文本切分成适合 RAG 的 chunk。
- chunk payload 中保留 paper_id、arXiv ID、section、page_start、page_end、chunk_type。
- 写入 Qdrant。

chunk 类型：

- abstract
- introduction
- related_work
- method
- algorithm
- experiment
- limitation
- conclusion

优先把方法、算法和实验章节切得更细，相关工作和引言可以较粗。

### 4.8 Chat Service

支持三种问答范围：

- 单篇论文问答：限定 paper_id 检索。
- 多篇论文问答：限定用户选中的 paper_id 列表。
- 最近阅读问答：基于 user_action 和最近 summaries 检索。

问题示例：

- 这篇论文的核心算法流程是什么？
- 这篇方法能不能用于我的 RAG 召回链路？
- 最近一周我看的论文主要集中在哪些方向？
- 哪几篇论文都在解决长期记忆检索问题？

回答时应引用论文标题、章节和页码，避免只给泛化答案。

### 4.9 Interest Profiler

第一版不要训练复杂推荐模型，采用显式反馈、隐式行为、embedding centroid 和 LLM profile 组合。

显式反馈：

- like
- dislike
- save
- ignore
- read_later
- inspiring
- too_theoretical
- too_application
- low_quality

隐式行为：

- 打开 PDF。
- 查看总结。
- 追问论文。
- 追问具体章节。
- 导出总结。
- 收藏。

画像更新策略：

- 每天定时更新一次。
- 或每累计 20 个有效行为更新一次。
- 同时生成自然语言画像和兴趣 embedding。

画像示例：

```markdown
用户最近关注：
- RAG 召回层设计
- 长期用户记忆
- 多阶段 retrieval / rerank
- embedding 与索引结构
- 工程可落地的大模型系统

用户不太关注：
- 纯数学证明
- 纯 benchmark 刷榜
- 与推荐/搜索无关的多模态生成
```

## 5. 数据模型

### 5.1 paper

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | uuid/int | 内部主键 |
| arxiv_id | text | arXiv ID，唯一 |
| title | text | 标题 |
| authors | jsonb | 作者列表 |
| abstract | text | 摘要 |
| categories | jsonb | arXiv 分类 |
| published_at | timestamp | 发布时间 |
| updated_at | timestamp | 更新时间 |
| pdf_url | text | PDF URL |
| local_pdf_path | text | 本地 PDF 路径 |
| pdf_sha256 | text | 文件 hash |
| status | text | 处理状态 |
| created_at | timestamp | 创建时间 |
| updated_at | timestamp | 更新时间 |

### 5.2 paper_summary

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | uuid/int | 主键 |
| paper_id | uuid/int | 论文 ID |
| summary_md_path | text | Markdown 总结路径 |
| problem | text | 问题定义 |
| method | text | 方法概述 |
| algorithm_design | text | 算法设计 |
| model_architecture | text | 模型或系统架构 |
| training_objective | text | 训练目标 |
| datasets | jsonb | 数据集 |
| experiments | text | 实验设置和结果 |
| contribution | text | 创新点 |
| limitations | text | 局限性 |
| reproducibility_notes | text | 可复现性 |
| llm_score | numeric | LLM 综合评分 |
| created_at | timestamp | 创建时间 |

### 5.3 paper_chunk

可存数据库，也可主要存 Qdrant payload。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | uuid/int | chunk ID |
| paper_id | uuid/int | 论文 ID |
| arxiv_id | text | arXiv ID |
| section | text | 章节 |
| chunk_type | text | chunk 类型 |
| page_start | int | 起始页 |
| page_end | int | 结束页 |
| text | text | chunk 文本 |
| embedding_model | text | embedding 模型 |

### 5.4 user_action

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | uuid/int | 主键 |
| paper_id | uuid/int | 论文 ID |
| action_type | text | 行为类型 |
| query | text | 触发行为的检索词或问题 |
| duration_seconds | int | 阅读时长，可选 |
| note | text | 用户备注 |
| created_at | timestamp | 创建时间 |

### 5.5 user_interest_profile

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | uuid/int | 主键 |
| profile_text | text | 自然语言画像 |
| positive_keywords | jsonb | 正向关键词 |
| negative_keywords | jsonb | 负向关键词 |
| preferred_methods | jsonb | 偏好的方法类型 |
| preferred_tasks | jsonb | 偏好的任务 |
| preferred_categories | jsonb | 偏好的 arXiv 分类 |
| liked_paper_ids | jsonb | 正反馈论文 |
| disliked_paper_ids | jsonb | 负反馈论文 |
| centroid_embedding_ref | text | 兴趣向量引用 |
| last_updated_at | timestamp | 更新时间 |

## 6. API 草案

### 6.1 创建检索任务

```http
POST /api/search-tasks
```

```json
{
  "keywords": ["RAG", "long-term memory"],
  "categories": ["cs.IR", "cs.AI"],
  "days": 30,
  "max_candidates": 100,
  "download_top_n": 10
}
```

### 6.2 查看推荐结果

```http
GET /api/search-tasks/{task_id}/papers
```

返回候选论文、相关性分数、匹配兴趣点和处理状态。

### 6.3 获取论文详情

```http
GET /api/papers/{paper_id}
```

返回元数据、总结路径、PDF 路径、状态、标签。

### 6.4 论文问答

```http
POST /api/chat
```

```json
{
  "scope": "paper",
  "paper_ids": ["paper-1"],
  "question": "这篇论文的核心算法流程是什么？"
}
```

### 6.5 记录反馈

```http
POST /api/papers/{paper_id}/actions
```

```json
{
  "action_type": "like",
  "note": "方法对推荐召回链路有启发"
}
```

### 6.6 更新兴趣画像

```http
POST /api/user-interest/refresh
```

手动触发画像更新。定时任务也可以调用同一逻辑。

## 7. LangGraph 工作流

推荐将一次论文发现任务拆成可恢复节点：

```text
plan_query
  -> search_arxiv
  -> persist_metadata
  -> rank_abstracts
  -> llm_relevance_judge
  -> download_selected_pdfs
  -> parse_pdfs
  -> summarize_papers
  -> index_chunks
  -> update_task_status
```

每个节点要求：

- 输入输出结构化。
- 幂等：重复执行不应生成重复论文或重复下载。
- 失败可重试。
- 失败信息写入 task log。

## 8. 推荐与评估指标

离线指标：

- top N 中用户 like/save 的比例。
- ignore/dislike 率。
- 下载后被阅读比例。
- 总结后被追问比例。
- 推荐结果多样性。

在线体验指标：

- 一次检索的总耗时。
- 单篇 PDF 解析耗时。
- 单篇总结 token 成本。
- 问答响应时间。
- arXiv 请求失败率。
- LLM 调用失败率。

推荐调优优先级：

1. 降低明显不相关论文。
2. 提高工程可迁移论文的排序。
3. 避免只围绕少数关键词越推越窄。
4. 引入负反馈，减少重复类型论文。

## 9. 开源工程规范

建议目录结构：

```text
recommand-paper/
  app/
    api/
    core/
    workflows/
    services/
    repositories/
    models/
    prompts/
  data/
    papers/
    summaries/
  design_doc/
  tests/
  scripts/
  pyproject.toml
  README.md
  .env.example
```

工程原则：

- 配置通过 `.env` 和配置文件管理，不把 API key 写入代码。
- 所有外部服务封装接口，方便替换 LLM、embedding、parser、vector store。
- prompt 模板版本化，避免总结格式漂移。
- 数据库 migration 使用 Alembic。
- 关键流程写集成测试：搜索、下载、解析、总结、索引、问答。
- 对 arXiv、LLM、embedding 调用提供 mock，避免测试依赖网络和高成本 API。
- 任务节点要记录 trace id，方便排查长流程失败。
- README 中说明快速启动、环境变量、数据目录和常见问题。

## 10. MVP 里程碑

### 阶段 1：单机可跑

目标：输入关键词后，自动拉取论文、下载 PDF、生成总结、支持单篇问答。

范围：

- FastAPI 或 Streamlit 单入口。
- SQLite 或 PostgreSQL。
- Qdrant local。
- arxiv.py 检索。
- PyMuPDF 解析。
- LlamaIndex 建索引。
- LangGraph 编排处理流程。
- Markdown 总结保存。

核心命令形态：

```text
search_arxiv
-> rank_abstracts
-> download_pdf
-> parse_pdf
-> summarize_algorithm
-> save_markdown
-> index_chunks
-> chat_with_paper
```

### 阶段 2：个人兴趣推荐

目标：系统能根据近期阅读和反馈影响下一轮排序。

新增：

- user_action 表。
- user_interest_profile 表。
- 显式反馈按钮。
- daily_interest_summary 定时任务。
- personalized_ranking。
- 最近阅读总结。

### 阶段 3：深度论文理解

目标：提升复杂论文解析和跨论文关联能力。

新增：

- Marker / MinerU / Docling parser。
- GROBID 结构化元数据，可选。
- PageIndex 单篇深度问答，可选。
- figure/table extraction。
- citation graph。
- 论文对比和方法迁移建议。

## 11. 主要风险与对策

| 风险 | 影响 | 对策 |
| --- | --- | --- |
| PDF 解析顺序错乱 | 总结质量下降 | Parser 抽象层；MVP 用 PyMuPDF，后续切高质量 parser |
| 过早 Agent 化 | 流程不可控、难调试 | 主流程用 LangGraph 确定性节点；LLM 只做判断、总结、问答 |
| 只用语义相似推荐 | 推荐越推越窄 | 结合关键词、兴趣标签、负反馈、diversity |
| 总结不结构化 | 后续难检索和分析 | Markdown 模板固定，同时关键字段入库 |
| LLM 输出不稳定 | 字段缺失、格式漂移 | 使用 JSON schema / Pydantic 校验和重试 |
| arXiv 请求过频 | 被限流或失败 | 请求限速、缓存、失败重试 |
| 成本不可控 | 下载和总结过多 | 只下载 top N；摘要级 LLM 轻判断；总结任务可排队 |

## 12. 推荐默认方案

第一版建议选择：

- 工作流：LangGraph
- RAG：LlamaIndex
- 向量库：Qdrant local
- 元数据：SQLite 起步，后续 PostgreSQL
- 原文件：本地文件系统
- PDF 解析：PyMuPDF
- Embedding：BGE-M3 或云端 embedding
- Reranker：bge-reranker-v2-m3 或云端 reranker
- LLM：优先使用稳定 API，后续替换成本地模型
- 前端：Streamlit

这套组合能快速做出可用 MVP，同时给后续工程化、个性化推荐和深度论文理解留下清晰扩展点。

## 13. 当前实现状态（workflows / tools）

本节记录 MVP 阶段已落地的代码模块，作为后续模块（Candidate Ranker、Download Manager、PDF Parser 等）的接入基线。当前仓库已实现 Query Planner 工作流和 arXiv 检索 / 元数据存储工具。

### 13.1 目录结构

```text
recommend-paper/
  workflows/
    __init__.py
    query_planner.py        # Query Planner Agent (LangGraph)
  tools/
    __init__.py
    arxiv_search.py         # arXiv 检索 / 下载 LangChain tools
    storage.py              # 论文元数据本地 JSON 存储
  data/
    papers/
      metadata/             # PaperMetadataStore 默认存储位置
  tests/
  examples/
  wiki/
    design_doc.md
```

模块定位：

- `workflows/`：基于 LangGraph 的确定性流程编排，每个工作流对应设计文档第 7 节的一段子图。
- `tools/`：被 workflow 节点调用的纯能力封装（外部 API、存储、解析等），尽量保持无状态、可单独测试。

### 13.2 tools 层

#### 13.2.1 `tools/arxiv_search.py`

基于 `arxiv` Python 客户端封装为 LangChain `@tool`，供 Query Planner 及后续 Download Manager 复用。

暴露的工具：

| 工具名 | 输入 schema | 用途 |
| --- | --- | --- |
| `search_arxiv_by_keyword` | `SearchByKeywordInput`（query / max_results / sort_by / sort_order） | 按 arXiv 查询语法检索论文元数据 |
| `search_arxiv_by_id` | `SearchByIdInput`（id_list） | 按 arXiv ID 批量获取元数据 |
| `download_arxiv_pdf` | `DownloadPdfInput`（arxiv_id / output_dir / filename） | 下载 PDF 到本地，返回 local_path 等 |
| `download_arxiv_source` | `DownloadSourceInput`（arxiv_id / output_dir / filename） | 下载 LaTeX 源码 tarball |

关键约束：

- 使用模块级单例 `_client = arxiv.Client()`，复用连接池并保持 arXiv API 频控状态。
- 所有结果通过 `_result_to_dict` 归一化为 JSON 友好 dict（含 `arxiv_id`、`title`、`summary`、`authors`、`categories`、`primary_category`、`published`、`updated`、`pdf_url`、`comment`、`journal_ref`、`doi`），与设计文档 5.1 paper 表字段一一对齐。
- 推荐 query 形式：`(cat:<domain>) AND (ti:<topic> OR abs:<topic>)`，由 Query Planner 自动拼接。
- 工具集合通过 `ARXIV_TOOLS`、`SEARCH_TOOLS` 导出，方便一次性 bind 到 LLM。

#### 13.2.2 `tools/storage.py`

`PaperMetadataStore` 负责把检索得到的元数据落到本地 JSON。当前为 MVP 单机方案，后续会被 SQLite / PostgreSQL 仓储取代，但保持接口兼容。

职责：

- 默认存储路径：`./data/papers/metadata`，构造时自动创建。
- 以 `arxiv_id` 为主键写入 `<arxiv_id>.json`（`/` 替换为 `_`），写入时附加 `stored_at`、`metadata_file` 字段。
- 提供 `save_paper` / `save_batch` / `load_paper` / `list_papers` / `exists` / `delete_paper` / `get_stats` 接口，覆盖单条与批量读写、去重检查、统计。
- `save_batch` 单条失败不影响整体，记录日志后继续，符合设计文档第 4.4 节的“幂等 + 失败可重试”原则。

后续扩展方向：

- 接 SQLite / PostgreSQL 时，新增 `PaperRepository` 接口，`PaperMetadataStore` 作为其文件实现保留为离线备份。
- 增加按 `published_at` / `categories` 的索引能力，供 Candidate Ranker 使用。

### 13.3 workflows 层

#### 13.3.1 `workflows/query_planner.py`

对应设计文档 4.1 Query Planner，是当前唯一已落地的工作流，使用 LangGraph 编排。

状态定义：`QueryPlannerState`（TypedDict）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `messages` | list | LangChain 消息列表，承载多轮对话 |
| `user_keywords` | List[str] | 用户关键词 |
| `user_categories` | List[str] | arXiv 分类过滤 |
| `days_back` | int | 时间窗口（天） |
| `max_results` | int | 单次检索最大返回数 |
| `query_string` | str | 拼接后的 arXiv 查询表达式 |
| `search_results` | List[dict] | arXiv 返回的原始元数据 |
| `saved_papers` | List[dict] | 已落盘的元数据 |
| `storage_path` | str | 元数据存储路径 |
| `current_step` | str | 当前阶段标识，便于 trace |
| `error` | Optional[str] | 错误信息 |

图结构：

```text
collect_params -> execute_search -> save_metadata -> END
```

节点职责：

- `_collect_parameters`：
  - 若调用方通过 `run_batch` 直接给定参数，直接拼接 query 并跳过 LLM 对话。
  - 否则用 `SYSTEM_PROMPT` 引导 LLM 与用户多轮对话，输出 JSON `{keywords, categories, days, max_results}`，由节点解析后构造 query。
  - query 拼接规则：`(cat:c1 OR cat:c2) AND ((ti:"k1" OR abs:"k1") OR (ti:"k2" OR abs:"k2"))`。
- `_execute_search`：调用 `search_arxiv_by_keyword.invoke(...)`，固定 `sort_by=submittedDate, sort_order=descending`，捕获异常并写入 `error`。
- `_save_metadata`：调用 `PaperMetadataStore.save_batch` 落盘，回写 `saved_papers` 与摘要 AIMessage。

对外入口：

- `QueryPlannerAgent(llm, storage_path)`：构造时绑定 LLM 和存储实例并编译图。
- `run_conversational(initial_message, max_turns)`：对话式入口，适合 CLI / 前端聊天交互。
- `run_batch(keywords, categories, days, max_results)`：参数式入口，适合定时任务或脚本调用。

与设计文档对齐说明：

- 当前实现覆盖第 7 节工作流中的 `plan_query -> search_arxiv -> persist_metadata` 三步，后续 `rank_abstracts` 起的节点会作为新 workflow 或扩展节点接入。
- `days_back` 参数已在 state 中预留，但当前未渲染进 query；待 arxiv API 时间过滤策略确定后在 `_collect_parameters` 中拼接 `submittedDate:[... TO ...]`。
- 失败处理目前停留在节点内 try/except + `error` 字段，后续接入 task log 表后再补幂等键与重试计数。

### 13.4 后续接入约束

新增 workflow / tool 时遵循以下约定，保持与现有结构一致：

- 工具放在 `tools/`，对外暴露 LangChain `@tool` 或纯类 / 纯函数；不直接在工具内访问数据库或全局状态。
- 工作流放在 `workflows/<name>.py`，State 用 TypedDict，节点为 `self._xxx` 方法，图在 `_build_graph` 中编译。
- 节点输入输出必须可 JSON 序列化，便于持久化 task 状态、回放与排错。
- 外部依赖（LLM、embedding、parser、vector store）通过构造函数注入，方便替换实现和写 mock 测试。
- 新增模块需在 `tools/__init__.py` 或 `workflows/__init__.py` 中导出，保持 import 路径稳定。
