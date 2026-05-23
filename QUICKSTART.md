# Query Planner Agent - 快速入门

## ✅ 已完成的功能

根据 design_doc.md 的 Query Planner 部分，已实现以下功能：

1. **对话式参数收集** - 通过 LLM 与用户对话，收集搜索关键词、arXiv 类别、时间窗口等
2. **批量模式** - 直接提供参数进行搜索，无需对话
3. **arXiv 检索集成** - 复用 arxiv/arxiv.py 中的工具
4. **本地元数据存储** - 将论文元数据保存为 JSON 文件
5. **LangGraph 工作流** - 使用确定性状态机编排整个流程

## 📁 文件结构

```
recommend-paper/
├── agent/                          # Query Planner Agent 模块
│   ├── __init__.py                # 模块导出
│   ├── query_planner.py           # 主 Agent 实现
│   ├── storage.py                 # 元数据存储
│   ├── tools.py                   # 工具导出
│   └── README.md                  # 详细文档
├── arxiv/
│   └── arxiv.py                   # arXiv API 工具（已修复）
├── examples/
│   └── query_planner_example.py   # 使用示例
├── tests/
│   └── test_query_planner.py      # 测试脚本
└── wiki/
    └── design_doc.md              # 设计文档
```

## 🚀 快速使用

### 方式 1: 批量模式（推荐用于测试）

```python
from langchain_qwq import ChatQwen
from agent import QueryPlannerAgent
import os

# 设置 API Key
if not os.getenv("DASHSCOPE_API_KEY"):
    os.environ["DASHSCOPE_API_KEY"] = "your-dashscope-api-key"

# 初始化 LLM
llm = ChatQwen(
    model="deepseek-v4-flash",
    max_tokens=3000,
    timeout=None,
    max_retries=2,
)

# 创建 agent
agent = QueryPlannerAgent(llm=llm)

# 运行搜索
result = agent.run_batch(
    keywords=["retrieval augmented generation", "long-term memory"],
    categories=["cs.IR", "cs.AI"],
    days=30,
    max_results=10,
)

# 查看结果
print(f"找到 {len(result['search_results'])} 篇论文")
print(f"保存 {len(result['saved_papers'])} 篇")
```

### 方式 2: 对话模式

```python
# 创建 agent
agent = QueryPlannerAgent(llm=llm)

# 开始对话
result = agent.run_conversational(
    initial_message="我对最近 14 天关于 RAG 和向量数据库的论文感兴趣",
    max_turns=5,
)

# 查看对话
for msg in result['messages']:
    print(msg.content)
```

### 方式 3: 运行示例脚本

```bash
# 激活虚拟环境
source .venv/bin/activate

# 批量模式
python examples/query_planner_example.py batch

# 对话模式
python examples/query_planner_example.py conversational

# 查看存储统计
python examples/query_planner_example.py stats
```

## 🧪 运行测试

```bash
source .venv/bin/activate
python tests/test_query_planner.py
```

测试验证了：
- ✅ 元数据存储（保存、加载、列表、删除、统计）
- ✅ arXiv 搜索工具
- ✅ 查询字符串构建逻辑

## 📊 数据存储

论文元数据保存在 `./data/papers/metadata/` 目录：

```
data/
└── papers/
    └── metadata/
        ├── 2305.12345.json
        ├── 2405.67890.json
        └── ...
```

每篇论文的 JSON 文件包含：
- arxiv_id, title, authors, summary
- categories, published, pdf_url
- stored_at, metadata_file

## 🔧 配置

### 环境变量

```bash
# 使用 Qwen (DashScope)
export DASHSCOPE_API_KEY="your-dashscope-api-key"
export LLM_MODEL="deepseek-v4-flash"  # 可选，默认 deepseek-v4-flash
```

### 使用其他 LLM

```python
# 使用 Ollama 本地模型
from langchain_community.llms import Ollama
llm = Ollama(model="qwen:7b")
agent = QueryPlannerAgent(llm=llm)

# 使用 OpenAI
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-3.5-turbo")
agent = QueryPlannerAgent(llm=llm)

# 使用 Anthropic
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-3-sonnet-20240229")
agent = QueryPlannerAgent(llm=llm)
```

## 🎯 工作流程

```
用户输入
    ↓
[collect_params] 节点
    ├─ 如果有明确参数 → 直接构建查询
    └─ 否则 → LLM 对话收集参数
    ↓
[execute_search] 节点
    └─ 调用 arXiv API 搜索
    ↓
[save_metadata] 节点
    └─ 保存论文元数据到本地 JSON
    ↓
完成
```

## 📝 下一步扩展

根据 design_doc.md，后续可以添加：

1. **Candidate Ranker** - 多阶段相关性排序
   - 关键词与元数据粗排
   - embedding 语义召回
   - 兴趣画像匹配
   - LLM 轻量判断

2. **Download Manager** - PDF 下载与管理
   - 下载高价值候选论文
   - 计算 sha256
   - 状态机管理

3. **PDF Parser** - 论文解析
   - PyMuPDF 基础解析
   - 后续接入 Marker/MinerU/Docling

4. **Summary Generator** - 结构化总结生成

5. **Interest Profiler** - 用户兴趣画像

## 🐛 已知问题

- arxiv.py 中的 Pydantic 模型需要在使用前调用 `model_rebuild()`（已修复）
- 需要确保虚拟环境已激活

## 📚 相关文档

- [Agent 详细文档](agent/README.md)
- [系统设计文档](wiki/design_doc.md)
- [arXiv API 文档](https://info.arxiv.org/help/api/index.html)
