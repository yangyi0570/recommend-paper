# 测试文档 — arxiv/arxiv.py

## 概述

本目录包含针对 `arxiv/arxiv.py` 模块的单元测试，覆盖其核心辅助函数、Pydantic 输入模型以及 LangChain 工具。

## 测试框架

| 组件 | 说明 |
|------|------|
| pytest | 测试运行器 & 断言 |
| unittest.mock | 隔离外部依赖（arXiv API、文件下载） |

## 测试文件

| 文件 | 说明 |
|------|------|
| `test_arxiv.py` | `arxiv/arxiv.py` 的全量单元测试 |

## 测试覆盖范围

### 1. `_result_to_dict` 辅助函数
- 基本字段映射（entry_id, title, authors 等）
- 日期 ISO 格式输出
- None 日期处理
- 可选字段（comment, journal_ref, doi）为空/有值时的行为

### 2. Pydantic 输入模型验证
- `SearchByKeywordInput`：默认值、max_results 边界（1~200）、非法 sort_by
- `SearchByIdInput`：空列表拒绝
- `DownloadPdfInput` / `DownloadSourceInput`：默认路径与 filename

### 3. `search_arxiv_by_keyword` 工具
- 正常返回 list[dict]
- 空结果
- sort 参数正确映射到 arxiv.SortCriterion / SortOrder

### 4. `search_arxiv_by_id` 工具
- 根据 ID 列表返回对应元数据
- Search 构造参数验证

### 5. `download_arxiv_pdf` 工具
- 默认文件名 `<short_id>.pdf`
- 自定义 output_dir 和 filename
- `os.makedirs` 与 `urlretrieve` 调用验证

### 6. `download_arxiv_source` 工具
- 默认文件名 `<short_id>.tar.gz`
- `source_url` 可调用时走正常路径
- `source_url` 不可调用时走 fallback（`/pdf/` → `/src/`）

### 7. `ARXIV_TOOLS` 导出
- 包含 4 个工具
- 每个工具均为 `BaseTool` 实例

## 运行方式

```bash
# 在项目根目录执行
pytest test/ -v

# 仅运行某个测试类
pytest test/test_arxiv.py::TestResultToDict -v

# 查看覆盖率（需安装 pytest-cov）
pytest test/ --cov=arxiv --cov-report=term-missing
```

## 设计原则

1. **离线可运行** — 所有外部调用（arXiv API、网络下载）均通过 mock 隔离，无需网络。
2. **快速执行** — 无 I/O，整体运行时间 < 1s。
3. **确定性** — 不依赖随机数据或时间，每次运行结果一致。
4. **独立性** — 每个测试类/方法之间无状态耦合，可单独运行。
