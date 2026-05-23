"""Conftest: load tools/arxiv_search.py as a module named 'arxiv_tools' to avoid
name collision with the third-party `arxiv` package."""

import importlib.util
import sys
from pathlib import Path

# Load tools/arxiv_search.py as a module called "arxiv_tools"
_MODULE_PATH = Path(__file__).resolve().parent.parent / "tools" / "arxiv_search.py"
_spec = importlib.util.spec_from_file_location("arxiv_tools", _MODULE_PATH)
arxiv_tools = importlib.util.module_from_spec(_spec)
sys.modules["arxiv_tools"] = arxiv_tools
_spec.loader.exec_module(arxiv_tools)
