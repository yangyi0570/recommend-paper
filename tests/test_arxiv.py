"""Tests for arxiv/arxiv.py module.

Uses pytest + unittest.mock to isolate external dependencies (arxiv API,
urlretrieve) so tests run fast, offline, and deterministically.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import List
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------


def _make_mock_result(
    entry_id: str = "http://arxiv.org/abs/2301.00001v1",
    short_id: str = "2301.00001v1",
    title: str = "Mock Paper Title",
    summary: str = "A short summary.",
    authors: List[str] | None = None,
    categories: set | None = None,
    primary_category: str = "cs.AI",
    published: datetime | None = None,
    updated: datetime | None = None,
    pdf_url: str = "http://arxiv.org/pdf/2301.00001v1",
    comment: str | None = None,
    journal_ref: str | None = None,
    doi: str | None = None,
) -> MagicMock:
    """Create a mock ``arxiv.Result`` object."""
    mock = MagicMock()
    mock.entry_id = entry_id
    mock.get_short_id.return_value = short_id
    mock.title = title
    mock.summary = summary

    author_mocks = []
    for name in (authors or ["Author A", "Author B"]):
        a = MagicMock()
        a.name = name
        author_mocks.append(a)
    mock.authors = author_mocks

    mock.categories = categories or {"cs.AI", "cs.LG"}
    mock.primary_category = primary_category
    mock.published = published or datetime(2023, 1, 1, tzinfo=timezone.utc)
    mock.updated = updated or datetime(2023, 1, 2, tzinfo=timezone.utc)
    mock.pdf_url = pdf_url
    mock.comment = comment
    mock.journal_ref = journal_ref
    mock.doi = doi
    return mock


# ---------------------------------------------------------------------------
# Tests for _result_to_dict
# ---------------------------------------------------------------------------


class TestResultToDict:
    """Unit tests for the _result_to_dict helper."""

    def test_basic_conversion(self):
        from arxiv_tools import _result_to_dict

        mock_result = _make_mock_result()
        d = _result_to_dict(mock_result)

        assert d["entry_id"] == "http://arxiv.org/abs/2301.00001v1"
        assert d["arxiv_id"] == "2301.00001v1"
        assert d["title"] == "Mock Paper Title"
        assert d["summary"] == "A short summary."
        assert d["authors"] == ["Author A", "Author B"]
        assert set(d["categories"]) == {"cs.AI", "cs.LG"}
        assert d["primary_category"] == "cs.AI"
        assert d["pdf_url"] == "http://arxiv.org/pdf/2301.00001v1"

    def test_published_and_updated_iso_format(self):
        from arxiv_tools import _result_to_dict

        mock_result = _make_mock_result(
            published=datetime(2023, 6, 15, 12, 0, 0, tzinfo=timezone.utc),
            updated=datetime(2023, 7, 1, 8, 30, 0, tzinfo=timezone.utc),
        )
        d = _result_to_dict(mock_result)

        assert d["published"] == "2023-06-15T12:00:00+00:00"
        assert d["updated"] == "2023-07-01T08:30:00+00:00"

    def test_none_dates(self):
        from arxiv_tools import _result_to_dict

        mock_result = _make_mock_result()
        mock_result.published = None
        mock_result.updated = None
        d = _result_to_dict(mock_result)

        assert d["published"] is None
        assert d["updated"] is None

    def test_optional_fields_none(self):
        from arxiv_tools import _result_to_dict

        mock_result = _make_mock_result(comment=None, journal_ref=None, doi=None)
        d = _result_to_dict(mock_result)

        assert d["comment"] is None
        assert d["journal_ref"] is None
        assert d["doi"] is None

    def test_optional_fields_with_values(self):
        from arxiv_tools import _result_to_dict

        mock_result = _make_mock_result(
            comment="10 pages", journal_ref="Nature 2023", doi="10.1234/test"
        )
        d = _result_to_dict(mock_result)

        assert d["comment"] == "10 pages"
        assert d["journal_ref"] == "Nature 2023"
        assert d["doi"] == "10.1234/test"


# ---------------------------------------------------------------------------
# Tests for Pydantic input schemas
# ---------------------------------------------------------------------------


class TestInputSchemas:
    """Validate the Pydantic input schemas for edge cases."""

    def test_search_by_keyword_defaults(self):
        from arxiv_tools import SearchByKeywordInput

        inp = SearchByKeywordInput(query="quantum computing")
        assert inp.max_results == 10
        assert inp.sort_by == "submittedDate"
        assert inp.sort_order == "descending"

    def test_search_by_keyword_max_results_bounds(self):
        from arxiv_tools import SearchByKeywordInput

        with pytest.raises(Exception):
            SearchByKeywordInput(query="test", max_results=0)
        with pytest.raises(Exception):
            SearchByKeywordInput(query="test", max_results=201)

    def test_search_by_keyword_invalid_sort(self):
        from arxiv_tools import SearchByKeywordInput

        with pytest.raises(Exception):
            SearchByKeywordInput(query="test", sort_by="invalid")

    def test_search_by_id_requires_non_empty_list(self):
        from arxiv_tools import SearchByIdInput

        with pytest.raises(Exception):
            SearchByIdInput(id_list=[])

    def test_download_pdf_defaults(self):
        from arxiv_tools import DownloadPdfInput

        inp = DownloadPdfInput(arxiv_id="2301.00001v1")
        assert inp.output_dir == "./data/papers/pdf"
        assert inp.filename is None

    def test_download_source_defaults(self):
        from arxiv_tools import DownloadSourceInput

        inp = DownloadSourceInput(arxiv_id="2301.00001v1")
        assert inp.output_dir == "./data/papers/source"
        assert inp.filename is None


# ---------------------------------------------------------------------------
# Tests for search_arxiv_by_keyword tool
# ---------------------------------------------------------------------------


class TestSearchByKeyword:
    """Tests for the search_arxiv_by_keyword LangChain tool."""

    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_returns_list_of_dicts(self, mock_search_cls, mock_client):
        from arxiv_tools import search_arxiv_by_keyword

        mock_results = [_make_mock_result(), _make_mock_result(short_id="2301.00002v1")]
        mock_client.results.return_value = mock_results

        result = search_arxiv_by_keyword.invoke(
            {"query": "cat:cs.AI AND ti:transformer", "max_results": 2}
        )

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["arxiv_id"] == "2301.00001v1"
        assert result[1]["arxiv_id"] == "2301.00002v1"

    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_empty_results(self, mock_search_cls, mock_client):
        from arxiv_tools import search_arxiv_by_keyword

        mock_client.results.return_value = []

        result = search_arxiv_by_keyword.invoke(
            {"query": "nonexistent_topic_xyz", "max_results": 5}
        )

        assert result == []

    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_sort_parameters_passed(self, mock_search_cls, mock_client):
        from arxiv_tools import search_arxiv_by_keyword

        mock_client.results.return_value = []

        search_arxiv_by_keyword.invoke(
            {
                "query": "test",
                "max_results": 5,
                "sort_by": "relevance",
                "sort_order": "ascending",
            }
        )

        # Verify Search was constructed with correct mapped values
        import arxiv as arxiv_lib

        mock_search_cls.assert_called_once_with(
            query="test",
            max_results=5,
            sort_by=arxiv_lib.SortCriterion.Relevance,
            sort_order=arxiv_lib.SortOrder.Ascending,
        )


# ---------------------------------------------------------------------------
# Tests for search_arxiv_by_id tool
# ---------------------------------------------------------------------------


class TestSearchById:
    """Tests for the search_arxiv_by_id LangChain tool."""

    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_returns_metadata_for_ids(self, mock_search_cls, mock_client):
        from arxiv_tools import search_arxiv_by_id

        mock_results = [_make_mock_result(short_id="1605.08386v1")]
        mock_client.results.return_value = mock_results

        result = search_arxiv_by_id.invoke({"id_list": ["1605.08386v1"]})

        assert len(result) == 1
        assert result[0]["arxiv_id"] == "1605.08386v1"

    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_search_constructed_with_id_list(self, mock_search_cls, mock_client):
        from arxiv_tools import search_arxiv_by_id

        mock_client.results.return_value = []

        search_arxiv_by_id.invoke({"id_list": ["2301.00001v1", "2301.00002v1"]})

        mock_search_cls.assert_called_once_with(
            id_list=["2301.00001v1", "2301.00002v1"]
        )


# ---------------------------------------------------------------------------
# Tests for download_arxiv_pdf tool
# ---------------------------------------------------------------------------


class TestDownloadPdf:
    """Tests for the download_arxiv_pdf LangChain tool."""

    @patch("arxiv_tools.urlretrieve")
    @patch("arxiv_tools.os.makedirs")
    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_downloads_pdf_default_filename(
        self, mock_search_cls, mock_client, mock_makedirs, mock_urlretrieve
    ):
        from arxiv_tools import download_arxiv_pdf

        mock_paper = _make_mock_result(short_id="2301.00001v1")
        mock_client.results.return_value = iter([mock_paper])

        result = download_arxiv_pdf.invoke({"arxiv_id": "2301.00001v1"})

        assert result["arxiv_id"] == "2301.00001v1"
        assert result["pdf_url"] == "http://arxiv.org/pdf/2301.00001v1"
        assert result["local_path"] == os.path.join(
            "./data/papers/pdf", "2301.00001v1.pdf"
        )
        mock_makedirs.assert_called_once_with("./data/papers/pdf", exist_ok=True)
        mock_urlretrieve.assert_called_once()

    @patch("arxiv_tools.urlretrieve")
    @patch("arxiv_tools.os.makedirs")
    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_downloads_pdf_custom_filename(
        self, mock_search_cls, mock_client, mock_makedirs, mock_urlretrieve
    ):
        from arxiv_tools import download_arxiv_pdf

        mock_paper = _make_mock_result(short_id="2301.00001v1")
        mock_client.results.return_value = iter([mock_paper])

        result = download_arxiv_pdf.invoke(
            {
                "arxiv_id": "2301.00001v1",
                "output_dir": "/tmp/pdfs",
                "filename": "custom.pdf",
            }
        )

        assert result["local_path"] == os.path.join("/tmp/pdfs", "custom.pdf")
        mock_makedirs.assert_called_once_with("/tmp/pdfs", exist_ok=True)


# ---------------------------------------------------------------------------
# Tests for download_arxiv_source tool
# ---------------------------------------------------------------------------


class TestDownloadSource:
    """Tests for the download_arxiv_source LangChain tool."""

    @patch("arxiv_tools.urlretrieve")
    @patch("arxiv_tools.os.makedirs")
    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_downloads_source_default_filename(
        self, mock_search_cls, mock_client, mock_makedirs, mock_urlretrieve
    ):
        from arxiv_tools import download_arxiv_source

        mock_paper = _make_mock_result(short_id="2301.00001v1")
        # Simulate no source_url method -> fallback to replacing /pdf/ with /src/
        mock_paper.source_url = None
        mock_client.results.return_value = iter([mock_paper])

        result = download_arxiv_source.invoke({"arxiv_id": "2301.00001v1"})

        assert result["arxiv_id"] == "2301.00001v1"
        assert "/src/" in result["source_url"]
        assert result["local_path"] == os.path.join(
            "./data/papers/source", "2301.00001v1.tar.gz"
        )
        mock_makedirs.assert_called_once_with("./data/papers/source", exist_ok=True)

    @patch("arxiv_tools.urlretrieve")
    @patch("arxiv_tools.os.makedirs")
    @patch("arxiv_tools._client")
    @patch("arxiv_tools.arxiv.Search")
    def test_downloads_source_with_callable_source_url(
        self, mock_search_cls, mock_client, mock_makedirs, mock_urlretrieve
    ):
        from arxiv_tools import download_arxiv_source

        mock_paper = _make_mock_result(short_id="2301.00001v1")
        mock_paper.source_url = MagicMock(
            return_value="http://arxiv.org/e-print/2301.00001v1"
        )
        mock_client.results.return_value = iter([mock_paper])

        result = download_arxiv_source.invoke({"arxiv_id": "2301.00001v1"})

        assert result["source_url"] == "http://arxiv.org/e-print/2301.00001v1"


# ---------------------------------------------------------------------------
# Tests for ARXIV_TOOLS export
# ---------------------------------------------------------------------------


class TestArxivToolsExport:
    """Verify the ARXIV_TOOLS list is properly exported."""

    def test_contains_all_tools(self):
        from arxiv_tools import ARXIV_TOOLS

        assert len(ARXIV_TOOLS) == 4
        tool_names = [t.name for t in ARXIV_TOOLS]
        assert "search_arxiv_by_keyword" in tool_names
        assert "search_arxiv_by_id" in tool_names
        assert "download_arxiv_pdf" in tool_names
        assert "download_arxiv_source" in tool_names

    def test_tools_are_langchain_tools(self):
        from langchain_core.tools import BaseTool

        from arxiv_tools import ARXIV_TOOLS

        for t in ARXIV_TOOLS:
            assert isinstance(t, BaseTool)
