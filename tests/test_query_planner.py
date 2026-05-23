"""Simple test for Query Planner Agent without LLM dependency."""

import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_storage():
    """Test PaperMetadataStore functionality."""
    from tools.storage import PaperMetadataStore
    
    print("Testing PaperMetadataStore...")
    
    # Create store
    store = PaperMetadataStore("./data/papers/metadata")
    
    # Test save
    test_paper = {
        "arxiv_id": "2305.00001",
        "title": "Test Paper Title",
        "authors": ["Test Author"],
        "summary": "This is a test abstract.",
        "categories": ["cs.AI"],
        "published": "2023-05-01T00:00:00",
        "pdf_url": "https://arxiv.org/pdf/2305.00001",
    }
    
    saved = store.save_paper(test_paper)
    assert saved["arxiv_id"] == "2305.00001"
    assert "stored_at" in saved
    print("✓ Save paper works")
    
    # Test load
    loaded = store.load_paper("2305.00001")
    assert loaded is not None
    assert loaded["title"] == "Test Paper Title"
    print("✓ Load paper works")
    
    # Test exists
    assert store.exists("2305.00001") == True
    assert store.exists("9999.99999") == False
    print("✓ Exists check works")
    
    # Test list
    papers = store.list_papers()
    assert len(papers) > 0
    print(f"✓ List papers works (found {len(papers)} papers)")
    
    # Test stats
    stats = store.get_stats()
    assert stats["total_papers"] > 0
    print(f"✓ Stats works (total: {stats['total_papers']}, size: {stats['storage_size_mb']:.2f} MB)")
    
    # Test delete
    store.delete_paper("2305.00001")
    assert store.exists("2305.00001") == False
    print("✓ Delete paper works")
    
    print("\n✅ All storage tests passed!\n")


def test_arxiv_tools():
    """Test arXiv search tools."""
    from tools.arxiv_search import search_arxiv_by_keyword
    
    print("Testing arXiv search tool...")
    
    # Search for papers
    results = search_arxiv_by_keyword.invoke({
        "query": "cat:cs.AI",
        "max_results": 3,
        "sort_by": "submittedDate",
        "sort_order": "descending"
    })
    
    assert len(results) > 0
    print(f"✓ Search returned {len(results)} papers")
    
    # Check result structure
    paper = results[0]
    assert "arxiv_id" in paper
    assert "title" in paper
    assert "authors" in paper
    assert "summary" in paper
    print(f"✓ Result structure is correct")
    print(f"  Sample: {paper['arxiv_id']} - {paper['title'][:60]}...")
    
    print("\n✅ All arXiv tool tests passed!\n")


def test_query_structure():
    """Test query string building logic."""
    print("Testing query structure building...")
    
    # Test 1: Categories only
    categories = ["cs.AI", "cs.IR"]
    cat_query = " OR ".join([f"cat:{cat}" for cat in categories])
    expected = "cat:cs.AI OR cat:cs.IR"
    assert cat_query == expected
    print(f"✓ Category query: {cat_query}")
    
    # Test 2: Keywords only
    keywords = ["RAG", "retrieval"]
    kw_query = " OR ".join([f'(ti:"{kw}" OR abs:"{kw}")' for kw in keywords])
    assert 'ti:"RAG"' in kw_query
    assert 'abs:"retrieval"' in kw_query
    print(f"✓ Keyword query: {kw_query}")
    
    # Test 3: Combined
    query_parts = []
    if categories:
        cat_query = " OR ".join([f"cat:{cat}" for cat in categories])
        query_parts.append(f"({cat_query})")
    
    if keywords:
        kw_query = " OR ".join([f'(ti:"{kw}" OR abs:"{kw}")' for kw in keywords])
        query_parts.append(f"({kw_query})")
    
    combined = " AND ".join(query_parts)
    assert "cat:cs.AI" in combined
    assert 'ti:"RAG"' in combined
    print(f"✓ Combined query: {combined}")
    
    print("\n✅ All query structure tests passed!\n")


if __name__ == "__main__":
    print("=" * 80)
    print("QUERY PLANNER AGENT - TESTS")
    print("=" * 80)
    print()
    
    try:
        test_storage()
        test_arxiv_tools()
        test_query_structure()
        
        print("=" * 80)
        print("✅ ALL TESTS PASSED!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
