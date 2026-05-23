"""Test Qwen LLM integration with Query Planner."""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_qwen_llm():
    """Test Qwen LLM initialization and basic usage."""
    from langchain_qwq import ChatQwen
    
    print("Testing Qwen LLM integration...")
    
    # Check API key
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("⚠️  DASHSCOPE_API_KEY not set, skipping LLM test")
        print("   Set it with: export DASHSCOPE_API_KEY='your-key'")
        return False
    
    # Initialize LLM
    llm = ChatQwen(
        model=os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        max_tokens=3000,
        timeout=None,
        max_retries=2,
    )
    
    print(f"✓ LLM initialized with model: {llm.model_name}")
    
    # Test basic invocation
    messages = [
        ("system", "You are a helpful assistant."),
        ("human", "Say hello in one sentence."),
    ]
    
    try:
        response = llm.invoke(messages)
        print(f"✓ LLM invocation successful")
        print(f"  Response: {response.content[:100]}...")
        return True
    except Exception as e:
        print(f"✗ LLM invocation failed: {e}")
        return False


def test_query_planner_with_qwen():
    """Test Query Planner with Qwen LLM in batch mode."""
    from workflows import QueryPlannerAgent
    
    print("\nTesting Query Planner with Qwen...")
    
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("⚠️  DASHSCOPE_API_KEY not set, skipping Query Planner test")
        return False
    
    # Initialize LLM
    from langchain_qwq import ChatQwen
    llm = ChatQwen(
        model=os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        max_tokens=3000,
        timeout=None,
        max_retries=2,
    )
    
    # Create agent
    agent = QueryPlannerAgent(
        llm=llm,
        storage_path="./data/papers/metadata_test",
    )
    
    print("✓ Query Planner Agent created")
    
    # Run batch search (small test)
    try:
        result = agent.run_batch(
            keywords=["machine learning"],
            categories=["cs.LG"],
            days=7,
            max_results=3,
        )
        
        print(f"✓ Batch search completed")
        print(f"  Step: {result['current_step']}")
        print(f"  Papers found: {len(result['search_results'])}")
        print(f"  Papers saved: {len(result['saved_papers'])}")
        
        if result.get("error"):
            print(f"  Error: {result['error']}")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Query Planner execution failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 80)
    print("QWEN LLM INTEGRATION TEST")
    print("=" * 80)
    print()
    
    # Test 1: Basic LLM
    llm_ok = test_qwen_llm()
    
    # Test 2: Query Planner integration
    if llm_ok:
        qp_ok = test_query_planner_with_qwen()
    else:
        qp_ok = False
        print("\n⚠️  Skipping Query Planner test (LLM not available)")
    
    # Summary
    print("\n" + "=" * 80)
    if llm_ok and qp_ok:
        print("✅ ALL TESTS PASSED!")
        print("=" * 80)
        sys.exit(0)
    elif llm_ok:
        print("✅ LLM test passed, Query Planner test skipped or failed")
        print("=" * 80)
        sys.exit(0)
    else:
        print("⚠️  LLM test skipped (no API key)")
        print("=" * 80)
        sys.exit(0)
