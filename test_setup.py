#!/usr/bin/env python3
"""
Quick test script to verify the setup is correct.

Run this to check:
1. All imports work
2. Memory system is accessible
3. LongMemEval data can be loaded
"""

import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_imports():
    """Test all imports"""
    print("Testing imports...")

    try:
        print("  - memory_system (A-mem core)...")
        from memory_system import AgenticMemorySystem, LLMController, MemoryNote, SimpleEmbeddingRetriever, HybridRetriever
        print("    OK")
    except Exception as e:
        print(f"    FAILED: {e}")
        return False

    try:
        print("  - adapter.data_loader...")
        from adapter.data_loader import LongMemEvalDataLoader, LongMemEvalEntry
        print("    OK")
    except Exception as e:
        print(f"    FAILED: {e}")
        return False

    try:
        print("  - adapter.memory_adapter...")
        from adapter.memory_adapter import AMemLongMemEvalAdapter, RetrievalResult
        print("    OK")
    except Exception as e:
        print(f"    FAILED: {e}")
        return False

    try:
        print("  - adapter.format_converter...")
        from adapter.format_converter import FormatConverter
        print("    OK")
    except Exception as e:
        print(f"    FAILED: {e}")
        return False

    try:
        print("  - config...")
        import config
        print("    OK")
    except Exception as e:
        print(f"    FAILED: {e}")
        return False

    return True


def test_data_loading():
    """Test loading LongMemEval data"""
    print("\nTesting data loading...")

    import config
    from adapter.data_loader import LongMemEvalDataLoader

    # Check if data file exists
    data_file = config.DATA_FILES.get("s")
    if not data_file or not os.path.exists(data_file):
        print(f"  WARNING: Data file not found: {data_file}")
        print("  Please download LongMemEval data first:")
        print("  cd /path/to/LongMemEval/data/")
        print("  wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json")
        return False

    try:
        loader = LongMemEvalDataLoader(data_file)
        entries = loader.load()
        print(f"  Loaded {len(entries)} entries")

        # Print first entry info
        if entries:
            entry = entries[0]
            print(f"  First entry: {entry.question_id}")
            print(f"  Question: {entry.question[:100]}...")
            print(f"  Type: {entry.question_type}")
            print(f"  Haystack sessions: {len(entry.haystack_session_ids)}")

        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_memory_system():
    """Test memory system initialization"""
    print("\nTesting memory system...")

    try:
        from memory_system import AgenticMemorySystem

        # Create a simple memory system (without LLM for testing)
        print("  Creating memory system...")
        memory = AgenticMemorySystem(
            model_name='all-MiniLM-L6-v2',
            llm_backend='openai',
            llm_model='gpt-4o-mini',
        )
        print("    OK")

        # Test adding a memory (without LLM analysis by passing pre-computed metadata)
        print("  Adding test memory...")
        memory_id = memory.add_note(
            "This is a test memory.",
            time="2024-01-01",
            corpus_id="test_session_1",
            keywords=["test", "memory"],
            context="Test context",
            tags=["test"]
        )
        print(f"    OK (ID: {memory_id[:8]}...)")

        # Test retrieval - find_related_memories returns (memory_str, indices)
        print("  Testing retrieval...")
        memory_str, indices = memory.find_related_memories("test", k=1)
        print(f"    OK (found {len(indices)} result)")

        # Test corpus_id tracking
        corpus_id = memory.get_corpus_id_for_memory(memory_id)
        print(f"  Corpus ID tracking: {corpus_id}")

        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_adapter():
    """Test the adapter initialization"""
    print("\nTesting adapter...")

    try:
        from adapter.memory_adapter import AMemLongMemEvalAdapter

        print("  Creating adapter...")
        adapter = AMemLongMemEvalAdapter(
            model="gpt-4o-mini",
            backend="openai",
            granularity="session",
            retrieve_k=10,
        )
        print("    OK")

        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("A-mem LongMemEval Setup Test")
    print("=" * 60)

    all_passed = True

    # Test imports
    if not test_imports():
        all_passed = False

    # Test memory system
    if not test_memory_system():
        all_passed = False

    # Test adapter
    if not test_adapter():
        all_passed = False

    # Test data loading (may fail if data not downloaded)
    test_data_loading()

    print("\n" + "=" * 60)
    if all_passed:
        print("All core tests passed! Setup is ready.")
        print("\nNext steps:")
        print("1. Download LongMemEval data (if not done)")
        print("2. Run: python run_evaluation.py --data_file <path> --output_dir ./results")
    else:
        print("Some tests failed. Please check the errors above.")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
