"""Test MemoryManager fixes - no embeddings required."""
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from friday.memory.models import MemoryRecord


def test_models_fixes():
    """Test the model fixes without requiring ChromaDB/Ollama."""
    print("=" * 60)
    print("TESTING MEMORY MODEL FIXES")
    print("=" * 60)
    
    # Test 1: Tags stored as comma-separated string
    print("\n[Test 1] Tags serialization (fix #3)")
    rec = MemoryRecord(
        id="mem_test_1",
        content="User loves Python programming",
        type="preference",
        source="user",
        confidence=0.9,
        status="active",
        locked=False,
        version=1,
        parent_id=None,
        created_at=datetime.now(tz=timezone.utc),
        last_used_at=None,
        tags=["programming", "python", "preference"],
        content_hash="abc123",
    )
    
    meta = rec.to_chroma_metadata()
    print(f"  Input tags:  {rec.tags}")
    print(f"  Stored as:   '{meta['tags']}' (type: {type(meta['tags']).__name__})")
    assert meta['tags'] == "programming,python,preference", "Tags should be comma-separated string"
    print("  ✓ Tags correctly stored as comma-separated string")
    
    # Test 2: Parse tags from comma-separated string
    print("\n[Test 2] Tags deserialization (fix #3)")
    parsed = MemoryRecord.from_chroma(
        mem_id="mem_test_1",
        content="User loves Python programming",
        metadata=meta
    )
    print(f"  Stored:      '{meta['tags']}'")
    print(f"  Parsed tags: {parsed.tags}")
    assert isinstance(parsed.tags, list), "Parsed tags should be list"
    assert parsed.tags == ["programming", "python", "preference"], "Tags should match original"
    print("  ✓ Tags correctly parsed from comma-separated string")
    
    # Test 3: Handle legacy list format
    print("\n[Test 3] Legacy list format (fix #3)")
    legacy_meta = meta.copy()
    legacy_meta['tags'] = ["old", "format"]  # legacy list format
    parsed_legacy = MemoryRecord.from_chroma(
        mem_id="mem_test_legacy",
        content="Legacy record",
        metadata=legacy_meta
    )
    print(f"  Legacy tags: {legacy_meta['tags']} (list)")
    print(f"  Parsed tags: {parsed_legacy.tags}")
    assert parsed_legacy.tags == ["old", "format"], "Should handle legacy list format"
    print("  ✓ Legacy list format handled correctly")
    
    # Test 4: Missing type/source defaults (fix #4)
    print("\n[Test 4] Missing type/source defaults (fix #4)")
    incomplete_meta = {
        "confidence": 0.5,
        "status": "active",
        "locked": False,
        "version": 1,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "tags": "",
        # Missing: type, source
    }
    
    parsed_incomplete = MemoryRecord.from_chroma(
        mem_id="mem_incomplete",
        content="Record without type/source",
        metadata=incomplete_meta
    )
    print(f"  type:   {parsed_incomplete.type} (default: 'context')")
    print(f"  source: {parsed_incomplete.source} (default: 'system')")
    print(f"  status: {parsed_incomplete.status} (default: 'active')")
    assert parsed_incomplete.type == "context", "Should default to 'context'"
    assert parsed_incomplete.source == "system", "Should default to 'system'"
    print("  ✓ Missing fields handled with sensible defaults")
    
    # Test 5: content_hash in MemoryRecord (fix #6)
    print("\n[Test 5] content_hash field (fix #6)")
    rec_with_hash = MemoryRecord(
        id="mem_hash",
        content="Test content",
        type="context",
        source="system",
        confidence=0.5,
        status="active",
        locked=False,
        version=1,
        parent_id=None,
        created_at=datetime.now(tz=timezone.utc),
        last_used_at=None,
        tags=[],
        content_hash="def456",
    )
    print(f"  content_hash: {rec_with_hash.content_hash}")
    assert rec_with_hash.content_hash == "def456", "content_hash should be preserved"
    print("  ✓ content_hash field added successfully")
    
    # Test 6: content_hash from metadata
    meta_with_hash = meta.copy()
    meta_with_hash['content_hash'] = "xyz789"
    parsed_with_hash = MemoryRecord.from_chroma(
        mem_id="mem_parsed_hash",
        content="Test",
        metadata=meta_with_hash
    )
    print(f"  Parsed content_hash: {parsed_with_hash.content_hash}")
    assert parsed_with_hash.content_hash == "xyz789", "content_hash should be read from metadata"
    print("  ✓ content_hash correctly parsed from metadata")
    
    print("\n" + "=" * 60)
    print("ALL MODEL TESTS PASSED ✓")
    print("=" * 60)
    print("\nNote: Full integration tests (list_memory, query_memory_all_types)")
    print("      require Ollama running. Model layer fixes verified here.")


if __name__ == "__main__":
    test_models_fixes()
