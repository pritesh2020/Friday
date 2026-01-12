from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional


MemoryType = Literal["fact", "preference", "rule", "context", "skill"]
MemorySource = Literal["user", "agent", "system"]
MemoryStatus = Literal["active", "archived", "deleted"]


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    content: str
    type: MemoryType
    source: MemorySource
    confidence: float
    status: MemoryStatus
    locked: bool
    version: int
    parent_id: Optional[str]
    created_at: datetime
    last_used_at: Optional[datetime]
    tags: List[str]
    content_hash: Optional[str] = None  # sha256 of content, populated from Chroma metadata

    def validate(self, *, require_id: bool = True) -> None:
        required = {
            "id": self.id if require_id else "ok",
            "content": self.content,
            "type": self.type,
            "source": self.source,
            "confidence": self.confidence,
            "status": self.status,
            "locked": self.locked,
            "version": self.version,
            "created_at": self.created_at,
            "tags": self.tags,
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise ValueError(f"MemoryRecord missing required fields: {missing}")
        if not isinstance(self.tags, list):
            raise ValueError("MemoryRecord.tags must be a list")
        if not isinstance(self.version, int) or self.version < 1:
            raise ValueError("MemoryRecord.version must be >= 1")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("MemoryRecord.confidence must be between 0.0 and 1.0")
        if require_id and (not isinstance(self.id, str) or not self.id or not self.id.startswith("mem_")):
            raise ValueError("MemoryRecord.id must be set and start with 'mem_'")
        if not self.content.strip():
            raise ValueError("MemoryRecord.content cannot be empty")

    def to_chroma_metadata(self) -> Dict[str, Any]:
        created = self.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)

        last_used = self.last_used_at
        if last_used is not None and last_used.tzinfo is None:
            last_used = last_used.replace(tzinfo=timezone.utc)

        # Chroma doesn't accept None values — use empty string or 0 for missing
        return {
            "type": self.type,
            "source": self.source,
            "confidence": float(self.confidence),
            "status": self.status,
            "locked": bool(self.locked),
            "version": int(self.version),
            "parent_id": self.parent_id or "",  # empty string if None
            "created_at": created.isoformat(),
            "created_at_ts": created.timestamp(),
            "last_used_at": last_used.isoformat() if last_used else "",
            "last_used_at_ts": last_used.timestamp() if last_used else 0.0,
            # Chroma only supports primitives — store tags as comma-separated string
            "tags": ",".join(self.tags) if self.tags else "",
        }

    @staticmethod
    def _parse_dt(value: Any) -> Optional[datetime]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        if isinstance(value, str):
            try:
                dt = datetime.fromisoformat(value)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except Exception:
                return None
        return None

    @classmethod
    def from_chroma(cls, *, mem_id: str, content: str, metadata: Dict[str, Any]) -> "MemoryRecord":
        created_at = cls._parse_dt(metadata.get("created_at")) or datetime.now(tz=timezone.utc)
        last_used_raw = metadata.get("last_used_at")
        # Handle empty string as None (Chroma doesn't store None)
        last_used_at = cls._parse_dt(last_used_raw) if last_used_raw else None

        # Parse tags: could be comma-separated string or legacy list
        raw_tags = metadata.get("tags")
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        elif isinstance(raw_tags, list):
            tags = list(raw_tags)  # legacy format
        else:
            tags = []

        # Provide defaults for type/source if missing (legacy/corrupt data)
        mem_type = metadata.get("type") or "context"
        mem_source = metadata.get("source") or "system"
        mem_status = metadata.get("status") or "active"
        
        # Handle empty string parent_id as None
        parent_id = metadata.get("parent_id") or None

        record = cls(
            id=mem_id,
            content=content,
            type=mem_type,
            source=mem_source,
            confidence=float(metadata.get("confidence", 0.5)),
            status=mem_status,
            locked=bool(metadata.get("locked", False)),
            version=int(metadata.get("version", 1)),
            parent_id=parent_id,
            created_at=created_at,
            last_used_at=last_used_at,
            tags=tags,
            content_hash=metadata.get("content_hash") or None,
        )
        record.validate(require_id=True)
        return record
