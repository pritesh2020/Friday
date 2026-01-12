from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from friday.config import get_config
from friday.memory.blacklist import BlacklistStore, content_sha256
from friday.memory.models import MemoryRecord, MemorySource, MemoryStatus, MemoryType

logger = logging.getLogger(__name__)


_COLLECTION_BY_TYPE: Dict[MemoryType, str] = {
    "fact": "memory_facts",
    "preference": "memory_preferences",
    "rule": "memory_rules",
    "context": "memory_context",
    "skill": "memory_skills",
}


class MemoryManager:
    """ChromaDB-backed memory manager with safety + governance."""

    def __init__(
        self,
        persist_path: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        blacklist_path: Optional[str] = None,
        audit_log_path: Optional[str] = None,
        min_confidence: Optional[float] = None,
    ):
        cfg = get_config()

        self.persist_path = persist_path or cfg.vector.chroma_path
        self.embedding_model = embedding_model or cfg.vector.embedding_model
        self.embedding_base_url = (embedding_base_url or cfg.ollama.base_url).rstrip("/")

        self.min_confidence = float(
            min_confidence
            if min_confidence is not None
            else float(os.getenv("MEMORY_MIN_CONFIDENCE", "0.5"))
        )

        default_blacklist = str(Path.home() / ".friday" / "memory" / "blacklist.json")
        default_audit = str(Path.home() / ".friday" / "memory" / "audit.jsonl")

        self.blacklist = BlacklistStore(Path(blacklist_path or os.getenv("MEMORY_BLACKLIST_PATH") or default_blacklist))
        self.audit_log_path = Path(audit_log_path or os.getenv("MEMORY_AUDIT_LOG_PATH") or default_audit)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._client = None
        self._collections: Dict[str, Any] = {}
        self._embed_timeout_seconds = float(os.getenv("MEMORY_EMBED_TIMEOUT", "30"))

    # ------------------------
    # Initialization
    # ------------------------
    def _ensure_initialized(self) -> None:
        if self._client is not None:
            return

        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as e:
            raise ImportError("chromadb not installed. Run: pip install chromadb") from e

        Path(self.persist_path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=self.persist_path,
            settings=Settings(anonymized_telemetry=False),
        )

        # Pre-create collections by type
        for mt, cname in _COLLECTION_BY_TYPE.items():
            self._collections[mt] = self._client.get_or_create_collection(
                name=cname,
                metadata={"hnsw:space": "cosine"},
            )

    def close(self) -> None:
        """Close the ChromaDB client and release file locks."""
        if self._client is not None:
            # ChromaDB PersistentClient doesn't have explicit close, but we can clear refs
            self._collections.clear()
            self._client = None

    def _collection_for_type(self, mem_type: MemoryType):
        self._ensure_initialized()
        if mem_type not in _COLLECTION_BY_TYPE:
            raise ValueError(f"Unknown memory type: {mem_type}")
        return self._collections[mem_type]

    # ------------------------
    # Safety + audit
    # ------------------------
    def _audit(self, action: str, *, requested_by: str, requested_by_source: MemorySource, reason: str, details: Dict[str, Any]) -> None:
        entry = {
            "ts": datetime.now(tz=timezone.utc).isoformat(),
            "action": action,
            "requested_by": requested_by,
            "requested_by_source": requested_by_source,
            "reason": reason,
            "details": details,
        }
        try:
            with self.audit_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write audit log: {e}")

        logger.info(f"MEMORY {action}: by={requested_by_source}/{requested_by} reason={reason}")

    def _new_id(self) -> str:
        return f"mem_{uuid.uuid4().hex[:12]}"

    def _find_by_id(self, mem_id: str) -> Tuple[MemoryType, str, Dict[str, Any]]:
        """Return (type, content, metadata) or raise KeyError."""
        self._ensure_initialized()
        for mt in _COLLECTION_BY_TYPE.keys():
            col = self._collection_for_type(mt)
            res = col.get(ids=[mem_id], include=["documents", "metadatas"])
            if res and res.get("ids"):
                ids = res.get("ids") or []
                if ids and ids[0] == mem_id:
                    doc = (res.get("documents") or [None])[0]
                    meta = (res.get("metadatas") or [None])[0] or {}
                    return mt, doc or "", meta
        raise KeyError(mem_id)

    def _exists_id(self, mem_id: str) -> bool:
        try:
            self._find_by_id(mem_id)
            return True
        except KeyError:
            return False

    def _touch_last_used(self, mem_type: MemoryType, mem_id: str) -> None:
        """Update last_used_at metadata only (no re-embedding)."""
        try:
            col = self._collection_for_type(mem_type)
            # Fetch current metadata
            res = col.get(ids=[mem_id], include=["metadatas"])
            if not res or not res.get("ids"):
                return
            meta = dict((res.get("metadatas") or [{}])[0] or {})
            now = datetime.now(tz=timezone.utc)
            meta["last_used_at"] = now.isoformat()
            meta["last_used_at_ts"] = now.timestamp()
            # Use update() to change metadata only — no re-embedding
            col.update(ids=[mem_id], metadatas=[meta])
        except Exception:
            return

    # ------------------------
    # Public API
    # ------------------------
    def add_memory(
        self,
        record: MemoryRecord,
        *,
        requested_by: str = "unknown",
        reason: str = "add_memory",
    ) -> str:
        self._ensure_initialized()

        # Governance rules
        if record.source == "user":
            record = MemoryRecord(
                **{**asdict(record), "confidence": 1.0, "version": max(1, int(record.version))}
            )

        # Allow id to be empty here; manager will generate.
        record.validate(require_id=False)

        mem_id = record.id.strip() if isinstance(record.id, str) else ""
        if not mem_id:
            mem_id = self._new_id()
        if not mem_id.startswith("mem_"):
            raise ValueError("MemoryRecord.id must start with 'mem_'")

        if self._exists_id(mem_id):
            raise ValueError(f"Memory id already exists: {mem_id}")

        content_hash = content_sha256(record.content)

        # Blacklist check
        if self.blacklist.is_blocked(content_hash):
            raise ValueError("Memory content is blacklisted")

        # Prevent agent re-creating deleted content
        if record.source != "user":
            tombstone = self.list_memory({"content_hash": content_hash, "status": "deleted"}, include_deleted=True)
            if tombstone:
                raise ValueError("Refusing to re-add content that was previously deleted")

        metadata = record.to_chroma_metadata()
        metadata["content_hash"] = content_hash

        col = self._collection_for_type(record.type)

        # Embed
        embedding = self._embed(record.content)
        col.add(ids=[mem_id], documents=[record.content], metadatas=[metadata], embeddings=[embedding])

        self._audit(
            "add",
            requested_by=requested_by,
            requested_by_source=record.source,
            reason=reason,
            details={"id": mem_id, "type": record.type, "status": record.status, "locked": record.locked},
        )
        return mem_id

    def list_memory(self, filters: Dict[str, Any], include_deleted: bool = False) -> List[MemoryRecord]:
        self._ensure_initialized()

        mem_type = filters.get("type")
        types: List[MemoryType]
        if mem_type:
            types = [mem_type]
        else:
            types = list(_COLLECTION_BY_TYPE.keys())

        where = self._build_where(filters, include_deleted=include_deleted)

        results: List[MemoryRecord] = []
        for mt in types:
            col = self._collection_for_type(mt)
            # Chroma returns nothing if where={}, so only pass where if non-empty
            if where:
                res = col.get(where=where, include=["documents", "metadatas"])
            else:
                res = col.get(include=["documents", "metadatas"])
            ids = res.get("ids") or []
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            for mem_id, doc, meta in zip(ids, docs, metas):
                try:
                    results.append(MemoryRecord.from_chroma(mem_id=mem_id, content=doc or "", metadata=meta or {}))
                except Exception:
                    continue

        # Simple sort by created_at desc
        results.sort(key=lambda r: r.created_at, reverse=True)
        return results

    def inspect_memory(self, id: str) -> MemoryRecord:
        mem_type, content, meta = self._find_by_id(id)
        return MemoryRecord.from_chroma(mem_id=id, content=content, metadata=meta)

    def update_memory(
        self,
        id: str,
        new_content: str,
        reason: str,
        *,
        requested_by: str = "unknown",
        requested_by_source: MemorySource = "agent",
    ) -> str:
        self._ensure_initialized()

        if requested_by_source not in ("user", "system"):
            raise PermissionError("update_memory requires user/system (human-in-the-loop)")

        mt, content, meta = self._find_by_id(id)
        old = MemoryRecord.from_chroma(mem_id=id, content=content, metadata=meta)

        if old.locked:
            raise ValueError("Memory is locked")

        if not new_content or not new_content.strip():
            raise ValueError("new_content cannot be empty")

        # Archive old (metadata-only change)
        archived_meta = dict(meta)
        archived_meta["status"] = "archived"
        self._collection_for_type(mt).upsert(ids=[id], documents=[content], metadatas=[archived_meta])

        # Create new version
        new_id = self._new_id()
        new_record = MemoryRecord(
            id=new_id,
            content=new_content.strip(),
            type=old.type,
            source=old.source,
            confidence=float(old.confidence),
            status="active",
            locked=False,
            version=int(old.version) + 1,
            parent_id=old.id,
            created_at=datetime.now(tz=timezone.utc),
            last_used_at=None,
            tags=list(old.tags),
        )
        new_record.validate(require_id=True)

        content_hash = content_sha256(new_record.content)
        if self.blacklist.is_blocked(content_hash):
            raise ValueError("Memory content is blacklisted")

        new_meta = new_record.to_chroma_metadata()
        new_meta["content_hash"] = content_hash

        embedding = self._embed(new_record.content)
        self._collection_for_type(old.type).add(
            ids=[new_id],
            documents=[new_record.content],
            metadatas=[new_meta],
            embeddings=[embedding],
        )

        self._audit(
            "update",
            requested_by=requested_by,
            requested_by_source=requested_by_source,
            reason=reason,
            details={"old_id": id, "new_id": new_id, "type": old.type, "old_version": old.version, "new_version": new_record.version},
        )

        return new_id

    def delete_memory(
        self,
        id: str,
        *,
        requested_by: str = "unknown",
        requested_by_source: MemorySource = "agent",
        reason: str = "delete_memory",
    ) -> None:
        self._ensure_initialized()

        if requested_by_source not in ("user", "system"):
            raise PermissionError("delete_memory requires user/system (human-in-the-loop)")
        mt, content, meta = self._find_by_id(id)
        meta = dict(meta)
        meta["status"] = "deleted"
        self._collection_for_type(mt).upsert(ids=[id], documents=[content], metadatas=[meta])

        self._audit(
            "delete",
            requested_by=requested_by,
            requested_by_source=requested_by_source,
            reason=reason,
            details={"id": id, "type": mt},
        )

    def purge_memory(
        self,
        id: str,
        *,
        admin: bool = False,
        requested_by: str = "unknown",
        requested_by_source: MemorySource = "system",
        reason: str = "purge_memory",
    ) -> None:
        self._ensure_initialized()
        if not admin:
            raise PermissionError("purge_memory requires admin=True")

        mt, content, meta = self._find_by_id(id)
        content_hash = meta.get("content_hash") or content_sha256(content)

        self._collection_for_type(mt).delete(ids=[id])
        self.blacklist.add(content_hash)

        self._audit(
            "purge",
            requested_by=requested_by,
            requested_by_source=requested_by_source,
            reason=reason,
            details={"id": id, "type": mt, "blacklisted_hash": content_hash},
        )

    def lock_memory(
        self,
        id: str,
        *,
        requested_by: str = "unknown",
        requested_by_source: MemorySource = "user",
        reason: str = "lock_memory",
    ) -> None:
        if requested_by_source not in ("user", "system"):
            raise PermissionError("Only user/system can lock memory")

        self._ensure_initialized()
        mt, content, meta = self._find_by_id(id)
        meta = dict(meta)
        meta["locked"] = True
        self._collection_for_type(mt).upsert(ids=[id], documents=[content], metadatas=[meta])

        self._audit(
            "lock",
            requested_by=requested_by,
            requested_by_source=requested_by_source,
            reason=reason,
            details={"id": id, "type": mt},
        )

    def unlock_memory(
        self,
        id: str,
        *,
        requested_by: str = "unknown",
        requested_by_source: MemorySource = "user",
        reason: str = "unlock_memory",
    ) -> None:
        if requested_by_source not in ("user", "system"):
            raise PermissionError("Only user/system can unlock memory")

        self._ensure_initialized()
        mt, content, meta = self._find_by_id(id)
        meta = dict(meta)
        meta["locked"] = False
        self._collection_for_type(mt).upsert(ids=[id], documents=[content], metadatas=[meta])

        self._audit(
            "unlock",
            requested_by=requested_by,
            requested_by_source=requested_by_source,
            reason=reason,
            details={"id": id, "type": mt},
        )

    def query_memory(
        self,
        query_text: str,
        type: MemoryType,
        n_results: int = 5,
        *,
        _embedding: Optional[List[float]] = None,
    ) -> List[MemoryRecord]:
        """Similarity query with mandatory safety filters.

        Args:
            _embedding: Pre-computed embedding to avoid redundant embedding calls.
        """
        if type not in _COLLECTION_BY_TYPE:
            raise ValueError("query_memory requires a valid type")
        if not query_text or not query_text.strip():
            return []

        self._ensure_initialized()
        # Build where with $and for multiple conditions (Chroma requirement)
        where = {
            "$and": [
                {"status": "active"},
                {"confidence": {"$gte": float(self.min_confidence)}},
            ]
        }

        col = self._collection_for_type(type)
        embedding = _embedding if _embedding is not None else self._embed(query_text)

        res = col.query(
            query_embeddings=[embedding],
            n_results=int(n_results),
            where=where,
            include=["documents", "metadatas"],
        )

        out: List[MemoryRecord] = []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]

        for mem_id, doc, meta in zip(ids, docs, metas):
            try:
                record = MemoryRecord.from_chroma(mem_id=mem_id, content=doc or "", metadata=meta or {})
                out.append(record)
                # touch last_used
                self._touch_last_used(type, mem_id)
            except Exception:
                continue

        return out

    def query_memory_all_types(
        self,
        query_text: str,
        n_results_per_type: int = 3,
    ) -> List[MemoryRecord]:
        """Query all memory types with a single embedding call.

        This is more efficient than calling query_memory() 5× separately.
        Returns up to n_results_per_type from each memory type.
        """
        if not query_text or not query_text.strip():
            return []

        self._ensure_initialized()

        # Single embedding call for all collections
        embedding = self._embed(query_text)

        all_records: List[MemoryRecord] = []
        for mem_type in _COLLECTION_BY_TYPE.keys():
            try:
                recs = self.query_memory(
                    query_text,
                    type=mem_type,
                    n_results=n_results_per_type,
                    _embedding=embedding,
                )
                all_records.extend(recs)
            except Exception as e:
                logger.warning(f"query_memory_all_types: failed for {mem_type}: {e}")
                continue

        return all_records

    def _embed(self, text: str) -> List[float]:
        """Embed text using Ollama /api/embeddings synchronously."""
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")

        url = f"{self.embedding_base_url}/api/embeddings"
        payload = {"model": self.embedding_model, "prompt": text.strip()}
        resp = requests.post(url, json=payload, timeout=self._embed_timeout_seconds)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        emb = data.get("embedding")
        if not emb or not isinstance(emb, list):
            raise ValueError("Empty embedding returned")
        return emb

    def review_memory(self) -> Dict[str, Any]:
        """Produce recommendations only; no mutation."""
        self._ensure_initialized()

        stale_days = int(os.getenv("MEMORY_REVIEW_STALE_DAYS", "30"))
        stale_before = datetime.now(tz=timezone.utc) - timedelta(days=stale_days)

        all_records = self.list_memory({}, include_deleted=True)

        total = len(all_records)
        counts = {
            "active": sum(1 for r in all_records if r.status == "active"),
            "archived": sum(1 for r in all_records if r.status == "archived"),
            "deleted": sum(1 for r in all_records if r.status == "deleted"),
            "locked": sum(1 for r in all_records if r.locked),
        }

        low_conf = [r.id for r in all_records if r.status == "active" and r.confidence < float(self.min_confidence)]
        stale = [
            r.id
            for r in all_records
            if r.status == "active" and not r.locked and (r.last_used_at is None or r.last_used_at < stale_before)
        ]

        # duplicates by content_hash among active (no N+1 — use hash from record)
        dup_pairs: List[List[str]] = []
        hash_to_ids: Dict[str, List[str]] = {}
        for r in all_records:
            if r.status != "active":
                continue
            h = r.content_hash
            if h:
                hash_to_ids.setdefault(h, []).append(r.id)
        for h, ids in hash_to_ids.items():
            if len(ids) > 1:
                # report pairs
                for i in range(len(ids)):
                    for j in range(i + 1, len(ids)):
                        dup_pairs.append([ids[i], ids[j]])

        report = {
            "total": total,
            **counts,
            "candidates": {
                "low_confidence": low_conf,
                "stale": stale,
                "duplicates": dup_pairs,
                "conflicts": [],
            },
        }
        return report

    # ------------------------
    # Helpers
    # ------------------------
    def _build_where(self, filters: Dict[str, Any], include_deleted: bool) -> Dict[str, Any]:
        conditions: List[Dict[str, Any]] = []

        # status
        status = filters.get("status")
        if status:
            conditions.append({"status": status})
        elif not include_deleted:
            conditions.append({"status": {"$in": ["active", "archived"]}})

        # source
        if "source" in filters and filters["source"] is not None:
            conditions.append({"source": filters["source"]})

        # locked
        if "locked" in filters and filters["locked"] is not None:
            conditions.append({"locked": bool(filters["locked"])})

        # content hash direct filter (used for tombstones/duplicates)
        if "content_hash" in filters and filters["content_hash"]:
            conditions.append({"content_hash": filters["content_hash"]})

        # confidence range
        conf_min = filters.get("confidence_min")
        conf_max = filters.get("confidence_max")
        if conf_min is not None or conf_max is not None:
            cond: Dict[str, Any] = {}
            if conf_min is not None:
                cond["$gte"] = float(conf_min)
            if conf_max is not None:
                cond["$lte"] = float(conf_max)
            conditions.append({"confidence": cond})

        # last_used_at (timestamp based)
        last_used_before = filters.get("last_used_before_ts")
        last_used_after = filters.get("last_used_after_ts")
        # Also accept ISO timestamps (or datetime) for convenience
        if last_used_before is None and "last_used_before" in filters:
            last_used_before = _to_ts(filters.get("last_used_before"))
        if last_used_after is None and "last_used_after" in filters:
            last_used_after = _to_ts(filters.get("last_used_after"))
        if last_used_before is not None or last_used_after is not None:
            cond: Dict[str, Any] = {}
            if last_used_after is not None:
                cond["$gte"] = float(last_used_after)
            if last_used_before is not None:
                cond["$lte"] = float(last_used_before)
            conditions.append({"last_used_at_ts": cond})

        # Return properly formatted where clause
        if len(conditions) == 0:
            return {}
        elif len(conditions) == 1:
            return conditions[0]
        else:
            return {"$and": conditions}


def _to_ts(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            return None
    return None
