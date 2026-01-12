from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Set


def content_sha256(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


@dataclass
class BlacklistStore:
    path: Path

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> Set[str]:
        if not self.path.exists():
            return set()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            hashes = data.get("blocked_hashes", []) if isinstance(data, dict) else []
            return set([h for h in hashes if isinstance(h, str) and h])
        except Exception:
            return set()

    def save(self, hashes: Set[str]) -> None:
        payload = {"blocked_hashes": sorted(list(hashes))}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def is_blocked(self, content_hash: str) -> bool:
        return content_hash in self.load()

    def add(self, content_hash: str) -> None:
        hashes = self.load()
        hashes.add(content_hash)
        self.save(hashes)
