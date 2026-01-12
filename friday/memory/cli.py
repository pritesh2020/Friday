from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from friday.memory.manager import MemoryManager
from friday.memory.models import MemoryRecord


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mem", description="FRIDAY Memory CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    ls = sub.add_parser("list", help="List memories")
    ls.add_argument("--type", dest="type", default=None, choices=["fact", "preference", "rule", "context", "skill"])
    ls.add_argument("--source", dest="source", default=None, choices=["user", "agent", "system"])
    ls.add_argument("--status", dest="status", default=None, choices=["active", "archived", "deleted"])
    ls.add_argument("--locked", dest="locked", default=None, choices=["true", "false"])
    ls.add_argument("--confidence-min", dest="confidence_min", type=float, default=None)
    ls.add_argument("--confidence-max", dest="confidence_max", type=float, default=None)
    ls.add_argument("--include-deleted", action="store_true")

    insp = sub.add_parser("inspect", help="Inspect memory by id")
    insp.add_argument("id")

    add = sub.add_parser("add", help="Add memory")
    add.add_argument("text")
    add.add_argument("--type", required=True, choices=["fact", "preference", "rule", "context", "skill"])
    add.add_argument("--source", default="user", choices=["user", "agent", "system"])
    add.add_argument("--confidence", type=float, default=None)
    add.add_argument("--locked", action="store_true")
    add.add_argument("--tags", nargs="*", default=[])

    upd = sub.add_parser("update", help="Update memory (versioned)")
    upd.add_argument("id")
    upd.add_argument("new_text")
    upd.add_argument("--reason", required=True)

    dele = sub.add_parser("delete", help="Soft delete")
    dele.add_argument("id")
    dele.add_argument("--reason", default="cli_delete")

    purge = sub.add_parser("purge", help="Hard delete (admin)")
    purge.add_argument("id")
    purge.add_argument("--admin", action="store_true")
    purge.add_argument("--reason", default="cli_purge")

    lock = sub.add_parser("lock", help="Lock memory")
    lock.add_argument("id")
    lock.add_argument("--reason", default="cli_lock")

    unlock = sub.add_parser("unlock", help="Unlock memory")
    unlock.add_argument("id")
    unlock.add_argument("--reason", default="cli_unlock")

    query = sub.add_parser("query", help="Query memory")
    query.add_argument("query_text")
    query.add_argument("--type", required=True, choices=["fact", "preference", "rule", "context", "skill"])
    query.add_argument("--n", type=int, default=5)

    sub.add_parser("review", help="Review memory (recommendations only)")

    return p


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    args = build_parser().parse_args(argv)

    mm = MemoryManager()

    if args.cmd == "list":
        filters: dict = {}
        if args.type:
            filters["type"] = args.type
        if args.source:
            filters["source"] = args.source
        if args.status:
            filters["status"] = args.status
        if args.locked is not None:
            filters["locked"] = args.locked.lower() == "true"
        if args.confidence_min is not None:
            filters["confidence_min"] = args.confidence_min
        if args.confidence_max is not None:
            filters["confidence_max"] = args.confidence_max

        records = mm.list_memory(filters, include_deleted=bool(args.include_deleted))
        _print([r.__dict__ for r in records])
        return 0

    if args.cmd == "inspect":
        rec = mm.inspect_memory(args.id)
        _print(rec.__dict__)
        return 0

    if args.cmd == "add":
        created_at = datetime.now(tz=timezone.utc)
        confidence = 1.0 if args.source == "user" else (args.confidence if args.confidence is not None else 0.7)
        rec = MemoryRecord(
            id="",  # allow manager to generate
            content=args.text,
            type=args.type,
            source=args.source,
            confidence=confidence,
            status="active",
            locked=bool(args.locked),
            version=1,
            parent_id=None,
            created_at=created_at,
            last_used_at=None,
            tags=list(args.tags or []),
        )
        mem_id = mm.add_memory(rec, requested_by="cli", reason="cli_add")
        _print({"id": mem_id})
        return 0

    if args.cmd == "update":
        new_id = mm.update_memory(args.id, args.new_text, args.reason, requested_by="cli", requested_by_source="user")
        _print({"new_id": new_id})
        return 0

    if args.cmd == "delete":
        mm.delete_memory(args.id, requested_by="cli", requested_by_source="user", reason=args.reason)
        _print({"deleted": args.id})
        return 0

    if args.cmd == "purge":
        mm.purge_memory(args.id, admin=bool(args.admin), requested_by="cli", requested_by_source="system", reason=args.reason)
        _print({"purged": args.id})
        return 0

    if args.cmd == "lock":
        mm.lock_memory(args.id, requested_by="cli", requested_by_source="user", reason=args.reason)
        _print({"locked": args.id})
        return 0

    if args.cmd == "unlock":
        mm.unlock_memory(args.id, requested_by="cli", requested_by_source="user", reason=args.reason)
        _print({"unlocked": args.id})
        return 0

    if args.cmd == "query":
        results = mm.query_memory(args.query_text, type=args.type, n_results=args.n)
        _print([r.__dict__ for r in results])
        return 0

    if args.cmd == "review":
        _print(mm.review_memory())
        return 0

    raise RuntimeError("Unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
