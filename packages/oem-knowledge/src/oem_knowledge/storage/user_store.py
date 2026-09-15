"""Hashed, owner-checked user event storage."""

from __future__ import annotations
import json
from pathlib import Path
from typing import TYPE_CHECKING
from oem_knowledge.fs import FileLock
from oem_knowledge.services.state import (
    get_user_events_path,
    resolve_user_identity,
    user_identity_key,
)

if TYPE_CHECKING:
    from oem_knowledge.engine import KnowledgeEngine


class IdentityRequiredError(ValueError):
    pass


_IDENTITY_UNSET = object()


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class UserStore:
    def __init__(self, engine: "KnowledgeEngine"):
        self._engine = engine

    def _identity(self):
        resolver = getattr(self._engine, "resolve_user_identity", None)
        return resolver() if callable(resolver) else resolve_user_identity()

    def get_events_path(self, identity=_IDENTITY_UNSET) -> Path | None:
        return get_user_events_path(
            self._identity() if identity is _IDENTITY_UNSET else identity
        )

    def load_events(self, identity=_IDENTITY_UNSET, *, lock=True) -> list[dict]:
        identity = self._identity() if identity is _IDENTITY_UNSET else identity
        path = get_user_events_path(identity)
        owner = user_identity_key(identity)
        if not path or not owner:
            return []
        lock_context = FileLock(path.with_suffix(".lock")) if lock else _NullLock()
        with lock_context:
            if not path.exists():
                return []
            result = []
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    value = json.loads(line)
                    if isinstance(value, dict) and value.get("user_id") == owner:
                        result.append(value)
                except (json.JSONDecodeError, OSError):
                    continue
            return result

    def _normalize_event(self, event, owner):
        value = dict(event)
        if not isinstance(value.get("event_id"), str) or not value["event_id"].strip():
            raise ValueError("event_id is required to append user events")
        supplied_user_id = value.get("user_id")
        if (
            isinstance(supplied_user_id, str)
            and supplied_user_id.strip()
            and supplied_user_id.strip() != owner
        ):
            raise IdentityRequiredError("Event user_id does not match current user")
        value["scope"] = "user"
        value["user_id"] = owner
        for key in ("user_email", "identity", "oem_user_id"):
            value.pop(key, None)
        return value

    def preview_events(self, events, identity=_IDENTITY_UNSET, *, lock=True) -> bytes:
        identity = self._identity() if identity is _IDENTITY_UNSET else identity
        owner = user_identity_key(identity)
        if not owner:
            raise IdentityRequiredError(
                "User identity is required to append user events"
            )
        path = get_user_events_path(identity)
        if path is None:
            raise IdentityRequiredError(
                "User identity is required to append user events"
            )

        def build():
            existing = set()
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    try:
                        value = json.loads(line)
                        if value.get("user_id") == owner and value.get("event_id"):
                            existing.add(value["event_id"])
                    except Exception:
                        continue
            output = []
            for event in events:
                value = self._normalize_event(event, owner)
                if value["event_id"] in existing:
                    continue
                existing.add(value["event_id"])
                output.append(json.dumps(value) + "\n")
            return "".join(output).encode("utf-8")

        if lock:
            with FileLock(path.with_suffix(".lock")):
                return build()
        return build()

    _preview_append_bytes = preview_events

    def append_event(self, event: dict, identity=_IDENTITY_UNSET, *, lock=True) -> None:
        identity_is_default = identity is _IDENTITY_UNSET
        identity = self._identity() if identity_is_default else identity
        owner = user_identity_key(identity)
        if not owner:
            raise IdentityRequiredError(
                "User identity is required to append user events"
            )
        path = (
            self.get_events_path()
            if identity_is_default
            else self.get_events_path(identity=identity)
        )
        if path is None:
            raise IdentityRequiredError(
                "User identity is required to append user events"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        value = self._normalize_event(event, owner)
        lock_context = FileLock(path.with_suffix(".lock")) if lock else _NullLock()
        with lock_context:
            event_id = value.get("event_id")
            if event_id:
                for line in (
                    path.read_text(encoding="utf-8").splitlines()
                    if path.exists()
                    else []
                ):
                    try:
                        existing = json.loads(line)
                        if (
                            existing.get("event_id") == event_id
                            and existing.get("user_id") == owner
                        ):
                            return
                    except (json.JSONDecodeError, AttributeError):
                        continue
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(value) + "\n")

    def migrate_legacy_user_events(self, identity: str, dry_run: bool = False) -> dict:
        if not isinstance(identity, str) or not identity.strip():
            raise IdentityRequiredError(
                "A nonblank identity is required for legacy migration"
            )
        identity = identity.strip()
        legacy = Path.home() / ".config" / "openempiric" / "user_events.jsonl"
        backup = legacy.with_suffix(legacy.suffix + ".legacy")
        target = get_user_events_path(identity)
        quarantine = (
            Path.home() / ".config" / "openempiric" / "quarantine" / "user_events.jsonl"
        )
        migrated = skipped = quarantined = 0
        with FileLock(legacy.with_suffix(".lock")):
            legacy_bytes = legacy.read_bytes() if legacy.exists() else b""
        lines = legacy_bytes.decode("utf-8").splitlines()
        existing = set()
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                    if item.get("event_id"):
                        existing.add(item["event_id"])
                except Exception:
                    pass
        out, bad = [], []
        owner = user_identity_key(identity)
        for raw in lines:
            try:
                item = json.loads(raw)
                if not isinstance(item, dict) or not item.get("event_id"):
                    raise ValueError()
                supplied = (
                    item.get("user_id")
                    or item.get("identity")
                    or item.get("user_email")
                )
                if supplied and supplied != owner and supplied != identity:
                    raise ValueError()
                if item["event_id"] in existing:
                    skipped += 1
                    continue
                item = dict(item)
                item["scope"] = "user"
                item["user_id"] = owner
                for key in ("identity", "user_email", "oem_user_id"):
                    item.pop(key, None)
                out.append(json.dumps(item))
                existing.add(item["event_id"])
                migrated += 1
            except Exception:
                bad.append(raw)
                quarantined += 1
        if not dry_run and lines:
            if not backup.exists():
                with FileLock(backup.with_suffix(".lock")):
                    if not backup.exists():
                        backup.write_bytes(legacy_bytes)
            if out:
                target.parent.mkdir(parents=True, exist_ok=True)
                with FileLock(target.with_suffix(".lock")):
                    with open(target, "a", encoding="utf-8") as f:
                        f.write("\n".join(out) + "\n")
            if bad:
                quarantine.parent.mkdir(parents=True, exist_ok=True)
                with FileLock(quarantine.with_suffix(".lock")):
                    with open(quarantine, "a", encoding="utf-8") as f:
                        f.write("\n".join(bad) + "\n")
        return {
            "migrated": migrated,
            "skipped": skipped,
            "quarantined": quarantined,
            "dry_run": dry_run,
            "legacy_path": str(legacy),
            "backup_path": str(backup),
            "target_path": str(target),
            "quarantine_path": str(quarantine),
            "hash": owner,
        }
