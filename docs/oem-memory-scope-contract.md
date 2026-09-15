# OEM memory scope contract

This document records the shipped boundaries for OEM memory.

## Scope rules

- Project and session memory live in the project's `.oem/events.jsonl` event log.
- User memory lives in the user's `UserStore` under the user configuration directory.
- Events from non-project reports are skipped during materialization; generated/runtime reports are not durable project concepts.

## Identity precedence and indexing

The standalone identity resolver accepts request metadata and uses `OEM_USER_ID` first, then an explicit engine/request identity, then a cached successful git identity fallback. The public `KnowledgeEngine` boundary snapshots the first resolved identity for the engine lifetime. User storage paths use a hash of the identity; raw identities are not placed in paths or metadata aliases.

User indexing keeps one identity snapshot, uses owner-qualified chunk IDs, and removes stale chunks only within that owner. Different owners therefore coexist without cross-owner cleanup.

## Inline quota

- A canonical project/session bucket accepts 20 inline memories. The 21st is rejected with `reason: rate_limit`.
- User scope includes the current owner and the user store only. Project and session scopes share the project bucket.
- A blank session belongs to the blank session bucket.
- Durable counts are read and written under the project inline lock. A direct `ReflectionService` without an engine uses a process-local fallback.
- Failed or partial writes are reconciled from actual persisted state, so only durable events consume quota.

## Recovery contracts

Transient cleanup removes stale runtime artifacts without deleting durable ledgers. Checkpoints capture restart state and readiness verification confirms that a resumed action can be selected after restart.

- Mixed-scope appends use a WAL with prefix/suffix checksums; partial writes roll back, while ambiguous checksums are quarantined without mutation.

## Compatibility

- Public engine and tool signatures remain compatible.
- Project event IDs remain the event identity used for deduplication and indexing.
- Export archives contain `.oem`, `manifest.json`, and (when available) `user_events.jsonl`; the manifest uses the project basename as `project_id`, never an absolute path.
- Source-corpus eligibility and BM25/ranking behavior are unchanged.
