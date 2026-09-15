from __future__ import annotations
import json
import logging
import re
from typing import TYPE_CHECKING, Callable
from oem_knowledge.runtime.instructions import OEM_MEMORY_INSTRUCTIONS

if TYPE_CHECKING:
    from oem_knowledge.engine import KnowledgeEngine


def _compile_oem_context(
    eng: KnowledgeEngine,
    *,
    task_query: str | None = None,
    retriever: Callable[[str, int], list[dict]] | None = None,
) -> dict:
    """Build the OEMRuntimeContext dict from the engine's registry and events."""
    active_concepts = []
    try:
        session_state = eng.restore_session_state()
    except Exception:
        session_state = {}
    if not isinstance(session_state, dict):
        session_state = {}
    try:
        registry = eng.state.load_registry()

        # Determine recommended concept IDs from session state (pre-search)
        rec_ids = set()
        try:
            rec_files = session_state.get("recommended_files", [])
            for f in rec_files:
                from pathlib import Path

                stem = Path(f).stem
                if stem.startswith("concept_") and stem in registry:
                    rec_ids.add(stem)

            # Boost active concepts directly
            for cid in session_state.get("active_concepts", []):
                if cid in registry:
                    rec_ids.add(cid)
        except Exception:
            pass

        from oem_knowledge.health import calculate_concept_health

        for cid, cdata in registry.items():
            if cdata.get("status") in ("validated", "canonical", "global"):
                desc = ""
                wiki_file = eng._concepts_dir() / f"{cid}.md"
                if wiki_file.exists():
                    try:
                        text = wiki_file.read_text(encoding="utf-8")
                        body_match = re.search(
                            r"^---\s*\n.*?\n---\s*\n(.*)$", text, re.DOTALL
                        )
                        body = (
                            body_match.group(1).strip() if body_match else text.strip()
                        )
                        body = re.sub(r"^#.*?\n", "", body).strip()
                        desc = body.split("\n")[0][:150].strip()
                    except Exception:
                        pass

                health = calculate_concept_health(cdata)
                boost = 50.0 if cid in rec_ids else 0.0
                priority_score = health + boost

                active_concepts.append(
                    {
                        "id": cid,
                        "name": cdata.get("canonical_name", cid),
                        "description": desc,
                        "priority_score": priority_score,
                    }
                )

        # Sort concepts by priority_score descending
        active_concepts.sort(key=lambda c: c["priority_score"], reverse=True)
        # Clean up the priority_score key
        for c in active_concepts:
            c.pop("priority_score", None)

    except Exception as e:
        logging.warning("Failed to compile active concepts: %s", e)

    active_decisions = []
    relevant_failures = []
    try:
        events = eng.state.load_events(include_user=True)
        seen_decisions = set()
        for ev in reversed(events):
            if ev.get("event_type") == "decision":
                d = ev.get("evidence", "")
                if d and d not in seen_decisions:
                    scope = ev.get("scope", "project")
                    if scope == "user":
                        d = f"[User memory] {d}"
                    elif scope == "session":
                        d = f"[Session memory] {d}"
                    seen_decisions.add(d)
                    active_decisions.append(d)
                    if len(active_decisions) >= 5:
                        break
        active_decisions.reverse()

        seen_failures = set()
        for ev in reversed(events):
            if ev.get("event_type") == "failure":
                f = ev.get("evidence", "")
                if f and f not in seen_failures:
                    scope = ev.get("scope", "project")
                    if scope == "user":
                        f = f"[User memory] {f}"
                    elif scope == "session":
                        f = f"[Session memory] {f}"
                    seen_failures.add(f)
                    relevant_failures.append(f)
                    if len(relevant_failures) >= 5:
                        break
        relevant_failures.reverse()
    except Exception as e:
        logging.warning("Failed to compile events context: %s", e)

    open_questions = []
    try:
        open_questions = session_state.get("active_goals", [])
    except Exception as e:
        logging.warning("Failed to compile active goals: %s", e)

    last_topic = "General development"
    if open_questions:
        last_topic = open_questions[0]
        open_questions = open_questions[1:]

    task_memories = _task_relevant_memories(eng, session_state, task_query, retriever)
    return {
        "active_concepts": active_concepts,
        "recent_decisions": active_decisions,
        "relevant_failures": relevant_failures,
        "open_questions": open_questions,
        "last_topic": last_topic,
        "memory_context": (
            "# OEM Runtime Notice\n"
            "Project memory is already active. Relevant project memory has been restored automatically. "
            "OEM memory serves as a persistent knowledge layer.\n\n"
            f"{OEM_MEMORY_INSTRUCTIONS}"
        ),
        "task_relevant_memories": task_memories,
    }


_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "this",
    "that",
    "what",
    "current",
    "project",
    "task",
    "please",
}


def _meaningful_query(query: str) -> bool:
    tokens = re.findall(r"[a-zA-Z0-9_.-]+", query.casefold())
    useful = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return len(useful) >= 2 or bool(
        re.search(r"[/\\]|\.[a-zA-Z]{2,}|[A-Za-z]+_[A-Za-z]+", query)
    )


def _task_relevant_memories(
    eng, state: dict, task_query: str | None, retriever
) -> list[dict]:
    if task_query is not None:
        query = task_query
    else:
        values = []
        for key in ("active_task", "active_topic", "active_work_item", "goal"):
            value = state.get(key)
            if isinstance(value, list):
                value = value[0] if value else ""
            if isinstance(value, str) and value.strip() and value.strip() not in values:
                values.append(value.strip())
        goals = state.get("active_goals", [])
        if goals and isinstance(goals[0], str) and goals[0].strip() not in values:
            values.append(goals[0].strip())
        query = " ".join(values)
    if not query.strip() or not _meaningful_query(query):
        return []
    try:
        if retriever is not None:
            results = retriever(query, 10) or []
        else:
            results = eng.search.search(
                query,
                k=10,
                record_references=False,
                auto_index=False,
                record_metrics=False,
            )
    except Exception as exc:
        logging.warning("Failed to retrieve task memories: %s", exc)
        return []
    if not isinstance(results, list):
        return []
    results = [r for r in results if isinstance(r, dict)]
    if not results:
        return []
    ranked = results
    if not all(
        isinstance(r, dict)
        and r.get("final_score") is not None
        and r.get("ranking_boosts") is not None
        for r in results
    ):
        from oem_knowledge.memory_ranking import rank_search_results

        ranked = rank_search_results(query, results)
    from oem_knowledge.preflight.router import (
        _extract_task_targets,
        is_weak_memory_match,
    )

    targets = _extract_task_targets(query)
    output, seen = [], set()
    for r in ranked:
        score = r.get("final_score")
        if not isinstance(score, (int, float)) or score <= 0:
            continue
        weak, _ = is_weak_memory_match(r, targets)
        if weak:
            continue
        meta = r.get("metadata") or {}
        if not isinstance(meta, dict):
            meta = {}
        event_id = r.get("event_id") or meta.get("event_id")
        source = r.get("source_path") or meta.get("source_path") or meta.get("source")
        event_id = str(event_id) if event_id is not None else None
        source = str(source) if source is not None else None
        ident = str(r.get("id") or "memory-fallback")
        document = str(r.get("document") or "")
        key = event_id or ident or (source, document)
        if key in seen:
            continue
        seen.add(key)
        citation = (
            f"event:{event_id}"
            if event_id
            else f"source:{source}"
            if source
            else f"memory:{ident}"
        )
        item = {
            "id": ident,
            "chunk_id": str(r.get("chunk_id") or ident),
            "title": str(r.get("title") or meta.get("title") or ident),
            "snippet": str(r.get("snippet") or r.get("document") or "")[:240],
            "memory_type": str(
                r.get("memory_type") or meta.get("memory_type") or "observation"
            ),
            "scope": str(r.get("scope") or meta.get("scope") or "project"),
            "score": score,
            "citation": str(citation),
        }
        for key_name in ("timestamp", "event_id", "source_path"):
            value = (
                r.get(key_name)
                or meta.get(key_name)
                or (source if key_name == "source_path" else None)
            )
            if value is not None:
                item[key_name] = str(value)
        output.append(item)
    while output and len(json.dumps(output, sort_keys=True)) > 6000:
        if len(output) > 1:
            output.pop()
            continue
        item = output[0]
        item["snippet"] = ""
        if len(json.dumps(output, sort_keys=True)) > 6000:
            for field in ("title", "chunk_id", "id"):
                excess = len(json.dumps(output, sort_keys=True)) - 6000
                if excess <= 0:
                    break
                item[field] = item[field][: max(0, len(item[field]) - excess)]
        if len(json.dumps(output, sort_keys=True)) > 6000:
            item["citation"] = item["citation"][:256] or "memory:unknown"
        if len(json.dumps(output, sort_keys=True)) > 6000:
            output.clear()
    return output
