"""Small deterministic retrieval scorecard; intentionally independent of the engine."""

from __future__ import annotations

import json
import math
from oem_knowledge.memory_ranking import rank_search_results

GOLDEN_CASES = [
    {
        "query": "edit packages/oem-knowledge/src/oem_knowledge/runtime/context.py",
        "relevant": {"context"},
        "path": "packages/oem-knowledge/src/oem_knowledge/runtime/context.py",
    },
    {"query": "fix timeout adapter regression", "relevant": {"failure"}},
    {"query": "workflow decision active project", "relevant": {"decision"}},
    {"query": "user preference formatting", "relevant": {"preference"}},
    {"query": "continue recent session work", "relevant": {"recent"}},
    {"query": "search command log", "relevant": {"command"}},
]


def evaluate_golden(retriever, cases, k=5) -> dict:
    reciprocal = []
    ndcgs = []
    hits = []
    path_ranks = []
    noise = []
    citations = []
    scopes = []
    for case in cases:
        rows = retriever(case["query"], k) or []
        rows = rows[:k]
        relevant = case.get("relevant", set())
        ranks = [
            i + 1
            for i, row in enumerate(rows)
            if row.get("id") in relevant or row.get("memory_type") in relevant
        ]
        reciprocal.append(1 / ranks[0] if ranks else 0.0)
        gains = [
            1
            if (row.get("id") in relevant or row.get("memory_type") in relevant)
            else 0
            for row in rows
        ]
        ideal = [1] * min(len(relevant), k)
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        ndcgs.append(dcg / idcg if idcg else 0.0)
        hits.append(bool(ranks))
        expected_path = case.get("path")
        path_ranks.extend(
            [
                i + 1
                for i, row in enumerate(rows)
                if row.get("source_path") == expected_path
            ]
        )
        noise.append(sum(not g for g in gains) / len(rows) if rows else 0.0)
        citations.extend(
            bool(
                row.get("citation")
                or row.get("event_id")
                or row.get("source_path")
                or row.get("id")
            )
            for row in rows
        )
        allowed_scopes = set(case.get("allowed_scopes", {"project", "user", "session"}))
        scopes.extend(
            (row.get("scope") or (row.get("metadata") or {}).get("scope"))
            not in allowed_scopes
            for row in rows
        )
    return {
        "MRR@5": sum(reciprocal) / len(cases) if cases else 0.0,
        "nDCG@5": sum(ndcgs) / len(cases) if cases else 0.0,
        "hit@5": sum(hits) / len(cases) if cases else 0.0,
        "exact-path rank": sum(path_ranks) / len(path_ranks) if path_ranks else None,
        "top-5 noise rate": sum(noise) / len(noise) if noise else 0.0,
        "citation coverage": sum(citations) / len(citations) if citations else 1.0,
        "scope violations": sum(scopes),
    }


def _local_retriever(query, k):
    candidates = [
        {
            "id": "context",
            "event_id": "event-context",
            "source_path": "packages/oem-knowledge/src/oem_knowledge/runtime/context.py",
            "citation": "event:event-context",
            "document": "runtime context.py task retrieval",
            "metadata": {
                "source_path": "packages/oem-knowledge/src/oem_knowledge/runtime/context.py",
                "scope": "project",
            },
        },
        {
            "id": "failure",
            "event_id": "event-failure",
            "source_path": "memory/failure.md",
            "citation": "event:event-failure",
            "document": "Failure: timeout adapter regression",
            "metadata": {"memory_type": "failure", "scope": "project"},
        },
        {
            "id": "decision",
            "event_id": "event-decision",
            "source_path": "memory/decision.md",
            "citation": "event:event-decision",
            "document": "Decision: workflow active project",
            "metadata": {"memory_type": "decision", "scope": "project"},
        },
        {
            "id": "preference",
            "event_id": "event-preference",
            "source_path": "memory/preference.md",
            "citation": "event:event-preference",
            "document": "Preference: formatting",
            "metadata": {"memory_type": "preference", "scope": "user"},
        },
        {
            "id": "recent",
            "event_id": "event-recent",
            "source_path": "memory/recent.md",
            "citation": "event:event-recent",
            "document": "Recent session work continuation",
            "metadata": {"memory_type": "observation", "scope": "session"},
        },
        {
            "id": "command",
            "event_id": "event-command",
            "source_path": "memory/command.md",
            "citation": "event:event-command",
            "document": "search command log distractor",
            "metadata": {"memory_type": "observation", "scope": "project"},
        },
    ]
    return rank_search_results(query, candidates)[:k]


def test_golden_metrics_shape_and_invariants():
    report = evaluate_golden(_local_retriever, GOLDEN_CASES)
    assert {
        "MRR@5",
        "nDCG@5",
        "hit@5",
        "exact-path rank",
        "top-5 noise rate",
        "citation coverage",
        "scope violations",
    } <= report.keys()
    assert 0 <= report["citation coverage"] <= 1
    assert report["scope violations"] == 0


if __name__ == "__main__":
    print(json.dumps(evaluate_golden(_local_retriever, GOLDEN_CASES), indent=2))
