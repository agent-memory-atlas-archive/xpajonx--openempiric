from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.health import build_health_report, build_runtime_health
from oem_knowledge.models import KnowledgeEvent
from oem_knowledge.runtime.working_set import (
    checkpoint_readiness,
    create_checkpoint,
    list_checkpoints,
    load_working_set,
    update_working_set,
)

PROBE_TASK = "Resume the workflow to verify flow rights and product cost gates after package drift; continue the task and fix the actionable restart failure."
IDS = ["probe-flow-rights", "probe-cost-gate", "probe-actionable-failure"]
DECOY_IDS = [
    "decoy-user-unrelated",
    "decoy-session-unrelated",
    "decoy-foreign-project-unrelated",
]


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def _event_id(m):
    md = getattr(m, "metadata", None) or (
        m.get("metadata", {}) if isinstance(m, dict) else {}
    )
    return (
        getattr(m, "event_id", None)
        or (m.get("event_id") if isinstance(m, dict) else None)
        or md.get("event_id")
    )


def _field(match, name):
    if isinstance(match, dict):
        return match.get(name)
    return getattr(match, name, None)


def _scope(match):
    scope = _field(match, "scope")
    if scope is not None:
        return scope
    metadata = _field(match, "metadata") or {}
    return metadata.get("scope") if isinstance(metadata, dict) else None


def _source_path(match):
    return _field(match, "source_path") or (_field(match, "metadata") or {}).get(
        "source_path"
    )


def _memory_type(match):
    return _field(match, "memory_type") or (_field(match, "metadata") or {}).get(
        "memory_type"
    )


def _text_fields(match):
    values = []
    for name in ("snippet", "document", "evidence", "summary"):
        value = _field(match, name)
        if value is not None:
            values.append(str(value))
    metadata = _field(match, "metadata") or {}
    if isinstance(metadata, dict):
        values.extend(str(value) for value in metadata.values())
    return values


def run_restart_to_action_probe(tmp_path: Path) -> dict:
    project = tmp_path / "restart-project"
    project.mkdir()
    checks = {
        k: False
        for k in (
            "health_resume_metadata",
            "task_continuity",
            "next_action",
            "flow_rights_workflow",
            "product_cost_gate",
            "actionable_failure",
            "runtime_provenance_diagnostic",
            "citations_and_scope",
            "preflight_no_write",
        )
    }
    evidence = {
        "event_ids": IDS,
        "selected_workflow_id": None,
        "resume_source": None,
        "next_action": None,
        "matched_event_ids": [],
    }
    first = KnowledgeEngine(project)
    first.init_project(str(project))
    first.search.set_retrieval_mode("bm25")
    (project / "AGENTS.md").write_text(
        "---\nscope: workflow_flow_rights_review\n---\n## Workflow: Flow Rights Review\n- MUST review flow rights and product cost gates before adapter execution.\n",
        encoding="utf-8",
    )
    first.session_start(str(project))
    handoff_path = project / ".oem" / "session-handoff.md"
    if handoff_path.exists():
        os.utime(handoff_path, (0, 0))
    events = [
        KnowledgeEvent(
            event_id="probe-flow-rights",
            timestamp="2026-01-01T00:00:00Z",
            project=str(project),
            event_type="decision",
            summary="Flow rights require explicit permission-boundary review before adapter execution.",
            evidence="flow rights permission boundary",
            source="probe",
            source_type="agent_structured",
            ingestion_eligible=True,
            scope="project",
            project_id=str(project),
        ),
        KnowledgeEvent(
            event_id="probe-cost-gate",
            timestamp="2026-01-01T00:01:00Z",
            project=str(project),
            event_type="decision",
            summary="Product cost gates require budget approval before expensive retrieval/model downloads.",
            evidence="product cost gates budget approval",
            source="probe",
            source_type="agent_structured",
            ingestion_eligible=True,
            scope="project",
            project_id=str(project),
        ),
        KnowledgeEvent(
            event_id="probe-actionable-failure",
            timestamp="2026-01-01T00:02:00Z",
            project=str(project),
            event_type="failure",
            summary="Package drift broke restart continuity.",
            evidence="Package drift broke restart continuity. Next action: align the locked dependencies, then restart the MCP server.",
            source="probe",
            source_type="agent_structured",
            ingestion_eligible=True,
            scope="project",
            project_id=str(project),
        ),
    ]
    first.event_store.append_events([e.model_dump() for e in events], str(project))
    decoys = [
        ("decoy-user-unrelated", "user", None),
        ("decoy-session-unrelated", "session", None),
        ("decoy-foreign-project-unrelated", "project", "foreign-project"),
    ]
    first.search.vector_store.upsert_batch(
        [
            (
                e.event_id,
                f"{e.summary}\n{e.evidence}",
                {
                    "event_id": e.event_id,
                    "memory_type": e.event_type,
                    "scope": "project",
                    "timestamp": e.timestamp,
                    "source_path": "events.jsonl",
                    "created_at": e.timestamp,
                },
                None,
            )
            for e in events
        ]
        + [
            (
                event_id,
                f"Unrelated decoy document for astronomy and gardening {event_id}",
                {
                    "event_id": event_id,
                    "memory_type": "observation",
                    "scope": scope,
                    "project_id": project_id,
                    "timestamp": "2026-01-01T00:03:00Z",
                    "source_path": "events.jsonl",
                    "created_at": "2026-01-01T00:03:00Z",
                },
                None,
            )
            for event_id, scope, project_id in decoys
        ]
    )
    next_action = (
        "Run the read-only preflight and verify the actionable failure before editing."
    )
    goal = "Resume OEM restart continuity safely."
    update_working_set(
        project=project,
        active_work_item="restart-probe",
        active_topic="OEM restart continuity",
        active_task=PROBE_TASK,
        goal=goal,
        next_action=next_action,
        active_files=["packages/oem-knowledge/src/oem_knowledge/runtime/context.py"],
    )
    create_checkpoint(
        "restart probe",
        project=project,
        goal=goal,
        active_task=PROBE_TASK,
        next_action=next_action,
        require_resume_ready=True,
    )
    first.close()
    fresh = KnowledgeEngine(project)
    try:
        health = build_health_report(str(project), include_daemon_runtime=False)
        listed = list_checkpoints(project)
        evidence["resume_source"] = health.get("resume", {}).get(
            "resume_source"
        ) or health.get("working_set", {}).get("resume_source")
        checks["health_resume_metadata"] = bool(
            health.get("working_set", {}).get("exists")
            and evidence["resume_source"] == "working_set"
            and listed
            and listed[-1].get("checkpoint_status") == "resume_ready"
        )
        restored = fresh.restore_session_state(str(project))
        checks["task_continuity"] = (
            all(
                restored.get(k) == v
                for k, v in {
                    "active_work_item": "restart-probe",
                    "active_topic": "OEM restart continuity",
                    "active_task": PROBE_TASK,
                }.items()
            )
            and "packages/oem-knowledge/src/oem_knowledge/runtime/context.py"
            in restored.get("recommended_files", [])
        )
        ws = load_working_set(project)
        checks["next_action"] = (
            ws.next_action == next_action
            and checkpoint_readiness(ws.model_dump()) == ("resume_ready", [])
            and listed[-1].get("next_action") == next_action
        )
        evidence["next_action"] = next_action
        before = _files(project / ".oem")
        with (
            patch.object(
                fresh,
                "_load_local_model",
                side_effect=AssertionError("restart probe must stay BM25/offline"),
            ) as load_model,
            patch.object(
                fresh,
                "_download_model",
                side_effect=AssertionError("restart probe must stay BM25/offline"),
            ) as download_model,
        ):
            result = fresh.preflight(
                PROBE_TASK,
                project=str(project),
                session_id="restart-probe",
                write_audit=False,
            )
        after = _files(project / ".oem")
        checks["preflight_no_write"] = (
            before == after and not load_model.called and not download_model.called
        )
        workflow = result.get("selected_workflow")
        evidence["selected_workflow_id"] = workflow.get("id") if workflow else None
        directives = result.get("matched_directives", [])
        checks["flow_rights_workflow"] = bool(
            workflow
            and (
                "workflow" in workflow.get("id", "")
                or "flow_rights" in workflow.get("id", "")
            )
            and any("flow rights" in str(d).lower() for d in directives)
        )
        matches = result.get("matched_memory", []) + result.get("matched_concepts", [])
        evidence["matched_event_ids"] = [_event_id(m) for m in matches if _event_id(m)]

        def find(i):
            return next((m for m in matches if _event_id(m) == i), None)

        citation_text = (
            str(result.get("citation", ""))
            + str(result.get("citations", ""))
            + str(result.get("citation_evidence", ""))
        )
        checks["citations_and_scope"] = all(
            (match := find(i))
            and _event_id(match) == i
            and _scope(match) == "project"
            and _source_path(match) == "events.jsonl"
            and _memory_type(match) == ("failure" if i == IDS[2] else "decision")
            and any(
                e.get("event_id") == i
                for e in fresh.event_store.load_events(str(project))
            )
            for i in IDS
        ) and not any(i in citation_text for i in DECOY_IDS)
        checks["citations_and_scope"] = checks["citations_and_scope"] and not any(
            i in evidence["matched_event_ids"] for i in DECOY_IDS
        )

        checks["product_cost_gate"] = bool(
            find(IDS[1]) and _scope(find(IDS[1])) == "project"
        )
        checks["actionable_failure"] = bool(
            find(IDS[2])
            and any("Next action:" in value for value in _text_fields(find(IDS[2])))
        )
        with patch(
            "oem_knowledge.runtime.provenance.detect_runtime",
            return_value={
                "runtime_kind": "editable_checkout",
                "executable_path": "/fake/bin/oem",
                "package_path": "/fake/package",
                "version": "0.0.0",
                "evidence": ["probe"],
            },
        ):
            rh = build_runtime_health(str(project))
        checks["runtime_provenance_diagnostic"] = any(
            "Dev checkout runtime serving non-dev project" in str(c)
            and "OEM_ALLOW_DEV_RUNTIME=1" in str(c)
            for c in rh.get("runtime", {}).get("checks", [])
        )
    finally:
        fresh.close()
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "evidence": evidence,
    }
