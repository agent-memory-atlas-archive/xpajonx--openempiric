from pathlib import Path

from oem_knowledge.memory_ranking import classify_memory_type
from oem_knowledge.preflight.router import _load_memory_matches
from oem_knowledge.project_layout import ProjectLayout
from oem_knowledge.preflight.scoring import _detect_memory_type
from oem_knowledge.preflight.models import MemoryMetadata
from oem_knowledge.preflight.scoring import score_memory


def test_load_memory_matches_prefers_top_level_metadata(tmp_path):
    layout = ProjectLayout(Path(tmp_path) / ".oem")
    warnings = []
    results = _load_memory_matches(
        "alpha beta",
        layout,
        warnings,
        retriever=lambda _task, _limit: [
            {
                "id": "memory-1",
                "document": "Section: Alpha\n\nalpha beta details",
                "memory_type": "top-type",
                "scope": "top-scope",
                "timestamp": "top-time",
                "event_id": "top-event",
                "source_path": "top-source",
                "metadata": {
                    "memory_type": "nested-type",
                    "scope": "nested-scope",
                    "timestamp": "nested-time",
                    "event_id": "nested-event",
                    "source_path": "nested-source",
                },
            }
        ],
    )

    assert len(results) == 1
    match = results[0]
    assert match.memory_type == "top-type"
    assert match.scope == "top-scope"
    assert match.timestamp == "top-time"
    assert match.event_id == "top-event"
    assert match.source_path == "top-source"


def test_explicit_memory_type_weights_and_defaults():
    for kind, multiplier in {
        "preference": 2.5,
        "technical_handoff": 2.5,
        "workaround": 2.5,
        "debug_note": 2.0,
    }.items():
        memory = MemoryMetadata(
            "id", "alpha beta", None, "alpha beta", memory_type=kind
        )
        assert score_memory("alpha beta", memory).score == 2.0 * multiplier
    assert MemoryMetadata("id", "alpha beta", None).scope is None
    assert (
        score_memory(
            "alpha beta", MemoryMetadata("id", "Decision: alpha beta", None)
        ).score
        == 6.0
    )


def test_detect_memory_type_first_line_decision_still_works():
    assert classify_memory_type("Decision: open project alpha") == "decision"


def test_detect_memory_type_first_line_failure_still_works():
    assert classify_memory_type("Failure: do not run tests") == "failure"


def test_detect_memory_type_first_line_outcome_still_works():
    assert classify_memory_type("Outcome: project complete") == "outcome"


def test_detect_memory_type_markdown_bold_decision_bullet():
    assert classify_memory_type("- **Decision**: Essay_ID.md is open") == "decision"


def test_detect_memory_type_markdown_bold_failure_bullet():
    assert (
        classify_memory_type("* **Failure**: Do not modify Indonesian essays")
        == "failure"
    )


def test_detect_memory_type_markdown_bold_outcome_bullet():
    assert (
        classify_memory_type("- **Outcome**: Successful materialization") == "outcome"
    )


def test_detect_memory_type_learnings_section_decision():
    content = "## Learnings\n\n- Decision: Essay_ID.md is open."
    assert classify_memory_type(content) == "decision"


def test_detect_memory_type_learnings_section_failure():
    content = "## Learnings\n\n- Failure: Do not write."
    assert classify_memory_type(content) == "failure"


def test_detect_memory_type_learnings_section_outcome():
    content = "## Learnings\n\n- Outcome: Clean code."
    assert classify_memory_type(content) == "outcome"


def test_detect_memory_type_multiple_labels_prioritizes_failure_over_decision():
    content = (
        "- **Decision**: Use main branch.\n- **Failure**: Avoid using draft configs."
    )
    assert classify_memory_type(content) == "failure"


def test_detect_memory_type_ignores_decision_word_in_plain_prose():
    assert (
        classify_memory_type("The decision tree algorithm is implemented in this file.")
        == "observation"
    )


def test_detect_memory_type_ignores_markers_inside_code_fence():
    content = (
        "Some context\n```text\nDecision: this should be ignored\n```\nNormal text"
    )
    assert classify_memory_type(content) == "observation"


def test_preflight_scoring_uses_materialized_wiki_memory_type_detection():
    # Verify that preflight's internal _detect_memory_type routes to our classifier
    snippet = "- **Decision**: 2_Essay/expertise-debt/Essay_ID.md is the open project."
    assert _detect_memory_type("Some Title", snippet) == "decision"


def test_detect_memory_type_supports_indented_bold_bullets():
    content = "  - **Decision**: indent works\n    - **Failure**: nested failure"
    assert classify_memory_type(content) == "failure"


def test_detect_memory_type_ignores_markers_inside_language_code_fence():
    content = 'Outside\n```json\n{"Failure": "example"}\n```\nOutside'
    assert classify_memory_type(content) == "observation"


def test_detect_memory_type_handles_unclosed_code_fence_conservatively():
    content = "Outside\n```text\nDecision: unclosed\n"
    assert classify_memory_type(content) == "decision"


def test_real_concept008_style_learnings_chunk_prioritizes_failure():
    content = """## Learnings

- **Decision**: 2_Essay/expertise-debt/Essay_ID.md is the open project.
- **Failure**: For Indonesian essays, do not modify the file unless explicitly asked.
- **Observation**: The essay uses a reflective tone."""
    assert classify_memory_type(content) == "failure"


def test_technical_handoff_signals_preserved_when_decision_marker_present():
    content = """- **Decision**: Use local database.
Handoff: pass source_ids explicitly chat.ask workaround"""
    # The primary classification is decision
    assert classify_memory_type(content) == "decision"
