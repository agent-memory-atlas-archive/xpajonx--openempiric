from pathlib import Path

import pytest

from oem_knowledge.runtime.config import cleanup_transient_paths, derive_transient_paths


def test_paths_are_keyed_and_safe(tmp_path):
    base = tmp_path / "context.json"
    instructions = tmp_path / "instructions.md"
    a, ai = derive_transient_paths(
        tmp_path / "a",
        "../very-long-id",
        context_base=base,
        instructions_base=instructions,
    )
    b, bi = derive_transient_paths(
        tmp_path / "b",
        "../very-long-id",
        context_base=base,
        instructions_base=instructions,
    )
    assert a != b and ai != bi
    assert a.parent == tmp_path and ai.parent == tmp_path


def test_whitespace_session_id_uses_legacy_paths(tmp_path):
    base = tmp_path / "context.json"
    instructions = tmp_path / "instructions.md"
    assert derive_transient_paths(
        tmp_path, " \t\n ", context_base=base, instructions_base=instructions
    ) == (base, instructions)
    assert derive_transient_paths(
        tmp_path, " session ", context_base=base, instructions_base=instructions
    ) == derive_transient_paths(
        tmp_path, "session", context_base=base, instructions_base=instructions
    )


def test_symlink_project_aliases_derive_identical_paths(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    alias = tmp_path / "project-alias"
    try:
        alias.symlink_to(project, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("symlink creation is unsupported")

    base = tmp_path / "context.json"
    instructions = tmp_path / "instructions.md"
    assert derive_transient_paths(
        project, "session", context_base=base, instructions_base=instructions
    ) == derive_transient_paths(
        alias, "session", context_base=base, instructions_base=instructions
    )


def test_long_traversal_session_id_stays_in_base_directory(tmp_path):
    base = tmp_path / "context.json"
    instructions = tmp_path / "instructions.md"
    session_id = "../" * 2000 + "session"
    context_path, instructions_path = derive_transient_paths(
        tmp_path, session_id, context_base=base, instructions_base=instructions
    )

    for path in (context_path, instructions_path):
        assert path.parent == tmp_path
        assert "/" not in path.name
        assert "\\" not in path.name
        assert ".." not in path.name


def test_cleanup_is_allowlisted_and_preserves_other_session(tmp_path):
    base = tmp_path / "context.json"
    inst = tmp_path / "instructions.md"
    a, ai = derive_transient_paths(
        tmp_path, "a", context_base=base, instructions_base=inst
    )
    b, bi = derive_transient_paths(
        tmp_path, "b", context_base=base, instructions_base=inst
    )
    outside = tmp_path / "outside"
    for path in (a, ai, b, bi, outside):
        path.write_text("sentinel")
    cleanup_transient_paths(
        tmp_path, "a", a, ai, context_base=base, instructions_base=inst
    )
    assert not a.exists() and not ai.exists()
    assert b.exists() and bi.exists() and outside.read_text() == "sentinel"


def test_cleanup_rejects_arbitrary_stored_path_and_cleans_derived_path(tmp_path):
    base = tmp_path / "context.json"
    inst = tmp_path / "instructions.md"
    context_path, instructions_path = derive_transient_paths(
        tmp_path, "session", context_base=base, instructions_base=inst
    )
    malicious = tmp_path / "arbitrary-stored-path"
    context_path.write_text("legitimate")
    instructions_path.write_text("legitimate")
    malicious.write_text("do not delete")

    cleanup_transient_paths(
        tmp_path,
        "session",
        context_path,
        malicious,
        context_base=base,
        instructions_base=inst,
    )

    assert malicious.read_text() == "do not delete"
    assert not context_path.exists()
    assert instructions_path.exists()


def test_legacy_cleanup(tmp_path):
    base = tmp_path / "context.json"
    inst = tmp_path / "instructions.md"
    base.write_text("x")
    inst.write_text("x")
    cleanup_transient_paths(
        None, None, base, inst, context_base=base, instructions_base=inst
    )
    assert not base.exists() and not inst.exists()
