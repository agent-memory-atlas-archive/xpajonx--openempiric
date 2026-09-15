from pathlib import Path
import re


PLUGIN = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "oem_knowledge"
    / "plugins"
    / "openempiric.ts"
)


def _context_callback_source() -> str:
    source = PLUGIN.read_text(encoding="utf-8")
    match = re.search(
        r"const contextCallback = async \(event: any\) => \{(.*?)\n      \}\n      await register",
        source,
        re.DOTALL,
    )
    assert match, "context callback was not found"
    return match.group(1)


def test_plugin_exports_an_opencode2_definition():
    source = PLUGIN.read_text(encoding="utf-8")

    assert 'id: "openempiric"' in source
    assert "async setup(ctx: any)" in source
    assert "export default definition" in source
    assert "export const OpenempiricPlugin" not in source


def test_plugin_registers_v2_hook_domains():
    source = PLUGIN.read_text(encoding="utf-8")

    assert 'ctx?.session, "prompt"' in source
    assert 'ctx?.session, "context"' in source
    assert 'ctx?.tool, "execute.after"' in source


def test_context_push_emits_valid_opencode2_text_part():
    callback = _context_callback_source()

    assert 'event.system.push({ type: "text", text: assembled })' in callback
    assert "event.system.push({ text: assembled })" not in callback
    assert 'type: "text", text: assembled' in callback
    assert 'event.system.push({ type: "text", text: assembled, ' not in callback


def test_context_callback_retains_fail_open_guards():
    callback = _context_callback_source()

    assert "if (!event || !Array.isArray(event.system)) return" in callback
    assert "if (!root) return" in callback
    assert "} catch { /* fail open */ }" in callback
