from __future__ import annotations

import json

from oem_knowledge.util import _strip_jsonc_comments


def test_strip_jsonc_comments_accepts_comments_and_trailing_commas():
    source = """
    {
      // Keep comments outside the parsed value.
      "url": "https://example.test/a//b",
      "literal": "comma,}",
      "items": [1, 2,],
    }
    """

    parsed = json.loads(_strip_jsonc_comments(source))

    assert parsed == {
        "url": "https://example.test/a//b",
        "literal": "comma,}",
        "items": [1, 2],
    }
