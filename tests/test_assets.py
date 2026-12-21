"""Checks that work before downloading any models."""

import json
from pathlib import Path
from scripts.prepare import MANIFEST, source

ROOT = Path(__file__).resolve().parents[1]


def test_public_inputs_are_pinned():
    for group, items in MANIFEST.items():
        for name, digest in items.items():
            assert ".." not in Path(name).parts and not Path(name).is_absolute()
            assert len(digest) == 64 and int(digest, 16) > 0
            if group != "checkpoints" and not name.startswith("vendor/mjlab_g1/"):
                url = source(name)
                assert url.startswith("https://") and "/main/" not in url


def test_examples_and_contact_text():
    hints = json.loads((ROOT / "prompts/locoman/contact.json").read_text())
    assert set(hints) == {"lid", "kick", "cart", "drawer", "pick"}
    for k, hint in hints.items():
        assert isinstance(hint, str) and 0 < len(hint) <= 1600
        lib = json.loads((ROOT / "plans/locoman" / (k + ".json")).read_text())
        actions = json.loads((ROOT / "examples/locoman" / (k + ".json")).read_text())["actions"]
        assert lib["task"] == k and len(actions) == len(set(actions)) > 0
        assert set(actions) <= lib["actions"].keys()
