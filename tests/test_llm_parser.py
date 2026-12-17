"""The answer parser of scripts/run_llm.py (no model needed)."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "run_llm", Path(__file__).parents[1] / "scripts" / "run_llm.py")
run_llm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_llm)


@pytest.mark.parametrize("text,label", [
    ("related\nThe post mentions chasing losses.", "related"),
    ("Unrelated\nNo mention of the item.", "unrelated"),
    ('...money."  Answer:  1. related 2. The post describes...', "related"),
    ('...pop!"  Answer:  1. unrelated 2. The post does not...', "unrelated"),
    ("**Unrelated.** The user talks about sports.", "unrelated"),
    ("I cannot determine this.", "unclear"),
])
def test_parse_label(text, label):
    assert run_llm.parse_label(text) == label
