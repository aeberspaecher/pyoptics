#!/usr/bin/env python

"""Check that every notebook ends its text with a summary and a reference list.

Every notebook has a section whose heading contains "Summary" and a
``## References`` section with a bulleted list of at least two entries
(see notebook 506, measuring polishing errors, or notebook 511, Schlieren and
knife-edge). The notebooks of parts 0 to 5 also have a ``## Exercises`` section
with two to four questions and their solutions in a ``<details>`` block.
"""

import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
NOTEBOOKS = sorted((ROOT/"notebooks").glob("*.ipynb"))


def _markdown(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    return "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_references(path):
    md = _markdown(path)
    m = re.search(r"^## References[ \t]*\n(.*?)(?=^#|\Z)", md, re.M | re.S)
    assert m, "add a '## References' section with a bulleted list"
    assert len(re.findall(r"^[-*] \S", m.group(1), re.M)) >= 2, "list the references as bullets"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_summary(path):
    assert re.search(r"^##+ .*Summary", _markdown(path), re.M), "add a summary section"


@pytest.mark.parametrize("path", [p for p in NOTEBOOKS if p.name[0] in "012345"],
                         ids=lambda p: p.stem)
def test_exercises(path):
    """Every question has a solution, and the section closes its <details>."""
    m = re.search(r"^## Exercises[ \t]*\n(.*?)<summary>Solutions</summary>(.*?)</details>",
                  _markdown(path), re.M | re.S)
    assert m, "add an '## Exercises' section with solutions in a <details> block"
    questions, solutions = (re.findall(r"^(\d+)\. ", part, re.M) for part in m.groups())
    assert questions == solutions == [str(i + 1) for i in range(len(questions))]
    assert 2 <= len(questions) <= 4
