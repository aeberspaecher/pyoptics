#!/usr/bin/env python

"""The version: one place (pyoptics.__version__), read by pyproject.toml,
and a section of the changelog for it."""

import re
from pathlib import Path

import pyoptics

ROOT = Path(__file__).resolve().parents[1]


def test_version_has_a_changelog_section():
    assert re.fullmatch(r"\d+\.\d+\.\d+", pyoptics.__version__)
    text = (ROOT/"CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(r"^## {} \(\d{{4}}-\d{{2}}-\d{{2}}\)$".format(re.escape(pyoptics.__version__)),
                     text, re.M)


def test_pyproject_reads_the_version():
    text = (ROOT/"pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in text
    assert 'version = { attr = "pyoptics.__version__" }' in text
