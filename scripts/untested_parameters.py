#!/usr/bin/env python

"""List the optional parameters of public functions that no test sets.

A parameter that every test leaves at its default can be wrong unnoticed
(the beta3 term of `fibrecomm.gaussian_width()` was). The script compares
the signatures of the module level functions in `pyoptics/` with the calls
in `test/`, by function name and without running anything, so it is a hint
where to look, not a coverage measure: functions of the same name in two
modules count as one, and parameters passed through ``**kwargs`` or by
another function of the package are not seen.

Usage: python scripts/untested_parameters.py [module ...]

e.g. ``python scripts/untested_parameters.py fibrecomm nonlinear``; without
arguments all modules.
"""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANY = 10**6

#: appearance and numerics that a test rarely needs to set
IGNORED = {"ax", "axes", "color", "colors", "cmap", "figsize", "label", "labels", "lw", "title", "chunk"}


def calls_in_tests():
    """{function name: (keywords used, largest number of positional arguments)}."""

    calls = {}
    for path in sorted((ROOT/"test").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            keywords, positional = calls.get(name, (set(), 0))
            starred = any(isinstance(a, ast.Starred) for a in node.args)
            calls[name] = (keywords | {k.arg for k in node.keywords},
                           max(positional, MANY if starred else len(node.args)))
    return calls


def optional_parameters(function):
    """[(position, name)] of the parameters with a default (keyword only
    ones at the position MANY)."""

    a = function.args
    positional = a.posonlyargs + a.args
    first = len(positional) - len(a.defaults)
    return ([(i, p.arg) for i, p in enumerate(positional) if i >= first]
            + [(MANY, p.arg) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None])


def untested(modules=()):
    """Yield (module, function, called in a test, [parameters])."""

    calls = calls_in_tests()
    for path in sorted((ROOT/"pyoptics").rglob("*.py")):
        module = ".".join(path.relative_to(ROOT/"pyoptics").with_suffix("").parts)
        if modules and module not in modules:
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            keywords, positional = calls.get(node.name, (set(), 0))
            if None in keywords:            # a call with **kwargs: unknown
                continue
            names = [name for i, name in optional_parameters(node)
                     if i >= positional and name not in keywords and name not in IGNORED]
            if names:
                yield module, node.name, node.name in calls, names


def main():
    total = 0
    for module, function, called, names in untested(sys.argv[1:]):
        total += len(names)
        print("{}.{}{}: {}".format(module, function, "" if called else " (not called in a test)",
                                   ", ".join(names)))
    print("{} optional parameters are not set by any test.".format(total))


if __name__ == "__main__":
    main()
