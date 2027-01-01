"""Check the docstrings of the package with numpydoc (rules in pyproject.toml).

Modules on the list `docs/docstring_todo.txt` still have gaps, which are
counted but do not fail. Every other module must be clean, so that the list
can only get shorter. Two kinds of findings are dropped: functions inside
functions, and methods without a docstring that override a documented method
of a base class in the same module (the documentation shows the inherited
text).

    python scripts/check_docstrings.py            # exit code 1 on findings
    python scripts/check_docstrings.py --update   # write the list anew
"""

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TODO = ROOT/"docs"/"docstring_todo.txt"


def exempt_lines(path):
    """Lines of definitions that need no docstring of their own."""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    lines = set()
    for f in ast.walk(tree):
        if isinstance(f, functions):
            for g in ast.walk(f):
                if g is not f and isinstance(g, functions + (ast.ClassDef,)):
                    lines.add(g.lineno)

    classes = {c.name: c for c in ast.walk(tree) if isinstance(c, ast.ClassDef)}

    def inherited(c, name):
        for b in c.bases:
            base = classes.get(getattr(b, "id", None))
            if base is None:
                continue
            for f in base.body:
                if isinstance(f, functions) and f.name == name and ast.get_docstring(f):
                    return True
            if inherited(base, name):
                return True
        return False

    for c in classes.values():
        for f in c.body:
            if isinstance(f, functions) and not ast.get_docstring(f) and inherited(c, f.name):
                lines.update((f.lineno, *(d.lineno for d in f.decorator_list)))

    return lines


def findings():
    """{module path: [findings]} of all modules, the parts of the packages included."""

    files = subprocess.run(["git", "ls-files", "pyoptics/*.py"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.split()
    files = [f for f in files if not f.endswith("_numba.py")]  # the compiled kernels are private
    out = subprocess.run([sys.executable, "-W", "ignore", "-m", "numpydoc", "lint", *files], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    found = {f: [] for f in files}
    exempt = {}
    for line in out.splitlines():
        m = re.match(r"(.*?\.py):(\d+): (\w+) ", line)
        if not m:
            continue
        name, number, rule = m.group(1), int(m.group(2)), m.group(3)
        if rule == "GL08":
            if name not in exempt:
                exempt[name] = exempt_lines(ROOT/name)
            if number in exempt[name]:
                continue
        found[name].append(line)

    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--update", action="store_true", help="write docs/docstring_todo.txt anew")
    args = parser.parse_args()

    found = findings()
    if not any(found.values()):
        sys.exit("no output from numpydoc, is it installed?")
    if args.update:
        TODO.write_text("".join(f + "\n" for f, lines in found.items() if lines), encoding="utf-8")
    todo = set(TODO.read_text(encoding="utf-8").split())
    new = [line for f, lines in found.items() if f not in todo for line in lines]
    clean = sorted(f for f in todo if not found.get(f))
    print("{} modules without findings, {} on the list with {} findings".format(
        len(found) - len(todo), len(todo), sum(len(found.get(f, [])) for f in todo)))
    if clean:
        print("clean now, take them off docs/docstring_todo.txt:", ", ".join(clean))
    if new:
        print("\n".join(new))
    sys.exit(1 if new else 0)


if __name__ == "__main__":
    main()
