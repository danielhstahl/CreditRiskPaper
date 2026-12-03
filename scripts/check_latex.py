"""Structural checks on the LaTeX sources, runnable without a TeX installation.

The point of this script is that a reviewer-style defect (a reference to a label
that does not exist, an unbalanced environment, a hard-coded equation number
that survives a renumbering) fails a build even on a machine without TeXLive.

Usage
-----
    python3 scripts/check_latex.py [--root main.tex] [--dir .] [--quiet]

Exit status is 0 when only warnings were found, 1 when there is at least one
error.  ``--strict`` turns warnings into errors.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

TEX_GLOB = re.compile(r"\\(?:input|include)\{([^}]+)\}")
BEGIN = re.compile(r"\\begin\{([^}]+)\}")
END = re.compile(r"\\end\{([^}]+)\}")
LABEL = re.compile(r"\\label\{([^}]+)\}")
REF = re.compile(r"\\(?:ref|eqref|pageref)\{([^}]+)\}")
CITE = re.compile(r"\\cite[a-zA-Z]*\{([^}]+)\}")
BIBITEM = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}")
HARD_EQNUM = re.compile(r"(?<![a-zA-Z\\])\((?:[1-9]\d?)\)\s*(?:is|are|reads|gives|becomes|in)\b")
GRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def strip_comments(text: str) -> str:
    """Drop ``%`` comments (keeping escaped ``\\%``)."""
    out = []
    for line in text.split("\n"):
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            i += 1
        out.append(line[:i])
    return "\n".join(out)


def read(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return strip_comments(fh.read())


def expand(root: str, seen=None):
    """The root file plus everything it ``\\input``s or ``\\include``s."""
    seen = seen if seen is not None else []
    base = os.path.dirname(os.path.abspath(root))
    text = read(root)
    seen.append((os.path.abspath(root), text))
    for m in TEX_GLOB.finditer(text):
        name = m.group(1)
        for cand in (name, name + ".tex"):
            p = os.path.join(base, cand)
            if os.path.exists(p) and os.path.abspath(p) not in [s[0] for s in seen]:
                expand(p, seen)
                break
    return seen


def check(root, extra=()):
    """Return ``(errors, warnings)`` as lists of strings."""
    errors, warnings = [], []
    files = expand(root)
    for path, text in files:
        name = os.path.basename(path)
        # --- environments (single interleaved pass, so nesting is detected)
        stack = []
        ENV = re.compile(r"\\(begin|end)\{([^}]+)\}")
        for m in ENV.finditer(text):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, text[:m.start()].count("\n") + 1))
            else:
                line = text[:m.start()].count("\n") + 1
                if not stack:
                    errors.append(f"{name}: " + "\\end{%s} without "
                                  "\\begin (line %d)" % (env, line))
                elif stack[-1][0] != env:
                    errors.append(f"{name}: " + "\\end{%s} (line %d) closes "
                                  "\\begin{%s} opened at line %d"
                                  % (env, line, stack[-1][0], stack[-1][1]))
                    names = [e for e, _ in stack]
                    if env in names:
                        while stack and stack.pop()[0] != env:
                            pass
                else:
                    stack.pop()
        if stack:
            errors.append(f"{name}: unclosed environments "
                          + ", ".join(f"{e} (line {ln})" for e, ln in stack))
        # --- braces
        n_open = len(re.findall(r"(?<!\\)\{", text))
        n_close = len(re.findall(r"(?<!\\)\}", text))
        if n_open != n_close:
            warnings.append(f"{name}: {n_open} '{{' vs {n_close} '}}'")
        # --- non-ascii
        bad = {c for c in text if ord(c) < 32 and c not in "\t\n\r"}
        if bad:
            warnings.append(f"{name}: control characters "
                            + " ".join(f"U+{ord(c):04X}" for c in bad))
        # --- hard-coded equation references
        for m in HARD_EQNUM.finditer(text):
            warnings.append(f"{name}: possible hard-coded equation number "
                            f"'{m.group(0).strip()}' (use \\eqref)")

    all_text = "\n".join(t for _, t in files)
    for path in extra:
        if os.path.exists(path):
            all_text += "\n" + read(path)
    labels = set(LABEL.findall(all_text))
    for path, text in files + [(p, read(p)) for p in extra if os.path.exists(p)]:
        name = os.path.basename(path)
        for m in REF.finditer(text):
            if m.group(1) not in labels:
                errors.append(f"{name}: reference to unknown label "
                              f"'{m.group(1)}'")
    cited = set()
    for m in CITE.finditer(all_text):
        cited |= {k.strip() for k in m.group(1).split(",")}
    # The paper uses author-date text rather than \cite macros (journal style),
    # so a bibitem also counts as used when its year and first author surname
    # appear literally in the running text.
    for path, text in files + [(p, read(p)) for p in extra if os.path.exists(p)]:
        for m in BIBITEM.finditer(text):
            key = m.group(1)
            entry = text[m.end():m.end() + 400]
            years = re.findall(r"\b(19|20)\d{2}\b", entry)
            year = re.search(r"\b((?:19|20)\d{2})\b", entry)
            surname = re.search(r"\b([A-Z][A-Za-z'\-]{2,})", entry)
            if key in cited:
                continue
            if year and surname and year.group(1) in all_text \
                    and surname.group(1) in all_text:
                continue
            warnings.append(f"{os.path.basename(path)}: bibitem '{key}' is "
                            + "neither \\cite-ed nor mentioned by author and year")
    # --- referenced files on disk
    for path, text in files:
        name = os.path.basename(path)
        for m in GRAPHICS.finditer(text):
            base = os.path.dirname(os.path.abspath(path))
            cand = [os.path.join(base, m.group(1) + e) for e in
                    ("", ".eps", ".pdf", ".png", ".ps")]
            if not any(os.path.exists(c) for c in cand):
                errors.append(f"{name}: graphics file not found: {m.group(1)}")
        for m in TEX_GLOB.finditer(text):
            base = os.path.dirname(os.path.abspath(path))
            if not any(os.path.exists(os.path.join(base, m.group(1) + e))
                       for e in ("", ".tex")):
                errors.append(f"{name}: \\input{{{m.group(1)}}} not found")
    if "\\end{document}" not in all_text:
        errors.append(f"{os.path.basename(root)}: no \\end{{document}}")
    return errors, warnings


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="main.tex")
    ap.add_argument("--extra", default="Appendix.tex",
                    help="comma separated files to check alongside the root")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--strict", action="store_true", help="warnings are errors")
    a = ap.parse_args(argv)
    errors, warnings = check(a.root, [p for p in a.extra.split(",") if p])
    if not a.quiet:
        for e in errors:
            print("ERROR  ", e)
        for w in warnings:
            print("warning", w)
        print(f"{len(errors)} error(s), {len(warnings)} warning(s)")
    if errors or (a.strict and warnings):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
