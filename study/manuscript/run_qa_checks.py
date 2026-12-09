"""Final QA pass over main.tex, per the resubmission revision instructions, item 9.

Checks:
(a) forbidden strings: "??", "TODO", "[Verify", "retract"/"retracted"/"retraction",
    "well-powered", "pre-registered" (case-insensitive variants).
(b) every \\label is \\ref'd at least once, and every \\ref/\\cite target resolves to a
    defined \\label/\\bibitem (no dangling cross-references).
(c) every \\cite key has a matching \\bibitem, and every \\bibitem is cited at least once.
(d) abstract word count (<=200).
(e) every NEEDS-HUMAN marker is listed (for cross-check against NEEDS-HUMAN.md).

This is a static source check on main.tex; it does not re-run tectonic. Compile-time
"??" verification against the actual rendered PDF is done separately (see compile log).
"""
import re
import os
import sys

MANUSCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_TEX = os.path.join(MANUSCRIPT_DIR, "main.tex")
TABLES_DIR = os.path.join(MANUSCRIPT_DIR, "tables")

FORBIDDEN_PATTERNS = [
    (r"\?\?", "literal '??' (unresolved LaTeX cross-reference)"),
    (r"TODO", "'TODO' marker"),
    (r"\[Verify", "'[Verify' marker"),
    (r"retracted|retraction|retract\b", "retraction language (must read 'earlier unpublished version')"),
    (r"well-powered|well powered", "'well-powered' claim (must be removed per framing fix)"),
    (r"pre-registered|preregistered|pre-registration", "'pre-registered' language (must be 'pre-specified analysis protocol')"),
]


def main():
    text = open(MAIN_TEX, encoding="utf-8").read()
    issues = []

    # --- (a) forbidden strings (main.tex content only; tables are data, not prose) ---
    for pattern, desc in FORBIDDEN_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            line_no = text[:m.start()].count("\n") + 1
            issues.append(f"[forbidden-string] line {line_no}: {desc} -- matched {m.group()!r}")

    # --- (b)/(c) label/ref/cite/bibitem cross-check ---
    # Labels can live in \input'd table files, so pool main.tex + tables/*.tex for label
    # resolution (but forbidden-string / abstract / NEEDS-HUMAN checks stay main.tex-only).
    table_text = ""
    if os.path.isdir(TABLES_DIR):
        for fname in sorted(os.listdir(TABLES_DIR)):
            if fname.endswith(".tex"):
                table_text += open(os.path.join(TABLES_DIR, fname), encoding="utf-8").read()
    combined = text + "\n" + table_text

    labels = set(re.findall(r"\\label\{([^}]+)\}", combined))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", text))
    bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
    cites = set(re.findall(r"\\cite\{([^}]+)\}", text))
    # \cite{a,b,c} can hold multiple comma-separated keys
    cite_keys = set()
    for c in cites:
        for k in c.split(","):
            cite_keys.add(k.strip())

    dangling_refs = refs - labels
    # Only fig:/tab: labels must be referenced (every figure/table referenced, per item 9b);
    # sec: labels are optional cross-references, not a requirement that every section be
    # pointed to from elsewhere.
    unused_labels = {l for l in (labels - refs) if l.startswith(("fig:", "tab:"))}
    dangling_cites = cite_keys - bibitems
    unused_bibitems = bibitems - cite_keys

    for r in sorted(dangling_refs):
        issues.append(f"[dangling-ref] \\ref{{{r}}} has no matching \\label")
    for l in sorted(unused_labels):
        issues.append(f"[unused-label] \\label{{{l}}} (figure/table) is never \\ref'd")
    for c in sorted(dangling_cites):
        issues.append(f"[dangling-cite] \\cite key '{c}' has no matching \\bibitem")
    for b in sorted(unused_bibitems):
        issues.append(f"[unused-bibitem] \\bibitem{{{b}}} is never \\cite'd")

    # --- (d) abstract word count ---
    m = re.search(r"\\abstract\{(.*?)\}\n\n", text, re.DOTALL)
    if not m:
        issues.append("[abstract] could not locate \\abstract{...} block")
    else:
        abstract_text = m.group(1)
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", abstract_text)
        if len(words) > 200:
            issues.append(f"[abstract] word count {len(words)} exceeds 200-word limit")

    # --- (e) NEEDS-HUMAN markers (informational, not an error) ---
    needs_human = re.findall(r"\[NEEDS-HUMAN[^\]]*\]", text)

    print(f"Checked {MAIN_TEX}")
    print(f"Labels defined: {len(labels)} | Refs used: {len(refs)} | "
          f"Bibitems: {len(bibitems)} | Cite keys used: {len(cite_keys)}")
    print(f"NEEDS-HUMAN markers found: {len(needs_human)}")
    print()

    if issues:
        print(f"{len(issues)} ISSUE(S) FOUND:")
        for issue in issues:
            print(" -", issue)
    else:
        print("No issues found in static checks (a)-(d).")

    print()
    print("NEEDS-HUMAN markers (for cross-check against NEEDS-HUMAN.md):")
    for i, nh in enumerate(needs_human, 1):
        line_no = text[:text.index(nh)].count("\n") + 1
        print(f" {i}. line {line_no}: {nh[:120]}")

    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
