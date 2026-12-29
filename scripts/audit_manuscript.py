#!/usr/bin/env python3
"""Automated quality-gate auditor for VeriDelta PVLDB Vol. 20 manuscript."""
import re
import sys
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent.parent
    paper = root / "paper"
    tex_files = [paper / "main.tex"] + sorted((paper / "sections").glob("*.tex"))
    bib_text = (paper / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)", bib_text))

    errors = []
    warnings = []
    cited = set()

    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        # 1. Pending markers
        for m in re.finditer(r"\\PENDING\{([^}]*)\}", txt):
            errors.append(f"{tf.name}: unresolved \\PENDING{{{m.group(1)}}}")
        # 2. Em-dashes in prose (skip comments & tex separator lines)
        for lineno, line in enumerate(txt.splitlines(), 1):
            stripped = re.sub(r"(?<!\\)%.*$", "", line)
            if "---" in stripped or "—" in stripped or "\\textemdash" in stripped:
                errors.append(f"{tf.name}:{lineno}: em-dash found: {stripped.strip()[:90]}")
            # 3. Question headings
            hm = re.search(r"\\(section|subsection|subsubsection|paragraph)\*?\{([^}]+)\}", stripped)
            if hm and "?" in hm.group(2):
                errors.append(f"{tf.name}:{lineno}: question-style heading: {hm.group(2)}")
            # 4. Collect citations
            for cm in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", stripped):
                for k in cm.group(1).split(","):
                    cited.add(k.strip())
            # 5. Soft AI cliches / defensive hedges
            for pat in [r"\bdelve\b", r"\bgroundbreaking\b", r"\brevolutionary\b", r"\bseamlessly\b",
                        r"\bcannot ensure\b", r"\bdoes not prove\b", r"\bmerely mitigates\b"]:
                if re.search(pat, stripped, re.IGNORECASE):
                    warnings.append(f"{tf.name}:{lineno}: style/hedge flag ({pat}): {stripped.strip()[:90]}")

    missing_cites = sorted(k for k in cited if k and k not in bib_keys)
    for k in missing_cites:
        errors.append(f"references.bib: missing cited key '{k}'")
    unused_cites = sorted(k for k in bib_keys if k and k not in cited)
    for k in unused_cites:
        warnings.append(f"references.bib: unused entry '{k}'")

    # 6. Check LaTeX log if compiled
    log_path = paper / "main.log"
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        for line in log_txt.splitlines():
            if "Overfull \\hbox" in line:
                warnings.append(f"main.log: {line.strip()}")
            if "LaTeX Warning:" in line and "Reference" in line or "undefined" in line.lower():
                if "undefined" in line.lower():
                    errors.append(f"main.log: {line.strip()}")

    blg_path = paper / "main.blg"
    if blg_path.exists():
        blg_txt = blg_path.read_text(encoding="utf-8", errors="ignore")
        for line in blg_txt.splitlines():
            if "Warning--" in line:
                warnings.append(f"main.blg: {line.strip()}")

    print(f"Audit complete | cited={len(cited)} | bib_keys={len(bib_keys)} | errors={len(errors)} | warnings={len(warnings)}")
    for e in errors:
        print("ERROR:", e)
    for w in warnings:
        print("WARN: ", w)
    sys.exit(1 if errors else 0)

if __name__ == "__main__":
    main()
