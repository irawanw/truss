#!/usr/bin/env python3
"""TRUSS structure check: enforces the measurable rules of docs/CODE.md, ratcheted.

What it measures per source file (C++/CUDA under src/ include/ tests/ tools/, Python under server/ tools/):
  fileLines   code file longer than the limit (500; src/kernels/ 800)
  fnLines     functions longer than FN_LINES (count of such functions)
  dupBlocks   6-line code windows that also appear elsewhere (copy-paste)
  envReads    getenv()/os.environ reads outside the one options file (one source of truth for every knob)
  familyNames a model-family name in engine/runtime/blocks/api/server (they must stay family-agnostic)
  history     history in comments: dates, "planner", step ids like I10b / E7 (history lives in git + TRACKER)
  naming      C++ function definitions not in snake_case
  undocumented  src/ file whose name appears in no docs/reference/*.md page

Ratchet: tools/structure_baseline.json holds today's counts. A count may only go down; a new file or a new
rule hit fails. `--update` lowers the baseline after a cleanup (never raises it); `--init` records everything
once. `--report` lists every file with its counts and long functions. Exit code is the verdict.

Safety: reads only text source files under 2 MB, never model files; stdlib only; runs in ~1 s.
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(ROOT, "tools", "structure_baseline.json")
CPP_ROOTS = ["src", "include", "tests", "tools"]
PY_ROOTS = ["server", "tools", "tests"]
CPP_EXT = (".cc", ".cu", ".h", ".cuh", ".cpp", ".hpp")
SKIP_DIRS = {"__pycache__", "third_party", "node_modules", ".git"}
FILE_LINES, KERNEL_FILE_LINES, FN_LINES, DUP_WINDOW = 500, 800, 120, 6
OPTION_FILES = {"src/engine/options.cc", "server/config.py"}  # the only places that read the environment
FAMILY_FREE = ("src/engine/", "src/runtime/", "src/blocks/", "src/api/", "server/")
FAMILIES = re.compile(r"\b(qwen4exp|lfm2moe|deepseek41|dense_hybrid|paw[-_]dense|ds41)\b", re.I)
HISTORY = re.compile(r"(\b(planner|executor)\b|\b20\d\d-\d\d-\d\d\b|\b1[0-2]-[0-3]\d\b|\b[IEW]\d{1,2}[a-z]?\b)")
MAX_BYTES = 2 << 20


def walk(roots, exts):
    out = []
    for r in roots:
        base = os.path.join(ROOT, r)
        for d, dirs, files in os.walk(base):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith("build")]
            for f in files:
                p = os.path.join(d, f)
                if f.endswith(exts) and os.path.getsize(p) < MAX_BYTES:
                    out.append(os.path.relpath(p, ROOT))
    return sorted(set(out))


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def comments(text, py):
    if py:
        return re.findall(r"#(.*)", text)
    return re.findall(r"//(.*)", text) + re.findall(r"/\*([\s\S]*?)\*/", text)


def code_lines(text, py):
    if not py:
        text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    out = []
    for ln in text.split("\n"):
        ln = re.sub(r"#.*$" if py else r"//.*$", "", ln)
        ln = re.sub(r"\s+", " ", ln).strip()
        if len(ln) > 3 and not re.match(r"^([{}()\[\];,]+|return;?|break;|else ?\{?|#include .*|import .*|from .* import .*)$", ln):
            out.append(ln)
    return out


DEF_CPP = re.compile(r"^[A-Za-z_][\w:<>,\s\*&~]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(const)?\s*(noexcept)?\s*(->[^{;]*)?\{\s*$")
CTRL = {"if", "for", "while", "switch", "catch", "return", "sizeof", "else", "do"}


NOT_FN = re.compile(r"^\s*(namespace|struct|class|enum|union|extern|typedef|using)\b|=\s*[^=]*$")


def _signature_name(lines, i):
    """Function name for a body opening at line i (Allman '{' alone, or '... ) {' K&R), else None."""
    cur = lines[i].rstrip()
    if cur.strip() == "{":
        k, sig = i - 1, []
        while k >= 0 and len(sig) < 8 and lines[k].strip() and not lines[k].rstrip().endswith((";", "}", "{")):
            sig.insert(0, lines[k].strip())
            k -= 1
        sig = " ".join(sig)
    else:
        sig = cur.strip()[:-1]
    if "(" not in sig or NOT_FN.search(sig.split("(")[0]):
        return None
    sig = re.sub(r"__\w+__\s*\([^()]*\)", "", sig)  # __launch_bounds__(..), __attribute__((..))
    m = re.search(r"([A-Za-z_~][\w:~]*)\s*\(", sig)
    name = m.group(1).split("::")[-1] if m else None
    return None if name is None or name in CTRL else name


def cpp_functions(text):
    """(name, lines) of function bodies opening at indent <= 4 (namespace or class level), K&R or Allman."""
    lines, fns, i = text.split("\n"), [], 0
    while i < len(lines):
        ln = lines[i]
        indent = len(ln) - len(ln.lstrip())
        opens = ln.strip() == "{" or (ln.rstrip().endswith(")  {") or re.search(r"\)\s*(const\s*)?(noexcept\s*)?(override\s*)?\{\s*$", ln))
        name = _signature_name(lines, i) if opens and indent <= 4 else None
        if name:
            depth, j = 0, i
            while j < len(lines):
                depth += lines[j].count("{") - lines[j].count("}")
                if depth <= 0:
                    break
                j += 1
            fns.append((name, j - i + 1))
            i = j + 1
            continue
        i += 1
    return fns


def py_functions(text):
    lines, fns = text.split("\n"), []
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s*)(async\s+)?def (\w+)", ln)
        if not m:
            continue
        ind, j = len(m.group(1)), i + 1
        while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > ind):
            j += 1
        fns.append((m.group(3), j - i))
    return fns


def measure(rel, docs_text):
    text, py = read(rel), rel.endswith(".py")
    v, long_fns = {}, []
    limit = KERNEL_FILE_LINES if rel.startswith("src/kernels/") else FILE_LINES
    n = text.count("\n") + 1
    if n > limit:
        v["fileLines"] = n
    fns = py_functions(text) if py else cpp_functions(text)
    long_fns = [(name, ln) for name, ln in fns if ln > FN_LINES]
    if long_fns:
        v["fnLines"] = len(long_fns)
    if rel not in OPTION_FILES:
        env = len(re.findall(r"\bgetenv\s*\(|os\.environ|os\.getenv", text))
        if env:
            v["envReads"] = env
    if rel.startswith(FAMILY_FREE):
        fam = len(FAMILIES.findall(re.sub(r"(#|//).*", "", text)))
        if fam:
            v["familyNames"] = fam
    hist = sum(1 for c in comments(text, py) for _ in HISTORY.finditer(c))
    if hist:
        v["history"] = hist
    if not py:
        bad = [name for name, _ in fns if re.search(r"[a-z][A-Z]", name) and not name.lstrip("~")[0].isupper()]
        if bad:
            v["naming"] = len(bad)
    if rel.startswith("src/") and os.path.basename(rel) not in docs_text:
        v["undocumented"] = 1
    return v, long_fns


def duplicate_blocks(files):
    seen, per = {}, {}
    for f in files:
        ls = code_lines(read(f), f.endswith(".py"))
        wins = ["\n".join(ls[i:i + DUP_WINDOW]) for i in range(len(ls) - DUP_WINDOW + 1)]
        per[f] = wins
        for w in set(wins):
            seen[w] = seen.get(w, 0) + 1
    return {f: n for f, wins in per.items() if (n := sum(1 for w in wins if seen[w] > 1))}


def main(argv):
    files = sorted(set(walk(CPP_ROOTS, CPP_EXT) + walk(PY_ROOTS, (".py",))))
    files = [f for f in files if f != "tools/structure_check.py"]
    ref = os.path.join(ROOT, "docs", "reference")
    docs_text = "".join(read(os.path.relpath(os.path.join(ref, p), ROOT)) for p in os.listdir(ref) if p.endswith(".md")) if os.path.isdir(ref) else ""
    now, detail = {}, {}
    for f in files:
        v, long_fns = measure(f, docs_text)
        if v:
            now[f] = v
        detail[f] = long_fns
    for f, n in duplicate_blocks([f for f in files if not f.startswith("tests/")]).items():
        now.setdefault(f, {})["dupBlocks"] = n
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    errors = [f"{f}: NEW {k} {n}" if base.get(f, {}).get(k) is None else f"{f}: {k} grew {base[f][k]} -> {n}"
              for f, v in now.items() for k, n in v.items()
              if base.get(f, {}).get(k) is None or n > base[f][k]]
    if "--report" in argv:
        for f, v in sorted(now.items(), key=lambda kv: -kv[1].get("fileLines", 0)):
            print(f, json.dumps(v), " ".join(f"{a}:{b}" for a, b in detail[f]))
        tot = {}
        for v in now.values():
            for k, n in v.items():
                tot[k] = tot.get(k, 0) + n
        print(f"{len(now)} files with findings; totals {json.dumps(tot)}")
    if "--update" in argv or "--init" in argv:
        init = "--init" in argv
        nxt = {}
        for f, v in now.items():
            kept = {k: (n if init else min(n, base[f][k])) for k, n in v.items() if init or base.get(f, {}).get(k) is not None}
            if kept:
                nxt[f] = kept
        with open(BASELINE, "w") as fh:
            json.dump(nxt, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print(f"baseline: {len(nxt)} files grandfathered (counts may only shrink)")
        return 0
    if errors:
        print(f"structure_check: {len(errors)} violation(s) (rules: docs/CODE.md 'Structure check')", file=sys.stderr)
        for e in errors[:40]:
            print("  " + e, file=sys.stderr)
        if len(errors) > 40:
            print(f"  ... {len(errors) - 40} more (--report lists all)", file=sys.stderr)
        return 1
    if "--report" not in argv:
        print(f"structure_check: ok ({len(base)} files grandfathered, must shrink)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
