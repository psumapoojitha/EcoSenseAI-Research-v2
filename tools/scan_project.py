#!/usr/bin/env python3
"""
scan_project.py - builds a compact text report of an entire project folder.

Usage (run from anywhere):
    python scan_project.py "path/to/your/project"
    python scan_project.py .                      # current folder

Output: folder  project_report/  with  report_part_01.txt, 02, ...
Send those files (they are small, text only). Nothing is modified or copied.

Options:
    --max-text-kb 30      max KB of content shown per non-python text file
    --part-kb 400         max KB per report part file
"""
import os, sys, ast, json, hashlib, argparse, collections
from datetime import datetime

SKIP_DIRS = {".git", "venv", ".venv", "env", "node_modules", "__pycache__",
             ".idea", ".vscode", ".ipynb_checkpoints", "project_report"}
TEXT_EXT = {".txt", ".md", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
            ".html", ".htm", ".css", ".js", ".sh", ".bat", ".sql", ".log",
            ".rst", ".env", ".gitignore", ".xml"}
GITHUB_WARN = 50 * 1024 * 1024
GITHUB_LIMIT = 100 * 1024 * 1024


def human(n):
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"


def read_text(path, limit=None):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read(limit) if limit else f.read()
    except Exception as e:
        return f"(could not read: {e})"


def analyze_py(src):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"  (syntax error, cannot analyse: {e})\n"
    imports, paths = set(), set()
    stdlib = getattr(sys, "stdlib_module_names", set())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if len(v) < 200 and any(v.lower().endswith(x) for x in (
                    ".h5", ".keras", ".pt", ".pth", ".pkl", ".npy", ".npz", ".csv",
                    ".wav", ".mp3", ".png", ".jpg", ".json", ".onnx", ".tflite", ".txt")):
                paths.add(v)
            elif len(v) < 200 and ("/" in v or "\\" in v) and " " not in v.strip() and len(v) > 3:
                paths.add(v)
    out = []
    doc = ast.get_docstring(tree)
    if doc:
        out.append("  docstring: " + doc.strip().splitlines()[0][:200])
    third = sorted(i for i in imports if i not in stdlib)
    out.append("  third-party imports: " + (", ".join(third) or "-"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            meths = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
            out.append(f"  class {node.name}({', '.join(bases)}): methods={meths}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(f"  def {node.name}({', '.join(a.arg for a in node.args.args)})")
    if paths:
        out.append("  referenced paths/files: " + "; ".join(sorted(paths)[:40]))
    return "\n".join(out) + "\n", third


def describe_csv(path, limit_rows=3):
    try:
        n = 0
        head = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if n <= limit_rows:
                    head.append(line.rstrip()[:300])
                n += 1
        return f"rows={n}\n" + "\n".join("    " + h for h in head)
    except Exception as e:
        return f"(error {e})"


def describe_ipynb(path):
    try:
        nb = json.loads(read_text(path))
        parts = []
        for i, c in enumerate(nb.get("cells", [])):
            src = "".join(c.get("source", []))
            parts.append(f"--- cell {i} [{c.get('cell_type')}] ---\n{src}")
        return "\n".join(parts)
    except Exception as e:
        return f"(could not parse notebook: {e})"


def build_tree(root, out):
    out.append("=" * 70 + "\nFOLDER TREE\n" + "=" * 70)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        ind = "  " * depth
        out.append(f"{ind}[{'ROOT' if rel == '.' else os.path.basename(dirpath)}/]")
        groups = collections.defaultdict(list)
        for fn in sorted(filenames):
            groups[os.path.splitext(fn)[1].lower()].append(fn)
        for ext, files in groups.items():
            if len(files) > 15:
                total = sum(os.path.getsize(os.path.join(dirpath, f)) for f in files)
                for f in files[:3]:
                    out.append(f"{ind}  {f}  ({human(os.path.getsize(os.path.join(dirpath, f)))})")
                out.append(f"{ind}  ... +{len(files) - 3} more '{ext or 'no-ext'}' files, total {human(total)}")
            else:
                for f in files:
                    p = os.path.join(dirpath, f)
                    try:
                        out.append(f"{ind}  {f}  ({human(os.path.getsize(p))})")
                    except OSError:
                        out.append(f"{ind}  {f}  (unreadable)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--max-text-kb", type=int, default=30)
    ap.add_argument("--part-kb", type=int, default=400)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        sys.exit(f"Not a folder: {root}")
    print(f"Scanning {root} ...")

    all_files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            all_files.append((p, st.st_size, st.st_mtime))

    blocks = []
    blocks.append(f"PROJECT REPORT\nroot: {root}\ngenerated: {datetime.now():%Y-%m-%d %H:%M}\n"
                  f"total files: {len(all_files)}   total size: {human(sum(s for _, s, _ in all_files))}\n")

    # extension summary
    by_ext = collections.defaultdict(lambda: [0, 0])
    for p, s, _ in all_files:
        e = os.path.splitext(p)[1].lower() or "(none)"
        by_ext[e][0] += 1
        by_ext[e][1] += s
    lines = ["=" * 70 + "\nFILE TYPES\n" + "=" * 70]
    for e, (c, s) in sorted(by_ext.items(), key=lambda x: -x[1][1]):
        lines.append(f"{e:12} {c:7} files  {human(s)}")
    blocks.append("\n".join(lines))

    # biggest + github problems
    lines = ["=" * 70 + "\nLARGEST FILES (top 40)\n" + "=" * 70]
    for p, s, _ in sorted(all_files, key=lambda x: -x[1])[:40]:
        flag = "  <-- OVER GITHUB 100MB LIMIT" if s > GITHUB_LIMIT else ("  <-- >50MB warning" if s > GITHUB_WARN else "")
        lines.append(f"{human(s):>10}  {os.path.relpath(p, root)}{flag}")
    blocks.append("\n".join(lines))

    # tree
    tree = []
    build_tree(root, tree)
    blocks.append("\n".join(tree))

    # duplicates
    lines = ["=" * 70 + "\nDUPLICATE FILES (same content)\n" + "=" * 70]
    by_size = collections.defaultdict(list)
    for p, s, _ in all_files:
        if 0 < s < 200 * 1024 * 1024:
            by_size[s].append(p)
    found = False
    for s, ps in by_size.items():
        if len(ps) < 2:
            continue
        hs = collections.defaultdict(list)
        for p in ps:
            h = hashlib.md5()
            try:
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
            except OSError:
                continue
            hs[h.hexdigest()].append(p)
        for h, group in hs.items():
            if len(group) > 1 and (s > 1024):
                found = True
                lines.append(f"[{human(s)}] " + "  ==  ".join(os.path.relpath(g, root) for g in group))
    if not found:
        lines.append("(none)")
    blocks.append("\n".join(lines))

    # python files
    py_files = sorted(p for p, _, _ in all_files if p.endswith(".py"))
    all_third = collections.Counter()
    py_blocks = ["=" * 70 + f"\nPYTHON FILES ({len(py_files)})\n" + "=" * 70]
    for p in py_files:
        src = read_text(p)
        res = analyze_py(src)
        if isinstance(res, tuple):
            summary, third = res
            all_third.update(third)
        else:
            summary = res
        mtime = datetime.fromtimestamp(os.stat(p).st_mtime).strftime("%Y-%m-%d %H:%M")
        py_blocks.append(f"\n##### FILE: {os.path.relpath(p, root)}  ({human(len(src.encode()))}, "
                         f"{src.count(chr(10)) + 1} lines, modified {mtime})\n{summary}"
                         f"----- SOURCE -----\n{src}\n##### END FILE")
    blocks.append("\n".join(py_blocks))
    blocks.append("=" * 70 + "\nALL THIRD-PARTY LIBRARIES USED\n" + "=" * 70 + "\n" +
                  ", ".join(f"{k}({v})" for k, v in all_third.most_common()))

    # other text-like files, csv, notebooks
    other = ["=" * 70 + "\nOTHER FILES (configs, notebooks, csv, docs)\n" + "=" * 70]
    limit = a.max_text_kb * 1024
    for p, s, _ in sorted(all_files):
        ext = os.path.splitext(p)[1].lower()
        rel = os.path.relpath(p, root)
        if ext == ".py":
            continue
        if ext in (".csv", ".tsv"):
            other.append(f"\n##### CSV: {rel} ({human(s)})\n    {describe_csv(p)}")
        elif ext == ".ipynb":
            txt = describe_ipynb(p)
            other.append(f"\n##### NOTEBOOK: {rel} ({human(s)})\n{txt[:limit]}")
        elif ext in TEXT_EXT or os.path.basename(p).lower() in ("requirements.txt", "dockerfile", "readme"):
            txt = read_text(p, limit)
            more = "\n...(truncated)" if s > limit else ""
            other.append(f"\n##### TEXT: {rel} ({human(s)})\n{txt}{more}")
    blocks.append("\n".join(other))

    # write parts
    outdir = os.path.join(root, "project_report")
    os.makedirs(outdir, exist_ok=True)
    for f in os.listdir(outdir):
        if f.startswith("report_part_"):
            os.remove(os.path.join(outdir, f))
    maxb = a.part_kb * 1024
    parts, cur, cursize = [], [], 0
    for b in blocks:
        for piece in b.split("\n"):
            line = piece + "\n"
            if cursize + len(line.encode()) > maxb and cur:
                parts.append("".join(cur))
                cur, cursize = [], 0
            cur.append(line)
            cursize += len(line.encode())
    if cur:
        parts.append("".join(cur))
    for i, text in enumerate(parts, 1):
        with open(os.path.join(outdir, f"report_part_{i:02d}.txt"), "w", encoding="utf-8") as f:
            f.write(text)
    print(f"\nDone. {len(parts)} report file(s) written to:\n  {outdir}")
    print("Send me those report_part_*.txt files. Nothing in your project was changed.")


if __name__ == "__main__":
    main()
