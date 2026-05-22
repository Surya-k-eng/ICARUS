import os

ROOT = "."  # Change this to your target directory if needed
OUTPUT = "master.txt"
EXTENSIONS = {".py", ".yaml", ".yml", ".cfg", ".toml", ".ini", ".json", ".txt"}

def build_tree(root):
    lines = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted([d for d in dirnames if not d.startswith(".")])
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        indent = "    " * depth
        folder = os.path.basename(dirpath) if rel != "." else os.path.abspath(root)
        lines.append(f"{indent}📁 {folder}/")
        for fname in sorted(filenames):
            lines.append(f"{indent}    📄 {fname}")
    return "\n".join(lines)

def collect_files(root):
    collected = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted([d for d in dirnames if not d.startswith(".")])
        for fname in sorted(filenames):
            if any(fname.endswith(ext) for ext in EXTENSIONS):
                full_path = os.path.join(dirpath, fname)
                rel_path = os.path.relpath(full_path, root)
                collected.append((rel_path, full_path))
    return collected

def main():
    tree = build_tree(ROOT)
    files = collect_files(ROOT)

    with open(OUTPUT, "w", encoding="utf-8") as out:
        out.write("=" * 80 + "\n")
        out.write("DIRECTORY MAP\n")
        out.write("=" * 80 + "\n")
        out.write(tree + "\n\n")

        out.write("=" * 80 + "\n")
        out.write("FILE CONTENTS\n")
        out.write("=" * 80 + "\n\n")

        for rel_path, full_path in files:
            out.write("=" * 80 + "\n")
            out.write(f"FILE: {rel_path}\n")
            out.write("=" * 80 + "\n")
            try:
                with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                out.write(content)
            except Exception as e:
                out.write(f"[ERROR reading file: {e}]\n")
            out.write("\n\n")

    print(f"Done! master.txt written with {len(files)} files.")

if __name__ == "__main__":
    main()
