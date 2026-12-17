"""Check tracked agent entrypoints and generated files, not local editor state."""

import os
from pathlib import Path, PurePosixPath
import subprocess
import sys


OTHER_INSTRUCTIONS = {
    "AGENTS.md", "AGENTS.override.md", "CLAUDE.md", "GEMINI.md",
    ".cursorrules", ".windsurfrules",
}


def check_index() -> None:
    root = Path(__file__).resolve().parent.parent
    index = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root)
    entrypoint = root / "AGENTS.md"
    tracked_root = False
    for record in index.split(b"\0"):
        if not record:
            continue
        meta, raw_path = record.split(b"\t", 1)
        path = PurePosixPath(os.fsdecode(raw_path))
        if path == PurePosixPath("AGENTS.md"):
            mode, _, stage = meta.split()
            tracked_root = mode in {b"100644", b"100755"} and stage == b"0"
            continue
        if path.name in OTHER_INSTRUCTIONS or ".clinerules" in path.parts or "/.cursor/rules/" in f"/{path}/":
            sys.exit(f"Competing agent instructions: {str(path)!r}")
        if path == PurePosixPath("CONTEXT.md"):
            sys.exit("Legacy CONTEXT.md: use AGENTS.md")
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            sys.exit(f"Tracked Python cache: {str(path)!r}")
    if not tracked_root or entrypoint.is_symlink() or not entrypoint.is_file():
        sys.exit("Expected a tracked regular AGENTS.md at the repository root")


if __name__ == "__main__":
    check_index()
