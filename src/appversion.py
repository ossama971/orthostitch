"""Which OrthoStitch is running: the `orthostitch_version` of each run's placement.json.

Run from source, the version is `git describe` of the source tree (e.g. "v1.0.0",
"v1.0.0-3-g1a2b3c4", "...-dirty"). A packaged app has no git repository, so the build
writes that string into the bundle (write_stamp, called from orthostitch.spec) and the
app reads it back. Standard library only: the spec imports this module at build time.
"""
import os
import subprocess
import sys

STAMP_NAME = "orthostitch_version.txt"   # at the root of the packaged app's data


def git_describe(repo_dir):
    """`git describe --tags --always --dirty` in repo_dir, or None (no git, no repo)."""
    try:
        out = subprocess.run(["git", "describe", "--tags", "--always", "--dirty"],
                             cwd=repo_dir, capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def write_stamp(workdir, repo_dir, fallback):
    """Write the version of the source tree in repo_dir to workdir/STAMP_NAME and
    return that path, for the spec's datas. Without git (e.g. a source download),
    the spec's version is used, marked "+nogit": it cannot vouch for the files."""
    version = git_describe(repo_dir) or f"v{fallback}+nogit"
    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, STAMP_NAME)
    with open(path, "w", encoding="utf-8") as f:
        f.write(version + "\n")
    return path


def version():
    """This OrthoStitch's version, or "unknown"."""
    if getattr(sys, "frozen", False):
        # packaged app: never ask git, which would describe whatever repository
        # the app happens to sit in
        try:
            with open(os.path.join(sys._MEIPASS, STAMP_NAME), encoding="utf-8") as f:
                return f.read().strip() or "unknown"
        except (AttributeError, OSError):
            return "unknown"
    return git_describe(os.path.dirname(os.path.abspath(__file__))) or "unknown"
