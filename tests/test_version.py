"""Which OrthoStitch produced a run: `orthostitch_version` in placement.json.

Source runs ask git; a packaged app has no git repository, so the build stamps the
version into the bundle (appversion.write_stamp, called from orthostitch.spec)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import appversion
import stitcher

ROOT = Path(__file__).resolve().parents[1]


def _git(repo, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


@pytest.fixture
def tagged_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a\n")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "first")
    _git(repo, "tag", "-a", "v9.9.9", "-m", "release")
    return repo


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    """Make this process look like a packaged app whose bundle is `bundle`."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    return bundle


# --- reading the version -------------------------------------------------------------

def test_packaged_app_reports_the_stamped_version(frozen):
    (frozen / appversion.STAMP_NAME).write_text("v1.0.0\n")
    assert stitcher._version() == "v1.0.0"


def test_packaged_app_without_a_stamp_is_unknown_and_never_runs_git(frozen, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: calls.append(a))
    assert stitcher._version() == "unknown"
    assert calls == [], "a packaged app must not ask git (it may sit inside someone's repo)"


def test_source_run_reports_git_describe_of_the_source_tree():
    out = subprocess.run(["git", "describe", "--tags", "--always", "--dirty"],
                         cwd=ROOT / "src", capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("source tree is not a git checkout")
    assert stitcher._version() == out.stdout.strip()


# --- stamping it at build time --------------------------------------------------------

def test_stamp_records_the_release_tag(tmp_path, tagged_repo):
    stamp = appversion.write_stamp(tmp_path / "work", tagged_repo, fallback="0.0.0")
    assert Path(stamp).name == appversion.STAMP_NAME
    assert Path(stamp).read_text().strip() == "v9.9.9"


def test_stamp_marks_uncommitted_changes(tmp_path, tagged_repo):
    (tagged_repo / "a.txt").write_text("changed\n")
    stamp = appversion.write_stamp(tmp_path / "work", tagged_repo, fallback="0.0.0")
    assert Path(stamp).read_text().strip() == "v9.9.9-dirty"


def test_stamp_without_git_uses_the_spec_version_marked_as_such(tmp_path, monkeypatch):
    not_a_repo = tmp_path / "src-download"
    not_a_repo.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))   # git must not look above
    stamp = appversion.write_stamp(tmp_path / "work", not_a_repo, fallback="1.0.0")
    assert Path(stamp).read_text().strip() == "v1.0.0+nogit"


def test_spec_bundles_the_version_stamp():
    spec = (ROOT / "orthostitch.spec").read_text()
    assert "appversion.write_stamp(" in spec

