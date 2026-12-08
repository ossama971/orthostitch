"""Guards for the PyInstaller spec: the packaged app must contain what it imports."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _analysis_list(kwarg):
    """Literal list given to Analysis(<kwarg>=...) in orthostitch.spec
    (for `hidden + [...]`, the literal part)."""
    tree = ast.parse((ROOT / "orthostitch.spec").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Analysis":
            for kw in node.keywords:
                if kw.arg == kwarg:
                    val = kw.value
                    if isinstance(val, ast.BinOp):
                        val = val.right
                    return [ast.literal_eval(e) for e in val.elts]
    raise AssertionError(f"Analysis({kwarg}=...) not found in orthostitch.spec")


def _top_level_imports():
    """Top-level package names imported anywhere in src/ (incl. lazy imports)."""
    names = set()
    for f in (ROOT / "src").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names.add(node.module.split(".")[0])
    return names


def test_spec_excludes_nothing_the_app_imports():
    clash = set(_analysis_list("excludes")) & _top_level_imports()
    assert not clash, f"orthostitch.spec excludes modules the app imports: {sorted(clash)}"


def test_spec_bundles_every_src_module():
    hidden = set(_analysis_list("hiddenimports"))
    src = {p.stem for p in (ROOT / "src").glob("*.py")} - {"__init__", "gui", "rthook_cv2"}
    assert src <= hidden, f"src modules missing from hiddenimports: {sorted(src - hidden)}"


# pulled in only through optional imports (e.g. scipy's array-API support tries
# torch) when they happen to be installed where the app is built; never used
HEAVY_UNUSED = {"torch", "torchvision", "transformers", "datasets", "tensorflow",
                "jax", "dask", "xarray", "seaborn", "sklearn", "skimage"}


def test_spec_excludes_heavy_unused_packages():
    missing = HEAVY_UNUSED - set(_analysis_list("excludes"))
    assert not missing, f"orthostitch.spec should exclude {sorted(missing)}"
    assert not (HEAVY_UNUSED & _top_level_imports())      # and the app truly doesn't use them


def test_spec_never_compresses_with_upx():
    """PyInstaller runs UPX wherever the build machine has it (GitHub's Ubuntu runners
    do, developers' Macs usually don't), so with UPX on, a release build would differ
    from the builds tested locally and start slower."""
    tree = ast.parse((ROOT / "orthostitch.spec").read_text())
    upx = [kw.value for node in ast.walk(tree)          # PyInstaller's default is off
           if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("EXE", "COLLECT")
           for kw in node.keywords if kw.arg == "upx"]
    assert all(isinstance(v, ast.Constant) and v.value is False for v in upx), \
        "orthostitch.spec turns UPX on"
