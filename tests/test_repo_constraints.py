import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = {".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".rs", ".nnue", ".onnx", ".pt", ".pth", ".safetensors"}
FORBIDDEN_ML_DEPS = {"torch", "tensorflow", "onnxruntime", "keras", "jax", "flax", "bullet"}


def _tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files"], cwd=str(REPO_ROOT), text=True)
    return [REPO_ROOT / line for line in out.splitlines() if line.strip()]


def test_no_forbidden_compiled_or_nn_files_tracked() -> None:
    for path in _tracked_files():
        assert path.suffix.lower() not in FORBIDDEN_SUFFIXES, f"Forbidden tracked file: {path}"


def test_no_inline_c_in_cython_sources() -> None:
    for path in (REPO_ROOT / "src").rglob("*.p*"):
        if path.suffix in {".pyx", ".pxd"}:
            text = path.read_text(encoding="utf-8")
            assert "cdef extern from" not in text, f"Inline C extern found in {path}"


def test_no_ml_dependencies_in_pyproject() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for dep in FORBIDDEN_ML_DEPS:
        assert dep not in pyproject, f"Forbidden ML dependency '{dep}' in pyproject.toml"


def test_no_secrets_committed() -> None:
    token_re = re.compile(r"lip_[A-Za-z0-9]{12,}")
    for path in _tracked_files():
        if path.name == "test_repo_constraints.py":
            continue
        if path.suffix in {".py", ".yml", ".yaml", ".md", ".toml", ".sh", ".env"} or path.name.startswith("Dockerfile"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not token_re.search(text), f"Possible real Lichess token found in {path}"
