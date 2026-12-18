"""Security gate: no API key may ever appear in source code or generated deliverables.

Scans every text-like file of the repository (code, notebooks, JSON, HTML, Markdown and the
XML inside .pptx archives) for Google API-key patterns and for the literal values held in
the local, git-ignored ``.env`` file.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"AQ\.[0-9A-Za-z\-_]{30,}"),
]
TEXT_SUFFIXES = {
    ".py", ".ipynb", ".json", ".md", ".txt", ".toml", ".html", ".htm", ".csv",
    ".yaml", ".yml", ".cfg", ".ini", ".js", ".css", ".xml", ".example",
}
SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", "data", "catboost_info", ".ipynb_checkpoints"}
SKIP_FILES = {".env", ".env.local"}


def _env_secret_values() -> list[str]:
    env = PROJECT_ROOT / ".env"
    if not env.exists():
        return []
    values = []
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        value = line.split("=", 1)[1].strip().strip('"').strip("'")
        if len(value) >= 12 and value != "your_gemini_api_key_here":
            values.append(value)
    return values


def _iter_documents():
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or path.name in SKIP_FILES:
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(PROJECT_ROOT).parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name.startswith(".env"):
            yield path, path.read_text(encoding="utf-8", errors="ignore")
        elif path.suffix.lower() in {".pptx", ".docx", ".xlsx"}:
            with zipfile.ZipFile(path) as zf:
                text = "\n".join(
                    zf.read(n).decode("utf-8", errors="ignore") for n in zf.namelist() if n.endswith((".xml", ".rels"))
                )
            yield path, text


def test_scanner_detects_synthetic_key():
    fake = "AIza" + "B" * 35
    assert any(p.search(f"key={fake}") for p in KEY_PATTERNS)


def test_env_is_gitignored():
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert re.search(r"^\.env\s*$", gitignore, flags=re.M), ".env must be git-ignored"


def test_no_secrets_in_repository_or_deliverables():
    secrets = _env_secret_values()
    offenders = []
    scanned = 0
    for path, text in _iter_documents():
        scanned += 1
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        for pat in KEY_PATTERNS:
            if pat.search(text):
                offenders.append(f"{rel}: matches pattern {pat.pattern[:8]}...")
        for s in secrets:
            if s in text:
                offenders.append(f"{rel}: contains a literal .env secret value")
    assert scanned > 0
    if offenders:
        pytest.fail("Leaked secrets detected:\n" + "\n".join(offenders))


def test_plans_and_submission_folder_are_gitignored():
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert re.search(r"^PLAN_\*\.md\s*$", gitignore, flags=re.M)
    assert re.search(r"^submission_email_ready/\s*$", gitignore, flags=re.M)


def test_submission_folder_is_clean_and_self_contained():
    folder = PROJECT_ROOT / "submission_email_ready"
    if not folder.exists():
        pytest.skip("run scripts/package_submission.py first")
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["DE_LU_Energy_Forecasting.ipynb", "DE_LU_Energy_Forecasting_Presentation.pptx",
                     "Energy_Trading_Desk_Simulator.html"]
    secrets = _env_secret_values()
    for path in folder.iterdir():
        if path.suffix == ".pptx":
            with zipfile.ZipFile(path) as zf:
                text = "\n".join(zf.read(n).decode("utf-8", errors="ignore") for n in zf.namelist() if n.endswith((".xml", ".rels")))
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        assert not any(p.search(text) for p in KEY_PATTERNS), path.name
        assert not any(s in text for s in secrets), path.name
        assert not re.search(r"[A-Za-z]:\\\\?Users", text), f"{path.name} contains a local path"
        if path.suffix == ".ipynb":
            assert not re.search(r"^\s*(from src[ .]|import src\b)", text.replace("\\n", "\n"), flags=re.M), "notebook imports src"
