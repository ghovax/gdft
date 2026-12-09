"""In-memory documentation integrity tests for docs/*.md."""

from __future__ import annotations

import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
INCLUDE_DIR = REPO_ROOT / "include"
APP_G16_HEADER = REPO_ROOT / "app" / "g16" / "g16.h"
CMAKE_LISTS = REPO_ROOT / "CMakeLists.txt"

_FENCED_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])(?:src|include|ffi|app)/[A-Za-z0-9_./{},*-]+"
)
_FILE_SUFFIX_RE = re.compile(r"[A-Za-z0-9_./-]+\.[ch]\b")
_C_SYM_RE = re.compile(r"\b(gdft_[A-Za-z0-9_]+)\b")
_CMAKE_TARGET_RE = re.compile(
    r"\b(?:add_library|add_executable)\s*\(\s*(gdft_[A-Za-z0-9_]+)\b"
)

_GENERATED_PATHS = frozenset({"ffi/python/gdft/_ffi.py"})


def _doc_files() -> list[pathlib.Path]:
    """Return sorted Markdown documentation files under docs/."""
    return sorted(DOCS_DIR.glob("*.md"))


def _expand_braces(path_token: str) -> list[str]:
    """Expand a single brace expression such as src/sym/{a,b}.c."""
    if "{" in path_token and "}" in path_token:
        prefix, rest = path_token.split("{", 1)
        body, suffix = rest.split("}", 1)
        return [f"{prefix}{part}{suffix}" for part in body.split(",")]
    return [path_token]


def _public_c_symbols() -> set[str]:
    """Collect all gdft_* identifiers declared in public headers and CMake targets."""
    symbols: set[str] = set()
    for header in INCLUDE_DIR.rglob("*.h"):
        symbols.update(
            _C_SYM_RE.findall(header.read_text(encoding="utf-8", errors="replace"))
        )
    if APP_G16_HEADER.exists():
        symbols.update(
            _C_SYM_RE.findall(
                APP_G16_HEADER.read_text(encoding="utf-8", errors="replace")
            )
        )
    if CMAKE_LISTS.exists():
        symbols.update(
            _CMAKE_TARGET_RE.findall(
                CMAKE_LISTS.read_text(encoding="utf-8", errors="replace")
            )
        )
    return symbols


def test_doc_paths_exist() -> None:
    """Every backtick-cited src/, include/, ffi/, or app/ path in docs/*.md must exist."""
    missing: list[str] = []
    for doc in _doc_files():
        text = _FENCED_RE.sub("", doc.read_text(encoding="utf-8"))
        for match in _INLINE_CODE_RE.finditer(text):
            span = match.group(1).strip()
            for raw_tok in _PATH_RE.findall(span):
                tok = raw_tok.rstrip(".,;:")
                for expanded in _expand_braces(tok):
                    clean = expanded.rstrip("/")
                    if "*" in clean or clean in _GENERATED_PATHS:
                        continue
                    if not (REPO_ROOT / clean).exists():
                        missing.append(f"{doc.name}: {expanded}")
    assert not missing, "Broken repo paths in docs/*.md:\n" + "\n".join(
        sorted(set(missing))
    )


def test_doc_c_symbols_exist() -> None:
    """Every backtick-cited gdft_* C symbol in docs/*.md must exist in public headers."""
    known = _public_c_symbols()
    missing: list[str] = []
    for doc in _doc_files():
        text = _FENCED_RE.sub("", doc.read_text(encoding="utf-8"))
        for match in _INLINE_CODE_RE.finditer(text):
            span = _FILE_SUFFIX_RE.sub("", match.group(1).strip())
            for sym in _C_SYM_RE.findall(span):
                if sym.endswith("_"):
                    continue
                if sym not in known:
                    missing.append(f"{doc.name}: {sym}")
    assert not missing, "Broken C symbols in docs/*.md:\n" + "\n".join(
        sorted(set(missing))
    )


def test_doc_no_arrows() -> None:
    """Markdown documentation in docs/*.md must contain zero arrow characters."""
    hits: list[str] = []
    for doc in _doc_files():
        for lineno, line in enumerate(
            doc.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if "->" in line or "\u2192" in line:
                hits.append(f"{doc.name}:{lineno}: {line.strip()}")
    assert not hits, "Forbidden arrow characters in docs/*.md:\n" + "\n".join(hits)
