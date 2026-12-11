"""Sphinx configuration for gdft documentation."""

import re
from typing import Any, ClassVar

from docutils import nodes
from pygments import lex
from pygments.formatters import HtmlFormatter
from pygments.lexer import RegexLexer, bygroups, inherit, words
from pygments.lexers import BashLexer, CLexer, PythonLexer
from pygments.token import (
    Comment,
    Keyword,
    Name,
    Number,
    Operator,
    Punctuation,
    String,
    Text,
)

project = "gdft"
author = "gdft contributors"
html_title = "gdft"

extensions = [
    "myst_parser",
]

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "tasklist",
]
myst_heading_anchors = 3

source_suffix = {
    ".md": "markdown",
}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["gdft.css"]
pygments_style = "tango"
pygments_dark_style = "monokai"
mathjax4_config = {
    "chtml": {
        "scale": 1.0,
        "matchFontHeight": True,
    },
}
html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
}


class GaussianInputLexer(RegexLexer):
    """Pygments lexer for Gaussian input (.gjf / .com) files and route keywords."""

    name = "Gaussian Input"
    aliases: ClassVar[list[str]] = ["gjf", "gaussian", "com"]
    filenames: ClassVar[list[str]] = ["*.gjf", "*.com"]

    _ROUTE_KW = (
        "SP",
        "Opt",
        "Freq",
        "IRC",
        "Scan",
        "TD",
        "TDA",
        "CIS",
        "SCRF",
        "NMR",
        "EPR",
        "Polar",
        "Pop",
        "Stable",
        "Guess",
        "Geom",
        "SCF",
        "Integral",
        "IOp",
        "EmpiricalDispersion",
        "Counterpoise",
        "ONIOM",
        "Force",
        "Scale",
        "Temperature",
        "Pressure",
        "NoSymm",
        "Symmetry",
        "Density",
        "CASSCF",
        "BOMD",
        "ADMP",
        "Output",
        "Field",
        "Pseudo",
        "Gen",
        "GenECP",
        "VCD",
        "ROA",
        "Anharm",
        "G4",
        "CBS-QB3",
    )

    tokens: ClassVar[dict[str, list[Any]]] = {
        "root": [
            (r"^!.*$", Comment.Single),
            (r"^--Link1--$", Keyword.Namespace),
            (
                r"^(%[A-Za-z][A-Za-z0-9_]*)(=)([^\n]+)$",
                bygroups(Name.Decorator, Operator, String),
            ),
            (r"^(%[A-Za-z][A-Za-z0-9_]*)$", Name.Decorator),
            (r"^(#[PNTpnTt]?)(\s+)", bygroups(Keyword.Reserved, Text), "route"),
            (r"^\*{4}$", Operator),
            (
                r"^(\s*[+-]?\d+)(\s+\d+(?:\s+[+-]?\d+\s+\d+)*)\s*$",
                bygroups(Number.Integer, Number.Integer),
            ),
            (
                r"^(\s*)([A-Z][a-z]?)(\()([A-Za-z]+)(=)(\d+)(\))",
                bygroups(
                    Text,
                    Name.Class,
                    Punctuation,
                    Name.Attribute,
                    Operator,
                    Number.Integer,
                    Punctuation,
                ),
                "coords",
            ),
            (
                r"^(\s*)([A-Z][a-z]?)(\s+)(?=[+-]?\d|\w+\s*$)",
                bygroups(Text, Name.Class, Text),
                "coords",
            ),
            (
                r"^([A-Za-z][A-Za-z0-9_]*)(\s*)(=)(\s*)([+-]?\d+\.\d*(?:[eEdD][+-]?\d+)?|[+-]?\d+)\s*$",
                bygroups(Name.Variable, Text, Operator, Text, Number.Float),
            ),
            (r"[^\n]+", Text),
            (r"\n", Text),
        ],
        "route": [
            (r"\n", Text, "#pop"),
            (r"\s+", Text),
            (
                r"([A-Za-z0-9_+-]+)(/)([A-Za-z0-9_()*+,-]+)",
                bygroups(Name.Function, Operator, Name.Builtin),
            ),
            (words(_ROUTE_KW, suffix=r"\b"), Keyword),
            (r"=", Operator),
            (r"[(),]", Punctuation),
            (r"[+-]?\d+\.\d*(?:[eEdD][+-]?\d+)?", Number.Float),
            (r"\d+/\d+", Number.Integer),
            (r"[+-]?\d+", Number.Integer),
            (r"[A-Za-z][A-Za-z0-9_-]*", Name.Attribute),
            (r"[^\s(),=]+", Text),
        ],
        "coords": [
            (r"\n", Text, "#pop"),
            (r"\s+", Text),
            (r"[+-]?\d+\.\d*(?:[eEdD][+-]?\d+)?", Number.Float),
            (r"[+-]?\d+", Number.Integer),
            (r"[A-Za-z][A-Za-z0-9_]*", Name.Variable),
            (r"[^\s]+", Text),
        ],
    }


class EnhancedBashLexer(BashLexer):
    """Bash lexer with vivid highlighting for CLI binaries and option flags."""

    name = "Enhanced Bash"
    aliases: ClassVar[list[str]] = ["bash", "sh", "shell"]

    tokens: ClassVar[dict[str, list[Any]]] = {
        "basic": [
            (
                r"\b(cmake|ctest|uv|pytest|ruff|python|python3|pip|git|bash|sbatch|make|ninja)\b",
                Name.Builtin,
            ),
            (r"(\./build/(?:g16|formchk|test_[A-Za-z0-9_]+))", Name.Function),
            (r"(?<=[\s])(--?[A-Za-z0-9_.-]+)(=)", bygroups(Name.Attribute, Operator)),
            (r"(?<=[\s])(--?[A-Za-z0-9_.-]+)(?=[\s]|$)", Name.Attribute),
            inherit,
        ],
    }


_GJF_INLINE_LEXER = GaussianInputLexer()
_PY_INLINE_LEXER = PythonLexer()
_C_INLINE_LEXER = CLexer()
_BASH_INLINE_LEXER = EnhancedBashLexer()
_INLINE_FMT = HtmlFormatter(nowrap=True)

_RE_GJF_INLINE = re.compile(
    r"^(?:%[A-Za-z]|--Link1--|#[PNTpnTt]?\s|"
    r"(?:Opt|Freq|SP|TD|TDA|CIS|SCRF|NMR|EPR|Polar|Pop|Stable|Guess|Geom|SCF|"
    r"Integral|IOp|EmpiricalDispersion|Counterpoise|ONIOM|IRC|Scan|Field|Scale|"
    r"G4|CBS-QB3)\b)"
)
_RE_BASH_INLINE = re.compile(
    r"^(?:cmake|ctest|uv\s+run|pytest|bash\s|\./build/|git\s|OMP_|GDFT_NTHREADS=|SLURM_)"
)
_RE_C_INLINE = re.compile(r"^(?:gdft_|g16_|gjf_|GDFT_|#include\b)")
_RE_PY_INLINE = re.compile(
    r"(?:^import\s|^from\s|^gdft\.|^mol\.|^mf\.|^ks\.|^workflow\.|^hessian\.|^lo\.|"
    r"^\.[A-Za-z_]+\(|[A-Za-z_][A-Za-z0-9_]*\([^)]*\))"
)


def _pick_inline_lexer(text: str):
    s = text.strip()
    if not s or len(s) < 2:
        return None
    if _RE_GJF_INLINE.match(s):
        return _GJF_INLINE_LEXER
    if _RE_BASH_INLINE.match(s):
        return _BASH_INLINE_LEXER
    if _RE_C_INLINE.match(s):
        return _C_INLINE_LEXER
    if _RE_PY_INLINE.search(s):
        return _PY_INLINE_LEXER
    return None


def _highlight_inline_literals(app, doctree, docname):
    """Apply Pygments syntax highlighting to inline code spans automatically."""
    if app.builder.format != "html":
        return
    for node in list(doctree.findall(nodes.literal)):
        if "highlight" in node.get("classes", []):
            continue
        text = node.astext()
        lexer = _pick_inline_lexer(text)
        if lexer is None:
            continue
        sink = _StringIO()
        if lexer is _GJF_INLINE_LEXER and not text.startswith(("%", "--Link1--", "#")):
            tokens = list(lex("#P " + text, lexer))
            trimmed = []
            skip = 3
            for tok, val in tokens:
                if skip > 0:
                    if len(val) <= skip:
                        skip -= len(val)
                        continue
                    val = val[skip:]
                    skip = 0
                trimmed.append((tok, val))
            _INLINE_FMT.format_unencoded(trimmed, sink)
        else:
            _INLINE_FMT.format_unencoded(lex(text, lexer), sink)
        html = sink.strip()
        raw = nodes.raw(
            "",
            f'<code class="docutils literal notranslate highlight">{html}</code>',
            format="html",
        )
        node.replace_self(raw)


class _StringIO:
    """Minimal string sink for HtmlFormatter.format_unencoded."""

    def __init__(self):
        self._buf = []

    def write(self, s: str):
        self._buf.append(s)

    def strip(self) -> str:
        return "".join(self._buf).strip()


def setup(app):
    """Register gdft Pygments lexers and inline code highlighter."""
    app.add_lexer("gjf", GaussianInputLexer)
    app.add_lexer("gaussian", GaussianInputLexer)
    app.add_lexer("bash", EnhancedBashLexer)
    app.add_lexer("sh", EnhancedBashLexer)
    app.connect("doctree-resolved", _highlight_inline_literals)
