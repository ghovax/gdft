"""Sphinx configuration for gdft documentation."""

from pygments.lexer import RegexLexer, bygroups, words
from pygments.token import Comment, Keyword, Name, Number, Operator, Punctuation, String, Text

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
html_css_files = ["custom.css"]
pygments_style = "default"
pygments_dark_style = "monokai"
html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
}


class GaussianInputLexer(RegexLexer):
    """Pygments lexer for Gaussian input (.gjf / .com) files."""

    name = "Gaussian Input"
    aliases = ["gjf", "gaussian", "com"]
    filenames = ["*.gjf", "*.com"]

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
    )

    tokens = {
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


def setup(app):
    """Register custom Pygments lexers for Sphinx."""
    app.add_lexer("gjf", GaussianInputLexer)
    app.add_lexer("gaussian", GaussianInputLexer)
