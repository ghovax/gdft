"""Automatic C-header to ctypes FFI generator for libgdft and libgdft_g16."""

from __future__ import annotations

import pathlib as P
import re
import subprocess

ROOT = P.Path(__file__).resolve().parents[3]

PRIM_MAP = {
    "void": "None",
    "char": "ctypes.c_char",
    "signed char": "ctypes.c_byte",
    "unsigned char": "ctypes.c_ubyte",
    "short": "ctypes.c_short",
    "unsigned short": "ctypes.c_ushort",
    "int": "ctypes.c_int",
    "unsigned": "ctypes.c_uint",
    "unsigned int": "ctypes.c_uint",
    "long": "ctypes.c_long",
    "unsigned long": "ctypes.c_ulong",
    "long long": "ctypes.c_longlong",
    "unsigned long long": "ctypes.c_ulonglong",
    "float": "ctypes.c_float",
    "double": "ctypes.c_double",
    "size_t": "ctypes.c_size_t",
    "int8_t": "ctypes.c_int8",
    "uint8_t": "ctypes.c_uint8",
    "int16_t": "ctypes.c_int16",
    "uint16_t": "ctypes.c_uint16",
    "int32_t": "ctypes.c_int32",
    "uint32_t": "ctypes.c_uint32",
    "int64_t": "ctypes.c_int64",
    "uint64_t": "ctypes.c_uint64",
    "FILE": "ctypes.c_void_p",
}


def preprocess(header: P.Path, includes: list[P.Path]) -> str:
    """Run the C preprocessor on ``header`` with ``includes`` and return expanded source text."""
    cmd = ["cc", "-E", "-P", "-D__attribute__(x)="]
    for inc in includes:
        cmd.extend(["-I", str(inc)])
    cmd.append(str(header))
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout


def split_top_decls(src: str) -> list[str]:
    """Split a C struct or file body into top-level declarations respecting brace nesting."""
    out, cur, depth = [], [], 0
    for ch in src:
        cur.append(ch)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            s = "".join(cur).strip()
            if s:
                out.append(s)
            cur = []
    return out


def clean_type(t: str) -> str:
    """Strip C type qualifiers (``const``, ``volatile``, ``restrict``) and normalize whitespace."""
    t = re.sub(r"\b(const|volatile|restrict|__restrict__)\b", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def ctype_for(t: str, enums: set[str], structs: set[str], fnptrs: set[str]) -> str:
    """Map a C type string ``t`` to its corresponding ``ctypes`` expression string."""
    t = clean_type(t)
    if t in ("void *", "const void *"):
        return "ctypes.c_void_p"
    if t in ("char *", "const char *"):
        return "ctypes.c_char_p"
    if t.endswith("*"):
        base = clean_type(t[:-1])
        if base in ("void", "FILE"):
            return "ctypes.c_void_p"
        if base == "char":
            return "ctypes.c_char_p"
        inner = ctype_for(base, enums, structs, fnptrs)
        return f"ctypes.POINTER({inner})"
    if t.startswith("struct "):
        name = t[7:].strip()
        return name if name in structs else "ctypes.c_void_p"
    if t in enums:
        return "ctypes.c_int"
    if t in structs or t in fnptrs:
        return t
    if t in PRIM_MAP:
        return PRIM_MAP[t]
    return "ctypes.c_void_p"


def parse_enums(src: str) -> dict[str, int]:
    """Extract all C ``enum`` constant names and integer values from preprocessed source ``src``."""
    consts: dict[str, int] = {}
    for body in re.findall(r"\benum(?:\s+\w+)?\s*\{([^}]*)\}", src, re.DOTALL):
        val = 0
        for item in body.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                k, expr = item.split("=", 1)
                k = k.strip()
                expr_py = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
                try:
                    val = int(eval(expr_py, {"__builtins__": {}}, consts))
                except (NameError, SyntaxError, TypeError, ValueError, ZeroDivisionError):
                    val += 1
                consts[k] = val
            else:
                consts[item] = val
            val += 1
    return consts


def parse_fields(
    body: str, consts: dict[str, int], enums: set[str], structs: set[str], fnptrs: set[str]
) -> list[tuple[str, str]]:
    """Parse C struct body declarations into a list of ``(field_name, ctype_expr)`` tuples."""
    fields: list[tuple[str, str]] = []
    for stmt in split_top_decls(body):
        stmt = stmt.strip().rstrip(";").strip()
        if not stmt:
            continue
        # Handle function pointer field: ret (*name)(args)
        fm = re.match(r"^(.*?)\(\s*\*\s*(\w+)\s*\)\s*\((.*)\)$", stmt, re.DOTALL)
        if fm:
            fields.append((fm.group(2), "ctypes.c_void_p"))
            continue
        # Split comma-separated declarators (strip qualifiers so `*const *name` parses cleanly)
        stmt_q = re.sub(r"\b(const|volatile|restrict|__restrict__)\b", "", stmt)
        parts = [p.strip() for p in stmt_q.split(",") if p.strip()]
        # Base type is before the first declarator name
        first = parts[0]
        # Match base type + optional leading '*' + name + optional [N][M]
        m = re.match(r"^(.*?)([*\s]+)(\w+)((?:\[[^\]]+\])*)$", first, re.DOTALL)
        if not m:
            continue
        base_type = clean_type(m.group(1))
        stars0 = m.group(2).count("*")
        decls = [(stars0, m.group(3), m.group(4))]
        for extra in parts[1:]:
            em = re.match(r"^([*\s]*)(\w+)((?:\[[^\]]+\])*)$", extra, re.DOTALL)
            if em:
                decls.append((em.group(1).count("*"), em.group(2), em.group(3)))
        for stars, fname, arr in decls:
            ct = ctype_for(base_type + (" *" * stars), enums, structs, fnptrs)
            if arr:
                dims = re.findall(r"\[([^\]]+)\]", arr)
                for dim in reversed(dims):
                    d_eval = int(eval(re.sub(r"\b(\d+)[uUlL]+\b", r"\1", dim), {"__builtins__": {}}, consts))
                    ct = f"({ct} * {d_eval})"
            fields.append((fname, ct))
    return fields


def generate() -> str:
    """Generate the complete ``ffi/python/gdft/_ffi.py`` bindings source from C headers."""
    includes = [ROOT / "include", ROOT / "include/gdft", ROOT / "app/g16"]
    pp_gdft = preprocess(ROOT / "include/gdft.h", includes)
    pp_posthf = preprocess(ROOT / "include/gdft/gdft_posthf.h", includes)
    pp_g16 = preprocess(ROOT / "app/g16/g16.h", includes)
    decls = split_top_decls(pp_gdft) + split_top_decls(pp_posthf) + split_top_decls(pp_g16)

    consts = parse_enums(pp_gdft + pp_posthf + pp_g16)
    enums: set[str] = set()
    structs: set[str] = set()
    fnptrs: set[str] = set()
    struct_bodies: dict[str, str] = {}
    funcs: dict[str, tuple[str, list[str]]] = {}

    for d in decls:
        em = re.match(r"^typedef\s+enum(?:\s+\w+)?\s*\{.*\}\s*(\w+)\s*;$", d, re.DOTALL)
        if em:
            enums.add(em.group(1))
            continue
        fm = re.match(r"^typedef\s+(.*?)\(\s*\*?\s*(\w+)\s*\)\s*\((.*)\)\s*;$", d, re.DOTALL)
        if fm and "struct" not in fm.group(1):
            fnptrs.add(fm.group(2))
            continue
        sm = re.match(r"^typedef\s+struct(?:\s+(\w+))?\s*\{(.*)\}\s*(\w+)\s*;$", d, re.DOTALL)
        if sm:
            sname = sm.group(3)
            structs.add(sname)
            if "union" not in sm.group(2):
                struct_bodies[sname] = sm.group(2)
            continue
        om = re.match(r"^typedef\s+struct\s+\w+\s+(\w+)\s*;$", d)
        if om:
            structs.add(om.group(1))
            continue

    def split_args(s: str) -> list[str]:
        out, cur, depth = [], [], 0
        for ch in s:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
            cur.append(ch)
        if cur:
            out.append("".join(cur).strip())
        return out

    for d in decls:
        if d.startswith(("typedef ", "struct ", "enum ")):
            continue
        # Function prototype
        pm = re.match(r"^(?:extern\s+)?(.*?)(\b(?:gdft|g16|gjf|pg)_\w+)\s*\((.*)\)\s*;$", d, re.DOTALL)
        if not pm:
            continue
        ret_t = clean_type(pm.group(1))
        fname = pm.group(2)
        args_s = pm.group(3).strip()
        if "..." in args_s:
            continue
        arg_types = []
        if args_s and args_s != "void":
            for a in split_args(args_s):
                a = a.strip()
                if "(*" in a:
                    arg_types.append("ctypes.c_void_p")
                    continue
                # Strip parameter name if present
                am = re.match(r"^(.*?)(\b\w+)(\s*\[[^\]]*\])?$", a)
                if am and not a.endswith("*"):
                    cand_t = clean_type(am.group(1))
                    if cand_t and cand_t not in ("const", "struct", "enum"):
                        a = cand_t + (" *" if am.group(3) else "")
                arg_types.append(ctype_for(a, enums, structs, fnptrs))
        funcs[fname] = (ctype_for(ret_t, enums, structs, fnptrs), arg_types)

    lines = [
        '"""Auto-generated ctypes FFI bindings for libgdft and libgdft_g16. Do not edit by hand."""',
        "from __future__ import annotations",
        "import ctypes",
        "import os",
        "import pathlib as P",
        "import sys",
        "",
        "def _load_libs():",
        '    ext = ".dylib" if sys.platform == "darwin" else ".so"',
        "    pkg = P.Path(__file__).resolve().parent",
        '    if not os.environ.get("GDFT_BASIS_DIR"):',
        '        for cand_b in (pkg / "basis", pkg.parents[2] / "basis" if len(pkg.parents) > 2 else pkg / "basis"):',
        "            if cand_b.is_dir():",
        '                os.environ["GDFT_BASIS_DIR"] = str(cand_b)',
        "                break",
        "    dirs = []",
        '    env_dir = os.environ.get("GDFT_LIB_DIR")',
        "    if env_dir:",
        "        dirs.append(P.Path(env_dir))",
        '    dirs.extend([pkg / "_libs", pkg])',
        "    if len(pkg.parents) > 2:",
        '        dirs.append(pkg.parents[2] / "build")',
        "    bdir = None",
        "    for d in dirs:",
        '        if (d / f"libgdft{ext}").exists():',
        "            bdir = d",
        "            break",
        "    if bdir is None:",
        '        raise OSError(f"libgdft{ext} not found in {[str(d) for d in dirs]}")',
        '    lib_gdft = ctypes.CDLL(str(bdir / f"libgdft{ext}"))',
        '    lib_g16_path = bdir / f"libgdft_g16{ext}"',
        "    lib_g16 = ctypes.CDLL(str(lib_g16_path)) if lib_g16_path.exists() else None",
        "    return lib_gdft, lib_g16",
        "",
        "LIB_GDFT, LIB_G16 = _load_libs()",
        "",
    ]
    for k, v in consts.items():
        lines.append(f"{k} = {v}")
    lines.append("")
    for fnptr in sorted(fnptrs):
        lines.append(f"{fnptr} = ctypes.c_void_p")
    for sname in sorted(structs):
        lines.append(f"class {sname}(ctypes.Structure): pass")
    lines.append("")
    parsed_fields: dict[str, list[tuple[str, str]]] = {
        sname: parse_fields(body, consts, enums, structs, fnptrs) for sname, body in struct_bodies.items()
    }
    ordered_structs: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit_struct(sname: str) -> None:
        if sname in visited or sname in visiting or sname not in parsed_fields:
            return
        visiting.add(sname)
        for _, ft in parsed_fields[sname]:
            for dep in re.findall(r"\b(\w+)\b", re.sub(r"ctypes\.POINTER\([^)]*\)", "", ft)):
                if dep in parsed_fields and dep != sname:
                    visit_struct(dep)
        visiting.remove(sname)
        visited.add(sname)
        ordered_structs.append(sname)

    for sname in sorted(parsed_fields):
        visit_struct(sname)

    for sname in ordered_structs:
        fields = parsed_fields[sname]
        lines.append(f"{sname}._fields_ = [")
        for fn, ft in fields:
            lines.append(f'    ("{fn}", {ft}),')
        lines.append("]")
    lines.append("")
    lines.append("def _bind():")
    for fname, (rt, ats) in sorted(funcs.items()):
        lib = "LIB_G16" if fname.startswith(("g16_", "gjf_")) else "LIB_GDFT"
        lines.append(f'    if {lib} is not None and hasattr({lib}, "{fname}"):')
        lines.append(f'        fn = getattr({lib}, "{fname}")')
        lines.append(f"        fn.restype = {rt}")
        lines.append(f"        fn.argtypes = [{', '.join(ats)}]")
    lines.append("_bind()")
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point that regenerates ``ffi/python/gdft/_ffi.py`` in place."""
    out = ROOT / "ffi/python/gdft/_ffi.py"
    out.write_text(generate())
    print(f"Generated {out}")


if __name__ == "__main__":
    main()
