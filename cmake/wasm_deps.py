"""Build the threaded WebAssembly dependencies of the browser driver.

Everything linked into the module must be compiled for shared memory (``-pthread``):

- libcint and libxc, from their source folders;
- Emscripten's OpenMP runtime, from a patched copy of Emscripten, because upstream's runtime stops at fifteen
  variables captured by a parallel region and its build script may pass a warning flag the compiler lacks.

Run ``python3 cmake/wasm_deps.py`` for all three, or name some: ``python3 cmake/wasm_deps.py openmp``.
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 64-bit memory: a fitting tensor and its derivatives pass what 32 bits address.
FLAGS = "-O3 -msimd128 -pthread -m64"
MICROTASK_ARGS = 64

LIBRARIES = {
    "cint": (
        "cint-6.1.3",
        "https://github.com/sunqm/libcint",
        [
            "-DENABLE_EXAMPLE=OFF",
            "-DENABLE_TEST=OFF",
            "-DWITH_CINT2_INTERFACE=ON",
            "-DWITH_FORTRAN=ON",
        ],
    ),
    "xc": (
        "xc-7.0.0",
        "https://gitlab.com/libxc/libxc",
        [
            "-DBUILD_TESTING=OFF",
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DDISABLE_FORTRAN=ON",
            "-DENABLE_FORTRAN=OFF",
            "-DENABLE_PYTHON=OFF",
            "-DDISABLE_KXC=ON",
            "-DDISABLE_LXC=ON",
        ],
    ),
}


def run(command, **options):
    subprocess.run(command, check=True, **options)


def output(command):
    return subprocess.run(
        command, check=True, capture_output=True, text=True
    ).stdout.strip()


def library(name, sources, work, prefix):
    folder, url, options = LIBRARIES[name]
    source = sources / folder
    if not source.is_dir():
        raise SystemExit(
            f"{source} is missing: unpack {folder} from {url} there, or pass --sources"
        )
    build = work / name
    run(
        [
            "emcmake",
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            f"-DCMAKE_C_FLAGS={FLAGS}",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DBUILD_SHARED_LIBS=OFF",
            *options,
        ]
    )
    run(["cmake", "--build", str(build), "-j", str(os.cpu_count())])
    run(["cmake", "--install", str(build)])


def patch_runtime(copy):
    """Let the runtime invoke parallel regions capturing up to ``MICROTASK_ARGS`` variables."""
    path = copy / "system/lib/openmp/src/z_Linux_util.cpp"
    text = path.read_text()
    if f"microtask_t{MICROTASK_ARGS}" in text:
        return
    types = "".join(
        f"typedef void (*microtask_t{n})(int *, int *{', void *' * n});\n"
        for n in range(16, MICROTASK_ARGS + 1)
    )
    cases = "".join(
        f"  case {n}:\n    (*(microtask_t{n})pkfn)(&gtid, &tid, {', '.join(f'p_argv[{i}]' for i in range(n))});\n"
        "    break;\n"
        for n in range(16, MICROTASK_ARGS + 1)
    )
    anchor = "// we really only need the case with 1 argument"
    if text.count(anchor) != 1 or "Too many args to microtask" not in text:
        raise SystemExit(
            f"{path}: the microtask invoker changed upstream; update patch_runtime"
        )
    text = text.replace(anchor, types + "\n" + anchor)
    first_case = text.index("  case 0:\n", text.index("Too many args to microtask"))
    path.write_text(text[:first_case] + cases + text[first_case:])


def patch_wasm64(copy):
    """Teach the runtime 64-bit WebAssembly: upstream knows only wasm32, which it also takes to mean 32-bit words."""
    source = copy / "system/lib/openmp/src"
    edits = {
        "kmp_platform.h": [
            (
                "#if defined(__wasm32__)\n#define KMP_ARCH_WASM 1\n",
                (
                    "#if defined(__wasm64__)\n#define KMP_ARCH_WASM32 0\n#else\n#define KMP_ARCH_WASM32 1\n#endif\n"
                    "#if defined(__wasm32__) || defined(__wasm64__)\n#define KMP_ARCH_WASM 1\n"
                ),
            ),
            (
                "(KMP_ARCH_X86 || KMP_ARCH_ARM || KMP_ARCH_MIPS || KMP_ARCH_WASM ||           \\\n",
                "(KMP_ARCH_X86 || KMP_ARCH_ARM || KMP_ARCH_MIPS || (KMP_ARCH_WASM && KMP_ARCH_WASM32) || \\\n",
            ),
        ],
        "kmp_os.h": [
            (
                "#if KMP_ARCH_X86 || KMP_ARCH_ARM || KMP_ARCH_MIPS || KMP_ARCH_WASM ||          \\\n",
                "#if KMP_ARCH_X86 || KMP_ARCH_ARM || KMP_ARCH_MIPS || (KMP_ARCH_WASM && KMP_ARCH_WASM32) || \\\n",
            ),
            (
                "#elif KMP_ARCH_X86_64 || KMP_ARCH_PPC64 || KMP_ARCH_AARCH64 ||                 \\\n",
                "#elif KMP_ARCH_X86_64 || KMP_ARCH_PPC64 || KMP_ARCH_AARCH64 || KMP_ARCH_WASM || \\\n",
            ),
            (
                "#if KMP_ARCH_X86 || KMP_ARCH_ARM || KMP_ARCH_WASM || KMP_ARCH_PPC\n",
                "#if KMP_ARCH_X86 || KMP_ARCH_ARM || (KMP_ARCH_WASM && KMP_ARCH_WASM32) || KMP_ARCH_PPC\n",
            ),
            (
                "#if KMP_ARCH_X86 || KMP_ARCH_MIPS || KMP_ARCH_WASM || KMP_ARCH_PPC",
                "#if KMP_ARCH_X86 || KMP_ARCH_MIPS || (KMP_ARCH_WASM && KMP_ARCH_WASM32) || KMP_ARCH_PPC",
            ),
        ],
        # the GCC-compatible entry points pick their loop width the same way
        "kmp_gsupport.cpp": [
            (
                "#if KMP_ARCH_X86 || KMP_ARCH_ARM || KMP_ARCH_MIPS || KMP_ARCH_WASM ||          \\\n",
                "#if KMP_ARCH_X86 || KMP_ARCH_ARM || KMP_ARCH_MIPS || (KMP_ARCH_WASM && KMP_ARCH_WASM32) || \\\n",
            ),
        ],
    }
    for name, replacements in edits.items():
        path = source / name
        text = path.read_text()
        if "KMP_ARCH_WASM32" in text:
            continue
        for old, new in replacements:
            if text.count(old) != 1:
                raise SystemExit(
                    f"{path}: {old!r} changed upstream; update patch_wasm64"
                )
            text = text.replace(old, new)
        path.write_text(text)


def openmp(work, prefix):
    """libopenmp.a, built by compiling a small OpenMP program with a patched copy of Emscripten."""
    upstream = Path(output(["em-config", "EMSCRIPTEN_ROOT"]))
    copy = work / "emscripten"
    if not copy.exists():
        shutil.copytree(
            upstream,
            copy,
            symlinks=True,
            ignore=shutil.ignore_patterns("cache", "test", "site", "docs"),
        )
        for path in [copy, *copy.rglob("*")]:
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | 0o200)
    script = copy / "tools/system_libs.py"
    script.write_text(
        script.read_text().replace(
            "'-Wno-unused-but-set-global'", "'-Wno-unknown-warning-option'"
        )
    )
    patch_runtime(copy)
    patch_wasm64(copy)
    environment = dict(
        os.environ,
        EM_CACHE=str(work / "emcache"),
        EM_LLVM_ROOT=output(["em-config", "LLVM_ROOT"]),
        EM_BINARYEN_ROOT=output(["em-config", "BINARYEN_ROOT"]),
        EM_NODE_JS=output(["em-config", "NODE_JS"]).strip("[]'\"").split("', '")[0],
    )
    probe = work / "probe.c"
    probe.write_text(
        "int main(void) {\n#pragma omp parallel\n    {}\n    return 0;\n}\n"
    )
    run(
        [
            "python3",
            str(copy / "emcc.py"),
            "-fopenmp",
            "-pthread",
            "-m64",
            str(probe),
            "-o",
            str(work / "probe.js"),
        ],
        env=environment,
    )
    built = next((work / "emcache").rglob("wasm64-emscripten/**/libopenmp*.a"))
    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    shutil.copy(built, prefix / "lib/libopenmp.a")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "what", nargs="*", help="any of cint, xc, openmp; all by default"
    )
    parser.add_argument("--prefix", type=Path, default=ROOT / "build_wasm_deps/install")
    parser.add_argument(
        "--sources", type=Path, default=Path.home() / ".cache/gdft/kernels/src"
    )
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    work = prefix.parent / "threads"
    work.mkdir(parents=True, exist_ok=True)
    for name in args.what or ["cint", "xc", "openmp"]:
        openmp(work, prefix) if name == "openmp" else library(
            name, args.sources, work, prefix
        )
        print(f"{name}: installed under {prefix}")


if __name__ == "__main__":
    main()
