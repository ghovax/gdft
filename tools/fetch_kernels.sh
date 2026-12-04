#!/bin/bash
# Fetch, verify, and natively build the libcint + libxc kernels that g16 and
# test_mol need (a fresh clone cannot build them: there is no fetch path, and
# the guards silently skip them). Pinned tarballs, sha256-verified, installed
# to ~/.cache/gdft/kernels by default (the first CMake hint path).
#
# Usage: tools/fetch_kernels.sh [--prefix DIR] [--force] [--check] [--dry-run]
#   --prefix DIR  install root (default ~/.cache/gdft/kernels); honours DESTDIR-free layout include/, lib/
#   --force       allow deleting build dirs and overwriting an existing install (refused by default)
#   --check       verify-only: report present/missing headers+libs, change nothing, nonzero when incomplete
#   --dry-run     print every command without executing it
#
# Native cmake build only (never emcmake): -pthread plus the 64-bit-only macOS/Linux ABI, per the
# CMakeLists:90 rule that every object must be threaded 64-bit code. FORTRAN is off: stock macOS ships no
# gfortran and only the C APIs are linked (wasm keeps its own flags in cmake/wasm_deps.py).
set -eu

PREFIX="${HOME}/.cache/gdft/kernels"
FORCE=0
CHECK=0
DRYRUN=0
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"

CINT_NAME="cint-6.1.3"
CINT_URL="https://github.com/sunqm/libcint/archive/refs/tags/v6.1.3.tar.gz"
CINT_SHA="e4d977d4aeb4d5b87639ea57a2d2f1d5c1001f3f94e480b08c297a6cbc186f27"
XC_NAME="xc-7.0.0"
XC_URL="https://gitlab.com/libxc/libxc/-/archive/7.0.0/libxc-7.0.0.tar.gz"
XC_SHA="8d4e343041c9cd869833822f57744872076ae709a613c118d70605539fb13a77"
# Source URLs reused from cmake/wasm_deps.py; tags confirmed live (cint v6.1.3, libxc 7.0.0) and the hashes
# below were verified byte-identical against fresh downloads of these URLs. The wasm script pins the same
# versions as git checkouts; this script pins the equivalent release tarballs for a fetch path.

log() { printf '%s\n' "$*"; }
die() { printf 'fetch_kernels: error: %s\n' "$*" >&2; exit 1; }

# Print every command; execute it unless --dry-run was given.
run() {
    printf '+ %s\n' "$*";
    if [ "$DRYRUN" -eq 0 ]; then
        "$@"
    fi
}

usage() { sed -n '2,12p' "$0"; exit "${1:-0}"; }

while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix) PREFIX="${2:?--prefix needs a directory}"; shift 2;;
        --prefix=*) PREFIX="${1#--prefix=}"; shift;;
        --force) FORCE=1; shift;;
        --check) CHECK=1; shift;;
        --dry-run) DRYRUN=1; shift;;
        -h|--help) usage 0;;
        *) die "unknown argument: $1 (see --help)";;
    esac
done

[ "$(uname)" = "Darwin" ] || [ "$(uname)" = "Linux" ] || die "unsupported OS: $(uname) (macOS/Linux only)"
case "$(uname -m)" in
    x86_64|arm64|aarch64) ;;
    *) die "32-bit ABI $(uname -m) rejected: kernels require the 64-bit memory rule (CMakeLists:90)";;
esac

need() { command -v "$1" >/dev/null 2>&1 || die "missing tool: $1"; }
need curl; need cmake; need make; need tar; need mkdir; need cut

check_sha() { # file want — real command, so --dry-run prints it verbatim and skips it
    _got="$(sha256_of "$1")"
    [ "$_got" = "$2" ] || die "sha256 mismatch for $1: got $_got, want $2 (refusing to build)"
}

sha256_of() {
    if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
    elif command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else die "no sha256 tool (need shasum or sha256sum)"; fi
}

have() { [ -e "$1" ]; }
report1() { if have "$1"; then log "present: $1"; else log "MISSING: $1"; fi; }

# Verify-only mode: report headers+libs, change nothing.
if [ "$CHECK" -eq 1 ]; then
    log "install root: $PREFIX"
    report1 "$PREFIX/include/cint.h"
    report1 "$PREFIX/include/xc.h"
    if ls "$PREFIX"/lib/libcint.* >/dev/null 2>&1; then log "present: $PREFIX/lib/libcint.*"; else log "MISSING: $PREFIX/lib/libcint.*"; fi
    if ls "$PREFIX"/lib/libxc.* >/dev/null 2>&1; then log "present: $PREFIX/lib/libxc.*"; else log "MISSING: $PREFIX/lib/libxc.*"; fi
    if have "$PREFIX/include/cint.h" && have "$PREFIX/include/xc.h" \
        && ls "$PREFIX"/lib/libcint.* >/dev/null 2>&1 && ls "$PREFIX"/lib/libxc.* >/dev/null 2>&1; then
        log "install complete"
    else
        log "install incomplete"; exit 1
    fi
    exit 0
fi

# Safety: never delete or overwrite an existing install without --force.
if have "$PREFIX/include/cint.h" || have "$PREFIX/include/xc.h" \
    || ls "$PREFIX"/lib/libcint.* >/dev/null 2>&1 || ls "$PREFIX"/lib/libxc.* >/dev/null 2>&1; then
    if [ "$FORCE" -eq 0 ]; then
        die "existing install under $PREFIX (pass --force to delete and rebuild it)"
    fi
    log "note: --force wipes build dirs and overwrites $PREFIX/{include,lib}"
fi

fetch() { # name url sha256
    tb="$PREFIX/src/$1.tar.gz"
    if have "$tb"; then
        log "reuse tarball: $tb"
    else
        run curl -fsSL -o "$tb" "$2"
    fi
    run check_sha "$tb" "$3"
    if [ "$DRYRUN" -eq 0 ]; then log "sha256 ok: $1"; fi
    if [ ! -d "$PREFIX/src/$1" ]; then
        run mkdir -p "$PREFIX/src/$1"
        run tar -xzf "$tb" -C "$PREFIX/src/$1" --strip-components=1
    else
        log "reuse source dir: $PREFIX/src/$1"
    fi
}

build_lib() { # name + cmake options...
    name="$1"; shift
    build="$PREFIX/build/$name"
    if [ "$FORCE" -eq 1 ] && [ -d "$build" ]; then
        run rm -rf "$build"
    fi
    run mkdir -p "$build"
    # Native (never emcmake) Release build: -pthread plus the 64-bit-only host ABI.
    run cmake -S "$PREFIX/src/$name" -B "$build" \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="-pthread" \
        "$@"
    run cmake --build "$build" -j "$JOBS"
    run cmake --install "$build"
}

run mkdir -p "$PREFIX/src" "$PREFIX/build"
fetch "$CINT_NAME" "$CINT_URL" "$CINT_SHA"
fetch "$XC_NAME" "$XC_URL" "$XC_SHA"
build_lib "$CINT_NAME" \
    -DENABLE_EXAMPLE=OFF \
    -DENABLE_TEST=OFF \
    -DWITH_CINT2_INTERFACE=ON \
    -DWITH_FORTRAN=OFF
build_lib "$XC_NAME" \
    -DBUILD_TESTING=OFF \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DDISABLE_FORTRAN=ON \
    -DENABLE_FORTRAN=OFF \
    -DENABLE_PYTHON=OFF \
    -DDISABLE_KXC=OFF \
    -DDISABLE_LXC=ON
if [ "$DRYRUN" -eq 0 ]; then log "installed libcint + libxc to $PREFIX (headers: include/cint.h include/xc.h)"; fi
