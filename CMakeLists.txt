cmake_minimum_required(VERSION 3.20)
# one -lm on a link line: Apple ld reports a repeated library
if(POLICY CMP0156)
    cmake_policy(SET CMP0156 NEW)
endif()
project(gdft C)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(GDFT_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(GDFT_TSAN "Enable ThreadSanitizer" OFF)
option(GDFT_OPT_REMARKS "Emit Clang vectorization and unroll remarks" OFF)
if(GDFT_ASAN)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()
if(GDFT_TSAN)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
endif()

# pgauss line and message catalogues compiled to C tables at build time
add_executable(pg_gentbl app/gentbl/main.c)
if(EMSCRIPTEN)
    target_link_options(pg_gentbl PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1)
endif()
set(PG_TBL "${CMAKE_CURRENT_BINARY_DIR}/gen/pg_tbl.c")
file(GLOB PG_LINES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/data/pgauss/lines/*.toml")
list(SORT PG_LINES)
set(PG_CORE "${CMAKE_CURRENT_SOURCE_DIR}/data/pgauss/lines/core.toml")
set(PG_GENERIC "${CMAKE_CURRENT_SOURCE_DIR}/data/pgauss/lines/generic.toml")
list(REMOVE_ITEM PG_LINES "${PG_CORE}" "${PG_GENERIC}")
set(PG_LINES "${PG_CORE}" ${PG_LINES} "${PG_GENERIC}")
add_custom_command(OUTPUT "${PG_TBL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/gen"
    COMMAND pg_gentbl "${PG_TBL}" "${CMAKE_CURRENT_SOURCE_DIR}/data/pgauss/catalogue.toml" ${PG_LINES}
    DEPENDS pg_gentbl "${CMAKE_CURRENT_SOURCE_DIR}/data/pgauss/catalogue.toml" ${PG_LINES}
    VERBATIM)
file(GLOB_RECURSE PG_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/pgauss/*.c")
file(GLOB_RECURSE GDFT_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c")
if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "WASI")
    option(GDFT_SHARED "Build shared library" OFF)
else()
    option(GDFT_SHARED "Build shared library" ON)
endif()
# every object of the browser module is built for threads and 64-bit memory
if(EMSCRIPTEN)
    add_compile_options(-pthread -m64)
    add_link_options(-m64)
    # relaxed SIMD FMA in the register-blocked kernels; native builds are untouched
    set_source_files_properties(src/core/runtime.c src/integrals/cint3c.c src/integrals/contract.c PROPERTIES COMPILE_OPTIONS "-mrelaxed-simd")
endif()
if(GDFT_SHARED)
add_library(gdft SHARED ${GDFT_SOURCES} "${PG_TBL}")
else()
    add_library(gdft STATIC ${GDFT_SOURCES} "${PG_TBL}")
endif()

target_include_directories(gdft
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft"
)

# Optional GPU backend (Metal on Apple Silicon, CUDA on NVIDIA, HIP on AMD, WebGPU in WASM, CPU fallback otherwise)
set(GDFT_GPU "AUTO" CACHE STRING "GPU backend: AUTO, METAL, CUDA, HIP, WEBGPU, or OFF")
set(GDFT_GPU_LIBS "")
if(EMSCRIPTEN AND NOT GDFT_GPU STREQUAL "OFF" AND (GDFT_GPU STREQUAL "AUTO" OR GDFT_GPU STREQUAL "WEBGPU"))
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/kernels.wgsl")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/kernels.wgsl" _gdft_wgsl_hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _gdft_wgsl_bytes "${_gdft_wgsl_hex}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gdft_wgsl_src.h"
        "static const char GDFT_WGSL_KERNEL_SRC[] = { ${_gdft_wgsl_bytes} 0x00 };
")
    target_include_directories(gdft PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(gdft PUBLIC GDFT_GPU_WEBGPU)
    message(STATUS "gdft GPU backend: WebGPU (WGSL compute shaders)")
elseif(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "WASI" AND NOT GDFT_GPU STREQUAL "OFF")
    if(APPLE AND (GDFT_GPU STREQUAL "AUTO" OR GDFT_GPU STREQUAL "METAL"))
        enable_language(OBJC)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/kernels.metal")
        file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/kernels.metal" _gdft_metal_hex HEX)
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _gdft_metal_bytes "${_gdft_metal_hex}")
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gdft_metal_src.h"
            "static const char GDFT_METAL_KERNEL_SRC[] = { ${_gdft_metal_bytes} 0x00 };\n")
        target_sources(gdft PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/metal.m")
        set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/metal.m"
            PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        target_include_directories(gdft PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        target_compile_definitions(gdft PRIVATE GDFT_GPU_METAL)
        set(GDFT_GPU_LIBS "-framework Foundation" "-framework Metal" "-framework MetalPerformanceShaders")
        target_link_libraries(gdft PRIVATE ${GDFT_GPU_LIBS})
        message(STATUS "gdft GPU backend: Metal + MPS (Apple Silicon unified memory)")
    elseif(GDFT_GPU STREQUAL "CUDA" OR GDFT_GPU STREQUAL "AUTO")
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            enable_language(CUDA)
            target_sources(gdft PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/cuda.cu")
            target_compile_definitions(gdft PRIVATE GDFT_GPU_CUDA)
            set(GDFT_GPU_LIBS CUDA::cudart CUDA::cublas)
            target_link_libraries(gdft PRIVATE ${GDFT_GPU_LIBS})
            message(STATUS "gdft GPU backend: CUDA + cuBLAS")
        elseif(GDFT_GPU STREQUAL "CUDA")
            message(FATAL_ERROR "GDFT_GPU=CUDA requested but CUDAToolkit was not found")
        endif()
    endif()
    if(NOT GDFT_GPU_LIBS AND (GDFT_GPU STREQUAL "HIP" OR GDFT_GPU STREQUAL "AUTO"))
        find_package(hip QUIET)
        find_package(rocblas QUIET)
        if(hip_FOUND AND rocblas_FOUND)
            enable_language(HIP)
            target_sources(gdft PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/hip.hip")
            target_compile_definitions(gdft PRIVATE GDFT_GPU_HIP)
            set(GDFT_GPU_LIBS hip::device roc::rocblas)
            target_link_libraries(gdft PRIVATE ${GDFT_GPU_LIBS})
            message(STATUS "gdft GPU backend: HIP + rocBLAS")
        elseif(GDFT_GPU STREQUAL "HIP")
            message(FATAL_ERROR "GDFT_GPU=HIP requested but hip/rocblas were not found")
        endif()
    endif()
endif()

# -ffast-math minus its finite-math and reciprocal parts: NaN and infinity guards must survive, and divisions stay divisions
set(GDFT_MATH_FLAGS -fno-math-errno -fno-trapping-math -fno-signed-zeros -fassociative-math)
option(GDFT_WASM_SIMD "Enable WebAssembly SIMD128" ON)
if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "WASI" OR CMAKE_SYSTEM_PROCESSOR MATCHES "wasm")
    if(GDFT_WASM_SIMD)
        set(GDFT_ARCH_FLAG -msimd128)
    else()
        set(GDFT_ARCH_FLAG "")
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(GDFT_ARCH_FLAG -mcpu=native)
else()
    set(GDFT_ARCH_FLAG -march=native)
endif()
set(GDFT_KERNEL_FLAGS -O3 ${GDFT_ARCH_FLAG} ${GDFT_MATH_FLAGS})
target_compile_options(gdft PRIVATE ${GDFT_KERNEL_FLAGS} -fPIC)
if(GDFT_OPT_REMARKS AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(gdft PRIVATE -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass=loop-unroll)
endif()
# the metric factorization and the optimizer need the written order of operations
set_source_files_properties(src/integrals/metric.c src/drv/opt/opt.c src/drv/opt/hess.c src/drv/opt/ic.c
    PROPERTIES COMPILE_OPTIONS "-fno-associative-math;-fsigned-zeros;-ftrapping-math")
set_source_files_properties(${PG_SOURCES} "${PG_TBL}"
    PROPERTIES
        COMPILE_OPTIONS "-Wall;-Wextra;-fno-associative-math;-fsigned-zeros"
        COMPILE_DEFINITIONS "_GNU_SOURCE;_DEFAULT_SOURCE;_DARWIN_C_SOURCE")

# Direct binding inside the shared library: no interposition, no procedure-linkage calls between its own functions.
include(CheckCCompilerFlag)
check_c_compiler_flag(-fno-semantic-interposition GDFT_HAS_NO_INTERPOSITION)
if(GDFT_HAS_NO_INTERPOSITION AND NOT APPLE)
    target_compile_options(gdft PRIVATE -fno-semantic-interposition)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(gdft PRIVATE -Wl,-Bsymbolic-functions)
endif()
include(CheckIPOSupported)
check_ipo_supported(RESULT GDFT_HAS_IPO LANGUAGES C)
option(GDFT_LTO "Link-time optimization of libgdft" ON)
if(GDFT_LTO AND GDFT_HAS_IPO AND NOT EMSCRIPTEN)
    set_property(TARGET gdft PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        target_link_options(gdft PRIVATE -flto=auto)
    endif()
endif()

# Profile-guided build: defaults to auto (uses existing profile in GDFT_PGO_DIR when present),
# or explicit generate / use / off. Run  for a full 2-pass PGO build.
set(GDFT_PGO "auto" CACHE STRING "Profile-guided optimization pass: auto, generate, use, or off")
set(GDFT_PGO_DIR "${CMAKE_BINARY_DIR}/pgo" CACHE PATH "Profile directory")
file(GLOB _GDFT_PGO_DATA "${GDFT_PGO_DIR}/*.gcda" "${GDFT_PGO_DIR}/*.profdata" "${GDFT_PGO_DIR}/*/*.gcda")
if(GDFT_PGO STREQUAL "generate")
    target_compile_options(gdft PRIVATE -fprofile-generate=${GDFT_PGO_DIR})
    target_link_options(gdft PRIVATE -fprofile-generate=${GDFT_PGO_DIR})
elseif(GDFT_PGO STREQUAL "use" OR (GDFT_PGO STREQUAL "auto" AND _GDFT_PGO_DATA))
    target_compile_options(gdft PRIVATE -fprofile-use=${GDFT_PGO_DIR})
    target_link_options(gdft PRIVATE -fprofile-use=${GDFT_PGO_DIR})
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        target_compile_options(gdft PRIVATE -fprofile-partial-training -Wno-missing-profile)
    endif()
elseif(NOT GDFT_PGO STREQUAL "auto" AND NOT GDFT_PGO STREQUAL "off" AND NOT GDFT_PGO STREQUAL "")
    message(FATAL_ERROR "GDFT_PGO must be auto, generate, use, off, or empty")
endif()

option(GDFT_TRACE "Compile trace spans into libgdft; recording still needs gdft_trc_start" ON)
if(NOT GDFT_TRACE)
    target_compile_definitions(gdft PUBLIC GDFT_NO_TRACE)
endif()

if(EMSCRIPTEN)
    # Emscripten's own OpenMP runtime over web workers, patched and built by cmake/wasm_deps.py, which also
    # builds libcint and libxc: every object of the module must be compiled with -pthread and 64-bit memory.
    set(GDFT_WASM_OMP "${CMAKE_CURRENT_SOURCE_DIR}/build_wasm_deps/install/lib/libopenmp.a" CACHE FILEPATH "libopenmp.a")
    if(NOT EXISTS "${GDFT_WASM_OMP}")
        message(STATUS "Building the WebAssembly OpenMP runtime")
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/wasm_deps.py" openmp
                        COMMAND_ERROR_IS_FATAL ANY)
    endif()
    target_compile_options(gdft PUBLIC -fopenmp -pthread)
    target_link_libraries(gdft PUBLIC "${GDFT_WASM_OMP}")
    target_link_options(gdft PUBLIC -pthread)
else()
    find_package(OpenMP)
    if(APPLE AND NOT OpenMP_C_FOUND)
        foreach(_omp_root "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
            if(EXISTS "${_omp_root}/include/omp.h" AND EXISTS "${_omp_root}/lib/libomp.dylib")
                set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${_omp_root}/include")
                set(OpenMP_C_LIB_NAMES "omp")
                set(OpenMP_omp_LIBRARY "${_omp_root}/lib/libomp.dylib")
                find_package(OpenMP)
                break()
            endif()
        endforeach()
    endif()
    if(OpenMP_C_FOUND)
        target_link_libraries(gdft PRIVATE OpenMP::OpenMP_C)
    endif()
endif()
target_link_libraries(gdft PRIVATE m ${CMAKE_DL_LIBS})

add_executable(pgauss_cli app/pgauss/main.c)
set_target_properties(pgauss_cli PROPERTIES OUTPUT_NAME pgauss)
target_compile_definitions(pgauss_cli PRIVATE _GNU_SOURCE _DEFAULT_SOURCE _DARWIN_C_SOURCE)
target_compile_options(pgauss_cli PRIVATE -Wall -Wextra)
target_link_libraries(pgauss_cli PRIVATE gdft m)
if(EMSCRIPTEN)
    target_link_options(pgauss_cli PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1)
endif()

if(EMSCRIPTEN)
    set(GDFT_BLAS_LIBS "")
elseif(APPLE)
    set(GDFT_BLAS_LIBS "-framework Accelerate")
    add_compile_definitions(ACCELERATE_NEW_LAPACK ACCELERATE_LAPACK_ILP64)
elseif(GDFT_OPENBLAS64)
    # path to a 64-bit-integer OpenBLAS; its headers sit next to the lib directory
    get_filename_component(GDFT_OB_DIR "${GDFT_OPENBLAS64}" DIRECTORY)
    include_directories(BEFORE "${GDFT_OB_DIR}/../include")
    set(GDFT_BLAS_LIBS "${GDFT_OPENBLAS64}" gomp pthread gfortran m)
    add_compile_definitions(GDFT_ILP64)
else()
    if(NOT BLA_VENDOR)
        set(BLA_VENDOR OpenBLAS)
        find_package(BLAS QUIET)
        if(BLAS_FOUND)
            add_compile_definitions(GDFT_HAVE_OPENBLAS)
        else()
            set(BLA_VENDOR Intel10_64lp)
            find_package(BLAS QUIET)
            if(NOT BLAS_FOUND)
                unset(BLA_VENDOR)
            endif()
        endif()
    endif()
    if(BLAS_FOUND)
        find_package(LAPACK REQUIRED)
        set(GDFT_BLAS_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    else()
        include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/openblas.cmake")
        include_directories(BEFORE "${GDFT_OPENBLAS_INC}")
        set(GDFT_BLAS_LIBS "${GDFT_OPENBLAS_LIB}" gomp pthread gfortran m)
        add_compile_definitions(GDFT_HAVE_OPENBLAS)
    endif()
endif()

if(NOT SKBUILD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ctest_cases.cmake")
    option(GDFT_BUILD_TESTS "Build C/CTest test executables" ON)
else()
    option(GDFT_BUILD_TESTS "Build C/CTest test executables" OFF)
endif()

if(GDFT_BUILD_TESTS)
enable_testing()
set(_gdft_unit_tests
    core/test_runtime
    core/test_ints_scf
    core/test_hpc_la
    core/test_sublin_la
    core/test_basis
    core/test_chem
    integrals/test_ints
    xc/test_xc
    scf/test_scf
    scf/test_excited
    scf/test_pcm
    scf/test_nddo
    geom/test_geom
    analysis/test_analysis
    analysis/test_lotus
    gpu/test_gpu
)
foreach(_tpath ${_gdft_unit_tests})
    get_filename_component(tname "${_tpath}" NAME)
    add_executable(${tname} "tests/${_tpath}.c")
    target_include_directories(${tname} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
    target_link_libraries(${tname} PRIVATE gdft m ${GDFT_BLAS_LIBS})
    if(EMSCRIPTEN)
        target_link_options(${tname} PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
    endif()
    add_test(NAME ${tname} COMMAND ${tname})
endforeach()
endif()

# Gaussian input reader of the g16 front end; its test needs neither libcint nor libxc
add_library(gdft_gjf STATIC app/g16/gjf.c app/g16/lex.c app/g16/link0.c app/g16/route.c app/g16/iop.c app/g16/mol.c app/g16/zmat.c app/g16/solvent.c)
target_include_directories(gdft_gjf PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/app/g16")
target_link_libraries(gdft_gjf PUBLIC gdft m)
add_executable(formchk "app/formchk/main.c")
target_include_directories(formchk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(formchk PRIVATE gdft)
if(EMSCRIPTEN)
    target_link_options(formchk PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
endif()
if(GDFT_BUILD_TESTS)
set(_gdft_aux_tests
    app/test_gjf
    app/test_fuzz_gjf
    trc/test_trc
    ckpt/test_ckpt
    core/test_gbs
)
foreach(_tpath ${_gdft_aux_tests})
    get_filename_component(tname "${_tpath}" NAME)
    add_executable(${tname} "tests/${_tpath}.c")
    target_include_directories(${tname} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
    target_link_libraries(${tname} PRIVATE gdft)
    if(EMSCRIPTEN)
        target_link_options(${tname} PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
    endif()
    add_test(NAME ${tname} COMMAND ${tname})
endforeach()
# libm reaches test_gjf through the reader; naming it twice makes Apple's linker warn
target_link_libraries(test_gjf PRIVATE gdft_gjf)
target_link_libraries(test_fuzz_gjf PRIVATE gdft_gjf)
target_link_libraries(test_trc PRIVATE m)
target_link_libraries(test_ckpt PRIVATE m)
target_link_libraries(test_gbs PRIVATE m)
target_compile_definitions(test_gbs PRIVATE GDFT_BASIS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/basis")

set(_pg_unit_tests
    test_chem
    test_ckpt
    test_cli
    test_core
    test_inp
    test_log
    test_re
    test_route
    test_sym
)
foreach(_pgt ${_pg_unit_tests})
    string(REPLACE "test_" "test_pg_" _pgt_target "${_pgt}")
    add_executable(${_pgt_target} "tests/pgauss/${_pgt}.c")
    target_include_directories(${_pgt_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests/pgauss")
    target_compile_definitions(${_pgt_target} PRIVATE _GNU_SOURCE _DEFAULT_SOURCE _DARWIN_C_SOURCE)
    target_compile_options(${_pgt_target} PRIVATE -Wall -Wextra)
    target_link_libraries(${_pgt_target} PRIVATE gdft m)
    if(EMSCRIPTEN)
        target_link_options(${_pgt_target} PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1)
    endif()
    if(_pgt STREQUAL "test_cli")
        add_test(NAME ${_pgt_target} COMMAND ${_pgt_target} $<TARGET_FILE:pgauss_cli>)
    else()
        add_test(NAME ${_pgt_target} COMMAND ${_pgt_target})
    endif()
endforeach()
endif()

if(EMSCRIPTEN)
find_path(CINT_INC cint.h HINTS "${CMAKE_CURRENT_SOURCE_DIR}/build_wasm_deps/install/include" NO_CMAKE_FIND_ROOT_PATH)
find_library(CINT_LIB cint HINTS "${CMAKE_CURRENT_SOURCE_DIR}/build_wasm_deps/install/lib" NO_CMAKE_FIND_ROOT_PATH)
else()
find_path(CINT_INC cint.h HINTS "$ENV{HOME}/.cache/gdft/kernels/include" "/tmp/gdft-cache-zen3/include")
find_library(CINT_LIB cint HINTS "$ENV{HOME}/.cache/gdft/kernels/lib" "/tmp/gdft-cache-zen3/lib")
endif()
if(CINT_INC AND CINT_LIB AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/integrals/test_shells.c")
    add_executable(test_shells "tests/integrals/test_shells.c")
    target_include_directories(test_shells PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common" "${CINT_INC}")
    target_link_libraries(test_shells PRIVATE gdft m ${GDFT_BLAS_LIBS} "${CINT_LIB}")
    target_compile_options(test_shells PRIVATE ${GDFT_KERNEL_FLAGS})
    if(EMSCRIPTEN)
        target_link_options(test_shells PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
    endif()
    add_test(NAME test_shells COMMAND test_shells)
endif()

if(EMSCRIPTEN)
find_path(XC_INC xc.h HINTS "${CMAKE_CURRENT_SOURCE_DIR}/build_wasm_deps/install/include" NO_CMAKE_FIND_ROOT_PATH)
find_library(XC_LIB xc HINTS "${CMAKE_CURRENT_SOURCE_DIR}/build_wasm_deps/install/lib" NO_CMAKE_FIND_ROOT_PATH)
else()
find_path(XC_INC xc.h HINTS "$ENV{HOME}/.cache/gdft/kernels/include" "/tmp/gdft-cache-zen3/include")
find_library(XC_LIB xc HINTS "$ENV{HOME}/.cache/gdft/kernels/lib" "/tmp/gdft-cache-zen3/lib")
endif()
# Automatic kernel fetch (native builds only): when the hints above miss and GDFT_FETCH_KERNELS is on,
# tools/fetch_kernels.sh builds libcint+libxc into the build tree (never the home cache), then the find
# below re-runs against that prefix. GDFT_FETCH_KERNELS=OFF restores the skip-silently behavior exactly;
# wasm builds never reach this block (their kernels come from cmake/wasm_deps.py).
option(GDFT_FETCH_KERNELS "Auto-fetch libcint/libxc at configure time when not found" ON)
if(NOT EMSCRIPTEN AND GDFT_FETCH_KERNELS AND (NOT CINT_INC OR NOT CINT_LIB OR NOT XC_INC OR NOT XC_LIB))
    find_program(GDFT_FETCH_BASH bash)
    if(NOT GDFT_FETCH_BASH)
        message(FATAL_ERROR "bash not found for the kernel auto-fetch: install bash, or run tools/fetch_kernels.sh --prefix <dir> by hand and re-configure")
    endif()
    message(STATUS "libcint/libxc not found: fetching into ${CMAKE_BINARY_DIR}/kernels")
    execute_process(
        COMMAND "${GDFT_FETCH_BASH}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/fetch_kernels.sh"
            --prefix "${CMAKE_BINARY_DIR}/kernels"
        RESULT_VARIABLE GDFT_FETCH_RC
        OUTPUT_VARIABLE GDFT_FETCH_OUT
        ERROR_VARIABLE GDFT_FETCH_ERR)
    if(NOT GDFT_FETCH_RC EQUAL 0)
        message(FATAL_ERROR "kernel auto-fetch failed (rc=${GDFT_FETCH_RC}): run tools/fetch_kernels.sh --prefix ${CMAKE_BINARY_DIR}/kernels [--force] by hand, then re-configure (or -DGDFT_FETCH_KERNELS=OFF to skip g16). Fetch output: ${GDFT_FETCH_ERR}${GDFT_FETCH_OUT}")
    endif()
    find_path(CINT_INC cint.h HINTS "${CMAKE_BINARY_DIR}/kernels/include" NO_DEFAULT_PATH)
    find_library(CINT_LIB cint HINTS "${CMAKE_BINARY_DIR}/kernels/lib" NO_DEFAULT_PATH)
    find_path(XC_INC xc.h HINTS "${CMAKE_BINARY_DIR}/kernels/include" NO_DEFAULT_PATH)
    find_library(XC_LIB xc HINTS "${CMAKE_BINARY_DIR}/kernels/lib" NO_DEFAULT_PATH)
endif()
if(CINT_INC AND CINT_LIB AND XC_INC AND XC_LIB AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/drv/test_mol.c")
    add_executable(test_mol "tests/drv/test_mol.c")
    target_include_directories(test_mol PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common" "${CINT_INC}" "${XC_INC}")
    target_compile_definitions(test_mol PRIVATE GDFT_BASIS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/basis")
    target_link_libraries(test_mol PRIVATE gdft m ${GDFT_BLAS_LIBS} "${CINT_LIB}" "${XC_LIB}")
    target_compile_options(test_mol PRIVATE ${GDFT_KERNEL_FLAGS})
    if(EMSCRIPTEN)
        target_link_options(test_mol PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
    endif()
    add_test(NAME test_mol COMMAND test_mol)
    set_tests_properties(test_mol PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME test_mol_slow COMMAND test_mol --slow)
    set_tests_properties(test_mol_slow PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" LABELS "slow")
endif()
if(CINT_INC AND CINT_LIB AND XC_INC AND XC_LIB)
    # job setup, checkpoint reuse and step execution, shared by the g16 binary, shared library and driver test
    add_library(gdft_app_obj OBJECT app/g16/setup.c app/g16/report.c app/g16/restart.c app/g16/run.c app/g16/orient.c app/g16/pop.c
        app/g16/berny.c app/g16/archive.c app/g16/basis.c app/g16/tdlog.c
        app/g16/mixed.c app/g16/freq.c app/g16/api_exec.c)
    set_target_properties(gdft_app_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set(G16_GEN "${CMAKE_CURRENT_BINARY_DIR}/gen")
    add_custom_target(g16_build_id BYPRODUCTS "${G16_GEN}/build_id.h"
        COMMAND ${CMAKE_COMMAND} "-DSRC=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUT=${G16_GEN}/build_id.h"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake")
    add_dependencies(gdft_app_obj g16_build_id)
    target_include_directories(gdft_app_obj PRIVATE "${G16_GEN}" "${CMAKE_CURRENT_SOURCE_DIR}/app/g16"
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/common" "${CINT_INC}" "${XC_INC}")
    if(EMSCRIPTEN)
        target_compile_definitions(gdft_app_obj PRIVATE G16_BASIS_DIR="/basis")
    else()
        target_compile_definitions(gdft_app_obj PRIVATE G16_BASIS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/basis")
    endif()
    target_compile_options(gdft_app_obj PRIVATE ${GDFT_KERNEL_FLAGS})
    add_library(gdft_app STATIC $<TARGET_OBJECTS:gdft_app_obj>)
    target_include_directories(gdft_app PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CINT_INC}" "${XC_INC}")
    target_link_libraries(gdft_app PUBLIC gdft_gjf gdft m ${GDFT_BLAS_LIBS} "${CINT_LIB}" "${XC_LIB}")
    if(EMSCRIPTEN)
        add_executable(gdft_g16_wasm "app/g16/wasm_main.c")
        set_target_properties(gdft_g16_wasm PROPERTIES OUTPUT_NAME gdft_g16 SUFFIX ".mjs")
        set_property(TARGET gdft_g16_wasm APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/webgpu_pre.js")
        target_link_libraries(gdft_g16_wasm PRIVATE gdft_app m)
        target_link_options(gdft_g16_wasm PRIVATE
            -O3 -msimd128 -mrelaxed-simd
            -sMODULARIZE=1 -sEXPORT_ES6=1 -sINVOKE_RUN=0
            -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sSTACK_SIZE=4194304
            -sMAXIMUM_MEMORY=16GB
            # one web worker per logical core, started before the calculation blocks its thread
            -pthread -sPTHREAD_POOL_SIZE=navigator.hardwareConcurrency -sENVIRONMENT=web,worker,node
            # a refused allocation is reported by size (wasm_main.c)
            -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign
            "-sEXPORTED_FUNCTIONS=['_rw_g16_start','_rw_g16_step','_rw_g16_free','_rw_g16_set_device','_rw_g16_gpu_selftest']"
            "-sEXPORTED_RUNTIME_METHODS=['FS','ccall','cwrap']"
            --pre-js "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/webgpu_pre.js"
            --embed-file "${CMAKE_CURRENT_SOURCE_DIR}/basis@/basis"
        )
    else()
    add_library(gdft_g16_lib SHARED $<TARGET_OBJECTS:gdft_app_obj>)
    set_target_properties(gdft_g16_lib PROPERTIES OUTPUT_NAME gdft_g16)
    target_link_libraries(gdft_g16_lib PUBLIC gdft_gjf gdft m ${GDFT_BLAS_LIBS} "${CINT_LIB}" "${XC_LIB}")
    file(GLOB PG_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/pgauss/*.h")
    find_program(GDFT_PYTHON python3)
    if(GDFT_PYTHON)
      add_custom_command(
        OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_ffi.py"
        COMMAND "${GDFT_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_gen.py"
        DEPENDS
          "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft/gdft_api.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft/gdft_mat.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/include/pgauss.h"
          ${PG_HEADERS}
          "${CMAKE_CURRENT_SOURCE_DIR}/app/g16/g16.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_gen.py"
        COMMENT "Generating Python FFI bindings (ffi/python/gdft/_ffi.py)"
      )
      add_custom_target(gdft_python_ffi ALL DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_ffi.py")
    endif()
    add_executable(gdft_g16 "app/g16/main.c")
    set_target_properties(gdft_g16 PROPERTIES OUTPUT_NAME g16)
    target_link_libraries(gdft_g16 PRIVATE gdft_app)
    if(GDFT_BUILD_TESTS)
    add_executable(test_api "tests/drv/test_api.c")
    target_include_directories(test_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/app/g16" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
    target_link_libraries(test_api PRIVATE gdft_app)
    add_test(NAME test_api COMMAND test_api)
    set_tests_properties(test_api PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_resp_spec.c")
        add_executable(test_resp_spec "tests/core/test_resp_spec.c")
        target_include_directories(test_resp_spec PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/app/g16" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
        target_link_libraries(test_resp_spec PRIVATE gdft_app)
        add_test(NAME test_resp_spec COMMAND test_resp_spec)
        set_tests_properties(test_resp_spec PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_sublin_mat.c")
        add_executable(test_sublin_mat "tests/core/test_sublin_mat.c")
        target_include_directories(test_sublin_mat PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/app/g16" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
        target_link_libraries(test_sublin_mat PRIVATE gdft_app)
        add_test(NAME test_sublin_mat COMMAND test_sublin_mat)
        set_tests_properties(test_sublin_mat PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_spec_nqd.c")
        add_executable(test_spec_nqd "tests/core/test_spec_nqd.c")
        target_include_directories(test_spec_nqd PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/app/g16" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
        target_link_libraries(test_spec_nqd PRIVATE gdft_app)
        add_test(NAME test_spec_nqd COMMAND test_spec_nqd)
        set_tests_properties(test_spec_nqd PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_freq_opt.c")
        add_executable(test_freq_opt "tests/core/test_freq_opt.c")
        target_include_directories(test_freq_opt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/app/g16" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
        target_link_libraries(test_freq_opt PRIVATE gdft_app)
        add_test(NAME test_freq_opt COMMAND test_freq_opt)
        set_tests_properties(test_freq_opt PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/test_resource_util.c")
        add_executable(test_resource_util "tests/core/test_resource_util.c")
        target_include_directories(test_resource_util PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/app/g16" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
        target_link_libraries(test_resource_util PRIVATE gdft_app)
        add_test(NAME test_resource_util COMMAND test_resource_util)
        set_tests_properties(test_resource_util PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" RUN_SERIAL TRUE)
    endif()
    # twin of tests/drv/mp2/test_mp2_parts.py: the library and front end with mp2.c replaced by a copy that records its stages, as a
    # test and as the library the oracle loads
    if(NOT EMSCRIPTEN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/drv/mp2/test_mp2_parts.c")
        get_target_property(_probe_lib gdft SOURCES)
        list(FILTER _probe_lib EXCLUDE REGEX "drv/mp2/hess(_df)?\\.c$")
        get_target_property(_probe_app gdft_app_obj SOURCES)
        get_target_property(_probe_gjf gdft_gjf SOURCES)
        add_library(mp2_probe_obj OBJECT ${_probe_lib} ${_probe_app} ${_probe_gjf})
        add_library(mp2_probe SHARED "tests/drv/mp2/test_mp2_parts.c")
        target_compile_definitions(mp2_probe PRIVATE GDFT_PROBE_LIB)
        add_executable(test_mp2_parts "tests/drv/mp2/test_mp2_parts.c")
        add_dependencies(mp2_probe_obj g16_build_id)
        foreach(_t mp2_probe_obj mp2_probe test_mp2_parts)
            set_target_properties(${_t} PROPERTIES POSITION_INDEPENDENT_CODE ON)
            target_include_directories(${_t} PRIVATE $<TARGET_PROPERTY:gdft,INCLUDE_DIRECTORIES>
                $<TARGET_PROPERTY:gdft_app_obj,INCLUDE_DIRECTORIES> "${CMAKE_CURRENT_SOURCE_DIR}/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/app/g16" "${CMAKE_CURRENT_SOURCE_DIR}/tests/common" "${CINT_INC}" "${XC_INC}")
            target_compile_definitions(${_t} PRIVATE $<TARGET_PROPERTY:gdft,COMPILE_DEFINITIONS>
                $<TARGET_PROPERTY:gdft_app_obj,COMPILE_DEFINITIONS>)
            target_compile_options(${_t} PRIVATE $<TARGET_PROPERTY:gdft,COMPILE_OPTIONS>)
            if(OpenMP_C_FOUND)
                target_link_libraries(${_t} PRIVATE OpenMP::OpenMP_C)
            endif()
        endforeach()
        foreach(_t mp2_probe test_mp2_parts)
            target_link_libraries(${_t} PRIVATE mp2_probe_obj m ${GDFT_BLAS_LIBS} ${GDFT_GPU_LIBS} "${CINT_LIB}" "${XC_LIB}")
        endforeach()
        add_test(NAME test_mp2_parts COMMAND test_mp2_parts)
    endif()
    set(_gdft_drv_tests
        drv/scf/test_drv_scf
        drv/hess/test_drv_hess
        drv/mp2/test_drv_mp2
        drv/cc/test_drv_cc
        core/test_posthf
        core/test_corr_qed
        core/test_sublin_corr
        drv/td/test_drv_td
        drv/opt/test_drv_opt
        drv/solv/test_drv_solv
        drv/prop/test_drv_prop
        drv/test_drv_env
        drv/test_drv_fail
        core/test_opt_api
        core/test_scaling
        core/test_mat_ad
    )
    foreach(_tpath ${_gdft_drv_tests})
        get_filename_component(tname "${_tpath}" NAME)
        add_executable(${tname} "tests/${_tpath}.c")
        target_include_directories(${tname} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/common")
        target_link_libraries(${tname} PRIVATE gdft_app)
        add_test(NAME ${tname} COMMAND ${tname})
    endforeach()
    set_tests_properties(test_scaling PROPERTIES RUN_SERIAL TRUE)
    set_tests_properties(test_hpc_la PROPERTIES RUN_SERIAL TRUE)
    set_tests_properties(test_sublin_corr test_sublin_la test_sublin_mat PROPERTIES RUN_SERIAL TRUE)
    add_executable(test_cli "tests/app/test_cli.c")
    target_include_directories(test_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/common" "${CMAKE_CURRENT_SOURCE_DIR}/app/g16")
    target_link_libraries(test_cli PRIVATE gdft_app m)
    add_test(NAME test_cli COMMAND test_cli $<TARGET_FILE:gdft_g16>)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tests/ctest_cases.cmake")
    endif()
    if(OpenMP_C_FOUND)
        target_link_libraries(gdft_g16 PRIVATE OpenMP::OpenMP_C)
    endif()
    endif()
else()
    message(STATUS "libcint or libxc not found: g16 is not built")
endif()

if(SKBUILD)
    if(APPLE)
        set(_gdft_rpath "@loader_path")
    else()
        set(_gdft_rpath "$ORIGIN")
    endif()
    set_target_properties(gdft PROPERTIES INSTALL_RPATH "${_gdft_rpath}" BUILD_WITH_INSTALL_RPATH ON)
    install(TARGETS gdft LIBRARY DESTINATION gdft/_libs RUNTIME DESTINATION gdft/_libs)
    if(TARGET gdft_g16_lib)
        set_target_properties(gdft_g16_lib PROPERTIES INSTALL_RPATH "${_gdft_rpath}" BUILD_WITH_INSTALL_RPATH ON)
        install(TARGETS gdft_g16_lib LIBRARY DESTINATION gdft/_libs RUNTIME DESTINATION gdft/_libs)
        get_filename_component(_cint_dir "${CINT_LIB}" DIRECTORY)
        get_filename_component(_xc_dir "${XC_LIB}" DIRECTORY)
        file(GLOB _cint_libs "${_cint_dir}/libcint*.dylib" "${_cint_dir}/libcint.so*")
        file(GLOB _xc_libs "${_xc_dir}/libxc*.dylib" "${_xc_dir}/libxc.so*")
        if(_cint_libs)
            install(FILES ${_cint_libs} DESTINATION gdft/_libs)
        endif()
        if(_xc_libs)
            install(FILES ${_xc_libs} DESTINATION gdft/_libs)
        endif()
    endif()
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/basis/" DESTINATION gdft/basis FILES_MATCHING PATTERN "*.gbs" PATTERN "*.ecp")
endif()
