cmake_minimum_required(VERSION 3.20)
project(gdft C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

file(GLOB_RECURSE GDFT_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c")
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
    set_source_files_properties(src/runtime.c src/integrals/cint3c.c src/integrals/contract.c PROPERTIES COMPILE_OPTIONS "-mrelaxed-simd")
endif()
if(GDFT_SHARED)
add_library(gdft SHARED ${GDFT_SOURCES})
else()
    add_library(gdft STATIC ${GDFT_SOURCES})
endif()

target_include_directories(gdft
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft"
)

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
# the metric factorization and the optimizer need the written order of operations
set_source_files_properties(src/integrals/metric.c src/drv/opt.c src/drv/ic.c
    PROPERTIES COMPILE_OPTIONS "-fno-associative-math;-fsigned-zeros;-ftrapping-math")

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
endif()

# Profile-guided build in two passes over one build directory: generate, train on one thread, then use.
set(GDFT_PGO "" CACHE STRING "Profile-guided optimization pass: generate, use, or empty")
set(GDFT_PGO_DIR "${CMAKE_BINARY_DIR}/pgo" CACHE PATH "Profile directory")
if(GDFT_PGO STREQUAL "generate")
    target_compile_options(gdft PRIVATE -fprofile-generate=${GDFT_PGO_DIR})
    target_link_options(gdft PRIVATE -fprofile-generate=${GDFT_PGO_DIR})
elseif(GDFT_PGO STREQUAL "use")
    target_compile_options(gdft PRIVATE -fprofile-use=${GDFT_PGO_DIR})
    target_link_options(gdft PRIVATE -fprofile-use=${GDFT_PGO_DIR})
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        target_compile_options(gdft PRIVATE -fprofile-partial-training -Wno-missing-profile)
    endif()
elseif(NOT GDFT_PGO STREQUAL "")
    message(FATAL_ERROR "GDFT_PGO must be generate, use or empty")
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
    if(OpenMP_C_FOUND)
        target_link_libraries(gdft PRIVATE OpenMP::OpenMP_C)
    endif()
endif()
target_link_libraries(gdft PRIVATE m)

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
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    set(GDFT_BLAS_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
endif()

enable_testing()
foreach(tname test_runtime test_scf test_xc test_ints test_analysis test_chem test_pcm test_nddo test_basis test_excited test_geom)
    add_executable(${tname} "tests/${tname}.c")
    target_include_directories(${tname} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_link_libraries(${tname} PRIVATE gdft m ${GDFT_BLAS_LIBS})
    if(EMSCRIPTEN)
        target_link_options(${tname} PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
    endif()
    add_test(NAME ${tname} COMMAND ${tname})
endforeach()

# Gaussian input reader of the g16 front end; its test needs neither libcint nor libxc
add_library(gdft_gjf STATIC app/g16/gjf.c app/g16/lex.c app/g16/link0.c app/g16/route.c app/g16/mol.c app/g16/zmat.c app/g16/solvent.c)
target_include_directories(gdft_gjf PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/app/g16")
target_link_libraries(gdft_gjf PUBLIC gdft m)
add_executable(formchk "app/formchk/main.c")
target_include_directories(formchk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(formchk PRIVATE gdft)
if(EMSCRIPTEN)
    target_link_options(formchk PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
endif()
foreach(tname test_gjf test_trc test_ckpt test_gbs test_fuzz_gjf)
    add_executable(${tname} "tests/${tname}.c")
    target_include_directories(${tname} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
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
target_include_directories(test_gbs PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_gbs PRIVATE GDFT_BASIS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/basis")

if(EMSCRIPTEN)
find_path(CINT_INC cint.h HINTS "${CMAKE_CURRENT_SOURCE_DIR}/build_wasm_deps/install/include" NO_CMAKE_FIND_ROOT_PATH)
find_library(CINT_LIB cint HINTS "${CMAKE_CURRENT_SOURCE_DIR}/build_wasm_deps/install/lib" NO_CMAKE_FIND_ROOT_PATH)
else()
find_path(CINT_INC cint.h HINTS "$ENV{HOME}/.cache/gdft/kernels/include" "/tmp/gdft-cache-zen3/include")
find_library(CINT_LIB cint HINTS "$ENV{HOME}/.cache/gdft/kernels/lib" "/tmp/gdft-cache-zen3/lib")
endif()
if(CINT_INC AND CINT_LIB AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_shells.c")
    add_executable(test_shells "tests/test_shells.c")
    target_include_directories(test_shells PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${CINT_INC}")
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
if(CINT_INC AND CINT_LIB AND XC_INC AND XC_LIB AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mol.c")
    add_executable(test_mol "tests/test_mol.c")
    target_include_directories(test_mol PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${CINT_INC}" "${XC_INC}")
    target_link_libraries(test_mol PRIVATE gdft m ${GDFT_BLAS_LIBS} "${CINT_LIB}" "${XC_LIB}")
    target_compile_options(test_mol PRIVATE ${GDFT_KERNEL_FLAGS})
    if(EMSCRIPTEN)
        target_link_options(test_mol PRIVATE -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=4194304)
    endif()
    add_test(NAME test_mol COMMAND test_mol)
    set_tests_properties(test_mol PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
if(CINT_INC AND CINT_LIB AND XC_INC AND XC_LIB)
    # job setup, checkpoint reuse and step execution, shared by the g16 binary and the driver test
    add_library(gdft_app STATIC app/g16/setup.c app/g16/report.c app/g16/restart.c app/g16/run.c app/g16/orient.c app/g16/pop.c
        app/g16/berny.c app/g16/archive.c app/g16/basis.c app/g16/tdlog.c
        app/g16/mixed.c app/g16/freq.c)
    set(G16_GEN "${CMAKE_CURRENT_BINARY_DIR}/gen")
    add_custom_target(g16_build_id BYPRODUCTS "${G16_GEN}/build_id.h"
        COMMAND ${CMAKE_COMMAND} "-DSRC=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUT=${G16_GEN}/build_id.h"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake")
    add_dependencies(gdft_app g16_build_id)
    target_include_directories(gdft_app PRIVATE "${G16_GEN}")
    if(EMSCRIPTEN)
        target_compile_definitions(gdft_app PRIVATE G16_BASIS_DIR="/basis")
    else()
        target_compile_definitions(gdft_app PRIVATE G16_BASIS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/basis")
    endif()
    target_include_directories(gdft_app PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CINT_INC}" "${XC_INC}"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_link_libraries(gdft_app PUBLIC gdft_gjf gdft m ${GDFT_BLAS_LIBS} "${CINT_LIB}" "${XC_LIB}")
    target_compile_options(gdft_app PRIVATE ${GDFT_KERNEL_FLAGS})
    if(EMSCRIPTEN)
        add_executable(gdft_g16_wasm "app/g16/wasm_main.c")
        set_target_properties(gdft_g16_wasm PROPERTIES OUTPUT_NAME gdft_g16 SUFFIX ".mjs")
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
            "-sEXPORTED_FUNCTIONS=['_rw_g16_start','_rw_g16_step','_rw_g16_free']"
            "-sEXPORTED_RUNTIME_METHODS=['FS','ccall','cwrap']"
            --embed-file "${CMAKE_CURRENT_SOURCE_DIR}/basis@/basis"
        )
    else()
    add_library(gdft_g16_lib SHARED app/g16/setup.c app/g16/report.c app/g16/restart.c app/g16/run.c app/g16/orient.c app/g16/pop.c app/g16/berny.c app/g16/archive.c app/g16/basis.c app/g16/tdlog.c app/g16/mixed.c app/g16/freq.c)
    set_target_properties(gdft_g16_lib PROPERTIES OUTPUT_NAME gdft_g16)
    add_dependencies(gdft_g16_lib g16_build_id)
    target_include_directories(gdft_g16_lib PRIVATE "${G16_GEN}" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${CINT_INC}" "${XC_INC}")
    target_compile_definitions(gdft_g16_lib PRIVATE G16_BASIS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/basis")
    target_link_libraries(gdft_g16_lib PUBLIC gdft_gjf gdft m ${GDFT_BLAS_LIBS} "${CINT_LIB}" "${XC_LIB}")
    target_compile_options(gdft_g16_lib PRIVATE ${GDFT_KERNEL_FLAGS})
    find_program(GDFT_PYTHON python3)
    if(GDFT_PYTHON)
      add_custom_command(
        OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_ffi.py"
        COMMAND "${GDFT_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_gen.py"
        DEPENDS
          "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/app/g16/g16.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_gen.py"
        COMMENT "Generating Python FFI bindings (ffi/python/gdft/_ffi.py)"
      )
      add_custom_target(gdft_python_ffi ALL DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/ffi/python/gdft/_ffi.py")
    endif()
    add_executable(gdft_g16 "app/g16/main.c")
    set_target_properties(gdft_g16 PROPERTIES OUTPUT_NAME g16)
    target_link_libraries(gdft_g16 PRIVATE gdft_app)
    add_executable(test_drv "tests/test_drv.c")
    target_include_directories(test_drv PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_link_libraries(test_drv PRIVATE gdft_app)
    add_test(NAME test_drv COMMAND test_drv)
    add_executable(test_cli "tests/test_cli.c")
    target_include_directories(test_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${CMAKE_CURRENT_SOURCE_DIR}/app/g16")
    target_link_libraries(test_cli PRIVATE gdft_app m)
    add_test(NAME test_cli COMMAND test_cli $<TARGET_FILE:gdft_g16>)
    if(OpenMP_C_FOUND)
        target_link_libraries(gdft_g16 PRIVATE OpenMP::OpenMP_C)
    endif()
    endif()
else()
    message(STATUS "libcint or libxc not found: g16 is not built")
endif()
