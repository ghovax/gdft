cmake_minimum_required(VERSION 3.20)
project(gdft C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

file(GLOB_RECURSE GDFT_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c")
add_library(gdft SHARED ${GDFT_SOURCES})

target_include_directories(gdft
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft"
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(gdft PRIVATE -O3 -ffast-math -fPIC -mcpu=native)
else()
    target_compile_options(gdft PRIVATE -O3 -ffast-math -fPIC -march=native)
endif()

find_package(OpenMP)
if(OpenMP_C_FOUND)
    target_link_libraries(gdft PRIVATE OpenMP::OpenMP_C)
endif()
target_link_libraries(gdft PRIVATE m)

if(APPLE)
    set(GDFT_BLAS_LIBS "-framework Accelerate")
    add_compile_definitions(ACCELERATE_NEW_LAPACK ACCELERATE_LAPACK_ILP64)
else()
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    set(GDFT_BLAS_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
endif()

enable_testing()
foreach(tname test_runtime test_scf test_xc test_ints test_ana test_chem)
    add_executable(${tname} "tests/${tname}.c")
    target_include_directories(${tname} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_link_libraries(${tname} PRIVATE gdft m ${GDFT_BLAS_LIBS})
    add_test(NAME ${tname} COMMAND ${tname})
endforeach()

add_executable(gdft_bench "benchmarks/bench.c")
target_include_directories(gdft_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/gdft" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_link_libraries(gdft_bench PRIVATE gdft m ${GDFT_BLAS_LIBS})
