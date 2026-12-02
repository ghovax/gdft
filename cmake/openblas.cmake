# Auto-build static OpenBLAS (with OpenMP) into ~/.cache/gdft/openblas on Linux when no optimized BLAS is installed.
set(GDFT_OPENBLAS_VERSION "0.3.28")
set(GDFT_OPENBLAS_ROOT "$ENV{HOME}/.cache/gdft/openblas/${GDFT_OPENBLAS_VERSION}")
set(GDFT_OPENBLAS_LIB "${GDFT_OPENBLAS_ROOT}/lib/libopenblas.a")
set(GDFT_OPENBLAS_INC "${GDFT_OPENBLAS_ROOT}/include")

if(NOT EXISTS "${GDFT_OPENBLAS_LIB}")
    message(STATUS "Building OpenBLAS ${GDFT_OPENBLAS_VERSION} into ${GDFT_OPENBLAS_ROOT}...")
    set(_ob_src "${GDFT_OPENBLAS_ROOT}/src")
    set(_ob_dir "${_ob_src}/OpenBLAS-${GDFT_OPENBLAS_VERSION}")
    set(_ob_tgz "${GDFT_OPENBLAS_ROOT}/openblas.tar.gz")
    file(MAKE_DIRECTORY "${GDFT_OPENBLAS_ROOT}")
    if(NOT EXISTS "${_ob_tgz}")
        file(DOWNLOAD
            "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${GDFT_OPENBLAS_VERSION}/OpenBLAS-${GDFT_OPENBLAS_VERSION}.tar.gz"
            "${_ob_tgz}"
            STATUS _dl_status
            SHOW_PROGRESS)
        list(GET _dl_status 0 _dl_rc)
        if(NOT _dl_rc EQUAL 0)
            file(REMOVE "${_ob_tgz}")
            message(FATAL_ERROR "Failed to download OpenBLAS ${GDFT_OPENBLAS_VERSION}: ${_dl_status}")
        endif()
    endif()
    if(NOT EXISTS "${_ob_dir}/Makefile")
        file(MAKE_DIRECTORY "${_ob_src}")
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E tar xzf "${_ob_tgz}"
            WORKING_DIRECTORY "${_ob_src}"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    include(ProcessorCount)
    ProcessorCount(_ncpu)
    if(_ncpu EQUAL 0)
        set(_ncpu 4)
    endif()
    execute_process(
        COMMAND make -j${_ncpu} USE_OPENMP=1 NUM_THREADS=128 NO_SHARED=1 DYNAMIC_ARCH=1 BINARY=64
        WORKING_DIRECTORY "${_ob_dir}"
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(
        COMMAND make PREFIX=${GDFT_OPENBLAS_ROOT} USE_OPENMP=1 NO_SHARED=1 install
        WORKING_DIRECTORY "${_ob_dir}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()
