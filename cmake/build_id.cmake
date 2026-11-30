# writes the build id header of g16: the revision of the source tree and the date of its commit
execute_process(COMMAND git -C "${SRC}" describe --always --dirty RESULT_VARIABLE status OUTPUT_VARIABLE rev
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git -C "${SRC}" log -1 --format=%cd "--date=format:%e-%b-%Y" OUTPUT_VARIABLE date
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT status EQUAL 0)
    set(rev unknown)
endif()
get_filename_component(_bid_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_bid_dir}")
file(WRITE "${OUT}.tmp" "#define G16_BUILD \"gdft-${rev}\"\n#define G16_BUILD_DATE \"${date}\"\n")
configure_file("${OUT}.tmp" "${OUT}" COPYONLY)
