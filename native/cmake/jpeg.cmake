# libjpeg-turbo refuses add_subdirectory(), so it is built as an external project from the local copy
# (SOURCE_DIR given, no download step). tools/build_jpeg.sh does it.
set(JPEG_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/../build/jpeg-${CMAKE_SYSTEM_NAME}" CACHE PATH "")
if(NOT EXISTS ${JPEG_PREFIX}/lib/libjpeg.a)
  message(FATAL_ERROR "run tools/build_jpeg.sh first: ${JPEG_PREFIX}/lib/libjpeg.a is missing")
endif()
add_library(jpeg_static STATIC IMPORTED)
set_target_properties(jpeg_static PROPERTIES IMPORTED_LOCATION ${JPEG_PREFIX}/lib/libjpeg.a
                      INTERFACE_INCLUDE_DIRECTORIES ${JPEG_PREFIX}/include)
