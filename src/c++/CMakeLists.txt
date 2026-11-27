cmake_minimum_required(VERSION 3.18)
project(clinical_bn_cpp_tools LANGUAGES CXX)

# C++ tools originally built against aGrUM.  Point CMake to a compatible
# installation using -DCMAKE_PREFIX_PATH=<prefix> or -DaGrUM_DIR=<config-dir>.
# Do not hard-code local user directories in a publicly shared project.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(aGrUM CONFIG REQUIRED)

# Compatibility with the aGrUM CMake configuration used by the original tools.
if(DEFINED AGRUM_USE_FILE AND EXISTS "${AGRUM_USE_FILE}")
  include("${AGRUM_USE_FILE}")
endif()
if(DEFINED AGRUM_INCLUDE_DIR AND AGRUM_INCLUDE_DIR)
  include_directories("${AGRUM_INCLUDE_DIR}")
endif()

if(MSVC)
  add_compile_definitions(
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
    _CRT_NONSTDC_NO_DEPRECATE
  )
  add_compile_options(/bigobj /utf-8 /MP)
else()
  add_compile_options(-Wall -pedantic -O3)
endif()

find_package(OpenMP QUIET COMPONENTS CXX)

include_directories("${CMAKE_CURRENT_SOURCE_DIR}/src")
file(GLOB SUPPORT_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
)

add_executable(csv2cpbayes csv2cpbayes.cpp ${SUPPORT_SOURCES})
add_executable(learnParams learnParams.cpp)
add_executable(shapley shapley.cpp ${SUPPORT_SOURCES})

foreach(tool IN ITEMS csv2cpbayes learnParams shapley)
  # Preserve the historical link target provided by aGrUM.
  target_link_libraries(${tool} PRIVATE agrum)
  if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(${tool} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endforeach()

# Compiled target names do not include the historical AIC suffix or .exe
# suffix on Unix. See the root README for the local bin/ installation steps.
