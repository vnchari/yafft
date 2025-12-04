set(CMAKE_CXX_STANDARD 17)

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-Og -Wextra -Wall -g3 -march=native)
endif ()

if (CMAKE_BUILD_TYPE STREQUAL "Release")
    # what it needs: -msse -mavx -mavx2 -mavx512f -mavx512dq -mfma
    add_compile_options(-O3 -Wall -Wextra -march=native -flto=thin)
endif ()

if (CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    add_compile_options(-fPIE -Wno-tautological-constant-compare -xHost)
endif()

include_directories(.)
add_library(fft fft.h fft.cpp common/number_theoretic.cpp core/kernels.cpp
        core/fft_pow2.cpp prime/fft_rader.cpp core/vector_kernels.cpp core/vector_kernels.h)
