


file(GLOB CODE_SOURCES "*.cu")

find_package(OpenMP REQUIRED)

set(_SVD_MKL_ROOT_HINTS "$ENV{MKLROOT}" "$ENV{CONDA_PREFIX}")
find_path(SVD_MKL_INCLUDE_DIR
          NAMES mkl.h
          HINTS ${_SVD_MKL_ROOT_HINTS}
          PATH_SUFFIXES include)
find_library(SVD_MKL_RT_LIBRARY
             NAMES mkl_rt
             HINTS ${_SVD_MKL_ROOT_HINTS}
             PATH_SUFFIXES lib lib/intel64)

if(NOT SVD_MKL_INCLUDE_DIR OR NOT SVD_MKL_RT_LIBRARY)
    message(FATAL_ERROR
            "SVD requires oneMKL development files. Set MKLROOT or activate a Conda environment containing mkl-devel.")
endif()

message(STATUS "SVD oneMKL include: ${SVD_MKL_INCLUDE_DIR}")

foreach(SRC ${CODE_SOURCES})
    get_filename_component(NAME ${SRC} NAME_WE)
    message(${NAME})
    add_executable(${NAME} "${NAME}.cu")
    set_property(TARGET ${NAME}
            PROPERTY CUDA_SEPARABLE_COMPILATION ON)

    
    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/util/inc)
    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/api/inc)
    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/inc)

    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/util/inc/SVD)
    target_include_directories(${NAME} PRIVATE ${SVD_MKL_INCLUDE_DIR})

    target_link_libraries(${NAME} my_api_shared_lib)
    target_link_libraries(${NAME}
                          curand
                          cusolver
                          cublas
                          ${SVD_MKL_RT_LIBRARY}
                          OpenMP::OpenMP_CXX)

endforeach()
