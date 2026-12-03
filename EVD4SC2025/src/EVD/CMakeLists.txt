
file(GLOB CODE_SOURCES "*.cu")

set(_EVD_MKL_ROOT_HINTS "$ENV{MKLROOT}" "$ENV{CONDA_PREFIX}")
find_path(EVD_MKL_INCLUDE_DIR
          NAMES mkl_lapacke.h
          HINTS ${_EVD_MKL_ROOT_HINTS}
          PATH_SUFFIXES include)
find_library(EVD_MKL_GF_ILP64_LIBRARY
             NAMES mkl_gf_ilp64
             HINTS ${_EVD_MKL_ROOT_HINTS}
             PATH_SUFFIXES lib lib/intel64)
find_library(EVD_MKL_GNU_THREAD_LIBRARY
             NAMES mkl_gnu_thread
             HINTS ${_EVD_MKL_ROOT_HINTS}
             PATH_SUFFIXES lib lib/intel64)
find_library(EVD_MKL_CORE_LIBRARY
             NAMES mkl_core
             HINTS ${_EVD_MKL_ROOT_HINTS}
             PATH_SUFFIXES lib lib/intel64)

if(NOT EVD_MKL_INCLUDE_DIR OR
   NOT EVD_MKL_GF_ILP64_LIBRARY OR
   NOT EVD_MKL_GNU_THREAD_LIBRARY OR
   NOT EVD_MKL_CORE_LIBRARY)
    message(FATAL_ERROR
            "EVD requires oneMKL development files. Set MKLROOT or activate a Conda environment containing mkl-devel.")
endif()

message(STATUS "EVD oneMKL include: ${EVD_MKL_INCLUDE_DIR}")

foreach(SRC ${CODE_SOURCES})
    get_filename_component(NAME ${SRC} NAME_WE)
    message(${NAME})
    add_executable(${NAME} "${NAME}.cu")
    set_property(TARGET ${NAME}
            PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    
    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/util/inc)
    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/api/inc)
    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/inc)

    target_link_libraries(${NAME} my_api_shared_lib)
    target_link_libraries(${NAME} curand cusolver cublas)


    if(${NAME} STREQUAL "myEVD" OR ${NAME} STREQUAL "myEVD_fp32")
        target_compile_definitions(${NAME} PRIVATE MKL_ILP64)
        target_include_directories(${NAME} PRIVATE ${EVD_MKL_INCLUDE_DIR})
        target_link_libraries(${NAME}
                              ${EVD_MKL_GF_ILP64_LIBRARY}
                              ${EVD_MKL_GNU_THREAD_LIBRARY}
                              ${EVD_MKL_CORE_LIBRARY}
                              gomp
                              "-fopenmp")
    endif()
    

endforeach()
