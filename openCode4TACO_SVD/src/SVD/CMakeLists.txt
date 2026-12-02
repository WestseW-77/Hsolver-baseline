


file(GLOB CODE_SOURCES "*.cu")

find_package(OpenMP REQUIRED)
# find_package(mkl REQUIRED)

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
    target_include_directories(${NAME} PRIVATE /opt/intel/oneapi/mkl/2023.2.0/include)

    target_link_directories(${NAME} PRIVATE /opt/intel/oneapi/mkl/2023.2.0/lib/intel64)



    target_link_libraries(${NAME} my_api_shared_lib)
    target_link_libraries(${NAME} curand cusolver cublas mkl_rt OpenMP::OpenMP_CXX)

endforeach()