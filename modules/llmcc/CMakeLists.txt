# FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/CMakeLists.txt
set(LLMCC_BACKEND "GGML" CACHE STRING "llmcc backend: GGML | CPU | MLX")
set_property(CACHE LLMCC_BACKEND PROPERTY STRINGS "GGML" "CPU" "MLX")

set(LLMCC_SOURCES
    src/model.cpp
)

if(LLMCC_BACKEND STREQUAL "GGML")
    list(APPEND LLMCC_SOURCES src/backend_ggml.cpp)
    set(LLMCC_BACKEND_MACRO LLMCC_BACKEND_GGML)
elseif(LLMCC_BACKEND STREQUAL "MLX")
    list(APPEND LLMCC_SOURCES src/backend_mlx.cpp)
    set(LLMCC_BACKEND_MACRO LLMCC_BACKEND_MLX)
else()
    list(APPEND LLMCC_SOURCES src/backend_cpu.cpp)
    set(LLMCC_BACKEND_MACRO LLMCC_BACKEND_CPU)
endif()

add_library(llmcc STATIC ${LLMCC_SOURCES})

# 架构注册文件通过 INTERFACE 挂载，确保链接可执行文件时静态注册不会被裁剪
target_sources(llmcc
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/arch_qwen2.cpp
)

target_include_directories(llmcc
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(llmcc
    PUBLIC
        ${LLMCC_BACKEND_MACRO}
)

if(LLMCC_BACKEND STREQUAL "GGML")
    target_link_libraries(llmcc PUBLIC ggml)
endif()
