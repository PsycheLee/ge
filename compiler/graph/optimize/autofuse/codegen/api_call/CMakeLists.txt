add_subdirectory(broadcast)
add_subdirectory(concat)
add_subdirectory(datacopy)
add_subdirectory(elewise)
add_subdirectory(gather)
add_subdirectory(reduce)
add_subdirectory(transpose)
add_subdirectory(utils)

target_include_directories(aihac_codegen PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)