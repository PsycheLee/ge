if (PRODUCT_SIDE STREQUAL "device")
    add_subdirectory(seccomp)
endif()

add_subdirectory(stackcore)
