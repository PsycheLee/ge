if (PRODUCT_SIDE STREQUAL "device")
    add_subdirectory(seccomp)
endif()

add_subdirectory(driver)
add_subdirectory(stackcore)
