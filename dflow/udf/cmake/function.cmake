if(NOT DEFINED install_package)
    macro(install_package)
        set(file_count 1)
        set(directory_count 1)
        foreach(arg ${ARGN})
            if (arg STREQUAL "PACKAGE")
                set (key PKG_NAME)
            elseif (arg STREQUAL "TARGETS")
                set (key TARGET_LIST)
            elseif (arg STREQUAL "FILES")
                set (key ${arg}_${file_count})
                set (prekey "FILES")
            elseif (arg STREQUAL "DIRECTORY")
                set (key ${arg}_${directory_count})
                set (prekey "DIRECTORY")
            elseif (arg STREQUAL "DESTINATION")
                if (prekey STREQUAL "FILES")
                    set (key ${prekey}_${arg}_${file_count})
                    math(EXPR file_count "${file_count}+1")
                else ()
                    set (key ${prekey}_${arg}_${directory_count})
                    math(EXPR directory_count "${directory_count}+1")
                endif()
            else ()
                list(APPEND ${key} ${arg})
            endif()
        endforeach()
        math(EXPR file_count "${file_count}-1")
        math(EXPR directory_count "${directory_count}-1")

        install(TARGETS ${TARGET_LIST}
            EXPORT ${PKG_NAME}-targets
            LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR} OPTIONAL COMPONENT opensdk
            ARCHIVE DESTINATION ${INSTALL_LIBRARY_DIR} OPTIONAL COMPONENT opensdk
            RUNTIME DESTINATION ${INSTALL_RUNTIME_DIR} OPTIONAL COMPONENT opensdk
        )

        if (file_count GREATER 0)
            foreach(i RANGE 1 ${file_count})
                install(FILES ${FILES_${i}} DESTINATION ${FILES_DESTINATION_${i}} COMPONENT opensdk EXCLUDE_FROM_ALL)
            endforeach()
        endif()

        if (directory_count GREATER 0)
            foreach(i RANGE 1 ${directory_count})
                install(DIRECTORY ${DIRECTORY_${i}} DESTINATION ${DIRECTORY_DESTINATION_${i}}
                    COMPONENT opensdk EXCLUDE_FROM_ALL
                    FILES_MATCHING 
                    PATTERN "*.h"
                    PATTERN "*.cppm")
            endforeach()
        endif()

        if (PACKAGE STREQUAL "opensdk")
            install(EXPORT ${PKG_NAME}-targets DESTINATION ${INSTALL_CONFIG_DIR}
                FILE ${PKG_NAME}-targets.cmake COMPONENT opensdk EXCLUDE_FROM_ALL
            )
            configure_package_config_file(${TOP_DIR}/cmake/config/pkg_config_template.cmake.in
                ${CMAKE_CURRENT_BINARY_DIR}/${PKG_NAME}-config.cmake
                INSTALL_DESTINATION ${INSTALL_CONFIG_DIR}
                PATH_VARS INSTALL_BASE_DIR INSTALL_INCLUDE_DIR INSTALL_LIBRARY_DIR INSTALL_RUNTIME_DIR INSTALL_CONFIG_DIR
                INSTALL_PREFIX ${CMAKE_INSTALL_PREFIX}
            )
            install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${PKG_NAME}-config.cmake
                DESTINATION ${INSTALL_CONFIG_DIR} COMPONENT opensdk EXCLUDE_FROM_ALL
            )
        endif()

        unset(PKG_NAME)
        unset(TARGET_LIST)
        if (file_count GREATER 0)
            foreach(i RANGE 1 ${file_count})
                unset(FILES_${i})
                unset(FILES_DESTINATION_${i})
            endforeach()
        endif()
        if (directory_count GREATER 0)
            foreach(i RANGE 1 ${directory_count})
                unset(DIRECTORY_${i})
                unset(DIRECTORY_DESTINATION_${i})
            endforeach()
        endif()
    endmacro(install_package)
endif()