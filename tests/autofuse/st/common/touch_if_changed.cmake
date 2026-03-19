function(compare_and_update file)
    if(NOT EXISTS "${file}")
        return()
    endif()
    
    set(backup_file "${file}.old")
    
    if(NOT EXISTS "${backup_file}")
        execute_process(COMMAND ${CMAKE_COMMAND} -E copy "${file}" "${backup_file}")
        return()
    endif()
    
    execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files "${file}" "${backup_file}"
        RESULT_VARIABLE DIFF_RESULT)
    
    if(DIFF_RESULT EQUAL 0)
        execute_process(COMMAND ${CMAKE_COMMAND} -E copy "${backup_file}" "${file}")
    else()
        execute_process(COMMAND ${CMAKE_COMMAND} -E copy "${file}" "${backup_file}")
    endif()
endfunction()

foreach(file ${FILES})
    compare_and_update(${file})
endforeach()