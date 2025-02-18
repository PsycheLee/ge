
add_executable(optimize_st optimize_st.cpp)

target_link_libraries(optimize_st PUBLIC
        error_manager
        expression
        ascir
        autofuse_backend
        GTest::Main
)