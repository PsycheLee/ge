file(REMOVE_RECURSE
  "libes_ut_test.pdb"
  "libes_ut_test.so"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/es_ut_test_so.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
