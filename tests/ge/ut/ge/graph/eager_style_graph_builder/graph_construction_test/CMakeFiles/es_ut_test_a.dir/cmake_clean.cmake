file(REMOVE_RECURSE
  "libes_ut_test.a"
  "libes_ut_test.pdb"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/es_ut_test_a.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
