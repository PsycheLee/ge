file(REMOVE_RECURSE
  "libes_ge_test.pdb"
  "libes_ge_test.so"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/es_ge_test_so.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
