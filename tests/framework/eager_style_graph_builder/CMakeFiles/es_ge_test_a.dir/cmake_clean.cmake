file(REMOVE_RECURSE
  "libes_ge_test.a"
  "libes_ge_test.pdb"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/es_ge_test_a.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
