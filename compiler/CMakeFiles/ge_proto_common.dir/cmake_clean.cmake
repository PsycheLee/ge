file(REMOVE_RECURSE
  "libge_proto_common.a"
  "libge_proto_common.pdb"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/ge_proto_common.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
