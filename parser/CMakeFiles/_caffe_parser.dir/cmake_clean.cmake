file(REMOVE_RECURSE
  "lib_caffe_parser.pdb"
  "lib_caffe_parser.so"
)

# Per-language clean rules from dependency scanning.
foreach(lang CXX)
  include(CMakeFiles/_caffe_parser.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
