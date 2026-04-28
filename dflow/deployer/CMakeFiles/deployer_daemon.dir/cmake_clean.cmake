file(REMOVE_RECURSE
  "../../proto_grpc/deployer/proto/deployer.pb.cc"
  "../../proto_grpc/deployer/proto/deployer.pb.h"
  "../../proto_grpc/deployer/proto/flow_model.pb.cc"
  "../../proto_grpc/deployer/proto/flow_model.pb.h"
  "../../proto_grpc/deployer/proto/ge_ir.pb.cc"
  "../../proto_grpc/deployer/proto/ge_ir.pb.h"
  "../../proto_grpc/deployer/proto/task.pb.cc"
  "../../proto_grpc/deployer/proto/task.pb.h"
  "../../proto_grpc/deployer/proto/var_manager.pb.cc"
  "../../proto_grpc/deployer/proto/var_manager.pb.h"
  "deployer_daemon"
  "deployer_daemon.pdb"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/deployer_daemon.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
