#include <gtest/gtest.h>
#include "faker/kernel_run_context_facker.h"
#include "register/kernel_registry.h"
#include "core/utils/tensor_utils.h"
#include "exe_graph/runtime/gert_tensor_data.h"

namespace gert {
class IdentityKernelUT : public testing::Test {
 public:
  KernelRegistry &registry = KernelRegistry::GetInstance();
};

TEST_F(IdentityKernelUT, test_identity_shape_and_addr_succeed) {
  auto run_context = BuildKernelRunContext(2, 2);
  auto kernel_funcs = registry.FindKernelFuncs("IdentityShapeAndAddr");
  ASSERT_NE(kernel_funcs, nullptr);
  ASSERT_EQ(kernel_funcs->outputs_creator(nullptr, run_context), ge::GRAPH_SUCCESS);
  StorageShape shape;
  shape.MutableOriginShape().SetDimNum(1);
  shape.MutableOriginShape().SetDim(0, 8);
  shape.MutableStorageShape().SetDimNum(2);
  shape.MutableStorageShape().SetDim(0, 2);
  shape.MutableStorageShape().SetDim(1, 3);
  void *address = reinterpret_cast<void *>(0xABC);
  GertTensorData data = {address, 64U, TensorPlacement::kFollowing, -1};
  run_context.value_holder[0].Set(&shape, nullptr);
  run_context.value_holder[1].Set(&data, nullptr);
  ASSERT_EQ(kernel_funcs->run_func(run_context), ge::GRAPH_SUCCESS);
  auto output_shape = run_context.GetContext<KernelContext>()->GetOutputPointer<StorageShape>(0);
  auto output_data = run_context.GetContext<KernelContext>()->GetOutputPointer<TensorData>(1);
  ASSERT_EQ(output_shape->GetStorageShape(), shape.GetStorageShape());
  ASSERT_EQ(output_shape->GetOriginShape(), shape.GetOriginShape());
  ASSERT_EQ(output_data->GetAddr(), data.GetAddr());
  ASSERT_EQ(output_data->GetPlacement(), data.GetPlacement());
  ASSERT_EQ(output_data->GetSize(), data.GetSize());
}

TEST_F(IdentityKernelUT, test_identity_shape_succeed) {
  auto run_context = BuildKernelRunContext(1, 1);
  auto kernel_funcs = registry.FindKernelFuncs("IdentityShape");
  ASSERT_NE(kernel_funcs, nullptr);
  ASSERT_EQ(kernel_funcs->outputs_creator(nullptr, run_context), ge::GRAPH_SUCCESS);
  StorageShape shape;
  shape.MutableOriginShape().SetDimNum(1);
  shape.MutableOriginShape().SetDim(0, 8);
  shape.MutableStorageShape().SetDimNum(2);
  shape.MutableStorageShape().SetDim(0, 2);
  shape.MutableStorageShape().SetDim(1, 3);
  run_context.value_holder[0].Set(&shape, nullptr);
  ASSERT_EQ(kernel_funcs->run_func(run_context), ge::GRAPH_SUCCESS);
  auto output_shape = run_context.GetContext<KernelContext>()->GetOutputPointer<StorageShape>(0);
  ASSERT_EQ(output_shape->GetStorageShape(), shape.GetStorageShape());
  ASSERT_EQ(output_shape->GetOriginShape(), shape.GetOriginShape());
}
}  // namespace gert
