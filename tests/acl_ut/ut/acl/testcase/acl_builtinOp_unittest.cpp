#include <gtest/gtest.h>

#include "acl/acl.h"
#include "acl/acl_op.h"
#include "acl/ops/acl_cblas.h"
#include "common/acl_op_executor_common_inner.h"
#include "acl_stub.h"

using namespace testing;
using namespace std;

class UTEST_ACL_BuiltinOpApi : public testing::Test {
protected:
    virtual void SetUp() {
        MockFunctionTest::aclStubInstance().ResetToDefaultMock();
    }
    virtual void TearDown() {}

};

TEST_F(UTEST_ACL_BuiltinOpApi, CastOpTest)
{
    aclopHandle *handle = nullptr;
    int64_t shape[2] = {16, 32};
    aclTensorDesc *inputDesc = aclCreateTensorDesc(ACL_FLOAT16, 2, shape, ACL_FORMAT_ND);
    aclTensorDesc *outputDesc = aclCreateTensorDesc(ACL_FLOAT16, 2, shape, ACL_FORMAT_ND);
    aclDataBuffer *inputBuffer = aclCreateDataBuffer(nullptr, 0);
    aclDataBuffer *outputBuffer = aclCreateDataBuffer(nullptr, 0);

    acl::SetCastHasTruncateAttr(true);
    ASSERT_NE(aclopCreateHandleForCast(inputDesc, outputDesc, false, &handle), ACL_SUCCESS);
    ASSERT_EQ(aclopCreateHandleForCast(inputDesc, outputDesc, false,&handle), ACL_ERROR_OP_NOT_FOUND);

    ASSERT_NE(aclopCast(inputDesc, inputBuffer, outputDesc, outputBuffer, false, nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclopCast(inputDesc, inputBuffer, outputDesc, outputBuffer, false, nullptr), ACL_ERROR_OP_NOT_FOUND);

    aclDestroyTensorDesc(inputDesc);
    aclDestroyTensorDesc(outputDesc);
    aclDestroyDataBuffer(inputBuffer);
    aclDestroyDataBuffer(outputBuffer);
    aclopDestroyHandle(handle);
}