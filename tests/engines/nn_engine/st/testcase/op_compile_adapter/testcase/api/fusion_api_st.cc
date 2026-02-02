#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <mockcpp/ChainingMockHelper.h>

#include "tensor_engine/fusion_api.h"
#include "te_llt_utils.h"

#define private public
#define protected public
#include "common/te_config_info.h"
#undef protected public
#undef private public

#include "ge_common/ge_api_types.h"

using namespace std;
using namespace testing;
namespace te {
namespace fusion {
class FusionApiSTest : public testing::Test
{
protected:
    static void SetUpTestCase() {
        std::cout << "FusionApiSTest SetUpTestCase" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "FusionApiSTest TearDownTestCase" << std::endl;
    }
};

TEST(FusionApiSTest, init_and_finalize)
{
    EXPECT_EQ(TbeFinalize(), true);
    InitPyHandleStub();
    TeConfigInfo::Instance().env_item_vec_[static_cast<size_t>(TeConfigInfo::EnvItem::TeParallelCompiler)] = "7";
    std::map<std::string, std::string> options;
    options.emplace(ge::SOC_VERSION, "Ascend910B1");
    bool isSupportParallel = false;
    bool* isSupportParallelCompilation = &isSupportParallel;
    EXPECT_EQ(TbeInitialize(options, isSupportParallelCompilation), true);
    EXPECT_EQ(isSupportParallel, true);
}
}
}