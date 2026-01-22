#include <gtest/gtest.h>
#include "python_adapter/py_wrapper.h"
#include "python_adapter/py_object_utils.h"

using namespace std;
using namespace testing;
namespace te {
namespace fusion {
class PyObjectUtilsUt : public testing::Test {
public:
    static void SetUpTestSuite() {
        std::cout << "PyObjectUtilsUt SetUpTestSuite" << std::endl;
    }

    static void TearDownTestSuite() {
        std::cout << "PyObjectUtilsUt TearDownTestSuite" << std::endl;
    }
};

TEST(PyObjectUtilsUt, TestGenPySocInfo)
{
    PyObject *pySocInfo = PyObjectUtils::GenPySocInfo();
    AUTO_PY_DECREF(pySocInfo);
    EXPECT_NE(pySocInfo, nullptr);
}

TEST(PyObjectUtilsUt, TestGenPyOptionDict)
{
    PyObject *pyOptionDict = PyObjectUtils::GenPyOptionDict();
    AUTO_PY_DECREF(pyOptionDict);
    EXPECT_NE(pyOptionDict, nullptr);
}

TEST(PyObjectUtilsUt, TestGenPyOptionsInfo_1)
{
    TbeOpInfoPtr tbeOpInfo = std::make_shared<TbeOpInfo>("relu_0", "impl.relu", "Relu", "AiCore");
    std::vector<ConstTbeOpInfoPtr> tbeOpInfoVec = {tbeOpInfo};
    PyObject *pyOptionInfo = PyObjectUtils::GenPyOptionsInfo(tbeOpInfoVec);
    AUTO_PY_DECREF(pyOptionInfo);
    EXPECT_NE(pyOptionInfo, nullptr);
}

TEST(PyObjectUtilsUt, TestGenPyOptionsInfo_2)
{
    TbeOpInfoPtr tbeOpInfo = std::make_shared<TbeOpInfo>("relu_0", "impl.relu", "Relu", "VectorCore");
    tbeOpInfo->SetOpCoreType("AiCore");
    std::vector<ConstTbeOpInfoPtr> tbeOpInfoVec = {tbeOpInfo};
    PyObject *pyOptionInfo = PyObjectUtils::GenPyOptionsInfo(tbeOpInfoVec);
    AUTO_PY_DECREF(pyOptionInfo);
    EXPECT_NE(pyOptionInfo, nullptr);
}
}
}