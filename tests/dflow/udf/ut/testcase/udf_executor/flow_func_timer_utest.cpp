/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 *
 * Description: read file from txt file
 */

#include <string>
#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#include "mockcpp/mockcpp.hpp"
#define private public
#include "flow_func/flow_func_timer.h"
#undef private

using namespace std;
namespace FlowFunc {
class FLOW_FUNC_TIMER_UTEST : public testing::Test {
 protected:
  virtual void SetUp()
    {
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
    }
};

TEST_F(FLOW_FUNC_TIMER_UTEST, timer_test)
{
    FlowFuncTimer::Instance().Init(0);
    int32_t ret = FlowFuncTimer::Instance().StartTimer(nullptr, 100, false);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_PARAM_INVALID);
    ret = FlowFuncTimer::Instance().StopTimer(nullptr);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_PARAM_INVALID);
    void *handle = FlowFuncTimer::Instance().CreateTimer(nullptr);
    EXPECT_EQ(handle, nullptr);
    handle = FlowFuncTimer::Instance().CreateTimer([]() { return; });
    ret = FlowFuncTimer::Instance().StartTimer(handle, 100, false);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = FlowFuncTimer::Instance().StopTimer(handle);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = FlowFuncTimer::Instance().DeleteTimer(handle);
    uint64_t timestamp = FlowFuncTimer::Instance().GetCurrentTimestamp();
    EXPECT_NE(timestamp, 0);
    MOCKER(halEschedSubmitEvent).expects(once()).will(returnValue(DRV_ERROR_NONE));
    FlowFuncTimer::Instance().TriggerTimerEvent(0);
    FlowFuncTimer::Instance().Finalize();
}

TEST_F(FLOW_FUNC_TIMER_UTEST, loop_thread_test)
{
    FlowFuncTimer timer;
    std::shared_ptr<TimerInfo> timerInfo1 = std::make_shared<TimerInfo>();
    timerInfo1->is_start = false;
    timerInfo1->timer_id = 1;
    timerInfo1->invoke_by_worker = true;
    timerInfo1->timer_callback = [](){};
    timer.timer_info_map_[0] = timerInfo1;
    std::shared_ptr<TimerInfo> timerInfo2 = std::make_shared<TimerInfo>();
    timerInfo2->is_start = true;
    timerInfo2->timer_id = 2;
    timerInfo2->oneshot_flag = true;
    timerInfo1->invoke_by_worker = true;
    timerInfo2->timer_callback = [](){};
    timer.timer_info_map_[1] = timerInfo2;
    std::shared_ptr<TimerInfo> timerInfo3 = std::make_shared<TimerInfo>();
    timerInfo3->is_start = true;
    timerInfo3->oneshot_flag = false;
    timerInfo3->timer_id = 3;
    timerInfo1->invoke_by_worker = true;
    timerInfo3->timer_callback = [](){};
    timer.timer_info_map_[2] = timerInfo3;
    timer.ProcessEachTimerInContext();
    EXPECT_EQ(timer.timer_info_map_[1]->is_start, false);
}

TEST_F(FLOW_FUNC_TIMER_UTEST, invoke_by_worker_false)
{
    FlowFuncTimer timer;
    std::shared_ptr<TimerInfo> timerInfo1 = std::make_shared<TimerInfo>();
    timerInfo1->is_start = true;
    timerInfo1->timer_id = 1;
    timerInfo1->invoke_by_worker = false;
    int testValue = 0;
    timerInfo1->timer_callback = [&testValue]() { testValue = 100; };
    timer.timer_info_map_[0] = timerInfo1;
    timer.ProcessEachTimerInContext();
    EXPECT_EQ(testValue, 100);
}
}
