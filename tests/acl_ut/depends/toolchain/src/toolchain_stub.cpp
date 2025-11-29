/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "acl_stub.h"
#include "adx_datadump_server.h"
#include "adump_api.h"
#include "awatchdog.h"

extern "C" int AdxDataDumpServerInit();
extern "C" int AdxDataDumpServerUnInit();

int aclStub::AdxDataDumpServerInit()
{
    return 0;
}

int aclStub::AdxDataDumpServerUnInit()
{
    return 0;
}

int32_t aclStub::AdumpSetDumpConfig(Adx::DumpType dumpType, const Adx::DumpConfig &dumpConfig)
{
    return 0;
}

bool aclStub::AdumpIsDumpEnable(Adx::DumpType dumpType)
{
    return true;
}

int AdxDataDumpServerInit()
{
    return MockFunctionTest::aclStubInstance().AdxDataDumpServerInit();
}

int AdxDataDumpServerUnInit()
{
    return MockFunctionTest::aclStubInstance().AdxDataDumpServerUnInit();
}

AwdHandle AwdCreateThreadWatchdog(uint32_t moduleId, uint32_t timeout, AwatchdogCallbackFunc callback)
{
    (void)moduleId;
    (void)timeout;
    (void)callback;
    AwdThreadWatchdog *hdl = new AwdThreadWatchdog();
    return (AwdHandle)hdl;
}

void AwdDestroyThreadWatchdog(AwdHandle handle)
{
    AwdThreadWatchdog *dog = (AwdThreadWatchdog *)handle;
    delete dog;
}

namespace Adx {
    int32_t AdumpSetDumpConfig(DumpType dumpType, const DumpConfig &dumpConfig)
    {
        return MockFunctionTest::aclStubInstance().AdumpSetDumpConfig(dumpType, dumpConfig);
    }

    bool AdumpIsDumpEnable(DumpType dumpType)
    {
        return MockFunctionTest::aclStubInstance().AdumpIsDumpEnable(dumpType);
    }
}

