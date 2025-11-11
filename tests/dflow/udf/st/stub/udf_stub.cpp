/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */
#include "udf_stub.h"
#include <mutex>
#include <vector>
#include <list>
#include <map>
#include <chrono>
#include <condition_variable>
#include <atomic>
#include "securec.h"
#include "ascend_hal.h"
#include "common/udf_log.h"

namespace {
std::condition_variable condition;
std::mutex eventMutex;
std::list<event_info> eventList;

std::mutex queueMutex;
std::map<uint32_t, std::list<Mbuf *>> queueList;
std::map<uint32_t, uint32_t> queueDepth;

std::map<uint32_t, uint32_t> g_LinkQueues;

std::atomic_int32_t g_nextQueueId(0);
}

namespace FlowFunc {
void ClearStubEschedEvents() {
    std::unique_lock<std::mutex> lk(eventMutex);
    if (eventList.empty()) {
        return;
    }
    UDF_LOG_INFO("clear events size=%zu", eventList.size());
    eventList.clear();
}

uint32_t CreateQueue(uint32_t depth)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    uint32_t queueId = g_nextQueueId++;
    auto iter = queueList.find(queueId);
    if (iter == queueList.end()) {
        queueList[queueId] = {};
        queueDepth[queueId] = depth;
        return queueId;
    }
    auto &queueData = iter->second;
    for (auto mbuf:queueData) {
        halMbufFree(mbuf);
    }
    queueData.clear();
}

void DestroyQueue(uint32_t queueId)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(queueId);
    if (iter == queueList.end()) {
        return;
    }
    auto &queueData = iter->second;
    for (auto mbuf:queueData) {
        halMbufFree(mbuf);
    }
    queueList.erase(queueId);
}

int32_t LinkQueueInTest(uint32_t queueId, uint32_t linkedQueueId)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(queueId);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    iter = queueList.find(linkedQueueId);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    if (g_LinkQueues.count(queueId) != 0) {
        return DRV_ERROR_QUEUE_INNER_ERROR;
    }
    g_LinkQueues[queueId] = linkedQueueId;
    return DRV_ERROR_NONE;
}

void UnlinkQueueInTest(uint32_t queueId)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    g_LinkQueues.erase(queueId);
}
}

using namespace FlowFunc;

drvError_t halEschedWaitEvent(unsigned int devId, unsigned int grpId,
    unsigned int threadId, int timeout, struct event_info *event)
{
    if (timeout == 0) {
        return DRV_ERROR_NO_EVENT;
    }
    UDF_LOG_INFO("thread %u wait, timeout=%d", threadId, timeout);
    std::unique_lock<std::mutex> lk(eventMutex);
    condition.wait_for(lk, std::chrono::milliseconds(timeout), [] { return !eventList.empty(); });
    if (eventList.empty()) {
        UDF_LOG_INFO("thread %u wait timeout", threadId);
        return DRV_ERROR_SCHED_WAIT_TIMEOUT;
    }
    *event = eventList.front();
    eventList.pop_front();
    UDF_LOG_INFO("thread %u wait exit, event_id=%d, subevent_id=%d", threadId, event->comm.event_id,
        event->comm.subevent_id);
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEvent(unsigned int devId, struct event_summary *event)
{
    std::unique_lock<std::mutex> lk(eventMutex);
    event_info eventInfo;
    eventInfo.comm.event_id = event->event_id;
    eventInfo.comm.subevent_id = event->subevent_id;
    eventInfo.priv.msg_len = event->msg_len;
    memcpy_s(eventInfo.priv.msg, 128, event->msg, event->msg_len);
    eventList.emplace_back(eventInfo);
    condition.notify_one();
    UDF_LOG_INFO("submit event, event_id=%d, subevent_id=%d", event->event_id, event->subevent_id);
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEventToThread(unsigned int devId, struct event_summary *event)
{
    std::unique_lock<std::mutex> lk(eventMutex);
    event_info eventInfo;
    eventInfo.comm.event_id = event->event_id;
    eventInfo.comm.subevent_id = event->subevent_id;
    eventInfo.priv.msg_len = event->msg_len;
    memcpy_s(eventInfo.priv.msg, 128, event->msg, event->msg_len);
    eventList.emplace_back(eventInfo);
    condition.notify_one();
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEventBatch(unsigned int devId, SUBMIT_FLAG flag,
    struct event_summary *events, unsigned int event_num, unsigned int *succ_event_num)
{
    for (unsigned int index = 0U; index < event_num; event_num++) {
        halEschedSubmitEvent(devId, events);
    }
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubmitEventSync(unsigned int devId,
    struct event_summary *event, int timeout, struct event_reply *reply)
{
    std::unique_lock<std::mutex> lk(eventMutex);
    return DRV_ERROR_NONE;
}

int halMbufAllocEx(uint64_t size, unsigned int align, unsigned long flag, int grp_id, Mbuf **mbuf)
{
    MbufStImpl *mbufImpl = new(std::nothrow)MbufStImpl();
    memset_s(mbufImpl, sizeof(MbufStImpl), 0, sizeof(MbufStImpl));
    mbufImpl->mbufSize = size;
    *mbuf = reinterpret_cast<Mbuf *>(mbufImpl);

    UDF_LOG_INFO("--------alloc mbuf=%p, size=%lu", *mbuf, size);
    return DRV_ERROR_NONE;
}

int halMbufCopyRef(Mbuf *mbuf, Mbuf **newMbuf)
{
    MbufStImpl *srcMbufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    MbufStImpl *newMbufImpl = new(std::nothrow)MbufStImpl();
    memcpy_s(newMbufImpl, sizeof(MbufStImpl), srcMbufImpl, sizeof(MbufStImpl));
    *newMbuf = reinterpret_cast<Mbuf *>(newMbufImpl);
    UDF_LOG_INFO("--------copy alloc mbuf=%p, size=%lu", newMbufImpl, newMbufImpl->mbufSize);
    return DRV_ERROR_NONE;
}

int halMbufFree(Mbuf *mbuf)
{
    UDF_LOG_INFO("--------free alloc mbuf=%p", mbuf);

    MbufStImpl *mbufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    delete mbufImpl;
    return DRV_ERROR_NONE;
}

int halMbufGetBuffAddr(Mbuf *mbuf, void **buf)
{
    MbufStImpl *mbufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    *buf = &(mbufImpl->tensorDesc);
    return DRV_ERROR_NONE;
}

int halMbufGetBuffSize(Mbuf *mbuf, uint64_t *totalSize)
{
    MbufStImpl *mbufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    *totalSize = mbufImpl->mbufSize;
    return DRV_ERROR_NONE;
}

int halMbufSetDataLen(Mbuf *mbuf, uint64_t len)
{
    MbufStImpl *mbufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    mbufImpl->mbufSize = len;
    return DRV_ERROR_NONE;
}

int halMbufGetPrivInfo(Mbuf *mbuf, void **priv, unsigned int *size)
{
    MbufStImpl *mbufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    // start from first byte.
    *priv = &mbufImpl->reserveHead;
    *size = 256;
    return DRV_ERROR_NONE;
}

int halMbufGetDataLen(Mbuf *mbuf, uint64_t *len)
{
    MbufStImpl *mbufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    *len = mbufImpl->mbufSize;
    return DRV_ERROR_NONE;
}

drvError_t halQueueDeQueue(unsigned int devId, unsigned int qid, void **mbuf)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    auto &queueData = iter->second;
    if (queueData.empty()) {
        auto iter = g_LinkQueues.find(qid);
        if (iter != g_LinkQueues.end()) {
            uint32_t linkedQid = iter->second;
            void *linkedMbuf = nullptr;
            lock.unlock();
            halQueueDeQueue(devId, linkedQid, &linkedMbuf);
            if (linkedMbuf != nullptr) {
                halQueueEnQueue(devId, qid, linkedMbuf);
                return halQueueDeQueue(devId, qid, mbuf);
            }
        }
        return DRV_ERROR_QUEUE_EMPTY;
    }
    bool queueFull = (queueData.size() >= queueDepth[qid]);
    *mbuf = queueData.front();
    queueData.pop_front();
    if (queueFull) {
        struct event_summary event = {};
        event.event_id = EVENT_QUEUE_FULL_TO_NOT_FULL;
        event.subevent_id = qid;
        halEschedSubmitEvent(0, &event);
    }
    return DRV_ERROR_NONE;
}

drvError_t halQueueEnQueue(unsigned int devId, unsigned int qid, void *mbuf)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    auto &queueData = iter->second;
    if (queueData.size() >= queueDepth[qid]) {
        return DRV_ERROR_QUEUE_FULL;
    }
    bool emptyToNotEmpty = queueData.empty();
    queueData.emplace_back((Mbuf *)mbuf);
    if (emptyToNotEmpty) {
        struct event_summary event = {};
        event.event_id = EVENT_QUEUE_EMPTY_TO_NOT_EMPTY;
        event.subevent_id = qid;
        halEschedSubmitEvent(0, &event);
    }
    return DRV_ERROR_NONE;
}

drvError_t halQueueSet(unsigned int devId, QueueSetCmdType cmd, QueueSetInputPara *inPut)
{
    return DRV_ERROR_NONE;
}

int halGrpAttach(const char *name, int timeout)
{
    return 0;
}

int halGrpQuery(GroupQueryCmdType cmd,
    void *inBuff, unsigned int inLen, void *outBuff, unsigned int *outLen)
{
    return 0;
}

drvError_t halQueueGetStatus(
    unsigned int devId, unsigned int qid, QUEUE_QUERY_ITEM queryItem, unsigned int len, void *data)
{
    if (queryItem == QUERY_QUEUE_STATUS) {
        *static_cast<int32_t *>(data) == static_cast<int32_t>(QUEUE_NORMAL);
    } else if (queryItem == QUERY_QUEUE_DEPTH) {
        *static_cast<int32_t *>(data) = UDF_ST_QUEUE_MAX_DEPTH;
    }
    return DRV_ERROR_NONE;
}

drvError_t halQueueAttach(unsigned int devId, unsigned int qid, int timeOut)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    return DRV_ERROR_NONE;
}

drvError_t drvQueryProcessHostPid(int pid, unsigned int *chip_id, unsigned int *vfid, unsigned int *host_pid,
    unsigned int *cp_type)
{
    *host_pid = 999999;
    return DRV_ERROR_NONE;
}

drvError_t halQueueInit(unsigned int devid)
{
    return DRV_ERROR_NONE;
}

drvError_t halQueueSubF2NFEvent(unsigned int devid, unsigned int qid, unsigned int groupid)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    return DRV_ERROR_NONE;
}

drvError_t halQueueSubscribe(unsigned int devid, unsigned int qid, unsigned int groupId, int type)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    return DRV_ERROR_NONE;
}

drvError_t halQueueUnsubF2NFEvent(unsigned int devId, unsigned int qid)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    return DRV_ERROR_NONE;
}

drvError_t halQueueUnsubscribe(unsigned int devId, unsigned int qid)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    return DRV_ERROR_NONE;
}

drvError_t halQueueSubEvent(struct QueueSubPara *subPara)
{
    return halQueueSubscribe(subPara->devId, subPara->qid, subPara->groupId, subPara->queType);
}

drvError_t halQueueUnsubEvent(struct QueueUnsubPara *unsubPara)
{
    return halQueueUnsubscribe(unsubPara->devId, unsubPara->qid);
}

pid_t drvDeviceGetBareTgid(void)
{
    return 0;
}

drvError_t halEschedAttachDevice(unsigned int devId)
{ return DRV_ERROR_NONE; }

drvError_t halEschedDettachDevice(unsigned int devId)
{
    return DRV_ERROR_NONE;
}

int halBuffInit(BuffCfg *cfg)
{
    return 0;
}

drvError_t halEschedCreateGrp(unsigned int devId, unsigned int grpId, GROUP_TYPE type)
{ return DRV_ERROR_NONE; }

drvError_t halEschedCreateGrpEx(uint32_t devId, struct esched_grp_para *grpPara, unsigned int *grpId)
{
    return DRV_ERROR_NONE;
}

drvError_t halEschedSubscribeEvent(unsigned int devId, unsigned int grpId, unsigned int threadId,
    unsigned long long eventBitmap)
{ return DRV_ERROR_NONE; }

drvError_t halEschedSetPidPriority(unsigned int devId, SCHEDULE_PRIORITY priority)
{
    return DRV_ERROR_NONE;
}

drvError_t halEschedSetEventPriority(unsigned int devId, EVENT_ID eventId, SCHEDULE_PRIORITY priority)
{
    return DRV_ERROR_NONE;
}

drvError_t halGetDeviceInfo(uint32_t devId, int32_t moduleType, int32_t infoType, int64_t *value)
{
    switch (moduleType) {
        case MODULE_TYPE_AICPU:
            if (infoType == INFO_TYPE_OS_SCHED) {
                *value = 1L;
            } else if (infoType == INFO_TYPE_CORE_NUM) {
                *value = 6L;
            } else if (infoType == INFO_TYPE_OCCUPY) {
                *value = 0b11111100L;
            } else {
                return DRV_ERROR_NOT_SUPPORT;
            }
            break;
        case MODULE_TYPE_CCPU:
        case MODULE_TYPE_DCPU:
            if (infoType == INFO_TYPE_OS_SCHED) {
                *value = 1L;
            } else if (infoType == INFO_TYPE_CORE_NUM) {
                *value = 1L;
            } else {
                return DRV_ERROR_NOT_SUPPORT;
            }
            break;
        default:
            return DRV_ERROR_NOT_SUPPORT;
    }
    return DRV_ERROR_NONE;
}

drvError_t halEschedThreadSwapout(unsigned int devId, unsigned int grpId, unsigned int threadId)
{
    return DRV_ERROR_NONE;
}

drvError_t halEschedGetEvent(unsigned int devId, unsigned int grpId, unsigned int threadId,
                             EVENT_ID eventId, struct event_info *event)
{
    return DRV_ERROR_NO_EVENT;
}

drvError_t halQueuePeek(unsigned int devId, unsigned int qid, uint64_t *buf_len, int timeout)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    auto &queueData = iter->second;
    if (queueData.empty()) {
        auto iter = g_LinkQueues.find(qid);
        if (iter != g_LinkQueues.end()) {
            uint32_t linkedQid = iter->second;
            lock.unlock();
            return halQueuePeek(devId, linkedQid, buf_len, timeout);
        }
        return DRV_ERROR_QUEUE_EMPTY;
    }
    MbufStImpl *bufImpl = reinterpret_cast<MbufStImpl *>(queueData.front());
    *buf_len = bufImpl->mbufSize;
    return DRV_ERROR_NONE;
}

int halMbufAlloc(uint64_t size, Mbuf **mbuf)
{
    return halMbufAllocEx(size, 64, 0, 0, mbuf);
}

drvError_t halQueueDeQueueBuff(unsigned int devId, unsigned int qid, struct buff_iovec *vector, int timeout)
{
    if (vector == nullptr || vector->count != 1) {
        return DRV_ERROR_PARA_ERROR;
    }
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    auto &queueData = iter->second;
    if (queueData.empty()) {
        auto iter = g_LinkQueues.find(qid);
        if (iter != g_LinkQueues.end()) {
            uint32_t linkedQid = iter->second;
            lock.unlock();
            return halQueueDeQueueBuff(devId, linkedQid, vector, timeout);
        }
        return DRV_ERROR_QUEUE_EMPTY;
    }

    Mbuf *buf = queueData.front();
    MbufStImpl *bufImpl = reinterpret_cast<MbufStImpl *>(buf);
    if (bufImpl->mbufSize != vector->ptr[0].len) {
        return DRV_ERROR_PARA_ERROR;
    }
    memcpy_s(vector->context_base, vector->context_len, &bufImpl->reserveHead, 256);
    memcpy_s(vector[0].ptr->iovec_base, vector[0].ptr->len, &bufImpl->tensorDesc, bufImpl->mbufSize);
    queueData.pop_front();
    halMbufFree(buf);
    return DRV_ERROR_NONE;
}

drvError_t halQueueEnQueueBuff(unsigned int devId, unsigned int qid, struct buff_iovec *vector, int timeout)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    auto &queueData = iter->second;
    if (queueData.size() >= queueDepth[qid]) {
        return DRV_ERROR_QUEUE_FULL;
    }
    Mbuf *mbuf = nullptr;
    halMbufAlloc(vector[0].ptr->len, &mbuf);
    MbufStImpl *bufImpl = reinterpret_cast<MbufStImpl *>(mbuf);
    memcpy_s(&bufImpl->reserveHead, 256, vector->context_base, vector->context_len);
    memcpy_s(&bufImpl->tensorDesc, bufImpl->mbufSize, vector[0].ptr->iovec_base, vector[0].ptr->len);
    queueData.emplace_back((Mbuf *)mbuf);
    return DRV_ERROR_NONE;
}

drvError_t drvGetProcessSign(struct process_sign *sign)
{
    return DRV_ERROR_NONE;
}

drvError_t halQueueQueryInfo(unsigned int devId, unsigned int qid, QueueInfo *queInfo)
{
    std::unique_lock<std::mutex> lock(queueMutex);
    auto iter = queueList.find(qid);
    if (iter == queueList.end()) {
        return DRV_ERROR_QUEUE_NOT_CREATED;
    }
    auto &queueData = iter->second;
    if (queueData.empty()) {
        auto iter = g_LinkQueues.find(qid);
        if (iter != g_LinkQueues.end()) {
            uint32_t linkedQid = iter->second;
            lock.unlock();
            return halQueueQueryInfo(devId, linkedQid, queInfo);
        }
        queInfo->size = queueData.size();
        return DRV_ERROR_QUEUE_EMPTY;
    }
    queInfo->size = queueData.size();
    return DRV_ERROR_NONE;
}

drvError_t halQueryDevpid(struct halQueryDevpidInfo info, pid_t *dev_pid) {
    dev_pid = 12345;
    return DRV_ERROR_NONE;
}