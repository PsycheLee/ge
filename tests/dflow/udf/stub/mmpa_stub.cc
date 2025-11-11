/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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

#include "mmpa/mmpa_api.h"
#include <string>

#ifdef __cplusplus
extern "C" {
#endif

INT32 mmRealPath(const CHAR *path, CHAR *realPath, INT32 realPathLen)
{
    if (path == nullptr || realPath == nullptr || realPathLen < MMPA_MAX_PATH) {
        return EN_INVALID_PARAM;
    }

    strncpy_s(realPath, realPathLen, path, realPathLen);
    return EN_OK;
}

INT32 mmOpen(const CHAR *path_name, INT32 flags)
{
    return open(path_name, flags);
}

INT32 mmOpen2(const CHAR *path_name, INT32 flags, MODE mode)
{
    return open(path_name, flags, mode);
}

INT32 mmClose(INT32 fd)
{
    return close(fd);
}

mmSsize_t mmWrite(INT32 fd, VOID *mm_buf, UINT32 mm_count)
{
    return write(fd, mm_buf, mm_count);
}

mmSsize_t mmRead(INT32 fd, VOID *mm_buf, UINT32 mm_count)
{
    return read(fd, mm_buf, mm_count);
}

INT32 mmMkdir(const CHAR *lp_path_name, mmMode_t mode)
{
    return mkdir(lp_path_name, mode);
}

INT32 mmRmdir(const CHAR *pathName)
{    INT32 ret;
    DIR *childDir = NULL;

    if (pathName == NULL) {
        return EN_INVALID_PARAM;
    }
    DIR *dir = opendir(pathName);
    if (dir == NULL) {
        return EN_INVALID_PARAM;
    }

    const struct dirent *entry = NULL;
    size_t bufSize = strlen(pathName) + (size_t)(PATH_SIZE + 2); // make sure the length is large enough
    while ((entry = readdir(dir)) != NULL) {
        if ((strcmp(".", entry->d_name) == MMPA_ZERO) || (strcmp("..", entry->d_name) == MMPA_ZERO)) {
            continue;
        }
        CHAR *buf = (CHAR *)malloc(bufSize);
        if (buf == NULL) {
            break;
        }
        ret = memset_s(buf, bufSize, 0, bufSize);
        if (ret == EN_ERROR) {
            free(buf);
            buf = NULL;
            break;
        }
        ret = snprintf_s(buf, bufSize, bufSize - 1U, "%s/%s", pathName, entry->d_name);
        if (ret == EN_ERROR) {
            free(buf);
            buf = NULL;
            break;
        }

        childDir = opendir(buf);
        if (childDir != NULL) {
            (VOID)closedir(childDir);
            (VOID)mmRmdir(buf);
            free(buf);
            buf = NULL;
            continue;
        } else {
            ret = unlink(buf);
            if (ret == EN_OK) {
                free(buf);
                continue;
            }
        }
        free(buf);
        buf = NULL;
    }
    (VOID)closedir(dir);

    ret = rmdir(pathName);
    if (ret == EN_ERROR) {
        return EN_ERROR;
    }
    return EN_OK;
}

mmTimespec mmGetTickCount()
{
    return {};
}

INT32 mmGetTid()
{
    INT32 ret = (INT32)syscall(SYS_gettid);

    if (ret < MMPA_ZERO) {
        return EN_ERROR;
    }

    return ret;
}

INT32 mmGetSystemTime(mmSystemTime_t *sysTime)
{
    // Beijing olympics
    sysTime->wYear = 2008;
    sysTime->wMonth = 8;
    sysTime->wDay = 8;
    sysTime->wHour = 20;
    sysTime->wMinute = 8;
    sysTime->wSecond = 0;
    return 0;
}

INT32 mmAccess(const CHAR *path_name)
{
    if (path_name == NULL) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = access(path_name, F_OK);
    if (ret != EN_OK) {
        return EN_ERROR;
    }
    return EN_OK;
}

INT32 mmStatGet(const CHAR *path, mmStat_t *buffer)
{
    if ((path == NULL) || (buffer == NULL)) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = stat(path, buffer);
    if (ret != EN_OK) {
        return EN_ERROR;
    }
    return EN_OK;
}

INT32 mmGetFileSize(const CHAR *file_name, ULONGLONG *length)
{
    if ((file_name == NULL) || (length == NULL)) {
        return EN_INVALID_PARAM;
    }
    struct stat file_stat;
    (void)memset_s(&file_stat, sizeof(file_stat), 0, sizeof(file_stat));  // unsafe_function_ignore: memset
    INT32 ret = lstat(file_name, &file_stat);
    if (ret < MMPA_ZERO) {
        return EN_ERROR;
    }
    *length = (ULONGLONG)file_stat.st_size;
    return EN_OK;
}

INT32 mmAccess2(const CHAR *pathName, INT32 mode)
{
    if (pathName == NULL) {
        return EN_INVALID_PARAM;
    }
    INT32 ret = access(pathName, mode);
    if (ret != EN_OK) {
        return EN_ERROR;
    }
    return EN_OK;
}

INT32 mmGetTimeOfDay(mmTimeval *timeVal, mmTimezone *timeZone)
{
    return 0;
}

INT32 mmGetErrorCode()
{
    return errno;
}

CHAR *mmDlerror()
{
    return dlerror();
}

VOID *mmDlopen(const CHAR *fileName, INT32 mode)
{
    static int64_t tmp = 0;
    return &tmp;
}

INT32 mmDlclose(VOID *handle)
{
    return 0;
}

VOID *mmDlsym(VOID *handle, const CHAR *func_name)
{
    return nullptr;
}

INT32 mmGetPid()
{
    return (INT32)getpid();
}

INT32 mmSetCurrentThreadName(const CHAR *name)
{
    return EN_OK;
}

CHAR *mmDirName(CHAR *path)
{
    if (path == NULL) {
        return NULL;
    }
    return dirname(path);
}

CHAR *mmBaseName(CHAR *path)
{
    if (path == NULL) {
        return NULL;
    }
    return basename(path);
}

INT32 mmRWLockRDLock(mmRWLock_t *rwLock)
{
    if (rwLock == NULL) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = pthread_rwlock_rdlock(rwLock);
    if (ret != MMPA_ZERO) {
        return EN_ERROR;
    }

    return EN_OK;
}

INT32 mmRWLockWRLock(mmRWLock_t *rwLock)
{
    if (rwLock == NULL) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = pthread_rwlock_wrlock(rwLock);
    if (ret != MMPA_ZERO) {
        return EN_ERROR;
    }

    return EN_OK;
}

INT32 mmRDLockUnLock(mmRWLock_t *rwLock)
{
    if (rwLock == NULL) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = pthread_rwlock_unlock(rwLock);
    if (ret != MMPA_ZERO) {
        return EN_ERROR;
    }

    return EN_OK;
}

INT32 mmWRLockUnLock(mmRWLock_t *rwLock)
{
    if (rwLock == NULL) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = pthread_rwlock_unlock(rwLock);
    if (ret != MMPA_ZERO) {
        return EN_ERROR;
    }

    return EN_OK;
}

INT32 mmRWLockInit(mmRWLock_t *rwLock)
{
    if (rwLock == NULL) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = pthread_rwlock_init(rwLock, NULL);
    if (ret != MMPA_ZERO) {
        return EN_ERROR;
    }

    return EN_OK;
}

INT32 mmRWLockDestroy(mmRWLock_t *rwLock)
{
    if (rwLock == NULL) {
        return EN_INVALID_PARAM;
    }

    INT32 ret = pthread_rwlock_destroy(rwLock);
    if (ret != MMPA_ZERO) {
        return EN_ERROR;
    }

    return EN_OK;
}

INT32 mmChmod(const CHAR *filename, int32_t mode)
{
    if (filename == NULL) {
        return EN_INVALID_PARAM;
    }

    return chmod(filename, (UINT32)mode);
}

INT32 mmFStatGet(INT32 fd, mmStat_t *buf)
{
    return fstat(fd, buf);
}

INT32 mmGetEnv(const CHAR *name, CHAR *value, UINT32 len) {
  const char *env = getenv(name);
  if (env == nullptr) {
    return EN_ERROR;
  }

  strncpy(value, env, len);
  return EN_OK;
}

INT32 mmSetEnv(const CHAR *name, const CHAR *value, INT32 overwrite)
{
    if ((name == NULL) || (value == NULL)) {
        return EN_INVALID_PARAM;
    }

    return setenv(name, value, overwrite);
}

#ifdef __cplusplus
}
#endif
