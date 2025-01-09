#ifndef OP_LOG_H_
#define OP_LOG_H_
#include <iostream>
#include <string>
#include <cstdarg>
#include <stdlib.h>

#ifdef STUB_LOG
#define OP_LOGD(...)
#define OP_LOGI(...)
#define OP_LOGE(...)
#define OP_LOGW(...)
#else
void OP_LOGD(const std::string &op_name, const std::string &log, ...) {
  const char* SLOG_PRINT = std::getenv("ASCEND_SLOG_PRINT_TO_STDOUT");
  if (SLOG_PRINT != nullptr) {
    if (std::atoi(SLOG_PRINT) == 0) {
      return;
    }
    const char* LOG_LEVEL = std::getenv("ASCEND_GLOBAL_LOG_LEVEL");
    if (LOG_LEVEL != nullptr) {
      if (std::atoi(LOG_LEVEL) <= 0) {
        std::string slog = "[" + op_name + "][DEBUG]" + log + "\n";
        va_list args;
        va_start(args, log);
        vprintf(slog.c_str(), args);
        va_end(args);
      }
    }
  }
}


void OP_LOGI(const std::string &op_name, const std::string &log, ...) {
  const char* SLOG_PRINT = std::getenv("ASCEND_SLOG_PRINT_TO_STDOUT");
  if (SLOG_PRINT != nullptr) {
    if (std::atoi(SLOG_PRINT) == 0) {
      return;
    }
    const char* LOG_LEVEL = std::getenv("ASCEND_GLOBAL_LOG_LEVEL");
    if (LOG_LEVEL != nullptr) {
      if (std::atoi(LOG_LEVEL) <= 1) {
        std::string slog = "[" + op_name + "][INFO]" + log + "\n";
        va_list args;
        va_start(args, log);
        vprintf(slog.c_str(), args);
        va_end(args);
      }
    }
  }
}


void OP_LOGW(const std::string &op_name, const std::string &log, ...) {
  const char* SLOG_PRINT = std::getenv("ASCEND_SLOG_PRINT_TO_STDOUT");
  if (SLOG_PRINT != nullptr) {
    if (std::atoi(SLOG_PRINT) == 0) {
      return;
    }
    const char* LOG_LEVEL = std::getenv("ASCEND_GLOBAL_LOG_LEVEL");
    if (LOG_LEVEL != nullptr) {
      if (std::atoi(LOG_LEVEL) <= 2) {
        std::string slog = "[" + op_name + "][WARNING]" + log + "\n";
        va_list args;
        va_start(args, log);
        vprintf(slog.c_str(), args);
        va_end(args);
      }
    }
  }
}


void OP_LOGE(const std::string &op_name, const std::string &log, ...) {
  const char* SLOG_PRINT = std::getenv("ASCEND_SLOG_PRINT_TO_STDOUT");
  if (SLOG_PRINT != nullptr) {
    if (std::atoi(SLOG_PRINT) == 0) {
      return;
    }
    const char* LOG_LEVEL = std::getenv("ASCEND_GLOBAL_LOG_LEVEL");
    if (LOG_LEVEL != nullptr) {
      if (std::atoi(LOG_LEVEL) <= 3) {
        std::string slog = "[" + op_name + "][ERROR]" + log + "\n";
        va_list args;
        va_start(args, log);
        vprintf(slog.c_str(), args);
        va_end(args);
      }
    }
  }
}
#endif
#endif