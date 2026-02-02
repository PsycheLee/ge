#include <stdio.h>
#include "securec.h"
#include "cce/dnn.h"
#include <cmath>

/**
  * @ingroup cce
  * @brief log level fatal
  */
#define CC_LOG_FATAL                   ("FATAL")

/**
  * @ingroup cce
  * @brief log level error
  */
#define CC_LOG_ERROR                   ("ERROR")

/**
  * @ingroup cce
  * @brief log level warning
  */
#define CC_LOG_WARNING                 ("WARNING")

/**
  * @ingroup cce
  * @brief log level info
  */
#define CC_LOG_INFO                    ("INFO")

/**
  * @ingroup cce
  * @brief log level debug
  */
#define CC_LOG_DEBUG                   ("DEBUG")

#define TVM_LOG(level, format, ...) \
    do {fprintf(stderr, "[%s] [%s] [%s:%d] " format "\n", \
                level, __FUNCTION__, __FILE__, __LINE__, ##__VA_ARGS__);}while(0);
