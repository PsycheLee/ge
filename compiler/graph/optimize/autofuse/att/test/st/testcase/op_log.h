#define OP_LOGD(OP_NAME, info, ...)  printf("[" OP_NAME "][DEBUG]" info "\n", ##__VA_ARGS__)
#define OP_LOGI(OP_NAME, info, ...)  printf("[" OP_NAME "][INFO]" info "\n", ##__VA_ARGS__)
#define OP_LOGW(OP_NAME, info, ...)  printf("[" OP_NAME "][WARNING]" info "\n", ##__VA_ARGS__)
#define OP_LOGE(OP_NAME, info, ...)  printf("[" OP_NAME "][ERROR]" info "\n", ##__VA_ARGS__)