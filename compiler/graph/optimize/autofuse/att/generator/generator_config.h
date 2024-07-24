#ifndef ATT_GENERATOR_CONFIG_H_
#define ATT_GENERATOR_CONFIG_H_
#include <string>
namespace att {
enum class TilingImplType {
    HIGH_PERF,
    MAX,
};

struct TilingCodeGenConfig {
    TilingImplType type;
    std::string path;
};
}  // namespace att
#endif  // ATT_GENERATOR_CONFIG_H
