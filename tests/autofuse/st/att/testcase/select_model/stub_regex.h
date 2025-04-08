#ifndef STUB_REGEX_H_
#define STUB_REGEX_H_
#include <regex>
#include <map>
#include <fstream>
namespace att {
bool CheckValidTilingkey();
bool ExistOutput(const std::string& pattern);
uint64_t ObtainOutput(const std::string& pattern);
}
#endif