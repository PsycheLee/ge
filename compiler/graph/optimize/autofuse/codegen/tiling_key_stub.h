#ifndef __AUTOFUSE_TILING_KEY_STUB_H__
#define __AUTOFUSE_TILING_KEY_STUB_H__

#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

namespace stub {
class TilingKeyStub {
 public:
  static TilingKeyStub &Instance() {
    static TilingKeyStub instance;
    return instance;
  }
  TilingKeyStub(const TilingKeyStub &) = delete;
  TilingKeyStub &operator=(const TilingKeyStub &) = delete;

  uint32_t GetTilingIndex(const std::string &graph_name) const;

 private:
  TilingKeyStub() {
    ParseConfig();
  }
  void ParseConfig();
  std::map<std::string, uint32_t> hint_graph_to_index_;
};

}  // namespace stub

#endif