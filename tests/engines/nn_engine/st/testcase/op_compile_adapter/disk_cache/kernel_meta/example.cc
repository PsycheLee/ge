// example.cpp
#include <iostream>
#include <string>
#include <vector>

#ifdef ENABLE_T
extern "C" {
void GetKernelBin(std::vector<char> &buffer) {
    buffer.resize(3, 'c');
}
}
#endif