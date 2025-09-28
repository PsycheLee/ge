#ifndef ATT_TEST_TEST_STUB_H_
#define ATT_TEST_TEST_STUB_H_
#include <iostream>
// #define TEST_F(test_part, test_case) \
//   void Test_##test_part_##test_case()

#define IS_TRUE(condi) \
  do {                 \
    if (condi) {       \
      std::cout << "[pass]: " << #condi << std::endl; \
    }                  \
    else {             \
      std::cout << "[failed]: " << #condi << std::endl; \
    }                 \
  } while (0);

#define DUMPS(info) \
  do {              \
    std::cout << "[info]: " << info << std::endl; \
  } while(0);

#define RUN_TEST_F(test_part, test_case) \
  do {                                   \
    std::cout << "========= " << #test_part << " : " << #test_case << " ==========" << std::endl; \
    Test_##test_part_##test_case();      \
  } while(0);
  
#endif  // ATT_TEST_TEST_STUB_H_