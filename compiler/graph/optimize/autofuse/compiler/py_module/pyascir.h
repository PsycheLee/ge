#ifndef __PYASCIR_H__
#define __PYASCIR_H__

#include <Python.h>

#ifdef __cplusplus
extern "C" {
#endif

void pyautofuse_type_init();
void pyascir_type_init();
void pyascir_types_type_init();

PyMODINIT_FUNC PyInit_ascir(void);
PyMODINIT_FUNC PyInit_pyautofuse(void);

#ifdef __cplusplus
}
#endif

#endif
