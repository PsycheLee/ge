/**
 * Stub implementation of libascend_hal.so for no-hardware unit testing.
 *
 * On machines without Ascend hardware the real libascend_hal.so is absent.
 * libruntime.so and libascend_dump.so (transitive deps of libge_compiler.so)
 * reference the symbols below.  These stubs satisfy the linker and runtime
 * loader; the functions are never actually called by the pass graph-transform
 * logic under test.
 *
 * Compile:
 *   gcc -shared -fPIC -o libascend_hal.so ascend_hal_stub.c
 */

/* All stubs return 1 (non-zero = "device not found" / "failed") which is
 * the safest sentinel for hardware APIs that are never actually invoked.  */

int drvDeviceGetIndexByPhyId(void)  { return 1; }
int drvDeviceGetPhyIdByIndex(void)  { return 1; }
int drvGetDevIDs(void)              { return 1; }
int drvGetDevNum(void)              { return 0; }  /* 0 devices present */

int drvHdcAddMsgBuffer(void)        { return 1; }
int drvHdcAllocMsg(void)            { return 1; }
int drvHdcClientCreate(void)        { return 1; }
int drvHdcClientDestroy(void)       { return 1; }
int drvHdcEpollClose(void)          { return 1; }
int drvHdcEpollCreate(void)         { return 1; }
int drvHdcEpollCtl(void)            { return 1; }
int drvHdcEpollWait(void)           { return 1; }
int drvHdcFreeMsg(void)             { return 1; }
int drvHdcGetCapacity(void)         { return 1; }
int drvHdcGetMsgBuffer(void)        { return 1; }
int drvHdcReuseMsg(void)            { return 1; }
int drvHdcServerCreate(void)        { return 1; }
int drvHdcServerDestroy(void)       { return 1; }
int drvHdcSessionAccept(void)       { return 1; }
int drvHdcSessionClose(void)        { return 1; }
int drvHdcSessionConnect(void)      { return 1; }
int drvHdcSetSessionReference(void) { return 1; }

int halGetDeviceInfo(void)          { return 1; }
int halHdcGetSessionAttr(void)      { return 1; }
int halHdcRecv(void)                { return 1; }
int halHdcSend(void)                { return 1; }
int halHdcSessionConnectEx(void)    { return 1; }
