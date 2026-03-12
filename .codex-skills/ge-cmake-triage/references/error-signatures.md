# GE CMake Error Signatures

Use this table for fast mapping from symptom to root cause and fix.

## 1) `Could NOT find securec (missing: C_SEC_INCLUDE C_SEC_STATIC_LIBRARY C_SEC_SHARED_LIBRARY)`

- Stage: configure
- Typical root cause:
- `ASCEND_INSTALL_PATH` points to package parent directory instead of `<...>/cann`.
- `ENABLE_OPEN_SRC=True` triggers `find_package(securec)` and exposes bad path.
- Check:
- Verify `${ASCEND_INSTALL_PATH}/lib64/libc_sec.so` and `${ASCEND_INSTALL_PATH}/include`.
- Fix:
- Set `-DASCEND_INSTALL_PATH=/path/to/xxx/cann`.

## 2) `Could NOT find zlib (missing: MINIZIP_INCLUDE MINIZIP_LIBRARY)`

- Stage: configure
- Typical root cause:
- Third-party zlib/minizip not prepared in `output/third_party/zlib`.
- Check:
- `output/third_party/zlib/include/minizip/{ioapi.h,unzip.h,zip.h}`
- `output/third_party/zlib/lib/libminizip.a`
- Fix:
- Re-run third-party preparation for zlib/minizip, or restore these artifacts in expected path.

## 3) `undefined reference to __gcov_init/__gcov_exit/__gcov_merge_add`

- Stage: link
- Typical root cause:
- GCOV instrumentation enabled by build type but link path lacks gcov runtime.
- Check:
- `CMAKE_BUILD_TYPE=GCOV` and `ENABLE_GCOV=true` are both set.
- `link.txt` contains `-lgcov`.
- Fix:
- Configure with both flags enabled.
- If target still misses `-lgcov`, ensure it links via `intf_pub` family.

## 4) `fatal error: proto/ascendc_ir.pb.h: No such file or directory`

- Stage: compile
- Typical root cause:
- Required protobuf header is generated file, but target misses include path and/or dependency on generator target.
- Check:
- Header exists at `${CMAKE_BINARY_DIR}/proto/metadef_protos/proto/ascendc_ir.pb.h`.
- Target `flags.make` contains `-I${CMAKE_BINARY_DIR}/proto/metadef_protos`.
- `Makefile2` has `<target>.dir/all: graph_metadef/proto/CMakeFiles/metadef_protos.dir/all`.
- Fix template:

```cmake
target_include_directories(<target> PRIVATE
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
)
if (TARGET metadef_protos)
    add_dependencies(<target> metadef_protos)
endif ()
```

## 5) `error while loading shared libraries: libunified_dlog.so`

- Stage: runtime
- Typical root cause:
- Runtime executable or its first-level linked library does not carry required shared lib dependency.
- Check:
- `ldd <binary>` and link order for first linked libs.
- Fix:
- Add `unified_dlog` in the relevant target link libraries so loader can resolve dependency chain.

## 6) Single target used to pass, now fails after update

- Typical root cause:
- Hidden dependency relied on full-build side effects or stale artifacts.
- Check:
- Build only failing target in clean or partially cleaned build dir.
- Compare generated `Makefile2` dependencies before/after.
- Fix:
- Declare explicit target dependency and include/link requirements in CMake.
