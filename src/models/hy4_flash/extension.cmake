# Hy4-Flash (hy_v4_flash) text generation extension.

# Step 28 Track 3a: the vision prompt wire format ships DEFLATE'd pixels, so the
# model library needs zlib on the link line (and on the link line of every test
# that links it). The host finds ZLIB for its own PNG test; an extension build
# resolves it from the pinned SDK profile instead.
if(NOT TARGET ZLIB::ZLIB)
  find_package(ZLIB REQUIRED)
endif()

gufo_extension_target(
  NAME gufo_hy4_flash
  SOURCES
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/config.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/engram.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/engram_nvme.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/weights.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/distributed/tp_partition.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/chat_template.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/tool_calls.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/vision_prompt.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    Threads::Threads
    ZLIB::ZLIB
)

if(TARGET gufo_hy4_flash)
  target_include_directories(gufo_hy4_flash PUBLIC ${PROJECT_SOURCE_DIR})
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/manifest_dump.cpp")
  add_executable(hy4_manifest_dump EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/manifest_dump.cpp)
  target_link_libraries(hy4_manifest_dump PRIVATE gufo_cache gufo_core)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_inspect.cpp")
  add_executable(hy4_inspect EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_inspect.cpp)
  target_link_libraries(hy4_inspect PRIVATE gufo_hy4_flash)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/engram_bench.cpp")
  add_executable(engram_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/engram_bench.cpp)
  target_link_libraries(engram_bench PRIVATE gufo_hy4_flash)
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_tokenizer_probe.cpp")
  add_executable(hy4_tokenizer_probe EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_tokenizer_probe.cpp)
  target_link_libraries(hy4_tokenizer_probe PRIVATE gufo_qwen_text gufo_core)
endif()

option(GUFO_HY4_HIP "Build the Hy4 ROCm kernels" ON)
if(ENGINE_ENABLE_HIP AND GUFO_HY4_HIP)
  set(HY4_MMQ_DIR
    "${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/mmq")
  set(HY4_MMQ_SOURCES
    ${HY4_MMQ_DIR}/qfn_ggml_stubs.hip.cpp
    ${HY4_MMQ_DIR}/qfn_mmq.hip.cpp
    ${HY4_MMQ_DIR}/mmid.hip.cpp
    ${HY4_MMQ_DIR}/mmvq.hip.cpp
    ${HY4_MMQ_DIR}/moe_wave64.hip.cpp
    ${HY4_MMQ_DIR}/quantize.hip.cpp)
  add_library(gufo_hy4_mmq STATIC ${HY4_MMQ_SOURCES})
  set_source_files_properties(${HY4_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${HY4_MMQ_DIR}/moe_wave64.hip.cpp
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  set_target_properties(gufo_hy4_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gufo_hy4_mmq PRIVATE
    GGML_HIP_NO_VMM ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_hy4_mmq PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_hy4_mmq SYSTEM PUBLIC ${HY4_MMQ_DIR})
  target_link_libraries(gufo_hy4_mmq PUBLIC hip::host roc::hipblas)

  gufo_extension_target(
    NAME gufo_hy4_flash_hip
    SOURCES
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/engine.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/engine_dfly.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/engine_cache.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/engine_vision.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/cache_adapter.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/runner.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/provider.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/npu_offload.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/vision_encoder.hip
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_ops.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_proj.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_moe.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_attn_wmma.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_proj_gemm.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_absorb_f16.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip
    LINK_LIBRARIES
      gufo_hy4_flash
      gufo_hy4_mmq
      gufo_cache_hip
      gufo_ext_runtime
      hip::host
      roc::hipblas
  )
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/vision_encoder.hip
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_ops.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_proj.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_moe.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_attn_wmma.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_proj_gemm.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_absorb_f16.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip
    PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  set_source_files_properties(${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_f16_mm.hip.cpp ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_mla_fused.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_gemv.hip.cpp PROPERTIES COMPILE_OPTIONS "-O3;-g0;-ffast-math;-fno-finite-math-only")
  # Q8 KV keeps IEEE RoPE/softmax/RMSNorm: -O3 -g0, never -ffast-math.
  set_source_files_properties(
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_mla_q8kv.hip.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-g0")
  set_source_files_properties(
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_absorb_f16.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_proj_gemm.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_indexer.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_dense.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_moe.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_router.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_layer.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/hy4_flash/kernels/rocm/hy4_npu.hip.cpp
      ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-g0")
  if(TARGET gufo_hy4_flash_hip)
    target_compile_definitions(gufo_hy4_flash_hip PRIVATE ENGINE_ENABLE_HIP=1)
    target_include_directories(gufo_hy4_flash_hip PUBLIC ${PROJECT_SOURCE_DIR})
    if(TARGET gufo_qwen_kernels)
      target_link_libraries(gufo_hy4_flash_hip PRIVATE gufo_qwen_kernels)
    else()
      target_sources(gufo_hy4_flash_hip PRIVATE
        ${PROJECT_SOURCE_DIR}/src/families/qwen/kernels/prefill_fp16.hip)
      set_source_files_properties(
        ${PROJECT_SOURCE_DIR}/src/families/qwen/kernels/prefill_fp16.hip
        PROPERTIES LANGUAGE HIP)
    endif()
    if(GUFO_ENABLE_TP2_RDMA)
      find_package(PkgConfig REQUIRED)
      pkg_check_modules(IBVERBS REQUIRED IMPORTED_TARGET GLOBAL libibverbs)
      add_library(gufo_hy4_rdma STATIC
        ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/verbs.cpp
        ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/distributed/rdma_gid.cpp)
      target_compile_features(gufo_hy4_rdma PRIVATE cxx_std_20)
      target_include_directories(gufo_hy4_rdma PRIVATE ${PROJECT_SOURCE_DIR})
      target_link_libraries(gufo_hy4_rdma PRIVATE
        PkgConfig::IBVERBS Threads::Threads hip::host)
      target_link_libraries(gufo_hy4_flash_hip PRIVATE gufo_hy4_rdma)
      target_compile_definitions(gufo_hy4_flash_hip PRIVATE
        GUFO_ENABLE_TP2_RDMA=1)
    endif()
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/tp_ar_test.cpp")
    add_executable(tp_ar_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/tp_ar_test.cpp)
    target_link_libraries(tp_ar_test PRIVATE
      gufo_hy4_flash_hip gufo_hy4_rdma hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/tp_ar_bench.cpp")
    add_executable(tp_ar_bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/tp_ar_bench.cpp)
    target_link_libraries(tp_ar_bench PRIVATE
      gufo_hy4_flash_hip gufo_hy4_rdma hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/l2_kept_test.cpp")
    add_executable(l2_kept_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/l2_kept_test.cpp)
    set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/hy4/l2_kept_test.cpp
      PROPERTIES LANGUAGE HIP)
    target_link_libraries(l2_kept_test PRIVATE hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_dense_bench.cpp")
    add_executable(hy4_dense_bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_dense_bench.cpp)
    target_compile_definitions(hy4_dense_bench PRIVATE ENGINE_ENABLE_HIP=1)
    target_link_libraries(hy4_dense_bench PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip gufo_hy4_rdma gufo_qwen_text hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_npu_bench.cpp")
    add_executable(hy4_npu_bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_npu_bench.cpp)
    target_compile_definitions(hy4_npu_bench PRIVATE ENGINE_ENABLE_HIP=1)
    target_link_libraries(hy4_npu_bench PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip gufo_hy4_rdma gufo_qwen_text hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_proj_gemm_test.cpp")
    add_executable(hy4_proj_gemm_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_proj_gemm_test.cpp)
    target_link_libraries(hy4_proj_gemm_test PRIVATE
      gufo_hy4_flash_hip gufo_hy4_rdma hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/indexer_scores_test.cpp")
    add_executable(indexer_scores_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/indexer_scores_test.cpp)
    set_source_files_properties(${PROJECT_SOURCE_DIR}/tools/hy4/indexer_scores_test.cpp
      PROPERTIES LANGUAGE HIP)
    target_link_libraries(indexer_scores_test PRIVATE
      gufo_hy4_flash_hip gufo_hy4_rdma hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/cells_attention_test.cpp")
    add_executable(cells_attention_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/cells_attention_test.cpp)
    target_link_libraries(cells_attention_test PRIVATE
      gufo_hy4_flash_hip gufo_hy4_rdma hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/mla_prefill_test.cpp")
    add_executable(mla_prefill_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/mla_prefill_test.cpp)
    target_link_libraries(mla_prefill_test PRIVATE
      gufo_hy4_flash_hip gufo_hy4_rdma hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_row_copy_test.cpp")
    add_executable(hy4_row_copy_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_row_copy_test.cpp)
    target_link_libraries(hy4_row_copy_test PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_decode_bench.cpp")
    add_executable(hy4_decode_bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_decode_bench.cpp)
    target_link_libraries(hy4_decode_bench PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_engine_smoke.cpp")
    add_executable(hy4_engine_smoke EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_engine_smoke.cpp)
    target_link_libraries(hy4_engine_smoke PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_det_test.cpp")
    add_executable(hy4_det_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_det_test.cpp)
    target_link_libraries(hy4_det_test PRIVATE gufo_hy4_flash gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_gemv_bench.cpp")
    add_executable(hy4_gemv_bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_gemv_bench.cpp)
    target_link_libraries(hy4_gemv_bench PRIVATE gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_attncheck.cpp")
    add_executable(hy4_attncheck EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_attncheck.cpp)
    target_link_libraries(hy4_attncheck PRIVATE gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_w8a8bench.cpp")
    add_executable(hy4_w8a8bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_w8a8bench.cpp)
    target_link_libraries(hy4_w8a8bench PRIVATE gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_mtpcheck.cpp")
    add_executable(hy4_mtpcheck EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_mtpcheck.cpp)
    target_link_libraries(hy4_mtpcheck PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip gufo_qwen_text hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_mtpcase.cpp")
    add_executable(hy4_mtpcase EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_mtpcase.cpp)
    target_link_libraries(hy4_mtpcase PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip gufo_qwen_text hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_specbench.cpp")
    add_executable(hy4_specbench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_specbench.cpp)
    target_link_libraries(hy4_specbench PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip gufo_qwen_text hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_topkcheck.cpp")
    add_executable(hy4_topkcheck EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_topkcheck.cpp)
    target_link_libraries(hy4_topkcheck PRIVATE gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_moecheck.cpp")
    add_executable(hy4_moecheck EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_moecheck.cpp)
    target_link_libraries(hy4_moecheck PRIVATE gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_mqacheck.cpp")
    add_executable(hy4_mqacheck EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_mqacheck.cpp)
    target_link_libraries(hy4_mqacheck PRIVATE gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tests/models/hy4_flash/hy4_ops_test.hip")
    add_executable(hy4_ops_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tests/models/hy4_flash/hy4_ops_test.hip)
    target_link_libraries(hy4_ops_test PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip gufo_hy4_rdma hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tests/models/hy4_flash/hy4_q8kv_test.hip")
    add_executable(hy4_q8kv_test EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tests/models/hy4_flash/hy4_q8kv_test.hip)
    # No gufo_hy4_rdma here: the Q8 suite needs no verbs, and this target has to
    # link in builds configured without GUFO_ENABLE_TP2_RDMA.
    target_link_libraries(hy4_q8kv_test PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_generate.cpp")
    add_executable(hy4_generate EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_generate.cpp)
    target_link_libraries(hy4_generate PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip gufo_qwen_text hip::host)
  endif()

  if(EXISTS "${PROJECT_SOURCE_DIR}/tools/hy4/hy4_vision_check.cpp")
    add_executable(hy4_vision_check EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_vision_check.cpp)
    target_link_libraries(hy4_vision_check PRIVATE
      gufo_hy4_flash gufo_hy4_flash_hip hip::host roc::hipblas)
  endif()
  endif()
