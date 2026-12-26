# Hy4 Flash (hy_v4_flash) model package. The first milestone is the
# model-private loader, Engram hasher and TP2 shard plan; the ROCm executor
# lands separately once the 395 target hardware is online.
add_library(gufo_hy4_flash STATIC
  config.cpp
  engram.cpp
  engram_nvme.cpp
  weights.cpp
  distributed/tp_partition.cpp
  chat_template.cpp
  tool_calls.cpp
  vision_prompt.cpp)

target_include_directories(gufo_hy4_flash PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_hy4_flash PUBLIC gufo_ext_runtime gufo_core Threads::Threads)

add_executable(hy4_inspect EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_inspect.cpp)
target_link_libraries(hy4_inspect PRIVATE gufo_hy4_flash)

add_executable(engram_bench EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/hy4/engram_bench.cpp)
target_link_libraries(engram_bench PRIVATE gufo_hy4_flash)

add_executable(hy4_tokenizer_probe EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_tokenizer_probe.cpp)
target_link_libraries(hy4_tokenizer_probe PRIVATE gufo_qwen_text gufo_core)

if(ENGINE_ENABLE_HIP)
  add_executable(hy4_gpu_probe EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_gpu_probe.cpp)
  target_link_libraries(hy4_gpu_probe PRIVATE
    gufo_hy4_flash gufo_deepseek_v4_flash hip::host)
endif()

option(GUFO_HY4_HIP "Build the Hy4 ROCm kernels" OFF)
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

  add_library(gufo_hy4_flash_hip STATIC
    engine.cpp
    engine_dfly.cpp
    engine_cache.cpp
    engine_vision.cpp
    cache_adapter.cpp
    runner.cpp
    npu_offload.cpp
    vision_encoder.hip
    kernels/rocm/hy4_ops.hip.cpp
    kernels/rocm/hy4_proj.hip.cpp
    kernels/rocm/hy4_router.hip.cpp
    kernels/rocm/hy4_layer.hip.cpp
    kernels/rocm/hy4_dense.hip.cpp
    kernels/rocm/hy4_indexer.hip.cpp
    kernels/rocm/hy4_moe.hip.cpp
    kernels/rocm/hy4_attn_wmma.hip.cpp
    kernels/rocm/hy4_f16_mm.hip.cpp
    kernels/rocm/hy4_absorb_f16.hip.cpp
    kernels/rocm/hy4_mla_fused.hip.cpp
    kernels/rocm/hy4_mla_q8kv.hip.cpp
    kernels/rocm/hy4_gemv.hip.cpp
    kernels/rocm/hy4_npu.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip)
  set_source_files_properties(
    vision_encoder.hip
    kernels/rocm/hy4_ops.hip.cpp
    kernels/rocm/hy4_proj.hip.cpp
    kernels/rocm/hy4_router.hip.cpp
    kernels/rocm/hy4_layer.hip.cpp
    kernels/rocm/hy4_dense.hip.cpp
    kernels/rocm/hy4_indexer.hip.cpp
    kernels/rocm/hy4_moe.hip.cpp
    kernels/rocm/hy4_attn_wmma.hip.cpp
    kernels/rocm/hy4_f16_mm.hip.cpp
    kernels/rocm/hy4_absorb_f16.hip.cpp
    kernels/rocm/hy4_mla_fused.hip.cpp
    kernels/rocm/hy4_mla_q8kv.hip.cpp
    kernels/rocm/hy4_gemv.hip.cpp
    kernels/rocm/hy4_npu.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip
    PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  set_source_files_properties(kernels/rocm/hy4_f16_mm.hip.cpp kernels/rocm/hy4_mla_fused.hip.cpp kernels/rocm/hy4_gemv.hip.cpp
    kernels/rocm/hy4_gemv.hip.cpp PROPERTIES COMPILE_OPTIONS "-O3;-g0;-ffast-math;-fno-finite-math-only")
  # Q8 KV keeps IEEE RoPE/softmax/RMSNorm: -O3 -g0, never -ffast-math.
  set_source_files_properties(kernels/rocm/hy4_mla_q8kv.hip.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-g0")
  set_source_files_properties(
    kernels/rocm/hy4_absorb_f16.hip.cpp
    kernels/rocm/hy4_indexer.hip.cpp
    kernels/rocm/hy4_dense.hip.cpp
    kernels/rocm/hy4_moe.hip.cpp
    kernels/rocm/hy4_router.hip.cpp
    kernels/rocm/hy4_layer.hip.cpp
    kernels/rocm/hy4_npu.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-g0")
  target_include_directories(gufo_hy4_flash_hip PUBLIC ${PROJECT_SOURCE_DIR})
  target_link_libraries(gufo_hy4_flash_hip PUBLIC
    hip::host gufo_hy4_mmq gufo_cache_hip)
  add_executable(hy4_ops_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/hy4_flash/hy4_ops_test.hip)
  target_link_libraries(hy4_ops_test PRIVATE gufo_hy4_flash_hip hip::host)

  add_executable(hy4_q8kv_test EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/hy4_flash/hy4_q8kv_test.hip)
  target_link_libraries(hy4_q8kv_test PRIVATE gufo_hy4_flash_hip hip::host)

  add_executable(hy4_engine_smoke EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_engine_smoke.cpp)
  target_link_libraries(hy4_engine_smoke PRIVATE
    gufo_hy4_flash gufo_hy4_flash_hip hip::host)

  add_executable(hy4_gemv_bench EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_gemv_bench.cpp)
  target_link_libraries(hy4_gemv_bench PRIVATE gufo_hy4_flash_hip hip::host)

  add_executable(hy4_generate EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_generate.cpp)
  target_link_libraries(hy4_generate PRIVATE
    gufo_hy4_flash gufo_hy4_flash_hip gufo_qwen_text hip::host)

  add_executable(hy4_vision_check EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/hy4/hy4_vision_check.cpp)
  target_link_libraries(hy4_vision_check PRIVATE
    gufo_hy4_flash gufo_hy4_flash_hip hip::host roc::hipblas)
endif()
