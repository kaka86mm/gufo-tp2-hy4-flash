add_custom_target(hy4_flash_tests)

function(add_hy4_flash_test name library labels)
  set(target hy4_flash_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_link_libraries(${target} PRIVATE ${library})
  add_test(NAME hy4_flash.${name} COMMAND ${target})
  set_tests_properties(hy4_flash.${name} PROPERTIES
    LABELS "hy4_flash;${labels}")
  add_dependencies(hy4_flash_tests ${target})
endfunction()

add_hy4_flash_test(config gufo_hy4_flash "cpu")
add_hy4_flash_test(weights gufo_hy4_flash "cpu")
add_hy4_flash_test(engram gufo_hy4_flash "cpu")
add_hy4_flash_test(engram_nvme gufo_hy4_flash "cpu")
add_hy4_flash_test(tp_partition gufo_hy4_flash "cpu")
add_hy4_flash_test(chat_template gufo_hy4_flash "cpu")
add_hy4_flash_test(vision_prompt gufo_hy4_flash "cpu")
