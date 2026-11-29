#include <gufo/ext/registry.hpp>

#include "src/models/hy4_flash/tool_calls.hpp"

void hy4_flash_register(gufo::ext::Registry&) {
  gufo::models::hy4_flash::RegisterHy4ToolDialects();
}
