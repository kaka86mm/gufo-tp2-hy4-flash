#include <gufo/ext/generated/hy4_flash_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/runner.hpp"
#include "src/models/hy4_flash/tool_calls.hpp"

namespace gufo::models::hy4_flash {
namespace {

bool ProbeHy4Gguf(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture").value_or("") ==
         "hy_v4_flash";
}

bool ProbeHy4Root(std::string_view model_root) {
  return model_root.find("Hy4") != std::string_view::npos ||
         model_root.find("hy4") != std::string_view::npos;
}

}  // namespace
}  // namespace gufo::models::hy4_flash

void hy4_flash_provider_register(gufo::ext::Registry& registry) {
  gufo::models::hy4_flash::RegisterHy4ToolDialects();
  registry.AddProvider(gufo::ext::generated::extension_hy4_flash::
                           kProvider_hy4_flash);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "hy4-flash",
      .probe = &gufo::models::hy4_flash::ProbeHy4Root,
      .probe_gguf = &gufo::models::hy4_flash::ProbeHy4Gguf,
      .create = &gufo::models::hy4_flash::CreateHy4TextRunner,
  });
#endif
}
