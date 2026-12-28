#ifndef GUFO_MODELS_HY4_FLASH_CHAT_TEMPLATE_HPP_
#define GUFO_MODELS_HY4_FLASH_CHAT_TEMPLATE_HPP_

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/models/hy4_flash/tool_calls.hpp"

namespace gufo::models::hy4_flash {

struct Hy4ChatDialect {
  std::string suffix{":6124c78e"};
  std::vector<std::string> efforts{"max", "high", "low", "no_think"};

  std::string hy_start;
  std::string hy_middle;
  std::string hy_end;
  std::string hy_pad;
  std::string reasoning_mode;
  std::string think_begin;
  std::string think_end;
  std::string toolresponse_begin;
  std::string toolresponse_end;
  std::string image_start;
  std::string image_pad;
  std::string image_end;
  std::string image_newline;
  Hy4ToolTokens tools;

  [[nodiscard]] static Hy4ChatDialect FromSuffix(std::string_view suffix,
                                                 std::vector<std::string> efforts =
                                                     {"max", "high", "low",
                                                      "no_think"});
  [[nodiscard]] static Hy4ChatDialect FromTemplate(
      std::string_view chat_template);
  [[nodiscard]] std::string ToolDialectId() const;
  [[nodiscard]] bool SupportsEffort(std::string_view effort) const noexcept;
};

struct Hy4ContentSpan {
  std::size_t offset{0};
  std::size_t size{0};
};

struct Hy4PromptPiece {
  std::string_view text;
  bool is_control{false};
};

[[nodiscard]] std::string ResolveHy4ReasoningEffort(
    const gufo::ReasoningOptions& reasoning, const Hy4ChatDialect& dialect);

[[nodiscard]] std::string RenderHy4Chat(
    const ext::ChatRequest& request, const Hy4ChatDialect& dialect,
    std::vector<Hy4ContentSpan>* content_spans = nullptr,
    std::vector<std::size_t>* image_offsets = nullptr,
    std::size_t* stable_prefix_bytes = nullptr,
    std::size_t* system_prefix_bytes = nullptr);

[[nodiscard]] std::vector<Hy4PromptPiece> SplitHy4ControlTokens(
    std::string_view rendered, const Hy4ChatDialect& dialect,
    std::span<const Hy4ContentSpan> content_spans);

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_CHAT_TEMPLATE_HPP_
