#ifndef GUFO_MODELS_HY4_FLASH_TOOL_CALLS_HPP_
#define GUFO_MODELS_HY4_FLASH_TOOL_CALLS_HPP_

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/core/json_constraint.hpp"

namespace gufo::models::hy4_flash {

inline constexpr std::string_view kDefaultToolDialectId = "hy4-flash";
inline constexpr std::string_view kOpensourceToolDialectId =
    "hy4-flash-opensource";

struct Hy4ToolTokens {
  std::string calls_open;
  std::string calls_close;
  std::string call_open;
  std::string call_close;
  std::string key_open;
  std::string key_close;
  std::string value_open;
  std::string value_close;
  std::string native_header;
  std::string raw_value_open;

  static Hy4ToolTokens ForSuffix(std::string_view suffix);
};

[[nodiscard]] sampling::JsonConstraint::ToolSyntax BuildHy4ToolSyntax(
    std::string_view suffix);

/// Scans Hy4-Flash `<tool_calls:...>` blocks and `<tool_call:...>` invocations.
/// Infers the HYTK suffix from `markers` (defaulting to `:6124c78e`).
void ScanHy4ToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr,
    bool partial = false);

/// Registers the Hy4-Flash tool dialects (`hy4-flash` and
/// `hy4-flash-opensource`). Safe to call repeatedly.
void RegisterHy4ToolDialects();

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_TOOL_CALLS_HPP_
