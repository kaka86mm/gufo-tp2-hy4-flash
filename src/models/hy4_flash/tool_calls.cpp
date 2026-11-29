#include "src/models/hy4_flash/tool_calls.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::hy4_flash {
namespace {

std::string_view TrimAscii(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front())) != 0) {
    value.remove_prefix(1);
  }
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back())) != 0) {
    value.remove_suffix(1);
  }
  return value;
}

std::string_view BeforePartialDelimiter(std::string_view value,
                                        std::string_view delimiter) {
  for (auto size = std::min(value.size(), delimiter.size()); size > 0; --size) {
    if (delimiter.starts_with(value.substr(value.size() - size))) {
      return value.substr(0, value.size() - size);
    }
  }
  return value;
}

std::string_view SuffixFromMarkers(std::span<const std::string_view> markers) {
  constexpr std::string_view kPrefix = "<tool_calls";
  for (const auto marker : markers) {
    if (marker.starts_with(kPrefix) && marker.ends_with('>')) {
      return marker.substr(kPrefix.size(),
                           marker.size() - kPrefix.size() - 1);
    }
  }
  return ":6124c78e";
}

struct DialectStrings {
  Hy4ToolTokens tokens;
  std::string dialect_id;

  explicit DialectStrings(std::string_view suffix, std::string id)
      : tokens(Hy4ToolTokens::ForSuffix(suffix)), dialect_id(std::move(id)) {}
};

ext::ToolDialect BuildDialect(const DialectStrings& storage,
                              std::string_view suffix) {
  return {
      .format = sampling::JsonConstraint::ToolFormat::kJson,
      .markers = {storage.tokens.calls_open},
      .reasoning_markers = {storage.tokens.native_header},
      .closers = {storage.tokens.value_close, storage.tokens.call_close,
                  storage.tokens.calls_close},
      .scan_tool_calls = &ScanHy4ToolCalls,
      .id = storage.dialect_id,
      .syntax = BuildHy4ToolSyntax(suffix),
  };
}

}  // namespace

Hy4ToolTokens Hy4ToolTokens::ForSuffix(std::string_view suffix) {
  const std::string s(suffix);
  Hy4ToolTokens t;
  t.calls_open = "<tool_calls" + s + ">";
  t.calls_close = "</tool_calls" + s + ">";
  t.call_open = "<tool_call" + s + ">";
  t.call_close = "</tool_call" + s + ">";
  t.key_open = "<arg_key" + s + ">";
  t.key_close = "</arg_key" + s + ">";
  t.value_open = "<arg_value" + s + ">";
  t.value_close = "</arg_value" + s + ">";
  t.native_header = t.calls_open + t.call_open;
  t.raw_value_open = t.key_close + t.value_open;
  return t;
}

sampling::JsonConstraint::ToolSyntax BuildHy4ToolSyntax(
    std::string_view suffix) {
  const auto tokens = Hy4ToolTokens::ForSuffix(suffix);
  return {
      .open = tokens.calls_open,
      .name_prefix = tokens.call_open,
      .name_suffix = "",
      .close = tokens.call_close,
      .block_close = tokens.calls_close,
      .name_delimiters = "<",
      .values = {},
      .tagged =
          sampling::JsonConstraint::TaggedArguments{
              .parameter_open = tokens.key_open,
              .raw_value_open = tokens.raw_value_open,
              .typed_value_open = tokens.raw_value_open,
              .value_close = tokens.value_close,
              .parameter_separator = "",
          },
      .reasoning_header = true,
  };
}

void ScanHy4ToolCalls(std::string_view text,
                      std::span<const std::string_view> markers,
                      std::vector<ext::ScannedToolCall>* calls,
                      std::vector<std::pair<std::size_t, std::size_t>>* spans,
                      bool partial) {
  if (calls == nullptr) return;
  const auto tokens = Hy4ToolTokens::ForSuffix(SuffixFromMarkers(markers));
  std::size_t cursor = 0;
  std::size_t envelope_begin = std::string_view::npos;
  while (cursor < text.size()) {
    const std::size_t invoke_start = text.find(tokens.call_open, cursor);
    if (spans != nullptr) {
      if (envelope_begin == std::string_view::npos) {
        std::size_t begin = std::string_view::npos;
        std::size_t marker_size = 0;
        for (const auto marker : markers) {
          const auto position = text.find(marker, cursor);
          if (position < begin) {
            begin = position;
            marker_size = marker.size();
          }
        }
        if (begin == std::string_view::npos) break;
        envelope_begin = begin;
        cursor = begin + marker_size;
        continue;
      }
      if (const auto end = text.find(tokens.calls_close, cursor);
          end < invoke_start) {
        cursor = end + tokens.calls_close.size();
        spans->emplace_back(envelope_begin, cursor);
        envelope_begin = std::string_view::npos;
        continue;
      }
    }
    if (invoke_start == std::string_view::npos) break;

    const std::size_t body_start = invoke_start + tokens.call_open.size();
    const std::size_t next_key = text.find(tokens.key_open, body_start);
    const std::size_t next_call_end = text.find(tokens.call_close, body_start);
    const std::size_t name_end = std::min(next_key, next_call_end);
    if (name_end == std::string_view::npos) break;

    ext::ScannedToolCall call;
    call.name = std::string(TrimAscii(text.substr(body_start, name_end - body_start)));
    bool valid = !call.name.empty();
    std::size_t protected_end = name_end;
    std::size_t parameter_cursor = name_end;

    while (parameter_cursor < text.size()) {
      auto remainder = TrimAscii(text.substr(parameter_cursor));
      parameter_cursor =
          static_cast<std::size_t>(remainder.data() - text.data());
      if (!remainder.starts_with(tokens.key_open)) break;

      const std::size_t key_start = parameter_cursor + tokens.key_open.size();
      const std::size_t raw_value_pos =
          text.find(tokens.raw_value_open, key_start);
      if (raw_value_pos == std::string_view::npos) {
        protected_end = text.size();
        valid = false;
        break;
      }
      const std::string_view key =
          text.substr(key_start, raw_value_pos - key_start);
      const std::size_t val_start =
          raw_value_pos + tokens.raw_value_open.size();
      const std::size_t val_end = text.find(tokens.value_close, val_start);
      if (val_end == std::string_view::npos) {
        if (partial && !key.empty()) {
          call.unfinished = ext::ScannedToolArgument{
              .name = std::string(key),
              .value = std::string(BeforePartialDelimiter(
                  text.substr(val_start), tokens.value_close)),
              .is_string = true};
        }
        protected_end = text.size();
        valid = false;
        break;
      }
      if (!key.empty()) {
        ext::ScannedToolArgument argument{
            .name = std::string(key),
            .value = std::string(text.substr(val_start, val_end - val_start)),
            .is_string = false,
        };
        const auto previous =
            std::ranges::find(call.arguments, argument.name,
                              [](const auto& arg) { return arg.name; });
        if (previous == call.arguments.end()) {
          call.arguments.push_back(std::move(argument));
        } else if (previous->value != argument.value) {
          valid = false;
        }
      } else {
        valid = false;
      }
      parameter_cursor = val_end + tokens.value_close.size();
      protected_end = parameter_cursor;
    }

    auto tail = TrimAscii(text.substr(parameter_cursor));
    const std::size_t close_offset =
        static_cast<std::size_t>(tail.data() - text.data());
    const bool complete = tail.starts_with(tokens.call_close);
    call.valid = valid;
    call.complete = complete;
    if ((valid && complete) || (partial && !call.name.empty())) {
      calls->push_back(std::move(call));
      if (!(valid && complete)) break;
    }
    cursor =
        complete ? close_offset + tokens.call_close.size() : protected_end;
  }
}

void RegisterHy4ToolDialects() {
  static const DialectStrings kDefault(":6124c78e",
                                       std::string(kDefaultToolDialectId));
  static const DialectStrings kOpensource(
      ":opensource", std::string(kOpensourceToolDialectId));
  ext::RegisterToolDialect(BuildDialect(kDefault, ":6124c78e"));
  ext::RegisterToolDialect(BuildDialect(kOpensource, ":opensource"));
}

}  // namespace gufo::models::hy4_flash
