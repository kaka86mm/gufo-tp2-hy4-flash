#include "src/models/hy4_flash/chat_template.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/json.hpp"

namespace gufo::models::hy4_flash {
namespace {

constexpr std::string_view kBarOpen = "<\xef\xbd\x9c";
constexpr std::string_view kBarClose = "\xef\xbd\x9c>";

void MarkContent(const std::string& output, std::size_t begin,
                 std::vector<Hy4ContentSpan>* spans) {
  if (spans != nullptr && output.size() > begin) {
    spans->push_back({begin, output.size() - begin});
  }
}

void AppendMarked(std::string& output, std::string_view text,
                  std::vector<Hy4ContentSpan>* spans) {
  const std::size_t begin = output.size();
  output.append(text);
  MarkContent(output, begin, spans);
}

bool TruthyFlag(const json::Value* v) {
  if (v == nullptr || v->is_null()) return false;
  if (v->is_bool()) return v->as_bool();
  if (v->is_number()) return v->as_double() != 0.0;
  return !v->empty();
}

std::string SerializeToolJson(const ext::ChatTool& tool, bool* skip_deferred) {
  if (skip_deferred != nullptr) *skip_deferred = false;
  if (!tool.definition_json.empty()) {
    const auto def = json::parse(tool.definition_json);
    const auto* fn = def.is_object() ? def.find("function") : nullptr;
    const auto& spec = (fn != nullptr && fn->is_object()) ? *fn : def;
    if (spec.is_object()) {
      if (skip_deferred != nullptr && TruthyFlag(spec.find("defer_loading"))) {
        *skip_deferred = true;
        return {};
      }
      json::Value filtered = json::Value::object();
      for (const auto& [k, v] : spec.members()) {
        if (k == "defer_loading" || k == "strict") continue;
        filtered.append_member(k, v);
      }
      return filtered.tojson(json::Value::Numbers::kAsParsed);
    }
  }
  json::Value obj = json::Value::object();
  obj.append_member("name", json::Value(tool.name));
  if (!tool.description.empty()) {
    obj.append_member("description", json::Value(tool.description));
  }
  obj.append_member("parameters",
                    tool.parameters_json.empty()
                        ? json::Value::object()
                        : json::parse(tool.parameters_json));
  return obj.tojson(json::Value::Numbers::kAsParsed);
}

void AppendToolsPrompt(std::string& output,
                       std::span<const ext::ChatTool> tools,
                       const Hy4ChatDialect& dialect,
                       std::vector<Hy4ContentSpan>* spans) {
  output.append(
      "# Tools\n\nYou may call one or more functions to assist with the user "
      "query.\n\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n<tools>\n");
  bool first = true;
  for (const auto& tool : tools) {
    bool deferred = false;
    const std::string line = SerializeToolJson(tool, &deferred);
    if (deferred) continue;
    if (!first) output.push_back('\n');
    first = false;
    AppendMarked(output, line, spans);
  }
  output.append("\n</tools>\n\nFor function call returns, you should first print ");
  output.append(dialect.tools.calls_open);
  output.append("\nFor each function call, you should return object like:\n");
  output.append(dialect.tools.call_open);
  output.append("{function-name}");
  output.append(dialect.tools.key_open);
  output.append("{arg-key-1}");
  output.append(dialect.tools.key_close);
  output.append(dialect.tools.value_open);
  output.append("{arg-value-1}");
  output.append(dialect.tools.value_close);
  output.append(dialect.tools.key_open);
  output.append("{arg-key-2}");
  output.append(dialect.tools.key_close);
  output.append(dialect.tools.value_open);
  output.append("{arg-value-2}");
  output.append(dialect.tools.value_close);
  output.append("...");
  output.append(dialect.tools.call_close);
  output.append("\nAt the end of function call returns, you should print ");
  output.append(dialect.tools.calls_close);
}

std::string_view RawRoleName(ext::ChatRole role) {
  switch (role) {
    case ext::ChatRole::kSystem:
      return "system";
    case ext::ChatRole::kDeveloper:
      return "developer";
    case ext::ChatRole::kUser:
      return "user";
    case ext::ChatRole::kAssistant:
      return "assistant";
    case ext::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

struct TurnEntry {
  const ext::ChatMessage* message{nullptr};
  std::vector<const ext::ChatMessage*> tools;
  [[nodiscard]] ext::ChatRole role() const noexcept {
    return message != nullptr ? message->role : ext::ChatRole::kTool;
  }
};

void AppendMessageBody(std::string& output, const ext::ChatMessage& message,
                       bool add_vision_id, const Hy4ChatDialect& dialect,
                       std::size_t& image_count,
                       std::vector<std::size_t>* image_offsets,
                       std::vector<Hy4ContentSpan>* spans) {
  if (message.images.empty()) {
    AppendMarked(output, message.content, spans);
    AppendMarked(output, message.framing_suffix, spans);
    return;
  }
  std::size_t cursor = 0;
  for (const auto& image : message.images) {
    const std::size_t at = std::min(image.offset, message.content.size());
    if (at > cursor) {
      AppendMarked(output,
                   std::string_view(message.content).substr(cursor, at - cursor),
                   spans);
    }
    ++image_count;
    if (add_vision_id) {
      output.append("Picture " + std::to_string(image_count) + ": ");
    }
    output.append(dialect.image_start);
    if (image_offsets != nullptr) {
      image_offsets->push_back(output.size());
    }
    output.append(dialect.image_pad);
    output.append(dialect.image_end);
    cursor = at;
  }
  if (cursor < message.content.size()) {
    AppendMarked(output, std::string_view(message.content).substr(cursor),
                 spans);
  }
  AppendMarked(output, message.framing_suffix, spans);
}

void AppendToolResponses(std::string& output,
                         std::span<const ext::ChatMessage* const> cluster,
                         std::span<const std::string> call_ids,
                         bool add_vision_id, const Hy4ChatDialect& dialect,
                         std::size_t& image_count,
                         std::vector<std::size_t>* image_offsets,
                         std::vector<Hy4ContentSpan>* spans) {
  std::vector<const ext::ChatMessage*> ordered;
  bool matched = !call_ids.empty() && call_ids.size() == cluster.size();
  if (matched) {
    ordered.reserve(cluster.size());
    for (const auto& cid : call_ids) {
      std::size_t hits = 0;
      const ext::ChatMessage* hit = nullptr;
      for (const auto* msg : cluster) {
        if (!msg->tool_call_id.empty() && msg->tool_call_id == cid) {
          ++hits;
          hit = msg;
        }
      }
      if (hits == 1U) {
        ordered.push_back(hit);
      } else {
        matched = false;
        break;
      }
    }
  }
  for (const auto* msg : matched ? std::span<const ext::ChatMessage* const>(ordered)
                                 : cluster) {
    output.append(dialect.toolresponse_begin);
    AppendMessageBody(output, *msg, add_vision_id, dialect, image_count,
                      image_offsets, spans);
    output.append(dialect.toolresponse_end);
  }
}

void AppendAssistantTurn(std::string& output, const ext::ChatMessage& message,
                         bool keep_reasoning, bool add_vision_id,
                         std::vector<std::string>* out_call_ids,
                         const Hy4ChatDialect& dialect,
                         std::size_t& image_count,
                         std::vector<std::size_t>* image_offsets,
                         std::vector<Hy4ContentSpan>* spans) {
  output.append(dialect.hy_start);
  output.append("assistant");
  output.append(dialect.hy_middle);
  output.append(dialect.think_begin);
  if (keep_reasoning && !message.thought.empty()) {
    AppendMarked(output, message.thought, spans);
  }
  output.append(dialect.think_end);
  AppendMessageBody(output, message, add_vision_id, dialect, image_count,
                    image_offsets, spans);

  if (message.tool_calls.empty()) {
    out_call_ids->clear();
    output.append(dialect.hy_end);
    return;
  }

  std::vector<std::string> ids;
  bool complete = true;
  for (const auto& call : message.tool_calls) {
    if (!call.id.empty()) {
      ids.push_back(call.id);
    } else {
      complete = false;
    }
  }
  *out_call_ids = complete ? std::move(ids) : std::vector<std::string>{};

  output.append(dialect.tools.calls_open);
  for (const auto& call : message.tool_calls) {
    output.append(dialect.tools.call_open);
    AppendMarked(output, call.name, spans);
    for (const auto& arg : call.arguments) {
      output.append(dialect.tools.key_open);
      AppendMarked(output, arg.name, spans);
      output.append(dialect.tools.key_close);
      output.append(dialect.tools.value_open);
      AppendMarked(output, arg.value, spans);
      output.append(dialect.tools.value_close);
    }
    output.append(dialect.tools.call_close);
  }
  output.append(dialect.tools.calls_close);
  output.append(dialect.hy_end);
}

}  // namespace

Hy4ChatDialect Hy4ChatDialect::FromSuffix(std::string_view suffix,
                                          std::vector<std::string> efforts) {
  Hy4ChatDialect d;
  d.suffix = std::string(suffix);
  d.efforts = std::move(efforts);
  d.hy_start = std::string(kBarOpen) + "hy_start" + d.suffix +
               std::string(kBarClose);
  d.hy_middle = std::string(kBarOpen) + "hy_middle" + d.suffix +
                std::string(kBarClose);
  d.hy_end =
      std::string(kBarOpen) + "hy_end" + d.suffix + std::string(kBarClose);
  d.hy_pad =
      std::string(kBarOpen) + "hy_pad" + d.suffix + std::string(kBarClose);
  d.reasoning_mode = std::string(kBarOpen) + "reasoning_mode" + d.suffix +
                     std::string(kBarClose);
  d.think_begin = "<think" + d.suffix + ">";
  d.think_end = "</think" + d.suffix + ">";
  d.toolresponse_begin = "<tool_response" + d.suffix + ">";
  d.toolresponse_end = "</tool_response" + d.suffix + ">";
  d.image_start = std::string(kBarOpen) + "hy_image\xe2\x96\x81" + "start" +
                  d.suffix + std::string(kBarClose);
  d.image_pad = std::string(kBarOpen) + "hy_image\xe2\x96\x81" + "pad" +
                d.suffix + std::string(kBarClose);
  d.image_end = std::string(kBarOpen) + "hy_image\xe2\x96\x81" + "end" +
                d.suffix + std::string(kBarClose);
  d.image_newline = std::string(kBarOpen) + "hy_image\xe2\x96\x81" + "newline" +
                    d.suffix + std::string(kBarClose);
  d.tools = Hy4ToolTokens::ForSuffix(d.suffix);
  return d;
}

Hy4ChatDialect Hy4ChatDialect::FromTemplate(std::string_view chat_template) {
  constexpr std::string_view kSuffixKey = "set HYTK = '";
  constexpr std::string_view kEffortsKey = "reasoning_effort not in [";
  const auto at = chat_template.find(kSuffixKey);
  if (at == std::string_view::npos) {
    return FromSuffix(":6124c78e");
  }
  const auto begin = at + kSuffixKey.size();
  const auto close = chat_template.find('\'', begin);
  if (close == std::string_view::npos || close == begin) {
    return FromSuffix(":6124c78e");
  }
  const auto suffix = chat_template.substr(begin, close - begin);
  std::vector<std::string> efforts{"max", "high", "low", "no_think"};
  if (const auto list = chat_template.find(kEffortsKey);
      list != std::string_view::npos) {
    const auto list_begin = list + kEffortsKey.size();
    if (const auto list_end = chat_template.find(']', list_begin);
        list_end != std::string_view::npos) {
      std::vector<std::string> parsed;
      const auto items = chat_template.substr(list_begin, list_end - list_begin);
      for (std::size_t p = items.find('\''); p != std::string_view::npos;
           p = items.find('\'', p)) {
        const auto q = items.find('\'', p + 1);
        if (q == std::string_view::npos) break;
        parsed.emplace_back(items.substr(p + 1, q - p - 1));
        p = q + 1;
      }
      if (!parsed.empty()) efforts = std::move(parsed);
    }
  }
  return FromSuffix(suffix, std::move(efforts));
}

std::string Hy4ChatDialect::ToolDialectId() const {
  return suffix == ":opensource" ? std::string(kOpensourceToolDialectId)
                                 : std::string(kDefaultToolDialectId);
}

bool Hy4ChatDialect::SupportsEffort(std::string_view effort) const noexcept {
  return std::ranges::find(efforts, effort) != efforts.end();
}

std::string ResolveHy4ReasoningEffort(const gufo::ReasoningOptions& reasoning,
                                      const Hy4ChatDialect& dialect) {
  if (reasoning.enabled.has_value() && !*reasoning.enabled) {
    return "no_think";
  }
  if (!reasoning.effort.has_value()) {
    return dialect.SupportsEffort("high") ? "high" : dialect.efforts.front();
  }
  std::string_view mapped = "high";
  switch (*reasoning.effort) {
    case gufo::ReasoningEffort::kMinimal:
    case gufo::ReasoningEffort::kLow:
      mapped = dialect.SupportsEffort("low") ? "low" : "high";
      break;
    case gufo::ReasoningEffort::kMedium:
    case gufo::ReasoningEffort::kHigh:
    case gufo::ReasoningEffort::kXHigh:
      mapped = "high";
      break;
    case gufo::ReasoningEffort::kMax:
      mapped = dialect.SupportsEffort("max") ? "max" : "high";
      break;
  }
  return dialect.SupportsEffort(mapped) ? std::string(mapped)
                                        : std::string("high");
}

std::string RenderHy4Chat(const ext::ChatRequest& request,
                          const Hy4ChatDialect& dialect,
                          std::vector<Hy4ContentSpan>* content_spans,
                          std::vector<std::size_t>* image_offsets,
                          std::size_t* stable_prefix_bytes,
                          std::size_t* system_prefix_bytes) {
  if (content_spans != nullptr) content_spans->clear();
  if (image_offsets != nullptr) image_offsets->clear();
  if (system_prefix_bytes != nullptr) *system_prefix_bytes = 0;

  const std::span<const ext::ChatTool> tools =
      request.tool_choice == ext::ChatRequest::ToolChoice::kNone
          ? std::span<const ext::ChatTool>{}
          : std::span<const ext::ChatTool>{request.tools};
  const bool has_tools = !tools.empty();
  const bool preserved_thinking =
      request.reasoning.preserve_thinking.value_or(has_tools);
  const std::string effort = ResolveHy4ReasoningEffort(request.reasoning, dialect);

  std::vector<TurnEntry> entries;
  entries.reserve(request.messages.size());
  for (const auto& message : request.messages) {
    if (message.role == ext::ChatRole::kTool) {
      if (entries.empty() || entries.back().message != nullptr) {
        entries.emplace_back();
      }
      entries.back().tools.push_back(&message);
    } else {
      entries.push_back(TurnEntry{.message = &message, .tools = {}});
    }
  }

  std::ptrdiff_t last_user_idx = -1;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].role() == ext::ChatRole::kUser) {
      last_user_idx = static_cast<std::ptrdiff_t>(i);
    }
  }

  const bool has_leading_system =
      !entries.empty() &&
      (entries.front().role() == ext::ChatRole::kSystem ||
       entries.front().role() == ext::ChatRole::kDeveloper);

  std::string output;
  const std::string mode_tag =
      dialect.reasoning_mode + "reasoning_effort:" + effort;
  if (!has_leading_system) {
    output.append(dialect.hy_start);
    output.append("system");
    output.append(dialect.hy_middle);
    if (has_tools) {
      AppendToolsPrompt(output, tools, dialect, content_spans);
    }
    output.append(mode_tag);
    output.append(dialect.hy_end);
    if (has_tools && system_prefix_bytes != nullptr) {
      *system_prefix_bytes = output.size();
    }
  }

  std::size_t image_count = 0;
  std::optional<std::size_t> mutable_reasoning_byte;
  std::vector<std::string> prev_call_ids;
  bool last_is_assistant = false;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& entry = entries[i];
    if (entry.message == nullptr) {
      output.append(dialect.hy_start);
      output.append("tool");
      output.append(dialect.hy_middle);
      AppendToolResponses(output, entry.tools, prev_call_ids,
                          request.add_vision_id, dialect, image_count,
                          image_offsets, content_spans);
      output.append(dialect.hy_end);
      prev_call_ids.clear();
      last_is_assistant = false;
      continue;
    }

    const auto& msg = *entry.message;
    if ((msg.role == ext::ChatRole::kSystem ||
         msg.role == ext::ChatRole::kDeveloper) &&
        !msg.images.empty()) {
      throw std::invalid_argument("System message cannot contain images.");
    }
    if (i == 0 && has_leading_system) {
      output.append(dialect.hy_start);
      output.append("system");
      output.append(dialect.hy_middle);
      if (has_tools) {
        AppendToolsPrompt(output, tools, dialect, content_spans);
      }
      const bool has_body =
          !msg.content.empty() || !msg.framing_suffix.empty();
      if (has_tools && has_body) {
        output.append("\n\n");
      }
      AppendMarked(output, msg.content, content_spans);
      AppendMarked(output, msg.framing_suffix, content_spans);
      output.append(mode_tag);
      output.append(dialect.hy_end);
      if (system_prefix_bytes != nullptr) {
        *system_prefix_bytes = output.size();
      }
      prev_call_ids.clear();
      last_is_assistant = false;
    } else if (msg.role == ext::ChatRole::kAssistant) {
      const bool keep =
          effort != "no_think" &&
          (preserved_thinking ||
           static_cast<std::ptrdiff_t>(i) > last_user_idx);
      if (effort != "no_think" && !preserved_thinking &&
          static_cast<std::ptrdiff_t>(i) > last_user_idx &&
          !msg.thought.empty() && !mutable_reasoning_byte.has_value()) {
        mutable_reasoning_byte = output.size();
      }
      AppendAssistantTurn(output, msg, keep, request.add_vision_id,
                          &prev_call_ids, dialect, image_count, image_offsets,
                          content_spans);
      last_is_assistant = (i + 1 == entries.size());
    } else {
      output.append(dialect.hy_start);
      output.append(RawRoleName(msg.role));
      output.append(dialect.hy_middle);
      AppendMessageBody(output, msg, request.add_vision_id, dialect,
                        image_count, image_offsets, content_spans);
      output.append(dialect.hy_end);
      prev_call_ids.clear();
      last_is_assistant = false;
    }
  }

  if (!last_is_assistant) {
    output.append(dialect.hy_start);
    output.append("assistant");
    output.append(dialect.hy_middle);
    output.append(dialect.think_begin);
    if (effort == "no_think") {
      output.append(dialect.think_end);
    }
  }

  if (stable_prefix_bytes != nullptr) {
    *stable_prefix_bytes = mutable_reasoning_byte.value_or(output.size());
  }
  return output;
}

std::vector<Hy4PromptPiece> SplitHy4ControlTokens(
    std::string_view rendered, const Hy4ChatDialect& dialect,
    std::span<const Hy4ContentSpan> content_spans) {
  const std::array<std::string_view, 21> controls{
      dialect.hy_start,
      dialect.hy_middle,
      dialect.hy_end,
      dialect.hy_pad,
      dialect.reasoning_mode,
      dialect.think_begin,
      dialect.think_end,
      dialect.tools.calls_open,
      dialect.tools.calls_close,
      dialect.tools.call_open,
      dialect.tools.call_close,
      dialect.tools.key_open,
      dialect.tools.key_close,
      dialect.tools.value_open,
      dialect.tools.value_close,
      dialect.toolresponse_begin,
      dialect.toolresponse_end,
      dialect.image_start,
      dialect.image_pad,
      dialect.image_end,
      dialect.image_newline,
  };

  std::vector<Hy4PromptPiece> pieces;
  std::size_t text_begin = 0;
  std::size_t pos = 0;
  std::size_t span_idx = 0;
  while (pos < rendered.size()) {
    while (span_idx < content_spans.size() &&
           (content_spans[span_idx].size == 0 ||
            content_spans[span_idx].offset + content_spans[span_idx].size <=
                pos)) {
      ++span_idx;
    }
    if (span_idx < content_spans.size() &&
        pos >= content_spans[span_idx].offset) {
      pos = content_spans[span_idx].offset + content_spans[span_idx].size;
      continue;
    }
    const std::size_t next_lt = rendered.find('<', pos);
    if (next_lt == std::string_view::npos) break;
    pos = next_lt;
    std::string_view matched;
    for (const auto token : controls) {
      if (!token.empty() && rendered.substr(pos).starts_with(token) &&
          token.size() > matched.size()) {
        matched = token;
      }
    }
    if (matched.empty()) {
      ++pos;
      continue;
    }
    const std::size_t end = pos + matched.size();
    while (span_idx < content_spans.size() &&
           (content_spans[span_idx].size == 0 ||
            content_spans[span_idx].offset + content_spans[span_idx].size <=
                pos)) {
      ++span_idx;
    }
    if (span_idx < content_spans.size() &&
        content_spans[span_idx].offset < end) {
      ++pos;
      continue;
    }
    if (pos > text_begin) {
      pieces.push_back(
          {rendered.substr(text_begin, pos - text_begin), false});
    }
    pieces.push_back({rendered.substr(pos, end - pos), true});
    pos = end;
    text_begin = end;
  }
  if (text_begin < rendered.size()) {
    pieces.push_back({rendered.substr(text_begin), false});
  }
  return pieces;
}

}  // namespace gufo::models::hy4_flash
