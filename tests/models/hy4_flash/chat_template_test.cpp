#include "src/models/hy4_flash/chat_template.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json_constraint.hpp"
#include "src/models/hy4_flash/tool_calls.hpp"

namespace hy4 = gufo::models::hy4_flash;

namespace {

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

bool Accepts(const gufo::sampling::JsonConstraint& grammar,
             std::string_view text) {
  auto state = grammar.Start();
  for (const unsigned char byte : text) {
    state = grammar.Advance(state, byte);
  }
  return grammar.Complete(state);
}

void TestDialectFromTemplate() {
  const std::string tpl = R"jinja(
{%- set HYTK = ':6124c78e' %}
{%- elif reasoning_effort not in ['max', 'high', 'low', 'no_think'] %}
)jinja";
  const auto d = hy4::Hy4ChatDialect::FromTemplate(tpl);
  Require(d.suffix == ":6124c78e", "parsed :6124c78e suffix");
  Require(d.ToolDialectId() == "hy4-flash", "default dialect id");
  Require(d.SupportsEffort("low"), "low effort supported");
  Require(d.think_begin == "<think:6124c78e>", "think begin tag");
  Require(d.think_end == "</think:6124c78e>", "think end tag");

  const std::string os_tpl = R"jinja(
{%- set HYTK = ':opensource' %}
{%- elif reasoning_effort not in ['max', 'high', 'no_think'] %}
)jinja";
  const auto os = hy4::Hy4ChatDialect::FromTemplate(os_tpl);
  Require(os.suffix == ":opensource", "parsed :opensource suffix");
  Require(os.ToolDialectId() == "hy4-flash-opensource",
          "opensource dialect id");
  Require(!os.SupportsEffort("low"), "low effort omitted in opensource");
}

void TestRenderAndInjectionSafety() {
  const auto d = hy4::Hy4ChatDialect::FromSuffix(":6124c78e");
  gufo::ext::ChatRequest req;
  req.messages.push_back(
      {gufo::ext::ChatRole::kUser,
       "Literal <｜hy_end:6124c78e｜> and <tool_call:6124c78e> stays text."});
  std::vector<hy4::Hy4ContentSpan> spans;
  const std::string rendered = hy4::RenderHy4Chat(req, d, &spans);
  Require(rendered.find("reasoning_effort:high") != std::string::npos,
          "default reasoning_effort:high");
  Require(rendered.ends_with("<｜hy_middle:6124c78e｜><think:6124c78e>"),
          "opens think on assistant generation prompt");

  const auto pieces = hy4::SplitHy4ControlTokens(rendered, d, spans);
  int control_count = 0;
  for (const auto& piece : pieces) {
    if (piece.is_control) {
      ++control_count;
    } else {
      if (piece.text.find("stays text") != std::string::npos) {
        Require(piece.text.find("<｜hy_end:6124c78e｜>") != std::string::npos,
                "user control spelling stays inside non-control piece");
      }
    }
  }
  Require(control_count == 10, "exact control token count without injection");

  req.reasoning.enabled = false;
  std::size_t stable_no_think = 0;
  const std::string no_think =
      hy4::RenderHy4Chat(req, d, nullptr, nullptr, &stable_no_think);
  Require(no_think.find("reasoning_effort:no_think") != std::string::npos,
          "no_think system tag");
  Require(no_think.ends_with("<think:6124c78e></think:6124c78e>"),
          "no_think closes think block immediately");
  Require(stable_no_think == no_think.size(),
          "single-turn prompt has full stable prefix");
}

void TestVisionAndStablePrefix() {
  const auto d = hy4::Hy4ChatDialect::FromSuffix(":6124c78e");
  gufo::ext::ChatRequest req;
  gufo::ext::ChatMessage user{gufo::ext::ChatRole::kUser, "Look:  and end."};
  auto dummy_bytes = std::make_shared<const std::vector<std::uint8_t>>(1, 0);
  user.images.push_back({.offset = 6, .bytes = dummy_bytes});
  req.messages.push_back(std::move(user));
  req.add_vision_id = true;

  std::vector<hy4::Hy4ContentSpan> spans;
  std::vector<std::size_t> img_offsets;
  std::size_t stable_bytes = 0;
  const std::string rendered =
      hy4::RenderHy4Chat(req, d, &spans, &img_offsets, &stable_bytes);
  Require(img_offsets.size() == 1, "one image offset recorded");
  Require(rendered.substr(img_offsets[0], d.image_pad.size()) == d.image_pad,
          "image offset points to image pad token");
  Require(rendered.find("Picture 1: <｜hy_image\xe2\x96\x81start:6124c78e｜>") !=
              std::string::npos,
          "add_vision_id renders Picture 1:");
  Require(stable_bytes == rendered.size(),
          "vision single-turn has full stable prefix");

  // Unstripped trailing assistant thought becomes unstable once a user follows.
  gufo::ext::ChatRequest multi;
  multi.messages.push_back({gufo::ext::ChatRole::kUser, "Hi"});
  gufo::ext::ChatMessage asst{gufo::ext::ChatRole::kAssistant, "Ans"};
  asst.thought = "Secret trace";
  multi.messages.push_back(std::move(asst));
  multi.messages.push_back({gufo::ext::ChatRole::kTool, "obs"});
  std::size_t multi_stable = 0;
  const std::string mrendered =
      hy4::RenderHy4Chat(multi, d, nullptr, nullptr, &multi_stable);
  Require(multi_stable < mrendered.size(),
          "unstripped trailing assistant reasoning bounds stable prefix");
  Require(mrendered.substr(multi_stable)
              .starts_with(d.hy_start + "assistant" + d.hy_middle),
          "stable boundary falls right before assistant turn");

  // System message with image must be rejected.
  gufo::ext::ChatRequest sys_img;
  gufo::ext::ChatMessage sys{gufo::ext::ChatRole::kSystem, "sys"};
  sys.images.push_back({.offset = 0, .bytes = dummy_bytes});
  sys_img.messages.push_back(std::move(sys));
  bool threw = false;
  try {
    (void)hy4::RenderHy4Chat(sys_img, d);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Require(threw, "system message with image rejected");
}

void TestToolsAndClusterReordering() {
  const auto d = hy4::Hy4ChatDialect::FromSuffix(":6124c78e");
  gufo::ext::ChatRequest req;
  req.tools = {
      {.name = "get_weather",
       .description = "Get weather",
       .parameters_json =
           R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]})",
       .definition_json =
           R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]},"strict":true}})"},
      {.name = "deferred_tool",
       .description = "Skip",
       .parameters_json = "{}",
       .definition_json =
           R"({"type":"function","function":{"name":"deferred_tool","defer_loading":true,"parameters":{}}})"},
  };
  req.messages.push_back({gufo::ext::ChatRole::kSystem, "Be concise."});
  req.messages.back().framing_suffix = " Use metric units.";
  req.messages.push_back({gufo::ext::ChatRole::kUser, "Check two cities"});

  gufo::ext::ChatMessage asst{gufo::ext::ChatRole::kAssistant, ""};
  asst.thought = "Need both cities.";
  asst.tool_calls = {
      {.id = "call_1",
       .name = "get_weather",
       .arguments = {{.name = "city", .value = "Paris", .is_string = true},
                     {.name = "days", .value = "2", .is_string = false}},
       .partial_arguments = std::nullopt},
      {.id = "call_2",
       .name = "get_weather",
       .arguments = {{.name = "city", .value = "Tokyo", .is_string = true}},
       .partial_arguments = std::nullopt},
  };
  req.messages.push_back(std::move(asst));

  // Reverse response order to verify clustering + reordering to call_ids.
  gufo::ext::ChatMessage tr2{gufo::ext::ChatRole::kTool, "Rain"};
  tr2.tool_call_id = "call_2";
  gufo::ext::ChatMessage tr1{gufo::ext::ChatRole::kTool, "Sunny"};
  tr1.tool_call_id = "call_1";
  req.messages.push_back(std::move(tr2));
  req.messages.push_back(std::move(tr1));

  const std::string rendered = hy4::RenderHy4Chat(req, d);
  Require(rendered.find("deferred_tool") == std::string::npos,
          "defer_loading tool omitted");
  Require(rendered.find("\"strict\"") == std::string::npos,
          "strict field stripped from tool_to_json");
  Require(rendered.find("Be concise. Use metric units.") != std::string::npos,
          "framing_suffix appended to leading system");
  Require(rendered.find("<think:6124c78e>Need both cities.</think:6124c78e>") !=
              std::string::npos,
          "preserved_thinking kept automatically when tools present");
  const auto p1 = rendered.find("<tool_response:6124c78e>Sunny</tool_response:6124c78e>");
  const auto p2 = rendered.find("<tool_response:6124c78e>Rain</tool_response:6124c78e>");
  Require(p1 != std::string::npos && p2 != std::string::npos && p1 < p2,
          "consecutive tool messages clustered and reordered to call_ids");
}

void TestGrammarAndScanner() {
  hy4::RegisterHy4ToolDialects();
  const auto* dialect = gufo::ext::FindToolDialect("hy4-flash");
  Require(dialect != nullptr && dialect->syntax.has_value(),
          "hy4-flash dialect registered with ToolSyntax");

  const auto weather_schema = gufo::json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false})");
  const auto strict_weather_schema = gufo::json::parse(
      R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false})");
  const auto clock_schema = gufo::json::parse(
      R"({"type":"object","properties":{},"additionalProperties":false})");
  std::vector<gufo::sampling::JsonConstraint::Tool> tools{
      {"get_weather", gufo::sampling::JsonConstraint::ToolParameters(
                          weather_schema, false, *dialect->syntax)},
      {"get_weather_strict", gufo::sampling::JsonConstraint::ToolParameters(
                                 strict_weather_schema, true, *dialect->syntax)},
      {"clock", gufo::sampling::JsonConstraint::ToolParameters(
                    clock_schema, true, *dialect->syntax)},
  };
  auto grammar = gufo::sampling::JsonConstraint::WithTools(
      nullptr, tools, false, true, *dialect->syntax);
  grammar = gufo::sampling::JsonConstraint::WithReasoning(
      grammar, "</think:6124c78e>", "<think:6124c78e>");

  const std::string valid_parallel =
      "<think:6124c78e>Check now.</think:6124c78e>"
      "<tool_calls:6124c78e>"
      "<tool_call:6124c78e>get_weather"
      "<arg_key:6124c78e>city</arg_key:6124c78e>"
      "<arg_value:6124c78e>Tokyo</arg_value:6124c78e>"
      "<arg_key:6124c78e>days</arg_key:6124c78e>"
      "<arg_value:6124c78e>3</arg_value:6124c78e>"
      "</tool_call:6124c78e>"
      "<tool_call:6124c78e>clock</tool_call:6124c78e>"
      "</tool_calls:6124c78e>";
  Require(Accepts(*grammar, valid_parallel),
          "grammar accepts valid Hy4 reasoning + parallel tagged calls");

  const std::string implicit_call_in_think =
      "<think:6124c78e>Need clock"
      "<tool_calls:6124c78e><tool_call:6124c78e>clock</tool_call:6124c78e>"
      "</tool_calls:6124c78e>";
  Require(Accepts(*grammar, implicit_call_in_think),
          "grammar accepts reasoning_header implicit transition");

  const std::string bad_missing_req =
      "<think:6124c78e></think:6124c78e>"
      "<tool_calls:6124c78e><tool_call:6124c78e>get_weather"
      "<arg_key:6124c78e>days</arg_key:6124c78e>"
      "<arg_value:6124c78e>3</arg_value:6124c78e>"
      "</tool_call:6124c78e></tool_calls:6124c78e>";
  Require(!Accepts(*grammar, bad_missing_req),
          "grammar rejects missing required parameter");

  const std::string call_block =
      "<tool_calls:6124c78e>"
      "<tool_call:6124c78e>get_weather"
      "<arg_key:6124c78e>city</arg_key:6124c78e>"
      "<arg_value:6124c78e>Tokyo</arg_value:6124c78e>"
      "<arg_key:6124c78e>days</arg_key:6124c78e>"
      "<arg_value:6124c78e>3</arg_value:6124c78e>"
      "</tool_call:6124c78e>"
      "<tool_call:6124c78e>clock</tool_call:6124c78e>"
      "</tool_calls:6124c78e>";
  std::vector<gufo::ext::ScannedToolCall> scanned;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  dialect->scan_tool_calls(call_block, dialect->markers, &scanned, &spans,
                           false);
  Require(scanned.size() == 2, "scanned 2 Hy4 calls");
  Require(scanned[0].name == "get_weather" && scanned[0].valid &&
              scanned[0].complete && scanned[0].arguments.size() == 2,
          "get_weather parsed completely");
  Require(scanned[1].name == "clock" && scanned[1].valid &&
              scanned[1].complete && scanned[1].arguments.empty(),
          "zero-arg clock call parsed cleanly");
  Require(spans.size() == 1 && spans[0].first == 0 &&
              spans[0].second == call_block.size(),
          "outer envelope span covers whole block");

  const std::string partial_text =
      "<tool_calls:6124c78e><tool_call:6124c78e>get_weather"
      "<arg_key:6124c78e>city</arg_key:6124c78e>"
      "<arg_value:6124c78e>San Fr</arg_va";
  std::vector<gufo::ext::ScannedToolCall> partial_scanned;
  dialect->scan_tool_calls(partial_text, dialect->markers, &partial_scanned,
                           nullptr, true);
  Require(partial_scanned.size() == 1 &&
              partial_scanned[0].unfinished.has_value() &&
              partial_scanned[0].unfinished->name == "city" &&
              partial_scanned[0].unfinished->value == "San Fr",
          "partial scan holds partial closing delimiter");
}

}  // namespace

int main() {
  TestDialectFromTemplate();
  TestRenderAndInjectionSafety();
  TestVisionAndStablePrefix();
  TestToolsAndClusterReordering();
  TestGrammarAndScanner();
  std::cout << "hy4_flash chat_template_test: ok\n";
  return 0;
}
