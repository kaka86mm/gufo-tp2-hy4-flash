#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s tokenizer-only.gguf [text...]\n", argv[0]);
    return 2;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  auto tokenizer = gufo::tokenization::QwenTokenizer::CreateFromGguf(
      *reader, &error);
  if (!tokenizer) {
    std::fprintf(stderr, "tokenizer: %s\n", error.c_str());
    return 1;
  }
  const char* defaults[] = {"你好，world 123", "Hello, world!",
                            "1 22 333 4444", "中文测试：混合English和123。",
                            "a  b\n\nc"};
  std::vector<std::string> texts;
  if (argc > 2) {
    for (int i = 2; i < argc; ++i) texts.emplace_back(argv[i]);
  } else {
    for (const char* t : defaults) texts.emplace_back(t);
  }
  for (const auto& text : texts) {
    const auto tokens = tokenizer->Encode(text, {});
    std::printf("TEXT %s\nIDS", text.c_str());
    for (auto id : tokens) std::printf(" %d", static_cast<int>(id));
    std::printf("\n");
  }
  return 0;
}
