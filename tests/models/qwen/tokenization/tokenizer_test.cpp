#include "src/families/qwen/text/tokenizer.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/control_tokens/control_tokens.hpp"

using gufo::tokenization::kEndOfText;
using gufo::tokenization::kImagePad;
using gufo::tokenization::kImEnd;
using gufo::tokenization::kImStart;

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

// Simple in-memory GGUF builder for tokenizer tests
class GgufTokenizerBuilder {
public:
  GgufTokenizerBuilder() {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(static_cast<std::uint32_t>(3));
    tensor_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
    metadata_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
  }

  void AddMetadataString(std::string_view key, std::string_view val) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(gufo::core::GgufValueType::kString));
    AppendString(val);
    metadata_count_++;
  }

  void AddMetadataUint32(std::string_view key, std::uint32_t val) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(gufo::core::GgufValueType::kUint32));
    AppendPod(val);
    metadata_count_++;
  }

  void AddMetadataStringArray(std::string_view key,
                              const std::vector<std::string>& arr) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(gufo::core::GgufValueType::kArray));
    AppendPod(static_cast<std::uint32_t>(gufo::core::GgufValueType::kString));
    AppendPod(static_cast<std::uint64_t>(arr.size()));
    for (const auto& s : arr) {
      AppendString(s);
    }
    metadata_count_++;
  }

  std::vector<std::uint8_t> Build() {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    // Align to 32
    std::size_t rem = buffer_.size() % 32;
    if (rem != 0) {
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    }
    return buffer_;
  }

private:
  void AppendBytes(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    buffer_.insert(buffer_.end(), p, p + len);
  }

  template<typename T>
  void AppendPod(T val) {
    AppendBytes(&val, sizeof(T));
  }

  void AppendString(std::string_view s) {
    std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t tensor_count_pos_{0};
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
};

void TestDirectVocabularyTokenizer() {
  std::vector<std::string> tokens = {
      std::string(kEndOfText),  // 0
      std::string(kImStart),    // 1
      std::string(kImEnd),      // 2
      "H",
      "e",
      "l",
      "o",
      "W",
      "r",
      "d",
      " ",  // 3..10
      "He",
      "ll",
      "llo",
      "Hello",
      "World"  // 11..15
  };

  std::vector<std::string> merges = {
      "H e",     // -> He (11)
      "l l",     // -> ll (12)
      "ll o",    // -> llo (13)
      "He llo",  // -> Hello (14)
      "W o",    "r d", "Wo r", "Wor d", "W orld",
  };

  std::unordered_map<std::string, gufo::tokenization::TokenId> specials = {
      {std::string(kEndOfText), 0},
      {std::string(kImStart), 1},
      {std::string(kImEnd), 2},
  };

  std::string err;
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      tokens, merges, specials, &err);
  Expect(tok != nullptr, "CreateFromVocabulary succeeds: " + err);
  Expect(tok->GetVocabSize() == tokens.size(), "Vocab size matches");

  // Test special token recognition
  Expect(tok->IsSpecialToken(0), "Token 0 is special");
  Expect(tok->IsSpecialToken(1), "Token 1 is special");
  Expect(tok->IsSpecialToken(2), "Token 2 is special");
  Expect(!tok->IsSpecialToken(3), "Token 3 is not special");

  // Encode with special tokens
  gufo::tokenization::TokenizerOptions opts;
  opts.parse_special_tokens = true;

  auto encoded = tok->Encode("<|im_start|>Hello World<|im_end|>", opts);
  Expect(!encoded.empty(), "Encoded not empty");
  Expect(encoded.front() == 1, "First token is <|im_start|>");
  Expect(encoded.back() == 2, "Last token is <|im_end|>");

  // Decode back
  auto decoded = tok->Decode(encoded);
  Expect(decoded == "<|im_start|>Hello World<|im_end|>",
         "Decoded text matches original");
}

void TestGgufTokenizerLoading() {
  GgufTokenizerBuilder builder;
  builder.AddMetadataString("tokenizer.ggml.model", "gpt2");
  builder.AddMetadataString("tokenizer.ggml.pre", "qwen35");
  builder.AddMetadataUint32("tokenizer.ggml.eos_token_id", 151645U);
  builder.AddMetadataUint32("tokenizer.ggml.padding_token_id", 151643U);

  std::vector<std::string> vocab;
  vocab.reserve(256 + 10);
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back("th");
  vocab.emplace_back("the");
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  const auto tool_call_start =
      static_cast<gufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("<tool_call>");
  const auto tool_call_end =
      static_cast<gufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("</tool_call>");
  const auto tool_response_start =
      static_cast<gufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("<tool_response>");
  const auto tool_response_end =
      static_cast<gufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("</tool_response>");

  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataStringArray("tokenizer.ggml.merges", {"t h", "th e"});

  auto binary = builder.Build();

  std::string err;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
  Expect(reader != nullptr, "Reader open succeeds: " + err);

  auto tok = gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &err);
  Expect(tok != nullptr, "Tokenizer created from GGUF: " + err);
  Expect(tok->GetEosTokenId() == 151645U, "EOS token ID matches");
  Expect(tok->GetPadTokenId() == 151643U, "PAD token ID matches");

  // Encode "the"
  auto encoded = tok->Encode("the");
  Expect(!encoded.empty(), "Encoded 'the' is not empty");
  auto decoded = tok->Decode(encoded);
  Expect(decoded == "the", "Roundtrip decoding of 'the' matches");

  encoded = tok->Encode("<tool_call>x</tool_call>");
  Expect(encoded.size() == 3 && encoded.front() == tool_call_start &&
             encoded.back() == tool_call_end,
         "Qwen tool-call markers are parsed as special tokens");
  encoded = tok->Encode("<tool_response>x</tool_response>");
  Expect(encoded.size() == 3 && encoded.front() == tool_response_start &&
             encoded.back() == tool_response_end,
         "Qwen tool-response markers are parsed as special tokens");

  // Independent short encodes provide exact token IDs at known regex
  // boundaries. Exercise repetition, memo saturation and unbounded pieces.
  std::string paragraph;
  std::vector<gufo::tokenization::TokenId> expected;
  for (std::size_t i = 0; i < 768; ++i) {
    const auto line =
        (i % 3 == 0 ? std::string("the the e\u0301")
         : i % 3 == 1
             ? std::string(i % 150 + 2, 't')
             : "the " + std::string{static_cast<char>('a' + i % 26),
                                    static_cast<char>('a' + i / 26 % 26)}) +
        "\n";
    paragraph += line;
    const auto part = tok->Encode(line);
    expected.insert(expected.end(), part.begin(), part.end());
  }
  Expect(tok->Encode(paragraph) == expected,
         "long normalized spans preserve exact per-piece BPE tokens");
  Expect(tok->Encode(paragraph) == expected,
         "BPE memo does not retain request state");
}

void TestStopTokensFollowVocabulary() {
  const std::vector<std::string> vocab{
      "text", std::string(kEndOfText), std::string(kImStart),
      std::string(kImEnd), std::string(kImagePad)};
  const std::unordered_map<std::string, gufo::tokenization::TokenId> specials{
      {std::string(kEndOfText), 1},
      {std::string(kImStart), 2},
      {std::string(kImEnd), 3},
      {std::string(kImagePad), 4}};
  auto direct = gufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials);
  Expect(direct && direct->IsStopToken(1) && direct->IsStopToken(3),
         "direct vocabulary derives both generation terminators");
  Expect(!direct->IsStopToken(0) && !direct->IsStopToken(4) &&
             !direct->IsStopToken(151643) && !direct->IsStopToken(248044) &&
             !direct->IsStopToken(248046) &&
             !direct->IsStopToken(gufo::tokenization::kInvalidTokenId),
         "ordinary, image and foreign-vocabulary IDs do not end generation");

  GgufTokenizerBuilder builder;
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataUint32("tokenizer.ggml.eos_token_id", 3);
  builder.AddMetadataUint32("tokenizer.ggml.padding_token_id", 4);
  auto bytes = builder.Build();
  auto reader = gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
  Expect(reader != nullptr, "stop-token GGUF opens");
  auto gguf = gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader);
  Expect(gguf && gguf->IsStopToken(1) && gguf->IsStopToken(3) &&
             !gguf->IsStopToken(gguf->GetPadTokenId()),
         "GGUF padding is not a generation terminator");
}

void TestUnicodeContractionBoundary() {
  GgufTokenizerBuilder builder;
  builder.AddMetadataString("tokenizer.ggml.model", "gpt2");
  builder.AddMetadataString("tokenizer.ggml.pre", "qwen35");
  // Byte-level spellings for U+017F, with a merge across the boundary that
  // the official case-insensitive 's contraction must prevent.
  builder.AddMetadataStringArray("tokenizer.ggml.tokens",
                                 {"'", "Å", "¿", "a", "Å¿", "Å¿a"});
  builder.AddMetadataStringArray("tokenizer.ggml.merges", {"Å ¿", "Å¿ a"});
  auto binary = builder.Build();
  std::string error;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, error);
  auto tokenizer =
      gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  Expect(tokenizer != nullptr, error);
  Expect(tokenizer->Encode("'ſa") ==
             std::vector<gufo::tokenization::TokenId>({0, 4, 3}),
         "Unicode contraction prevents a merge into the following word");
}

void TestEmptyAndSpecialEdgeCases() {
  std::vector<std::string> tokens = {std::string(kEndOfText), "a", "b", "c"};
  std::vector<std::string> merges = {};
  std::string err;
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      tokens, merges, {{std::string(kEndOfText), 0}}, &err);
  Expect(tok != nullptr, "Tokenizer initialized");

  gufo::tokenization::TokenizerOptions opts;
  opts.add_bos = false;
  opts.add_eos = false;
  auto empty_encoded = tok->Encode("", opts);
  Expect(empty_encoded.empty(), "Empty input encodes to empty vector");

  auto empty_decoded = tok->Decode({});
  Expect(empty_decoded.empty(), "Empty vector decodes to empty string");
}

void TestCorpusConformance() {
  std::vector<std::string> vocab;
  vocab.reserve(256 + 20);
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  vocab.emplace_back(kEndOfText);
  vocab.emplace_back("<think>");
  vocab.emplace_back("</think>");

  std::unordered_map<std::string, gufo::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {std::string(kEndOfText), 258},
      {"<think>", 259},
      {"</think>", 260},
  };

  std::string err;
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tok != nullptr, "Tokenizer initialized for corpus conformance");

  const std::vector<std::string> test_strings = {
      "",
      "Hello, world! Welcome to Strix Halo.",
      "  Leading spaces\n\nDouble newline\tTab\r\nCRLF",
      "你好世界！ Привет мир! Γειά σου κόσμε! مرحبا بالعالم! 🚀✨🔥",
      "<|im_start|>system\nYou are a helpful assistant.<|im_end|>",
      "<think>\nLet's analyze the hardware "
      "architecture.\n</think><|endoftext|>",
      "template <typename T>\nconstexpr T Square(T x) noexcept {\n  return x "
      "* "
      "x;\n}\n",
      "3.1415926535 0xDEADBEEF 128*1024=131072",
  };

  gufo::tokenization::TokenizerOptions opts;
  opts.parse_special_tokens = true;

  for (const auto& text : test_strings) {
    auto encoded = tok->Encode(text, opts);
    auto decoded = tok->Decode(encoded);
    Expect(decoded == text, "Corpus roundtrip matches exactly: " + text);
  }
}

std::string Gpt2ByteToken(std::uint8_t byte) {
  if ((byte >= '!' && byte <= '~') || (byte >= 161 && byte <= 172) ||
      (byte >= 174 && byte <= 255)) {
    if (byte < 0x80) {
      return std::string(1, static_cast<char>(byte));
    }
    return {static_cast<char>(0xC0 | (byte >> 6)),
            static_cast<char>(0x80 | (byte & 0x3F))};
  }
  int n = 0;
  for (int i = 0; i < static_cast<int>(byte); ++i) {
    if ((i < '!' || i > '~') && (i < 161 || i > 172) &&
        (i < 174 || i > 255)) {
      ++n;
    }
  }
  const int cp = 256 + n;
  return {static_cast<char>(0xC0 | (cp >> 6)),
          static_cast<char>(0x80 | (cp & 0x3F))};
}

std::string ToGpt2Bytes(std::string_view raw) {
  std::string out;
  for (const unsigned char b : raw) {
    out.append(Gpt2ByteToken(b));
  }
  return out;
}

void TestHyV4PreTokenizer() {
  std::vector<std::string> vocab;
  std::unordered_map<std::string, gufo::tokenization::TokenId> token_ids;
  std::vector<std::string> merges;
  std::unordered_set<std::string> seen_merges;
  vocab.reserve(512);
  for (int b = 0; b < 256; ++b) {
    const std::string sym = Gpt2ByteToken(static_cast<std::uint8_t>(b));
    token_ids.emplace(sym, static_cast<gufo::tokenization::TokenId>(vocab.size()));
    vocab.push_back(sym);
  }

  auto ensure_tok = [&](const std::string& sym) {
    auto it = token_ids.find(sym);
    if (it != token_ids.end()) return it->second;
    const auto id = static_cast<gufo::tokenization::TokenId>(vocab.size());
    vocab.push_back(sym);
    token_ids.emplace(sym, id);
    return id;
  };
  auto add_merge = [&](const std::string& a, const std::string& b) {
    ensure_tok(a);
    ensure_tok(b);
    const std::string key = a + " " + b;
    if (seen_merges.insert(key).second) {
      merges.push_back(key);
      ensure_tok(a + b);
    }
  };
  // Builds merges by folding left-to-right on top of already-registered pairs
  // (using the earliest matching merge first) so earlier atomic pieces like
  // "__" win cleanly inside " __", "(__", and "__\n".
  auto add_piece = [&](std::string_view raw) {
    std::vector<std::string> syms;
    syms.reserve(raw.size());
    for (const unsigned char b : raw) {
      syms.push_back(Gpt2ByteToken(b));
    }
    if (syms.empty()) return gufo::tokenization::kInvalidTokenId;
    while (syms.size() > 1) {
      std::size_t merge_idx = 0;
      std::size_t best_rank = merges.size();
      for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
        const std::string key = syms[i] + " " + syms[i + 1];
        for (std::size_t r = 0; r < best_rank; ++r) {
          if (merges[r] == key) {
            best_rank = r;
            merge_idx = i;
            break;
          }
        }
      }
      if (best_rank == merges.size()) {
        add_merge(syms[0], syms[1]);
        merge_idx = 0;
      }
      syms[merge_idx] += syms[merge_idx + 1];
      syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(merge_idx + 1));
    }
    return ensure_tok(syms[0]);
  };

  // Atomic double-underscore tokens first so "__" beats "_g" across boundaries.
  const auto tok_dunder = add_piece("__");
  const auto tok_sp_dunder = add_piece(" __");
  const auto tok_lp_dunder = add_piece("(__");
  const auto tok_dunder_nl = add_piece("__\n");
  const auto tok_sp_under = add_piece(" _");
  const auto tok_global = add_piece("global");
  const auto tok_uglobal = add_piece("_global");
  const auto tok_shared = add_piece("shared");
  const auto tok_device = add_piece("device");
  const auto tok_ub = add_piece("_b");
  const auto tok_uc = add_piece("_c");
  const auto tok_arrow = add_piece("->");
  const auto tok_colons = add_piece("::");
  const auto tok_eq = add_piece("==");
  const auto tok_slash_star = add_piece("/*");
  const auto tok_star_slash = add_piece("*/");
  const auto tok_fence = add_piece("```");
  const auto tok_call_nl = add_piece("();\n");
  const auto tok_cuda = add_piece("CUDA");
  const auto tok_cjk_code = add_piece("编程");
  const auto tok_cjk_zh = add_piece("中文");
  const auto tok_kata1 = add_piece("カタ");
  const auto tok_kata2 = add_piece("カナ");
  const auto tok_sp2 = add_piece("  ");
  const auto tok_sp3 = add_piece("   ");
  const auto tok_123 = add_piece("123");
  const auto tok_dot = add_piece("・");
  const auto tok_nl = token_ids.at(ToGpt2Bytes("\n"));
  const auto tok_sp = token_ids.at(ToGpt2Bytes(" "));
  const auto tok_a = token_ids.at(ToGpt2Bytes("a"));
  const auto tok_nul = token_ids.at(ToGpt2Bytes(std::string(1, '\0')));
  const auto tok_bang = token_ids.at(ToGpt2Bytes("!"));

  GgufTokenizerBuilder builder;
  builder.AddMetadataString("tokenizer.ggml.model", "gpt2");
  builder.AddMetadataString("tokenizer.ggml.pre", "hy_v4");
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataStringArray("tokenizer.ggml.merges", merges);
  auto binary = builder.Build();
  std::string err;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
  Expect(reader != nullptr, "hy_v4 GGUF reader opens: " + err);
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &err);
  Expect(tok != nullptr, "hy_v4 tokenizer created: " + err);

  using Ids = std::vector<gufo::tokenization::TokenId>;
  // 1. CUDA double-underscore keywords (never shatter into ['_', '_global', '_', '_']).
  Expect(tok->Encode("__global__") == Ids({tok_dunder, tok_global, tok_dunder}),
         "hy_v4 encodes __global__ as [__, global, __]");
  Expect(tok->Encode("\n__global__\n") ==
             Ids({tok_nl, tok_dunder, tok_global, tok_dunder_nl}),
         "hy_v4 encodes \\n__global__\\n with trailing newline attached to __");
  Expect(tok->Encode("(__shared__") ==
             Ids({tok_lp_dunder, tok_shared, tok_dunder}),
         "hy_v4 encodes (__shared__ as [(__, shared, __]");
  Expect(tok->Encode(" __device__") ==
             Ids({tok_sp_dunder, tok_device, tok_dunder}),
         "hy_v4 encodes ' __device__' as [' __', device, __]");

  // 2. Multi-char ASCII punctuation without leading space stays grouped.
  Expect(tok->Encode("->") == Ids({tok_arrow}), "hy_v4 groups '->'");
  Expect(tok->Encode("::") == Ids({tok_colons}), "hy_v4 groups '::'");
  Expect(tok->Encode("==") == Ids({tok_eq}), "hy_v4 groups '=='");
  Expect(tok->Encode("/*") == Ids({tok_slash_star}), "hy_v4 groups '/*'");
  Expect(tok->Encode("*/") == Ids({tok_star_slash}), "hy_v4 groups '*/'");
  Expect(tok->Encode("```") == Ids({tok_fence}), "hy_v4 groups '```'");
  Expect(tok->Encode("();\n") == Ids({tok_call_nl}), "hy_v4 groups '();\\n'");

  // 3. Single underscore + ASCII letter still merges as [punct][A-Za-z]+.
  Expect(tok->Encode("a_b_c") == Ids({tok_a, tok_ub, tok_uc}),
         "hy_v4 encodes a_b_c as [a, _b, _c]");
  Expect(tok->Encode("_global") == Ids({tok_uglobal}),
         "hy_v4 encodes _global as [_global]");
  Expect(tok->Encode(" _global") == Ids({tok_sp_under, tok_global}),
         "hy_v4 encodes ' _global' as [' _', global]");

  // 4. Pass 1 & Pass 2 isolation.
  Expect(tok->Encode("CUDA编程") == Ids({tok_cuda, tok_cjk_code}),
         "hy_v4 isolates CJK from Latin in CUDA编程");
  Expect(tok->Encode(" 中文") == Ids({tok_sp, tok_cjk_zh}),
         "hy_v4 keeps leading space separate from CJK");
  Expect(tok->Encode("  123") == Ids({tok_sp2, tok_123}),
         "hy_v4 keeps two spaces together before digits");
  Expect(tok->Encode("   中文") == Ids({tok_sp3, tok_cjk_zh}),
         "hy_v4 keeps three spaces together before CJK");
  Expect(tok->Encode("カタ・カナ") == Ids({tok_kata1, tok_dot, tok_kata2}),
         "hy_v4 splits Katakana middle dot in pass 3");

  // 5. Control char is NOT absorbed into punctuation runs.
  Expect(tok->Encode(std::string("\x00!", 2)) == Ids({tok_nul, tok_bang}),
         "hy_v4 does not absorb NUL into punctuation run");

  // 6. Long-span memo parity (>= 1024 bytes) matches piece-by-piece encoding.
  const std::string line =
      "__global__ __device__ (__shared__ _global CUDA编程 中文  123   中文 "
      "カタ・カナ ->::==();\n";
  const Ids line_tokens = tok->Encode(line);
  std::string long_text;
  Ids expected_long;
  for (std::size_t i = 0; i < 24; ++i) {
    long_text.append(line);
    expected_long.insert(expected_long.end(), line_tokens.begin(),
                         line_tokens.end());
  }
  Expect(long_text.size() >= 1024, "hy_v4 memo test input >= 1024 bytes");
  Expect(tok->Encode(long_text) == expected_long,
         "hy_v4 long-span memo matches piece-by-piece encoding");
  Expect(tok->Encode(long_text) == expected_long,
         "hy_v4 long-span memo is deterministic across calls");
}

}  // namespace

int main() {
  std::cout << "Running QwenTokenizer unit tests...\n";
  TestDirectVocabularyTokenizer();
  TestGgufTokenizerLoading();
  TestStopTokensFollowVocabulary();
  TestUnicodeContractionBoundary();
  TestEmptyAndSpecialEdgeCases();
  TestCorpusConformance();
  TestHyV4PreTokenizer();
  std::cout << "All QwenTokenizer tests passed successfully!\n";
  return 0;
}
