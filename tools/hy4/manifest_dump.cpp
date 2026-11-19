#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "src/cache/disk.hpp"

int main(int argc, char** argv) {
  for (int a = 1; a < argc; ++a) {
    std::ifstream in(argv[a], std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    try {
      const auto m = gufo::cache::DecodeManifest(bytes);
      std::printf("%s checkpoint=%llu tokens=%zu first:", argv[a],
                  static_cast<unsigned long long>(m.checkpoint.value),
                  m.tokens.size());
      for (std::size_t i = 0; i < std::min<std::size_t>(16, m.tokens.size());
           ++i)
        std::printf(" %u", m.tokens[i]);
      for (const auto& c : m.components)
        std::printf("\nCOMP state_bytes=%zu row=%zu chunk=%llu kind=%u "
                    "layout=%u pos=%llu",
                    c.descriptor.state_bytes, c.descriptor.row_bytes,
                    static_cast<unsigned long long>(c.descriptor.rows_per_chunk),
                    static_cast<unsigned>(c.descriptor.kind),
                    c.descriptor.layout_version,
                    static_cast<unsigned long long>(c.position.valid_rows));
      std::printf("\nINPUT size=%zu bytes=", m.input.size());
      for (auto b : m.input) std::printf("%02x", b);
      std::printf("\nCOMPAT");
      for (auto b : m.compatibility) std::printf("%02x", b);
      std::printf("\nALL");
      for (auto t : m.tokens) std::printf(" %u", t);
      std::printf("\n");
    } catch (const std::exception& e) {
      std::printf("%s: %s\n", argv[a], e.what());
    }
  }
  return 0;
}
