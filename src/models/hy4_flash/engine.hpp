#ifndef GUFO_MODELS_HY4_FLASH_ENGINE_HPP_
#define GUFO_MODELS_HY4_FLASH_ENGINE_HPP_

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/hy4_flash/config.hpp"

namespace gufo {
namespace core {
class GgufReader;
}
namespace models::qwen38_flash_next::rocm {
class Communicator;
}
}  // namespace gufo

namespace gufo::models::hy4_flash {

class Hy4Engine {
 public:
  struct State;

  Hy4Engine(std::string model_path, std::uint32_t rank, std::uint32_t world,
            std::uint32_t context, std::uint32_t layers,
            std::uint32_t pad_gib,
            std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator>
                communicator);
  ~Hy4Engine();
  Hy4Engine(const Hy4Engine&) = delete;
  Hy4Engine& operator=(const Hy4Engine&) = delete;

  void Load();
  [[nodiscard]] std::shared_ptr<State> NewState();
  void Reset(State& state);
  void Prefill(State& state, std::span<const int> tokens, bool want_logits);
  void PrefillChunk(State& state, std::span<const int> tokens,
                    bool want_logits);
  [[nodiscard]] std::vector<float> Evaluate(State& state, int token,
                                            bool want_logits = true);
  [[nodiscard]] std::vector<float> LogitsHost();
  [[nodiscard]] const Config& config() const;
  [[nodiscard]] const gufo::core::GgufReader* reader_for_tokenizer() const;
  [[nodiscard]] std::uint32_t Context() const;
  [[nodiscard]] std::uint32_t RunLayers() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_ENGINE_HPP_
