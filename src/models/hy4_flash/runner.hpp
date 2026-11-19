#ifndef GUFO_MODELS_HY4_FLASH_RUNNER_HPP_
#define GUFO_MODELS_HY4_FLASH_RUNNER_HPP_

#include <memory>
#include <string>

#include "gufo/ext/text.hpp"

namespace gufo::models::hy4_flash {

std::shared_ptr<ext::TextModelRunner> CreateHy4TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_RUNNER_HPP_
