#include "src/models/hy4_flash/runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/host_budget.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/admission_query.hpp"
#include "src/core/hip/component_cache_resources.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/logging/logging.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/hy4_flash/cache_adapter.hpp"
#include "src/models/hy4_flash/chat_template.hpp"
#include "src/models/hy4_flash/engine.hpp"
#include "src/models/hy4_flash/hy4_flags.hpp"
#include "src/models/hy4_flash/tool_calls.hpp"
#include "src/models/hy4_flash/vision_prompt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"
#ifdef GUFO_ENABLE_TP2_RDMA
#include "src/models/qwen38_flash_next/kernels/rocm/verbs.hpp"
#endif

namespace gufo::models::hy4_flash {
namespace {

using namespace gufo::ext;

bool Step14SpecEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP14")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP14_SPEC")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step14") &&
         !Hy4FileExists("/tmp/hy4-no-step14-spec");
}

bool Step18Enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP18")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step18");
}

bool Step18BatchEnabled() {
  if (!Step18Enabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP18_BATCH")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step18-batch");
}

bool Step18SpecEnabled() {
  if (!Step18Enabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP18_SPEC")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step18-spec");
}

bool Step20Enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP20")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step20");
}

bool Step20GrammarEnabled() {
  if (!Step20Enabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP20_GRAMMAR")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step20-grammar");
}

bool Step21AdaptKEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP21")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP21_ADAPTK")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step21") &&
         !Hy4FileExists("/tmp/hy4-no-step21-adaptk");
}

// Step 25 master switch: gates the first-token preview (Track 1A) so it can be
// toggled off without rebuilding the wider switch surface of Steps 18/21.
bool NoStep25() {
  if (const char* v = std::getenv("HY4_NO_STEP25")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step25");
}

bool Step25PreviewEnabled() {
  if (NoStep25()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP25_PREVIEW")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step25-preview");
}

// ---- Step 26 Track 2 -------------------------------------------------------
// 100% lossless wide-tree speculation, cross-session suffix PLD and the hybrid
// batch PLD. Same env-var + /tmp sentinel convention as Step 25; every
// sub-feature is independently toggleable for A/B timing and exact-hash diffs.
bool NoStep26() {
  if (const char* v = std::getenv("HY4_NO_STEP26")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step26");
}

bool Step26PldEnabled() {
  if (NoStep26()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP26_PLD")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step26-pld");
}

[[maybe_unused]] bool Step26CorpusEnabled() {
  if (!Step26PldEnabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP26_CORPUS")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step26-corpus");
}

[[maybe_unused]] bool Step26WideTreeEnabled() {
  if (NoStep26()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP26_WIDETREE")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step26-widetree");
}

bool Step26BatchPldEnabled() {
  if (!Step26PldEnabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP26_BATCH_PLD")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step26-batch-pld");
}

// ---- Step 27 Track 2 -------------------------------------------------------
// Batched prefill (several prompts in one pass, final-token logits inside that
// pass), 96-row verify capacity with an adaptive per-session draft width, and
// the batch-mode FP16 attention-heads path. Same env-var + /tmp sentinel
// convention as Steps 25/26; every sub-feature is independently toggleable for
// A/B timing and exact-hash diffs.
bool NoStep27() {
  if (const char* v = std::getenv("HY4_NO_STEP27")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step27");
}

[[maybe_unused]] bool Step27BatchHalfEnabled() {
  if (NoStep27()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP27_BATCH_HALF")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step27-batch-half");
}

bool Step27Verify96Enabled() {
  if (NoStep27()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP27_VERIFY96")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step27-verify96");
}

bool Step27MixedFinalEnabled() {
  if (NoStep27()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP27_MIXED_FINAL")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step27-mixed-final");
}

bool Step27BatchPrefillEnabled() {
  if (NoStep27()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP27_BATCH_PREFILL")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step27-batch-prefill");
}

// ---- Step 28 --------------------------------------------------------------
// Track 1: the sequence-parallel prefill pipeline also covers a batched pass.
// Track 3b: one elastic prefill chunk for a whole image prompt, so a
// 2,048x2,048 image (4,189 tokens) is one pass instead of 4,096 + 93 rows.
// Same env-var + /tmp sentinel convention as Steps 25-27. How many chunks a
// prompt runs in is a TP2 pass shape, so the elastic decision is agreed across
// ranks with SyncRank0Flag before it is used.
bool NoStep28() {
  if (const char* v = std::getenv("HY4_NO_STEP28")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step28");
}

[[maybe_unused]] bool Step28BatchSp2Enabled() {
  if (NoStep28()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP28_BATCH_SP2")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step28-batch-sp2");
}

bool Step28ElasticChunkEnabled() {
  if (NoStep28()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP28_ELASTIC_CHUNK")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step28-elastic-chunk");
}

// Step 28 Honesty Gate: batched mini-tree increases acceptance/round (+10..26%)
// at C=2..6, but serial per-session tree attention + KV compact + indexer tree
// commit overhead outweighs it (-0.9..-3.9% net tok/s). Default OFF; opt-in via
// HY4_STEP28_BATCH_TREE=1 or /tmp/hy4-step28-batch-tree for experiments.
bool Step28BatchTreeEnabled() {
  if (NoStep28()) return false;
  if (const char* v = std::getenv("HY4_STEP28_BATCH_TREE")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  return Hy4FileExists("/tmp/hy4-step28-batch-tree");
}

// Step 29 master switch: gates every Step 29 track so the coordinator can A/B
// a whole boot without rebuilding. Same env-var + /tmp sentinel convention as
// Steps 25-28; each track keeps its own sub-hatch below.
bool NoStep29() {
  if (const char* v = std::getenv("HY4_NO_STEP29")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step29");
}

// Track 1: speculative riders inside PrefillBesideDecode (a rider that has
// `max_tokens` budget rides as its pending token plus a verified draft chain).
bool Step29MixedSpecEnabled() {
  if (NoStep29()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP29_MIXED_SPEC")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step29-mixed-spec");
}

// Track 3: one fused multi-session tree attention + KV/indexer commit instead
// of a serial launch per session (the engine owns the kernels; the runner only
// has to agree the toggle across ranks when it hands over the commit batch).
[[maybe_unused]] bool Step29FusedTreeEnabled() {
  if (NoStep29()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP29_FUSED_TREE")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step29-fused-tree");
}

// ---- Step 30 --------------------------------------------------------------
// Track 1A: the FP16 all-reduce gap for a 96-row verify block and short prefill
// bursts. Track 1B: DFly2 backbone Q4_K. Track 2: sampling-aware Top-4
// stochastic tree (width planning + verifier flag). Track 3: NPU arena 2
// shared-expert / routed_up / wq_a / wq_b co-execution. Same env-var + /tmp
// sentinel convention as Steps 25-29, one live hatch per track for a same-boot
// ABBA. Only Track 2 reaches the runner's plan, and only for a session that
// samples freely, so the greedy and grammar paths stay byte-identical.
bool NoStep30() {
  if (const char* v = std::getenv("HY4_NO_STEP30")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step30");
}

bool Step30SampledTreeEnabled() {
  if (NoStep30()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP30_SAMPLED_TREE")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step30-sampled-tree");
}

// ---- Step 32 --------------------------------------------------------------
// Zero-split in-pass prefix checkpoint capture: one 42-layer prefill pass can
// capture intermediate component checkpoints without splitting the prompt.
// Same env-var + /tmp sentinel convention as Steps 25-30.
bool NoStep32() {
  if (const char* v = std::getenv("HY4_NO_STEP32")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step32");
}

bool Step32InPassCheckpointEnabled() {
  if (NoStep32()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP32_INPASS")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step32-inpass");
}

// ---- Step 33 --------------------------------------------------------------
// Same env-var + /tmp sentinel convention as Steps 25-32: a master switch plus
// one independent escape hatch per sub-track for same-boot ABBA runs.
bool NoStep33() {
  if (const char* v = std::getenv("HY4_NO_STEP33")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step33");
}

bool Step33MixedSampleEnabled() {
  if (NoStep33()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP33_MIXED_SAMPLE")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step33-mixed-sample");
}

bool Step33MixedInPassEnabled() {
  if (NoStep33()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP33_MIXED_INPASS")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step33-mixed-inpass");
}

// Step 33 Honesty Gate: explicit opt-in matching Hy4Engine::Step33BatchSampledTreeEnabled().
bool Step33BatchSampledTreeEnabled() {
  if (NoStep33()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP33_BATCH_SAMPLED_TREE")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  if (Hy4FileExists("/tmp/hy4-no-step33-batch-sampled-tree")) return false;
  if (const char* v = std::getenv("HY4_STEP33_BATCH_SAMPLED_TREE")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  return Hy4FileExists("/tmp/hy4-step33-batch-sampled-tree");
}

// ---- Step 34 --------------------------------------------------------------
// Same env-var + /tmp sentinel convention as Steps 25-33: a master switch plus
// one independent escape hatch per sub-track for same-boot ABBA runs.
bool NoStep34() {
  if (const char* v = std::getenv("HY4_NO_STEP34")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step34");
}

bool Step34VisionSliceEnabled() {
  if (NoStep34()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP34_VISION_SLICE")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step34-vision-slice");
}

bool Step34VisionSpecEnabled() {
  if (NoStep34()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP34_VISION_SPEC")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step34-vision-spec");
}

bool Step34SubsetLogitsEnabled() {
  if (NoStep34()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP34_SUBSET_LOGITS")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step34-subset-logits");
}

// Opt-in 2-pass head GEMM (`HeadArgmaxRows` + gathered subset `DenseMatmulN`).
// Off by default because two passes over the 394.4 MB Q8_0 LM head read more
// DRAM on Rank 0 (591.6 MB) than a single `DenseMatmulN` (394.4 MB) paired
// with per-session pinned `CopyBatchLogitsRange` D2H.
bool Step34SubsetHeadGemmOptIn() {
  if (NoStep34()) return false;
  const char* v = std::getenv("HY4_STEP34_SUBSET_HEAD_GEMM");
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// ---- Step 43 --------------------------------------------------------------
// Same env-var + /tmp sentinel convention as Steps 25-34: a master switch plus
// one independent escape hatch per sub-track for same-boot ABBA runs.
bool Step43Enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP43")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step43");
}

bool Step43AsymBatchEnabled() {
  if (!Step43Enabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP43_ASYM_BATCH")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step43-asym-batch");
}

// ---- Step 44 --------------------------------------------------------------
// Same env-var + /tmp sentinel convention as Steps 25-43: a master switch plus
// one independent escape hatch per sub-track for same-boot ABBA runs.
bool Step44Enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP44")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step44");
}

bool Step44Wide16Enabled() {
  if (!Step44Enabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP44_WIDE16")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step44-wide16");
}

bool Step44BatchKsEnabled() {
  if (!Step44Enabled()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP44_BATCH_KS")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step44-batch-ks");
}

// ---- Step 45 Track 2 ------------------------------------------------------
// Auto system+tools in-pass boundary and explicit cache_control breakpoints.
bool Step45CacheEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP45")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP45_CACHE")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step45") &&
         !Hy4FileExists("/tmp/hy4-no-step45-cache");
}

// ---- Step 46 --------------------------------------------------------------
// High-efficiency PD mixing: 16 mixed riders (matching Step 44 wide-16) and
// the T <= 96 fused fast path kept for short warm deltas. Same env-var + /tmp
// sentinel convention as Steps 25-45.
bool NoStep46() {
  if (const char* v = std::getenv("HY4_NO_STEP46")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  return Hy4FileExists("/tmp/hy4-no-step46");
}

bool Step46PdEnabled() {
  if (NoStep46()) return false;
  if (const char* v = std::getenv("HY4_NO_STEP46_PD")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  return !Hy4FileExists("/tmp/hy4-no-step46-pd");
}

std::uint32_t SampledTreeKCap() {
  std::uint32_t k = 3u;
  if (const char* v = std::getenv("HY4_SAMPLED_K")) {
    const int parsed = std::atoi(v);
    if (parsed >= 1 && parsed <= 7) k = static_cast<std::uint32_t>(parsed);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-sampled-k", "r")) {
    unsigned parsed = 0u;
    if (std::fscanf(f, "%u", &parsed) == 1 && parsed >= 1u && parsed <= 7u) {
      k = parsed;
    }
    std::fclose(f);
  }
  return k;
}

// Track 1 live cap: how many drafted tokens one rider may verify beside the
// prefill slice. 0 restores one row per rider (the legacy pass), 5 is the
// default that fits six riders in the 96-row verify block. The file form is
// what a running TP2 pair flips without a rebuild; rank 0 reads it and the
// pass syncs the value, so both ranks always plan the same rows.
int MixedRiderKCap() {
  int n = 5;
  if (const char* v = std::getenv("HY4_MIXED_RIDER_K")) {
    if (v[0] != '\0') n = std::atoi(v);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-mixed-rider-k", "r")) {
    int file_n = 0;
    if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
    std::fclose(f);
  }
  return std::clamp(n, 0, 8);
}

// Step 33 Track 1A live cap for non-plain-argmax riders (sampled, penalized,
// constrained, or logprobs). Unlike greedy riders (which verify via
// hy4_head_argmax), sampled riders require full-vocab OutputHead + D2H copy per
// verify row. Default 0 (1 token/rider/pass, skipping DFly2 draft and extra
// full-vocab rows) beat k=5 on every metric in same-boot ABBA (+5.6% decode
// tok/s, -6.2% max ITL, -268 ms prefill TTFT), while greedy riders keep k=5.
int SampledMixedRiderKCap() {
  int n = 0;
  if (const char* v = std::getenv("HY4_MIXED_SAMPLED_RIDER_K")) {
    if (v[0] != '\0') n = std::atoi(v);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-mixed-sampled-rider-k", "r")) {
    int file_n = 0;
    if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
    std::fclose(f);
  }
  return std::clamp(n, 0, 8);
}

// Step 20 P1.2 policy: the batched draft path keeps the whole draft block by
// default (0.15) and asks for every proposal when the Step 6 policy is off.
float BatchDraftMinAccept() {
  const bool step6_policy_off =
      (std::getenv("HY4_NO_STEP6") != nullptr &&
       std::strcmp(std::getenv("HY4_NO_STEP6"), "0") != 0) ||
      (std::getenv("HY4_NO_STEP6_POLICY") != nullptr &&
       std::strcmp(std::getenv("HY4_NO_STEP6_POLICY"), "0") != 0) ||
      Hy4FileExists("/tmp/hy4-no-step6") ||
      Hy4FileExists("/tmp/hy4-no-step6-policy");
  float min_accept = step6_policy_off ? 0.0F : 0.15F;
  if (const char* v = std::getenv("HY4_DFLY_BATCH_MIN_ACCEPT")) {
    min_accept = std::strtof(v, nullptr);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-dfly-batch-min-accept", "r")) {
    float file_value = 0.0F;
    if (std::fscanf(f, "%f", &file_value) == 1) min_accept = file_value;
    std::fclose(f);
  }
  return min_accept;
}

bool HasBatchSpecOverride() {
  if (const char* v = std::getenv("HY4_BATCH_SPEC_K")) {
    if (v[0] != '\0') return true;
  }
  return Hy4FileExists("/tmp/hy4-batch-spec-k");
}

constexpr std::string_view kStateAbi = "hy4-flash-rocm-session-v1";
// Bump this whenever a kernel that feeds the KV cache or the logits changes:
// checkpoints carry KV rows and a logits row, so a build with different
// arithmetic must never restore another build's checkpoint.
constexpr std::string_view kNumericsId = "hy4-num-20261206-b62dec2";
std::uint32_t SpeculativeWidth() {
  const char* v = std::getenv("HY4_SPEC_K");
  int n = v != nullptr ? std::atoi(v) : 0;
  // Development-only tuning hook: lets a running TP2 pair compare draft
  // widths without paying a full model reload per experiment.
  if (std::FILE* f = std::fopen("/tmp/hy4-spec-k", "r")) {
    int file_n = 0;
    if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
    std::fclose(f);
  }
  return static_cast<std::uint32_t>(n > 0 ? std::min(n, 8) : 0);
}

// Zero means "choose from the prompt length": short prompts amortize weight
// reads with a wide 2048-token chunk, while long prompts keep the 512-token
// sparse/masked attention footprint.
std::uint32_t PrefillChunkOverride() {
  std::uint32_t v = 0;
  if (const char* s = std::getenv("HY4_PREFILL_CHUNK")) {
    const int n = std::atoi(s);
    if (n >= 16) v = static_cast<std::uint32_t>(n);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-prefill-chunk", "r")) {
    int n = 0;
    if (std::fscanf(f, "%d", &n) == 1 && n >= 16) {
      v = static_cast<std::uint32_t>(n);
    }
    std::fclose(f);
  }
  return v;
}

// Memory the sessions' demand-mapped state may come to hold on this host,
// read after the model and its scratch are resident. The HIP heap is the
// GTT aperture, wider than RAM, so its free bytes are not memory the host
// can back: what counts is the host's available memory above the floor the
// state page pool keeps free. HY4_STATE_CAPACITY_GIB names the figure
// instead, for two ranks that must share one budget or for a small pool.
// The aperture's free bytes are read raw: every admission reads them less
// the state sessions were promised, and this figure is what bounds that
// promise (so read on rank 1, it found 3 GiB where the host could back
// over 20).
bool Step44StateCapEnabled() noexcept {
  auto env_off = [](const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  };
  return !env_off("HY4_NO_STEP44") && !env_off("HY4_NO_STEP44_STATE_CAP") &&
         !Hy4FileExists("/tmp/hy4-no-step44") &&
         !Hy4FileExists("/tmp/hy4-no-step44-state-cap");
}

std::optional<std::size_t> StateCapacityBytes(std::size_t session_bytes) {
  if (const char* v = std::getenv("HY4_STATE_CAPACITY_GIB")) {
    const double gib = std::atof(v);
    if (gib > 0.0 && gib < 1024.0)
      return static_cast<std::size_t>(
          gib * static_cast<double>(std::uint64_t{1} << 30));
  }
  std::size_t aperture_free = 0, aperture_total = 0;
  if (hipMemGetInfo(&aperture_free, &aperture_total) != hipSuccess) {
    (void)hipGetLastError();
    return std::nullopt;
  }
  const std::uint64_t host = gufo::mem::HostAvailableBytes();
  const std::uint64_t floor = gufo::mem::HostFloorBytes();
  std::uint64_t host_left = host > floor ? host - floor : 0;
  // StateCapacityBytes() runs before the L1 RAM cache commits its own pinned
  // backing (14-16 GiB on 128 GiB unified-memory APUs) and before Rank 1's
  // unborrowed TpPeerStore stashes fill it. Reserve 16 GiB of host_left for L1
  // cache + OS/sidecars while keeping a floor of max(22 GiB, 2 * session_bytes)
  // when raw host_left permits: 16 x 512K FP16 and 16 x 1M Q8 stay at 22 GiB,
  // while a 1M FP16 session (~15.96 GiB) keeps a ~31.92 GiB floor so two full
  // sessions still fit instead of being clamped to 22 GiB and refused.
  host_left =
      Step44ApplyStateCap(host_left, session_bytes, Step44StateCapEnabled());
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(aperture_free, host_left));
}

// Draft width for one batched speculative verify pass. The default is
// intentionally smaller than the single-session width: one pass carries
// sessions * (drafts + 1) rows.
std::uint32_t BatchSpecWidth() {
  int n = 3;
  if (const char* v = std::getenv("HY4_BATCH_SPEC_K")) {
    if (v[0] != '\0') n = std::atoi(v);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-batch-spec-k", "r")) {
    int file_n = 0;
    if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
    std::fclose(f);
  }
  if (n < 0) n = 0;
  if (n > 7) n = 7;
  return static_cast<std::uint32_t>(n);
}

class Hy4TextRunnerState final : public TextRunnerState {
 public:
  Hy4TextRunnerState(Hy4Engine& engine,
                     std::shared_ptr<Hy4Engine::State> engine_state,
                     cache::Slot* slot)
      : engine_(&engine),
        engine_state_(std::move(engine_state)),
        slot_(slot) {}

  void Invalidate() noexcept override {
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[pending] invalidate pos=%zu pending=%d\n",
                   position_, static_cast<int>(pending_));
    }
    position_ = 0;
    capture_position_override_.reset();
    try {
      engine_->Reset(*engine_state_);
    } catch (...) {
    }
    if (slot_ != nullptr) Hy4CacheAdapter::As(*slot_).valid = false;
    pending_ = -1;
    reset_spec_ema();
    logits_.clear();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    // What the session holds now: its rings, and the pages of its regions
    // that are mapped (all of them where the regions are allocated whole).
    std::size_t held = engine_->FixedStateBytes();
    const auto account = engine_->StateAccount(*engine_state_);
    held += account ? account->mapped_bytes() : engine_->DemandStateBytes();
    return {.per_request_state_bytes = held, .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] std::shared_ptr<gufo::mem::StateAccount> state_account()
      const override {
    return engine_->StateAccount(*engine_state_);
  }

  [[nodiscard]] Hy4Engine::State& engine_state() const {
    return *engine_state_;
  }
  [[nodiscard]] const std::vector<float>& logits() const { return logits_; }
  void set_logits(std::vector<float> values) {
    logits_ = std::move(values);
  }
  [[nodiscard]] std::int32_t pending() const noexcept { return pending_; }
  void set_pending(std::int32_t v) noexcept { pending_ = v; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  [[nodiscard]] cache::Slot* slot() const noexcept { return slot_; }
  [[nodiscard]] std::optional<std::size_t> capture_position_override()
      const noexcept {
    return capture_position_override_;
  }
  void set_capture_position_override(std::size_t boundary) {
    capture_position_override_ = boundary;
  }
  void clear_capture_position_override() noexcept {
    capture_position_override_.reset();
  }
  void set_position(std::size_t value) noexcept {
    position_ = value;
    if (slot_ != nullptr) Hy4CacheAdapter::As(*slot_).position = value;
  }
  void mark_valid() noexcept {
    if (slot_ != nullptr) Hy4CacheAdapter::As(*slot_).valid = true;
  }
  [[nodiscard]] std::uint32_t ema_accept_pm() const noexcept {
    return ema_accept_pm_;
  }
  [[nodiscard]] std::uint32_t ema_accepted_milli() const noexcept {
    return ema_accepted_milli_;
  }
  [[nodiscard]] std::uint32_t spec_rounds() const noexcept {
    return spec_rounds_;
  }
  /// Step 27: how many tokens this session's batched draft block really lands
  /// per 1000 proposed (0..1000), as an EMA of one batched round's
  /// `acceptance`. Both TP ranks commit identical (accepted, proposed) counts
  /// every round, so both compute the same value and pick the same width.
  [[nodiscard]] std::uint32_t batch_acc_milli() const noexcept {
    return batch_acc_milli_;
  }
  void update_batch_acc_milli(std::uint32_t accepted,
                             std::uint32_t proposed) noexcept {
    if (proposed == 0) return;
    const std::uint32_t clamped = std::min(accepted, proposed);
    const std::uint32_t rate_milli = (clamped * 1000u) / proposed;
    batch_acc_milli_ = (batch_acc_milli_ * 3u + rate_milli) / 4u;
  }
  [[nodiscard]] std::uint32_t batch_rounds() const noexcept {
    return batch_rounds_;
  }
  void note_batch_round() noexcept {
    if (batch_rounds_ < 0xffffffffu) ++batch_rounds_;
  }
  void reset_spec_ema() noexcept {
    ema_accept_pm_ = 500;
    ema_accepted_milli_ = 3000;
    batch_acc_milli_ = 700;
    batch_rounds_ = 0;
    spec_rounds_ = 0;
  }
  void note_spec_round(std::uint32_t proposed,
                       std::uint32_t accepted) noexcept {
    if (proposed == 0) return;
    const std::uint32_t clamped = std::min(accepted, proposed);
    const std::uint32_t rate_pm = (clamped * 1000u) / proposed;
    ema_accept_pm_ = (ema_accept_pm_ * 3u + rate_pm) / 4u;
    ema_accepted_milli_ =
        (ema_accepted_milli_ * 3u + clamped * 1000u) / 4u;
    if (spec_rounds_ < 0xffffffffu) ++spec_rounds_;
  }

 private:
  Hy4Engine* engine_{nullptr};
  std::shared_ptr<Hy4Engine::State> engine_state_;
  cache::Slot* slot_{nullptr};
  std::size_t position_{0};
  // Step 32: during an in-pass checkpoint consumer callback the state reports
  // the captured boundary as its checkpoint position.
  std::optional<std::size_t> capture_position_override_;
  std::vector<float> logits_;
  // Last token a speculative step emitted but did not feed; SelectNext feeds
  // it before sampling so the trunk logits always match the state.
  std::int32_t pending_{-1};
  std::uint32_t ema_accept_pm_{500};
  std::uint32_t ema_accepted_milli_{3000};
  // Step 27: acceptance per 1000 proposed in the batched verify path only
  // (the single-stream EMA above resets at every prefill, this one does not).
  std::uint32_t batch_acc_milli_{700};
  // Step 43: batched speculative rounds this session has completed since its
  // last EMA reset; both ranks commit identical counts so it stays symmetric.
  std::uint32_t batch_rounds_{0};
  std::uint32_t spec_rounds_{0};
};

Hy4TextRunnerState& RequireState(TextRunnerState& state) {
  auto* result = dynamic_cast<Hy4TextRunnerState*>(&state);
  if (result == nullptr) {
    throw std::logic_error("text runner state is not Hy4");
  }
  return *result;
}

const Hy4TextRunnerState& RequireState(const TextRunnerState& state) {
  const auto* result = dynamic_cast<const Hy4TextRunnerState*>(&state);
  if (result == nullptr) {
    throw std::logic_error("text runner state is not Hy4");
  }
  return *result;
}

Hy4ChatDialect LoadDialect(const Hy4Engine& engine) {
  const auto* reader = engine.reader_for_tokenizer();
  const auto raw =
      reader != nullptr ? reader->GetMetadataString("tokenizer.chat_template")
                        : std::nullopt;
  return raw ? Hy4ChatDialect::FromTemplate(*raw)
             : Hy4ChatDialect::FromSuffix(":6124c78e");
}

}  // namespace

class Hy4TextRunner final : public HipTextModelRunner {
 public:
  Hy4TextRunner(std::shared_ptr<Hy4Engine> engine,
                std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                cache::Identity identity)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        identity_(std::move(identity)),
        dialect_(LoadDialect(*engine_)) {
    InitVocabByteTable();
  }

  ~Hy4TextRunner() override {
    // Generic lambda: the discarded branch is only instantiated once the
    // engine side (W3) declares ClearVocabPieces, so this builds both before
    // and after that merge and never lets the engine call a dangling tokenizer.
    auto clear = [](auto* engine) {
      if constexpr (requires { engine->ClearVocabPieces(); }) {
        if (engine != nullptr) engine->ClearVocabPieces();
      }
    };
    clear(engine_.get());
  }

  // Tokens of one prefill pass: the engine's widest, unless overridden.
  [[nodiscard]] std::uint32_t PassTokens() const {
    const std::uint32_t override = PrefillChunkOverride();
    return override != 0 ? override : engine_->ChunkTokens();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const std::size_t max_w = Step44Wide16Enabled() ? 16U : 12U;
    TextRunnerCapabilities capabilities{
        .supports_vision = engine_->HasVision(),
        .incremental_prefill = true,
        .final_token_advance_required = false,
        .incremental_text_is_exact = true,
        .multi_token_decode = SpeculativeWidth() > 0,
        .batched_multi_token_decode =
            !Hy4FileExists("/tmp/hy4-no-batch-lookahead"),
        .batched_multi_token_decode_max_width = max_w,
        .prefix_reuse = true,
        .mixed_prefill_decode = true,
        // Step 27: the mixed pass can also finish the prompt (its
        // final-token logits ride beside the decoder rows), and one
        // pass can advance several prompt slices together.
        .mixed_prefill_final_token = true,
        .batched_prefill = true,
        .in_pass_checkpoint = Step32InPassCheckpointEnabled(),
        .prefill_alignment = 1,
        .max_in_pass_checkpoints = Hy4Engine::kMaxInPassCheckpoints,
    };
    capabilities.mixed_prefill_sampling = Step33MixedSampleEnabled();
    capabilities.mixed_prefill_in_pass_checkpoint =
        Step32InPassCheckpointEnabled() && Step33MixedInPassEnabled();
    return {
        .model_id = "hy4-flash",
        .state_abi = std::string(kStateAbi) +
                     (engine_->Q8KvEnabled() ? "-q8kv" : "") +
                     (engine_->SwaCheckpointTrimEnabled() ? "-swatrim" : ""),
        .max_context = engine_->Context(),
        .capabilities = capabilities,
        .scheduling =
            TextSchedulingProfile{
                .pass_tokens = PassTokens(),
                .max_layer_groups = 1,
                .max_yield_decode_width = max_w,
            },
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    const std::size_t max_w = Step44Wide16Enabled() ? 16U : 12U;
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= max_w; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    const std::size_t fixed = engine_->FixedStateBytes();
    const std::size_t demand = engine_->DemandStateBytes();
    // Sessions that map their state on demand share what the host can back
    // of it; where the regions are allocated whole, every session holds all
    // of it from its creation and the claim says so.
    const bool shared = engine_->DemandMapped();
    const std::optional<std::size_t> capacity =
        shared ? StateCapacityBytes(fixed + demand) : std::nullopt;
    server::Logger::Info(
        "loader",
        "event=hy4_state fixed_bytes=" + std::to_string(fixed) +
            " demand_bytes=" + std::to_string(demand) +
            " capacity_bytes=" +
            (capacity ? std::to_string(*capacity) : std::string("none")) +
            " demand_mapped=" + (shared ? "true" : "false") +
            " chunk_tokens=" + std::to_string(engine_->ChunkTokens()));
    return {
        .resident_weights_bytes = engine_->WeightBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = fixed + demand,
        // Pass scratch is shared and already resident; the host fits the
        // sessions' state against the capacity only when this is set.
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = ext::HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
        .demand_mapped_state_bytes = capacity ? demand : 0,
    };
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id),
              tokenizer_->IsStopToken(
                  static_cast<tokenization::TokenId>(id))};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return dialect_.ToolDialectId();
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {
        .start = dialect_.think_begin,
        .forced_end = dialect_.think_end,
        .ends = {dialect_.think_end, dialect_.tools.calls_open},
    };
  }

  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return {.open = dialect_.think_begin, .close = dialect_.think_end};
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return ResolveHy4ReasoningEffort(request.reasoning, dialect_) == "no_think"
               ? ext::InitialOutputState::kContent
               : ext::InitialOutputState::kThought;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto ids = tokenizer_->Encode(std::string(text), {});
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    const auto ids = tokenizer_->Encode(
        std::string(text),
        {.add_bos = false, .add_eos = false, .parse_special_tokens = true});
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderHy4Chat(request, dialect_);
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizePieces(
      std::string_view rendered, std::span<const Hy4ContentSpan> spans,
      std::optional<std::size_t> stable_prefix_bytes = std::nullopt,
      std::size_t* out_stable_tokens = nullptr,
      std::optional<std::size_t> alt_prefix_bytes = std::nullopt,
      std::size_t* out_alt_tokens = nullptr) const {
    const auto pieces = SplitHy4ControlTokens(rendered, dialect_, spans);
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(rendered.size() / 3 + 16);
    const tokenization::TokenizerOptions raw_opts{
        .add_bos = false, .add_eos = false, .parse_special_tokens = false};
    if (out_stable_tokens != nullptr) *out_stable_tokens = 0;
    if (out_alt_tokens != nullptr) *out_alt_tokens = 0;
    bool recorded_stable = false;
    bool recorded_alt = false;
    for (const auto& piece : pieces) {
      const std::size_t piece_start =
          static_cast<std::size_t>(piece.text.data() - rendered.data());
      if (stable_prefix_bytes.has_value() && !recorded_stable &&
          piece_start >= *stable_prefix_bytes) {
        if (piece_start != *stable_prefix_bytes) {
          throw std::logic_error("Hy4 stable prefix is not a token boundary");
        }
        if (out_stable_tokens != nullptr) *out_stable_tokens = tokens.size();
        recorded_stable = true;
      }
      if (alt_prefix_bytes.has_value() && !recorded_alt &&
          piece_start >= *alt_prefix_bytes) {
        if (piece_start != *alt_prefix_bytes) {
          throw std::logic_error("Hy4 system prefix is not a token boundary");
        }
        if (out_alt_tokens != nullptr) *out_alt_tokens = tokens.size();
        recorded_alt = true;
      }
      if (piece.is_control) {
        if (const auto id = tokenizer_->FindSpecialToken(piece.text)) {
          tokens.push_back(static_cast<TextRunnerToken>(*id));
          continue;
        }
      }
      const auto chunk = tokenizer_->Encode(piece.text, raw_opts);
      tokens.insert(tokens.end(), chunk.begin(), chunk.end());
    }
    if (stable_prefix_bytes.has_value() && !recorded_stable) {
      if (*stable_prefix_bytes != rendered.size()) {
        throw std::logic_error("Hy4 stable prefix landed inside a piece");
      }
      if (out_stable_tokens != nullptr) *out_stable_tokens = 0;
    }
    if (alt_prefix_bytes.has_value() && !recorded_alt) {
      if (*alt_prefix_bytes != rendered.size()) {
        throw std::logic_error("Hy4 system prefix landed inside a piece");
      }
      if (out_alt_tokens != nullptr) *out_alt_tokens = 0;
    }
    return tokens;
  }

  [[nodiscard]] static bool RequestHasImages(
      const ChatRequest& request) noexcept {
    return std::any_of(request.messages.begin(), request.messages.end(),
                       [](const auto& msg) { return !msg.images.empty(); });
  }

  [[nodiscard]] Hy4TokenizerAdapter MakeTokenizerAdapter() const {
    return {
        .encode_raw =
            [this](std::string_view text) {
              const auto ids = tokenizer_->Encode(
                  text, {.add_bos = false,
                         .add_eos = false,
                         .parse_special_tokens = false});
              return std::vector<TextRunnerToken>(ids.begin(), ids.end());
            },
        .find_special =
            [this](std::string_view token) -> std::optional<TextRunnerToken> {
          if (const auto id = tokenizer_->FindSpecialToken(token)) {
            return static_cast<TextRunnerToken>(*id);
          }
          return std::nullopt;
        },
    };
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<Hy4ContentSpan> spans;
    const std::string rendered = RenderHy4Chat(request, dialect_, &spans);
    return TokenizePieces(rendered, spans);
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (!RequestHasImages(request)) {
      std::vector<Hy4ContentSpan> spans;
      std::size_t stable_prefix_bytes = 0;
      std::size_t system_prefix_bytes = 0;
      const std::string rendered =
          RenderHy4Chat(request, dialect_, &spans, nullptr,
                        &stable_prefix_bytes, &system_prefix_bytes);
      TextPreparedPrompt prepared;
      std::size_t sys_tokens = 0;
      prepared.tokens = TokenizePieces(
          rendered, spans, stable_prefix_bytes,
          &prepared.cache_prefix_tokens,
          system_prefix_bytes > 0
              ? std::optional<std::size_t>(system_prefix_bytes)
              : std::nullopt,
          &sys_tokens);
      if (Step45CacheEnabled() && prepared.cache_prefix_tokens == 0 &&
          sys_tokens > 0 && sys_tokens < prepared.tokens.size()) {
        const std::size_t tail = prepared.tokens.size() - sys_tokens;
        if ((sys_tokens >= 128 && tail >= 32 && tail < 512) ||
            (sys_tokens >= 512 && tail >= 32)) {
          prepared.cache_prefix_tokens = sys_tokens;
        }
      }
      return prepared;
    }
    if (!engine_->HasVision()) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj BF16 sidecar");
    }
    auto prompt = std::make_shared<Hy4VisionPrompt>(PrepareHy4VisionPrompt(
        request, dialect_, MakeTokenizerAdapter(), engine_->VisionConfig(),
        engine_->VisionIdentity(), engine_->Context()));
    auto context = std::make_shared<Hy4ImageContext>();
    context->cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto prefix_id = prompt->IdentityForPrefix(image.grid.offset);
      context->cache_prefixes.push_back(
          {image.grid.offset, {prefix_id.begin(), prefix_id.end()}});
    }
    context->prompt = prompt;
    const std::size_t stable_prefix = prompt->stable_prefix_tokens;
    return TextPreparedPrompt{prompt->tokens, std::move(context),
                              stable_prefix};
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (!RequestHasImages(request)) {
      const auto tokens = RenderAndTokenize(request);
      return tokens ? std::optional<std::size_t>(tokens->size()) : std::nullopt;
    }
    if (!engine_->HasVision()) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj BF16 sidecar");
    }
    const auto prompt = PrepareHy4VisionPrompt(
        request, dialect_, MakeTokenizerAdapter(), engine_->VisionConfig(),
        engine_->VisionIdentity(), engine_->Context());
    return prompt.tokens.size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& hy4 = RequireState(state);
    // A new request must not inherit the corrected token of the last
    // speculative cycle of whatever ran on this state before it: the next
    // cycle would emit that stale token instead of sampling the one the new
    // prompt's logits call for. Both ranks bind the context at the same point
    // in the call order, so clearing it here clears it alike on both.
    hy4.set_pending(-1);
    hy4.reset_spec_ema();
    if (!context) {
      engine_->ConfigureVision(hy4.engine_state(), nullptr);
      return;
    }
    const auto* image = dynamic_cast<const Hy4ImageContext*>(context.get());
    if (image == nullptr) {
      throw std::invalid_argument("invalid Hy4 prompt context");
    }
    engine_->ConfigureVision(hy4.engine_state(), image->prompt);
  }

  [[nodiscard]] std::vector<std::uint8_t> EncodePromptContext(
      const TextPromptContext& context) const override {
    return EncodeHy4ImageContext(context);
  }

  [[nodiscard]] std::shared_ptr<const TextPromptContext> DecodePromptContext(
      std::span<const std::uint8_t> bytes) const override {
    if (!engine_->HasVision()) {
      throw std::invalid_argument("image input requires --mmproj");
    }
    return DecodeHy4ImageContext(bytes, engine_->Context(),
                                 engine_->VisionIdentity());
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
    return tokenizer_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    return CreateResources(ledger, ram);
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(cache::ResourceLedger& ledger,
                                           std::size_t ram,
                                           std::size_t sessions) const override {
    return CreateResources(ledger, ram, sessions);
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources> CreateResources(
      cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions = 0) const {
    // Backing diagnostics (segments prepared, grown or refused) go to the
    // process log under the cache component, as the other runners' do.
    hip::ComponentCacheHooks hooks{
        [] { return ext::HostSnapshotCeilingBytes(); },
        [](std::string_view message) { server::Logger::Warn("cache", message); },
        [](std::string_view message) {
          server::Logger::Info("cache", message);
        }};
    if (sessions > 0) {
      const auto plan = hip::PlanComponentTransfers(sessions);
      hooks.transfer_streams =
          std::max<std::size_t>(hooks.transfer_streams, plan.native_streams);
      hooks.transfer_leases =
          std::max<std::size_t>(hooks.transfer_streams, plan.leases);
    }
    return hip::CreateHipComponentCacheResources(
        std::make_unique<Hy4CacheAdapter>(engine_, identity_), ledger,
        std::move(hooks));
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& hy4 = dynamic_cast<Hy4CacheAdapter&>(adapter);
    auto& state = Hy4CacheAdapter::As(slot);
    auto bound =
        std::make_unique<Hy4TextRunnerState>(*engine_, state.state, &slot);
    if (!state.valid) engine_->Reset(*state.state);
    bound->set_position(state.valid ? state.position : 0);
    return bound;
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& hy4 = RequireState(state);
    hy4.set_position(position);
    hy4.set_pending(-1);
    hy4.set_logits({});
    engine_->ReconcilePosition(hy4.engine_state(), position);
    hy4.reset_spec_ema();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& hy4 = RequireState(state);
    if (offset != hy4.position()) {
      throw std::logic_error("Hy4 prefill offset does not match its state");
    }
    const std::size_t available =
        offset >= prompt.size() ? 0 : prompt.size() - offset;
    std::size_t count =
        std::min({available, max_input_tokens,
                  static_cast<std::size_t>(engine_->Context()) - offset});
    if (count == 0) return {.consumed_tokens = 0, .decode_ready = true};
    // Step 34 Track 1A: when the scheduler slices a vision prompt beside
    // active decoders, cap this pass after the image encode yield so the
    // decoders get a round back promptly. Solo prompts pass
    // max_input_tokens >= available and keep their elastic pass untouched.
    // Both conditions are deterministic and identical on every TP rank, so
    // only this path runs the rank-0 sync of the live toggle.
    if (max_input_tokens < available) {
      if (const auto img_offset = engine_->FirstUnencodedImageOffsetInSpan(
              hy4.engine_state(), offset, count)) {
        if (engine_->SyncRank0Flag(Step34VisionSliceEnabled())) {
          const std::size_t prefix_before_img = *img_offset - offset;
          count = prefix_before_img >= 64u
                      ? prefix_before_img
                      : std::min<std::size_t>(count, 64u);
        }
      }
    }
    std::size_t done = 0;
    while (done < count) {
      std::size_t chunk = std::min<std::size_t>(
          PassTokens(), count - done);
      // Step 28 Track 3b: a whole image prompt that is a little wider than
      // one pass runs as one elastic chunk instead of a full pass plus a
      // trailing sliver. Only a first chunk of a single-prompt pass qualifies,
      // and only a vision prompt: text prompts keep the pass size their
      // stream cache identity and checkpoints are keyed on.
      const bool elastic_pass =
          done == 0u && offset == 0u && count == prompt.size() &&
          prompt.size() > engine_->ChunkTokens() &&
          prompt.size() <= engine_->ElasticChunkTokens() &&
          max_input_tokens >= prompt.size() &&
          engine_->HasVisionPrompt(hy4.engine_state());
      if (elastic_pass && engine_->SyncRank0Flag(Step28ElasticChunkEnabled())) {
        chunk = prompt.size();
      }
      const bool last = offset + done + chunk == prompt.size();
      std::vector<int> ids(chunk);
      for (std::size_t i = 0; i < chunk; ++i) {
        ids[i] = static_cast<int>(prompt[offset + done + i]);
      }
      engine_->PrefillChunk(hy4.engine_state(), ids, last);
      if (last) {
        auto host_logits = engine_->LogitsHost();
        engine_->SetStateLogits(hy4.engine_state(), host_logits);
        hy4.set_logits(std::move(host_logits));
      }
      done += chunk;
    }
    hy4.set_position(offset + count);
    hy4.mark_valid();
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[spec] prefill done pos=%zu ar=%llu\n",
                   hy4.position(),
                   static_cast<unsigned long long>(engine_->AllReduceCount()));
    }
    {
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 prefill drain failed: " + drain_error);
      }
    }
    return {.consumed_tokens = count,
            .decode_ready = offset + count == prompt.size()};
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override {
    if (!Step32InPassCheckpointEnabled()) return std::nullopt;
    const auto& hy4 = RequireState(state);
    if (offset != hy4.position() ||
        engine_->HasVisionPrompt(hy4.engine_state()) ||
        engine_->StateHasVisionRope(hy4.engine_state())) {
      return std::nullopt;
    }
    const std::size_t available =
        offset >= prompt.size() ? 0 : prompt.size() - offset;
    const std::size_t context = static_cast<std::size_t>(engine_->Context());
    const std::size_t count = std::min(
        {available, max_input_tokens,
         static_cast<std::size_t>(PassTokens()),
         context > offset ? context - offset : 0});
    const std::size_t end = offset + count;
    if (boundary <= offset || boundary >= end) return std::nullopt;
    if (!InPassRingSafe(end, boundary)) return std::nullopt;
    return Hy4CacheAdapter::EstimateCheckpointBytesFor(*engine_, boundary);
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    auto& hy4 = RequireState(state);
    if (!Step32InPassCheckpointEnabled() || offset != hy4.position() ||
        boundaries.empty() ||
        boundaries.size() > Hy4Engine::kMaxInPassCheckpoints) {
      throw std::logic_error("invalid Hy4 in-pass checkpoint request");
    }
    if (engine_->HasVisionPrompt(hy4.engine_state()) ||
        engine_->StateHasVisionRope(hy4.engine_state())) {
      throw std::logic_error(
          "Hy4 vision prompts do not support in-pass checkpoints");
    }
    const std::size_t available =
        offset >= prompt.size() ? 0 : prompt.size() - offset;
    const std::size_t context = static_cast<std::size_t>(engine_->Context());
    const std::size_t count = std::min(
        {available, max_input_tokens,
         static_cast<std::size_t>(PassTokens()),
         context > offset ? context - offset : 0});
    const std::size_t end = offset + count;
    if (count == 0 || boundaries.front() <= offset ||
        boundaries.back() >= end) {
      throw std::logic_error("invalid Hy4 in-pass checkpoint boundaries");
    }
    std::size_t previous = offset;
    for (const std::size_t boundary : boundaries) {
      if (boundary <= previous || boundary >= end ||
          !InPassRingSafe(end, boundary)) {
        throw std::logic_error("invalid Hy4 in-pass checkpoint boundary");
      }
      previous = boundary;
    }
    std::vector<int> ids(count);
    for (std::size_t i = 0; i < count; ++i) {
      ids[i] = static_cast<int>(prompt[offset + i]);
    }
    std::vector<std::uint32_t> points;
    points.reserve(boundaries.size());
    for (const std::size_t boundary : boundaries) {
      points.push_back(static_cast<std::uint32_t>(boundary));
    }
    const bool last = offset + count == prompt.size();
    engine_->PrefillChunkWithCheckpoints(hy4.engine_state(), ids, points,
                                         last);
    if (last) {
      auto host_logits = engine_->LogitsHost();
      engine_->SetStateLogits(hy4.engine_state(), host_logits);
      hy4.set_logits(std::move(host_logits));
    }
    hy4.set_position(offset + count);
    hy4.mark_valid();
    {
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 in-pass prefill drain failed: " +
                                 drain_error);
      }
    }
    double capture_ms = 0;
    if (consume) {
      struct EndCaptureGuard {
        const Hy4TextRunner* runner;
        TextRunnerState* state;
        ~EndCaptureGuard() {
          try {
            runner->EndInPassCapture(*state);
          } catch (...) {
          }
        }
      } guard{this, &state};
      for (std::size_t i = 0; i < boundaries.size(); ++i) {
        const auto started = std::chrono::steady_clock::now();
        BeginInPassCapture(state, boundaries[i], i);
        consume(i);
        capture_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started)
                          .count();
      }
    }
    return {.consumed_tokens = count,
            .decode_ready = last,
            .checkpoint_ms = capture_ms};
  }

  void BeginInPassCapture(TextRunnerState& state, std::size_t boundary,
                          std::size_t index) const override {
    auto& hy4 = RequireState(state);
    hy4.set_capture_position_override(boundary);
    if (hy4.slot() != nullptr) {
      Hy4CacheAdapter::As(*hy4.slot()).capture_override_pos = boundary;
    }
    engine_->SetCaptureBoundary(hy4.engine_state(), index);
  }

  void EndInPassCapture(TextRunnerState& state) const override {
    auto& hy4 = RequireState(state);
    hy4.clear_capture_position_override();
    if (hy4.slot() != nullptr) {
      Hy4CacheAdapter::As(*hy4.slot()).capture_override_pos.reset();
    }
    engine_->ClearCaptureBoundary(hy4.engine_state());
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& hy4 = RequireState(state);
    if (hy4.position() >= engine_->Context()) {
      return {.stop = true, .piece = {}};
    }
    if (hy4.pending() >= 0 && hy4.logits().empty() &&
        !sampler.config().uses_random_sampling() &&
        sampler.config().can_use_unmodified_argmax() &&
        !sampler.config().logprobs.has_value() &&
        !sampler.ForcedToken().has_value()) {
      const auto token = hy4.pending();
      const bool stop = hy4.stop_at_eos() && tokenizer_->IsStopToken(token);
      return {.stop = stop,
              .token = static_cast<TextRunnerToken>(token),
              .piece = stop ? std::string{} : tokenizer_->DecodeTokenCopy(token)};
    }
    const auto sel_start = std::chrono::steady_clock::now();
    const auto logits =
        hy4.logits().empty() ? engine_->LogitsHost(hy4.engine_state())
                             : hy4.logits();
    const auto logits_done = std::chrono::steady_clock::now();
    if (logits.empty()) {
      throw std::runtime_error("Hy4 token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    if (std::getenv("HY4_RUNNER_TIMING") != nullptr) {
      const auto sample_done = std::chrono::steady_clock::now();
      std::fprintf(stderr,
                   "[hy4] select %.1f ms (logits %.1f sample %.1f)\n",
                   std::chrono::duration<double, std::milli>(sample_done -
                                                             sel_start)
                       .count(),
                   std::chrono::duration<double, std::milli>(logits_done -
                                                             sel_start)
                       .count(),
                   std::chrono::duration<double, std::milli>(sample_done -
                                                             logits_done)
                       .count());
    }
    const bool stop = hy4.stop_at_eos() && tokenizer_->IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : tokenizer_->DecodeTokenCopy(token),
            .logprobs =
                sampling::CollectLogprobs(logits, token,
                                          sampler.config().logprobs)};
  }

  /// Step 25 / Track 1A: the first token of a decode-ready request comes from
  /// the prompt logits that are already on the host, so the serve loop can
  /// publish it before it pays for the L1 prompt-snapshot capture. Ranks 1 of
  /// a TP2 pair never reach this: TpMirroredRunner::PreviewFirstToken forwards
  /// it locally on rank 0 only, with no RDMA involved.
  ///
  /// It stays bit-exact with the first selection of DecodeStepPlanned and
  /// RunDecodeBatch because both take the emit_pending branch for a state
  /// without a pending token and select that token with the very same
  /// SelectNext call on a copy of the sampler. Only that branch has to be
  /// previewed: a state that already holds an inherited pending token emits
  /// the pending token itself instead of sampling, so previewing it would
  /// disagree with decoding.
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    if (!Step25PreviewEnabled()) {
      return std::nullopt;
    }
    auto& hy4 = RequireState(state);
    // Only preview when DecodeStepPlanned / RunDecodeBatch will enter the
    // emit_pending path and call SelectNext for the first emitted token.
    // If a state already holds an inherited pending token, leave it to decode
    // so CheckPreviewResult can never see a mismatch.
    if (hy4.pending() >= 0) {
      return std::nullopt;
    }
    return SelectNext(state, sampler);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& hy4 = RequireState(state);
    const auto adv_start = std::chrono::steady_clock::now();
    engine_->Evaluate(hy4.engine_state(), static_cast<int>(token), false);
    {
      auto host_logits = engine_->LogitsHost();
      engine_->SetStateLogits(hy4.engine_state(), host_logits);
      hy4.set_logits(std::move(host_logits));
      hy4.set_pending(-1);
    }
    if (std::getenv("HY4_RUNNER_TIMING") != nullptr) {
      std::fprintf(stderr, "[hy4] advance %.1f ms\n",
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - adv_start)
                       .count());
    }
    hy4.set_position(hy4.position() + 1);
    hy4.mark_valid();
    {
      const auto drain_start = std::chrono::steady_clock::now();
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 decode drain failed: " + drain_error);
      }
      if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
        std::fprintf(stderr, "[hy4] decode drain %.1f ms\n",
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - drain_start)
                         .count());
      }
    }
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    // A batch may hold several consecutive rows of one state: that is how a
    // prefill slice rides beside one decode row per other state. Gather the
    // states it names, then index every row into that list.
    std::vector<Hy4TextRunnerState*> states;
    std::vector<Hy4Engine::State*> engine_states;
    std::vector<int> tokens;
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> state_indices;
    tokens.reserve(advances.size());
    positions.reserve(advances.size());
    state_indices.reserve(advances.size());
    states.reserve(advances.size());
    engine_states.reserve(advances.size());
    for (const auto& advance : advances) {
      auto& hy4 = RequireState(advance.state.get());
      if (!states.empty() && states.back() == &hy4) {
        state_indices.push_back(static_cast<std::uint32_t>(states.size() - 1));
      } else {
        auto found = std::find(states.begin(), states.end(), &hy4);
        state_indices.push_back(
            found != states.end()
                ? static_cast<std::uint32_t>(found - states.begin())
                : static_cast<std::uint32_t>(states.size()));
        if (found == states.end()) {
          states.push_back(&hy4);
          engine_states.push_back(&hy4.engine_state());
        }
      }
      tokens.push_back(static_cast<int>(advance.token));
      positions.push_back(advance.position != 0
                              ? advance.position
                              : static_cast<std::uint32_t>(hy4.position()));
    }
    const bool one_row_per_state = states.size() == advances.size();
    try {
      std::vector<std::int32_t> argmax;
      if (one_row_per_state)
        engine_->PrefillBatch(engine_states, tokens, &argmax, positions);
      else
        engine_->PrefillBatchRows(engine_states, tokens, state_indices,
                                  positions, &argmax, true);
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 batch decode drain failed: " +
                                 drain_error);
      }
      const std::size_t vocab = engine_->config().vocab_size;
      std::vector<float> all(states.size() * vocab);
      engine_->CopyBatchLogits(states.size(), all);
      for (std::size_t i = 0; i < states.size(); ++i) {
        states[i]->set_logits(std::vector<float>(
            all.begin() + static_cast<std::ptrdiff_t>(i * vocab),
            all.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab)));
        engine_->SetStateLogits(*engine_states[i], states[i]->logits());
        states[i]->set_pending(-1);
        states[i]->set_position(states[i]->position() + 1);
        states[i]->mark_valid();
      }
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& advance : advances) {
        if (advance.failure != nullptr) {
          *advance.failure = failure;
        } else {
          std::rethrow_exception(failure);
        }
      }
    }
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    return DecodeStepPlanned(state, max_tokens, sampler,
                             PlanDecodeStep(state, max_tokens, sampler, 1));
  }

  [[nodiscard]] bool MixedDecodeReady(
      const TextRunnerState& state) const override {
    // The row's input is the corrected token the last cycle left pending. A
    // state without one would have to sample the pass's logits for that row
    // alone, which the mixed pass does not produce.
    return RequireState(state).pending() >= 0;
  }

  /// One pass that carries a prompt slice and one row per greedy decoder.
  /// The prompt rows come first; each decoder's pending token is its own row,
  /// at its own position, and its token is that row's argmax.
  [[nodiscard]] TextMixedStep PrefillBesideDecode(
      TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t rows,
      std::span<TextMixedDecode> decoders) const override {
    return RunPrefillBesideDecode(prefill_state, prompt, offset, rows, decoders,
                                  {}, {});
  }

  [[nodiscard]] TextMixedStep PrefillBesideDecodeThrough(
      TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t rows,
      std::span<TextMixedDecode> decoders,
      std::span<const std::size_t> checkpoints,
      const std::function<void(std::size_t)>& capture) const override {
    return RunPrefillBesideDecode(prefill_state, prompt, offset, rows, decoders,
                                  checkpoints, capture);
  }

  [[nodiscard]] TextMixedStep RunPrefillBesideDecode(
      TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t rows,
      std::span<TextMixedDecode> decoders,
      std::span<const std::size_t> checkpoints,
      const std::function<void(std::size_t)>& capture) const {
    auto& prefill = RequireState(prefill_state);
    // Vision prompts require InjectImageEmbeddings + M-RoPE, which the batched
    // PrefillBesideDecode pass skips (`!batch_mode`). Decline symmetrically on
    // both ranks so the scheduler falls back to plain Prefill.
    // Keep the pre-sync cap strictly compile-time symmetric across TP2 ranks;
    // Rank 0's live Step 46 / wide-16 rider cap rides in SyncRank0Int below.
    if (decoders.empty() || rows == 0 || decoders.size() > 16u ||
        engine_->HasVisionPrompt(prefill.engine_state())) {
      return {.supported = false};
    }
    // Step 27: this slice may be the prompt's last one, so the pass also has to
    // produce the prompt's logits (which is what keeps the final token out of a
    // separate pass). Decline symmetrically on both ranks while that is off.
    const bool finish_prompt = offset + rows == prompt.size();
    if (finish_prompt &&
        !engine_->SyncRank0Flag(Step27MixedFinalEnabled())) {
      return {.supported = false};
    }
    if (offset != prefill.position()) {
      throw std::logic_error(
          "Hy4 mixed prefill offset does not match its state");
    }
    if (offset + rows > prompt.size()) {
      throw std::invalid_argument("Hy4 mixed prefill rows exceed the prompt");
    }
    std::vector<std::uint32_t> capture_boundaries;
    if (!checkpoints.empty()) {
      // Step 33 Track 1A: in-pass checkpoints inside a mixed pass. The gate is
      // a pass shape, so agree rank 0's answer symmetrically before validating
      // or mutating anything.
      if (!engine_->SyncRank0Flag(Step32InPassCheckpointEnabled() &&
                                  Step33MixedInPassEnabled()) ||
          checkpoints.size() > Hy4Engine::kMaxInPassCheckpoints) {
        return {.supported = false};
      }
      capture_boundaries.reserve(checkpoints.size());
      std::size_t previous = offset;
      for (const std::size_t pos : checkpoints) {
        if (pos <= previous || pos >= offset + rows) {
          throw std::invalid_argument(
              "Hy4 mixed in-pass checkpoint boundaries are out of range");
        }
        previous = pos;
        capture_boundaries.push_back(static_cast<std::uint32_t>(pos));
      }
    }
    const bool is_rank0 = engine_->WorldSize() <= 1 || engine_->Rank() == 0;
    std::vector<bool> bare_greedy(decoders.size(), true);
    std::vector<bool> sampler_verify(decoders.size(), false);
    bool local_any_sampler_verify = false;
    bool local_any_forced = false;
    bool local_any_constrained = false;
    std::uint32_t local_sampler_mask = 0u;
    for (std::size_t i = 0; i < decoders.size(); ++i) {
      if (decoders[i].sampler == nullptr) {
        bare_greedy[i] = true;
        continue;
      }
      auto& sampler = *decoders[i].sampler;
      const auto& cfg = sampler.config();
      if (sampler.ForcedToken().has_value()) {
        local_any_forced = true;
      }
      if (sampler.HasConstraint()) {
        local_any_constrained = true;
      }
      bare_greedy[i] = !cfg.uses_random_sampling() &&
                       !cfg.logprobs.has_value() &&
                       cfg.can_use_unmodified_argmax() &&
                       !sampler.ForcedToken().has_value();
      sampler_verify[i] = !bare_greedy[i];
      if (sampler_verify[i]) {
        local_any_sampler_verify = true;
        local_sampler_mask |= (1u << i);
      }
    }
    // Single authoritative rank-0 broadcast covering mixed-pass decline,
    // constraint repair, greedy/sampled rider k caps, per-rider sampler mask
    // (which also carries any_sampler_verify), and Step 34 subset logits.
    // SyncRank0Int transfers all 32 bits exactly through two 16-bit float
    // lanes, so the packed value stays under 2^31 (bit 27 is the highest).
    const bool local_step46_pd = Step46PdEnabled();
    const std::size_t local_max_riders =
        (local_step46_pd && Step44Wide16Enabled()) ? 16u : 12u;
    const bool local_spec = Step29MixedSpecEnabled();
    const std::uint32_t local_base_k =
        local_spec ? static_cast<std::uint32_t>(MixedRiderKCap()) : 0u;
    const std::uint32_t local_sampled_k =
        local_spec ? static_cast<std::uint32_t>(SampledMixedRiderKCap()) : 0u;
    const bool local_decline =
        decoders.size() > local_max_riders ||
        local_any_forced ||
        (local_any_sampler_verify && !Step33MixedSampleEnabled());
    const std::uint32_t local_mixed_pack =
        (local_decline ? 1u : 0u) |
        (local_any_constrained ? 2u : 0u) |
        ((local_base_k & 0xFu) << 2u) |
        ((local_sampled_k & 0xFu) << 6u) |
        ((local_sampler_mask & 0xFFFFu) << 10u) |
        (Step34SubsetLogitsEnabled() ? (1u << 26u) : 0u) |
        (local_step46_pd ? (1u << 27u) : 0u);
    const std::uint32_t synced_mixed = static_cast<std::uint32_t>(
        engine_->SyncRank0Int(static_cast<int>(local_mixed_pack)));
    if ((synced_mixed & 1u) != 0u) {
      return {.supported = false};
    }
    const bool synced_any_constrained = (synced_mixed & 2u) != 0u;
    const std::uint32_t base_k = (synced_mixed >> 2u) & 0xFu;
    const std::uint32_t sampled_k = (synced_mixed >> 6u) & 0xFu;
    const std::uint32_t synced_sampler_mask = (synced_mixed >> 10u) & 0xFFFFu;
    const bool any_sampler_verify = synced_sampler_mask != 0u;
    const bool step34_subset_logits =
        (synced_mixed & (1u << 26u)) != 0u;
    const bool synced_step46_pd = (synced_mixed & (1u << 27u)) != 0u;
    const bool use_spec_riders = (base_k > 0u || sampled_k > 0u);
    std::vector<std::optional<sampling::SamplerState>> working_samplers(
        decoders.size());
    if (is_rank0 && any_sampler_verify) {
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        if (sampler_verify[i]) {
          working_samplers[i].emplace(*decoders[i].sampler);
        }
      }
    }
    std::vector<Hy4Engine::State*> states;
    std::vector<Hy4TextRunnerState*> row_states;
    std::vector<int> tokens;
    std::vector<std::uint32_t> state_indices;
    std::vector<std::uint32_t> positions;
    states.push_back(&prefill.engine_state());
    row_states.push_back(&prefill);
    for (std::size_t i = 0; i < rows; ++i) {
      tokens.push_back(static_cast<int>(prompt[offset + i]));
      state_indices.push_back(0);
      positions.push_back(static_cast<std::uint32_t>(offset + i));
    }
    // ---- Step 29 Track 1 + Step 33 Track 1A: speculative riders -----------
    const std::size_t pass_tokens =
        static_cast<std::size_t>(engine_->ChunkTokens());
    std::size_t max_verify_rows = std::min<std::size_t>(
        Hy4Engine::kMaxVerifyRows,
        pass_tokens > rows ? (pass_tokens - rows) : decoders.size());
    if (synced_step46_pd && rows <= 64u &&
        rows + decoders.size() <= Hy4Engine::kMaxVerifyRows) {
      max_verify_rows = std::min<std::size_t>(
          max_verify_rows, Hy4Engine::kMaxVerifyRows - rows);
    }
    const std::size_t avail_drafts = max_verify_rows > decoders.size()
                                         ? (max_verify_rows - decoders.size())
                                         : 0u;
    const std::size_t share =
        decoders.empty() ? 0u : (avail_drafts / decoders.size());
    std::vector<int> rider_firsts(decoders.size(), -1);
    std::vector<std::size_t> rider_k_cap(decoders.size(), 0u);
    std::vector<std::vector<int>> rider_drafts(decoders.size());
    std::vector<bool> rider_used_pld(decoders.size(), false);
    std::size_t want_count = 0u;
    const std::size_t ctx_limit = static_cast<std::size_t>(engine_->Context());
    for (std::size_t i = 0; i < decoders.size(); ++i) {
      auto& hy4 = RequireState(decoders[i].state.get());
      rider_firsts[i] = hy4.pending();
      const std::size_t rider_limit =
          decoders[i].max_tokens > 0 ? decoders[i].max_tokens : 1u;
      const std::size_t ctx_left =
          ctx_limit > hy4.position() + 1u ? (ctx_limit - hy4.position() - 1u)
                                          : 0u;
      const bool rider_is_sampled =
          ((synced_sampler_mask >> i) & 1u) != 0u;
      const std::size_t k_budget =
          rider_is_sampled ? static_cast<std::size_t>(sampled_k)
                           : static_cast<std::size_t>(base_k);
      rider_k_cap[i] =
          use_spec_riders
              ? std::min<std::size_t>({k_budget, share, rider_limit - 1u,
                                       ctx_left})
              : 0u;
      if (rider_k_cap[i] > 0u) ++want_count;
    }
    // Draft once. Rank 0 first probes each rider's suffix in the session
    // history and the shared corpus (Step 26 Track 2's batch PLD); whatever a
    // rider's chain then is, both ranks end up with rank 0's copy.
    std::vector<std::size_t> draft_riders;
    if (want_count > 0u) {
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        if (rider_k_cap[i] == 0u || rider_firsts[i] < 0) continue;
        auto& hy4 = RequireState(decoders[i].state.get());
        if (!engine_->HasSpecHidden(hy4.engine_state())) continue;
        draft_riders.push_back(i);
      }
    }
    int local_pld = 0;
    if (is_rank0 && want_count > 0u) {
      bool all_hit = true;
      bool any_hit = false;
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        if (rider_k_cap[i] == 0u || rider_firsts[i] < 0) continue;
        if (decoders[i].sampler != nullptr &&
            decoders[i].sampler->HasConstraint()) {
          all_hit = false;
          continue;
        }
        auto& hy4 = RequireState(decoders[i].state.get());
        std::vector<int> cont;
        std::uint32_t mlen = 0u;
        bool unique = false;
        if (engine_->LookupBatchPld(
                hy4.engine_state(), rider_firsts[i],
                static_cast<std::uint32_t>(rider_k_cap[i]), &cont, &mlen,
                &unique) &&
            cont.size() >= 2u) {
          rider_drafts[i] = std::move(cont);
          rider_used_pld[i] = true;
          any_hit = true;
        } else {
          all_hit = false;
        }
      }
      if (!any_hit) all_hit = false;
      local_pld = all_hit ? 2 : (any_hit ? 1 : 0);
    }
    // ONE 4-byte AllReduce carries both decisions: rank 0's PLD outcome (0 = no
    // rider, 1 = some riders, 2 = every rider) and the number of riders the
    // DFly2 draft will run for. When the two ranks disagree on that set (a live
    // toggle or a diverged hidden slot), the draft is dropped rather than
    // making one rank call the drafter and the other not.
    const int packed =
        want_count > 0u
            ? engine_->SyncRank0Int(
                  local_pld + 4 * static_cast<int>(draft_riders.size()))
            : 0;
    const int pld_decision = packed % 4;
    if (packed / 4 != static_cast<int>(draft_riders.size())) {
      throw std::runtime_error(
          "Hy4 mixed rider draft eligibility diverged across TP ranks");
    }
    const bool skip_dfly = pld_decision >= 2;
    const bool apply_partial_pld = pld_decision == 1;
    bool batch_tp_synced = false;
    // A partial PLD pass drafts every rider below, which overwrites the PLD
    // chains; rank 0 keeps them here and puts them back for the riders that
    // hit before the broadcast hands both to rank 1.
    std::vector<std::vector<int>> rider_pld_chain(decoders.size());
    if (is_rank0 && apply_partial_pld) {
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        if (rider_used_pld[i]) rider_pld_chain[i] = rider_drafts[i];
      }
    }
    if (!skip_dfly && !draft_riders.empty()) {
      std::vector<Hy4Engine::State*> draft_states;
      std::vector<int> draft_anchors;
      std::vector<std::uint32_t> draft_counts;
      std::vector<std::vector<int>> dfly_drafts(draft_riders.size());
      for (const std::size_t idx : draft_riders) {
        auto& hy4 = RequireState(decoders[idx].state.get());
        draft_states.push_back(&hy4.engine_state());
        draft_anchors.push_back(rider_firsts[idx]);
        draft_counts.push_back(static_cast<std::uint32_t>(rider_k_cap[idx]));
      }
      if (engine_->DraftBatchNext(draft_states, draft_anchors, draft_counts,
                                  dfly_drafts, BatchDraftMinAccept(),
                                  &batch_tp_synced)) {
        for (std::size_t j = 0; j < draft_riders.size(); ++j) {
          rider_drafts[draft_riders[j]] = std::move(dfly_drafts[j]);
        }
      }
    }
    if (is_rank0 && apply_partial_pld) {
      // The DFly2 draft above replaced every rider's chain, so the riders where
      // PLD hit take their suffix continuation back; the rest keep the
      // drafter's proposals. The broadcast below hands both to rank 1.
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        if (!rider_used_pld[i]) continue;
        rider_drafts[i] = rider_pld_chain[i];
      }
    }
    // Step 33 Track 1A: constrained riders keep their grammar. Use the
    // rank-0-synced `synced_any_constrained` flag so a constraint rebuild
    // difference across ranks can never desync `SyncBatchSpec`.
    if (synced_any_constrained && want_count > 0u) {
      const std::size_t vocab_size = engine_->config().vocab_size;
      if (is_rank0) {
        for (std::size_t i = 0; i < decoders.size(); ++i) {
          if (decoders[i].sampler == nullptr ||
              !decoders[i].sampler->HasConstraint() ||
              !working_samplers[i].has_value() || rider_k_cap[i] == 0u) {
            continue;
          }
          auto walk = *working_samplers[i];
          const bool stop_at_eos =
              RequireState(decoders[i].state.get()).stop_at_eos();
          std::size_t valid = 0;
          for (; valid < rider_drafts[i].size() && valid < rider_k_cap[i];
               ++valid) {
            const int tok = rider_drafts[i][valid];
            if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size ||
                !walk.AllowsToken(static_cast<sampling::TokenId>(tok))) {
              break;
            }
            walk.Accept(static_cast<sampling::TokenId>(tok));
            if (stop_at_eos && tokenizer_->IsStopToken(tok)) {
              ++valid;
              break;
            }
          }
          rider_drafts[i].resize(valid);
          if (rider_drafts[i].size() < rider_k_cap[i] &&
              !(stop_at_eos && !rider_drafts[i].empty() &&
                tokenizer_->IsStopToken(rider_drafts[i].back()))) {
            const auto forced = walk.DraftGrammarTokens(
                rider_k_cap[i] - rider_drafts[i].size());
            for (const auto tok : forced) {
              if (tok >= vocab_size) break;
              if (stop_at_eos &&
                  tokenizer_->IsStopToken(static_cast<std::int32_t>(tok))) {
                break;
              }
              rider_drafts[i].push_back(static_cast<int>(tok));
            }
          }
        }
      }
      batch_tp_synced = false;
    }
    if (want_count > 0u && (skip_dfly || apply_partial_pld)) {
      batch_tp_synced = false;
    }
    for (std::size_t i = 0; i < decoders.size(); ++i) {
      if (rider_drafts[i].size() > rider_k_cap[i]) {
        rider_drafts[i].resize(rider_k_cap[i]);
      }
    }
    if (want_count > 0u && !batch_tp_synced) {
      std::uint32_t max_k_wanted = 0u;
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        max_k_wanted = std::max<std::uint32_t>(
            max_k_wanted, static_cast<std::uint32_t>(rider_k_cap[i]));
      }
      engine_->SyncBatchSpec(rider_firsts, rider_drafts, max_k_wanted);
      // The invariant the verify loop relies on: a rider never receives more
      // rows than it planned, so the pass stays inside kMaxVerifyRows.
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        if (rider_drafts[i].size() > rider_k_cap[i]) {
          rider_drafts[i].resize(rider_k_cap[i]);
        }
      }
    }
    std::vector<std::size_t> rider_row0(decoders.size(), 0u);
    for (std::size_t i = 0; i < decoders.size(); ++i) {
      auto& hy4 = RequireState(decoders[i].state.get());
      if (hy4.pending() < 0) {
        throw std::logic_error("Hy4 mixed decode row has no pending token");
      }
      rider_row0[i] = tokens.size() - rows;
      const std::uint32_t rcount =
          1u + static_cast<std::uint32_t>(rider_drafts[i].size());
      engine_->PrepareBatchSpecState(hy4.engine_state(), rcount);
      state_indices.push_back(static_cast<std::uint32_t>(states.size()));
      states.push_back(&hy4.engine_state());
      row_states.push_back(&hy4);
      tokens.push_back(hy4.pending());
      positions.push_back(static_cast<std::uint32_t>(hy4.position()));
      for (std::size_t d = 0; d < rider_drafts[i].size(); ++d) {
        state_indices.push_back(static_cast<std::uint32_t>(states.size() - 1));
        tokens.push_back(rider_drafts[i][d]);
        positions.push_back(
            static_cast<std::uint32_t>(hy4.position() + 1u + d));
      }
    }
    const std::size_t total_rider_rows = tokens.size() - rows;
    // Only the decode rows produce a token: the prompt rows keep no logits,
    // which is what keeps the prompt's final slice out of this call.
    TextMixedStep step;
    std::vector<std::int32_t> argmax;
    if (Hy4FileExists("/tmp/hy4-mixed-debug")) {
      std::fprintf(stderr, "[mixed] runner enter offset=%zu rows=%zu decoders=%zu\n",
                   offset, rows, decoders.size());
      std::fflush(stderr);
    }
    try {
      const bool need_full_logits = any_sampler_verify;
      const bool rank0_only_logits =
          any_sampler_verify && engine_->WorldSize() > 1;
      std::vector<std::uint32_t> logit_rows;
      if (any_sampler_verify && step34_subset_logits &&
          Step34SubsetHeadGemmOptIn()) {
        for (std::size_t i = 0; i < decoders.size(); ++i) {
          if (bare_greedy[i]) continue;
          const std::uint32_t r0 =
              static_cast<std::uint32_t>(rider_row0[i]);
          const std::uint32_t rcount =
              1u + static_cast<std::uint32_t>(rider_drafts[i].size());
          for (std::uint32_t d = 0u; d < rcount; ++d) {
            logit_rows.push_back(r0 + d);
          }
        }
        std::sort(logit_rows.begin(), logit_rows.end());
        if (!logit_rows.empty() && logit_rows.size() < total_rider_rows) {
          engine_->SetNextVerifyLogitRows(logit_rows);
        }
      }
      engine_->PrefillBatchRows(states, tokens, state_indices, positions,
                                &argmax, need_full_logits,
                                static_cast<std::uint32_t>(rows),
                                rank0_only_logits,
                                /*want_prefill_logits=*/finish_prompt,
                                capture_boundaries);
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 mixed pass drain failed: " +
                                 drain_error);
      }
      if (Hy4FileExists("/tmp/hy4-mixed-debug")) {
        std::fprintf(stderr, "[mixed] runner pass returned argmax=%zu\n",
                     argmax.size());
        std::fflush(stderr);
      }
      if (argmax.size() != total_rider_rows) {
        throw std::runtime_error(
            "Hy4 mixed pass returned the wrong row count");
      }
      prefill.set_position(offset + rows);
      prefill.mark_valid();
      // The pass ran the head over the prompt's last row beside the decode
      // rows, so the prompt's logits are already on the host: capture them the
      // way the single-request Prefill does before the request's first sample.
      if (finish_prompt) {
        auto host_logits = engine_->LogitsHost();
        engine_->SetStateLogits(prefill.engine_state(), host_logits);
        prefill.set_logits(std::move(host_logits));
      }
      step.prefill = {.consumed_tokens = rows,
                      .decode_ready = finish_prompt};
      step.decoders.resize(decoders.size());
      if (!any_sampler_verify) {
        for (std::size_t i = 0; i < decoders.size(); ++i) {
          // row_states is the prompt's state followed by one per decoder.
          auto& hy4 = *row_states[1 + i];
          auto& engine_state = hy4.engine_state();
          auto& out = step.decoders[i];
          const auto& drafts = rider_drafts[i];
          const std::uint32_t r0 = static_cast<std::uint32_t>(rider_row0[i]);
          std::uint32_t accepted = 0u;
          // 100% lossless greedy verification of the rider's chain: row d holds
          // the argmax after the pending token and the first d drafts, so a
          // matching draft is worth one more row. An empty chain runs the loop
          // once, which is exactly the legacy one-row rider.
          for (std::uint32_t d = 0u;
               d <= static_cast<std::uint32_t>(drafts.size()); ++d) {
            const std::int32_t target = argmax[r0 + d];
            if (hy4.stop_at_eos() && tokenizer_->IsStopToken(target)) {
              out.stop = true;
              hy4.set_pending(-1);
              accepted = d;
              break;
            }
            TextDecodeSelection selection;
            selection.token = static_cast<TextRunnerToken>(target);
            selection.piece = tokenizer_->DecodeTokenCopy(target);
            out.selections.push_back(std::move(selection));
            if (d < static_cast<std::uint32_t>(drafts.size()) &&
                target == drafts[d]) {
              continue;
            }
            hy4.set_pending(target);
            accepted = d;
            break;
          }
          // The row consumed the pending token plus every accepted draft, and
          // the token that did not match (or the bonus token after a full match)
          // stays pending, exactly as a batched verify row with `accepted`
          // landed drafts.
          const std::size_t keep = hy4.position() + 1u + accepted;
          engine_->CommitBatchSpecState(engine_state, keep, accepted);
          // The head ran over the decode rows alone, so this row's hidden state
          // sits at its index among them, not at its index in the pass.
          engine_->SaveBatchSpecRow(engine_state, r0 + accepted);
          hy4.set_position(keep);
          hy4.mark_valid();
          hy4.set_logits({});
          // Both ranks report the same reported width (a PLD chain is a draft
          // for this purpose), so the TP2 digest can never see a rank-local
          // PLD / DFly2 split.
          if (!drafts.empty()) {
            out.draft_rounds = 1;
            out.draft_tokens = drafts.size();
            out.draft_accepted_tokens = accepted;
          }
          out.execution_plan = {
              .kind = TextExecutionPlanKind::kBatched,
              .physical_width = static_cast<std::uint32_t>(1 + decoders.size()),
          };
        }
      } else {
        // Step 33 Track 1A: exact sampled/penalized/constrained/logprobs
        // verification for mixed-pass riders. Rank 0 runs the sampler over the
        // verify rows and broadcasts compact decisions on TP2, exactly like the
        // batched decode sampler verifier.
        std::vector<Hy4Engine::BatchVerifyDecision> decisions(decoders.size());
        std::vector<std::vector<sampling::TokenLogprobs>> rider_lps(
            decoders.size());
        if (is_rank0) {
          const std::size_t vocab = engine_->config().vocab_size;
          std::vector<float> item_logits;
          for (std::size_t i = 0; i < decoders.size(); ++i) {
            auto& hy4 = *row_states[1 + i];
            const auto& drafts = rider_drafts[i];
            const std::uint32_t r0 = static_cast<std::uint32_t>(rider_row0[i]);
            std::uint32_t accepted = 0u;
            std::int32_t corrected = -1;
            bool stopped = false;
            if (bare_greedy[i]) {
              for (std::uint32_t d = 0u;
                   d <= static_cast<std::uint32_t>(drafts.size()); ++d) {
                const std::int32_t target = argmax[r0 + d];
                accepted = d;
                corrected = target;
                if (hy4.stop_at_eos() && tokenizer_->IsStopToken(target)) {
                  stopped = true;
                  break;
                }
                if (d < static_cast<std::uint32_t>(drafts.size()) &&
                    target == drafts[d]) {
                  continue;
                }
                break;
              }
            } else {
              auto& working = *working_samplers[i];
              const auto& cfg = decoders[i].sampler->config();
              const std::uint32_t rcount =
                  1u + static_cast<std::uint32_t>(drafts.size());
              item_logits.resize(static_cast<std::size_t>(rcount) * vocab);
              engine_->CopyBatchLogitsRange(r0, rcount, item_logits);
              for (std::uint32_t d = 0u;
                   d <= static_cast<std::uint32_t>(drafts.size()); ++d) {
                const std::span<const float> row_logits(
                    item_logits.data() + static_cast<std::size_t>(d) * vocab,
                    vocab);
                const auto tok =
                    static_cast<std::int32_t>(working.Sample(row_logits));
                if (cfg.logprobs.has_value()) {
                  if (auto lp = sampling::CollectLogprobs(
                          row_logits, tok, cfg.logprobs)) {
                    rider_lps[i].push_back(std::move(*lp));
                  }
                }
                if (hy4.stop_at_eos() && tokenizer_->IsStopToken(tok)) {
                  stopped = true;
                  corrected = tok;
                  accepted = d;
                  break;
                }
                if (d < static_cast<std::uint32_t>(drafts.size()) &&
                    tok == drafts[d]) {
                  working.Accept(static_cast<sampling::TokenId>(tok));
                  continue;
                }
                corrected = tok;
                accepted = d;
                break;
              }
              // The host accepts every returned selection on the outer
              // sampler; publish only the tentative draw state (RNG/pending),
              // never an extra Accept here.
              decoders[i].sampler->CopyDrawStateFrom(working);
            }
            decisions[i] = {.accepted = accepted,
                            .corrected = corrected,
                            .stopped = stopped};
          }
        }
        if (engine_->WorldSize() > 1) {
          engine_->SyncBatchVerifyDecisions(decisions);
        }
        for (std::size_t i = 0; i < decoders.size(); ++i) {
          auto& hy4 = *row_states[1 + i];
          auto& engine_state = hy4.engine_state();
          auto& out = step.decoders[i];
          const auto& drafts = rider_drafts[i];
          const std::uint32_t r0 = static_cast<std::uint32_t>(rider_row0[i]);
          const std::uint32_t accepted = std::min<std::uint32_t>(
              decisions[i].accepted,
              static_cast<std::uint32_t>(drafts.size()));
          const bool want_lp = !bare_greedy[i] && is_rank0 &&
                               decoders[i].sampler != nullptr &&
                               decoders[i].sampler->config().logprobs.has_value();
          for (std::uint32_t j = 0u; j < accepted; ++j) {
            TextDecodeSelection selection;
            selection.token = static_cast<TextRunnerToken>(drafts[j]);
            selection.piece = tokenizer_->DecodeTokenCopy(drafts[j]);
            if (want_lp && j < rider_lps[i].size()) {
              selection.logprobs = rider_lps[i][j];
            }
            out.selections.push_back(std::move(selection));
          }
          if (decisions[i].stopped) {
            out.stop = true;
            if (want_lp && accepted < rider_lps[i].size()) {
              out.terminal_logprobs = rider_lps[i][accepted];
            }
            hy4.set_pending(-1);
          } else {
            const std::int32_t corrected = decisions[i].corrected;
            if (corrected < 0) {
              throw std::runtime_error(
                  "Hy4 mixed sample verifier returned no token");
            }
            TextDecodeSelection selection;
            selection.token = static_cast<TextRunnerToken>(corrected);
            selection.piece = tokenizer_->DecodeTokenCopy(corrected);
            if (want_lp && accepted < rider_lps[i].size()) {
              selection.logprobs = rider_lps[i][accepted];
            }
            out.selections.push_back(std::move(selection));
            hy4.set_pending(corrected);
          }
          const std::size_t keep = hy4.position() + 1u + accepted;
          const bool allow_corpus =
              decoders[i].sampler == nullptr ||
              !decoders[i].sampler->config().uses_random_sampling();
          engine_->CommitBatchSpecState(engine_state, keep, accepted,
                                        allow_corpus);
          engine_->SaveBatchSpecRow(engine_state, r0 + accepted);
          hy4.set_position(keep);
          hy4.mark_valid();
          hy4.set_logits({});
          if (!drafts.empty()) {
            out.draft_rounds = 1;
            out.draft_tokens = drafts.size();
            out.draft_accepted_tokens = accepted;
          }
          out.execution_plan = {
              .kind = TextExecutionPlanKind::kBatched,
              .physical_width = static_cast<std::uint32_t>(1 + decoders.size()),
          };
        }
      }
      double capture_ms = 0.0;
      if (!checkpoints.empty() && capture) {
        struct ClearInPass {
          const Hy4TextRunner* runner;
          TextRunnerState* state;
          ~ClearInPass() {
            try {
              runner->EndInPassCapture(*state);
            } catch (...) {
            }
          }
        } guard{this, &prefill_state};
        for (std::size_t i = 0; i < checkpoints.size(); ++i) {
          const auto started = std::chrono::steady_clock::now();
          BeginInPassCapture(prefill_state, checkpoints[i], i);
          capture(i);
          capture_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - started)
                            .count();
        }
      }
      if (!checkpoints.empty() && capture) {
        step.prefill.checkpoint_ms = capture_ms;
      }
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& decoder : decoders) {
        if (decoder.failure != nullptr) {
          *decoder.failure = failure;
        }
      }
      throw;
    }
    return step;
  }

  /// Step 27: one pass that advances several prompt slices together. Every
  /// slice's rows are consecutive in the pass, and a slice that reaches its
  /// prompt's end gets its logits from that same pass. The whole batch is
  /// validated before any state changes, so a decline leaves every state as it
  /// was and the caller falls back to single-request Prefill. Both ranks
  /// decline alike: nothing here is rank-local.
  [[nodiscard]] TextPrefillBatchStep PrefillBatch(
      std::span<const TextPrefillBatchItem> items) const override {
    if (items.size() < 2 || items.size() > 16) {
      return {.supported = false};
    }
    if (!engine_->SyncRank0Flag(Step27BatchPrefillEnabled())) {
      return {.supported = false};
    }
    std::vector<Hy4TextRunnerState*> row_states;
    std::vector<std::size_t> finish_slot(items.size(), items.size());
    std::size_t pass_rows = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& hy4 = RequireState(items[i].state.get());
      // A slice has to start at its state's frontier, stay inside its own
      // prompt, and name a state no other slice names.
      if (items[i].rows == 0 || items[i].offset != hy4.position() ||
          items[i].offset + items[i].rows > items[i].prompt.size() ||
          engine_->HasVisionPrompt(hy4.engine_state()) ||
          std::find(row_states.begin(), row_states.end(), &hy4) !=
              row_states.end()) {
        return {.supported = false};
      }
      row_states.push_back(&hy4);
      pass_rows += items[i].rows;
    }
    // One pass is bounded by the engine's chunk; a wider batch falls back so
    // the scheduler keeps control of how the prompt is split.
    if (pass_rows > engine_->ChunkTokens()) return {.supported = false};

    std::vector<Hy4Engine::State*> states;
    std::vector<int> tokens;
    std::vector<std::uint32_t> state_indices;
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> finish_states;
    std::vector<std::uint32_t> finish_rows;
    states.reserve(items.size());
    tokens.reserve(pass_rows);
    state_indices.reserve(pass_rows);
    positions.reserve(pass_rows);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& hy4 = *row_states[i];
      const std::uint32_t sidx = static_cast<std::uint32_t>(states.size());
      states.push_back(&hy4.engine_state());
      for (std::size_t r = 0; r < items[i].rows; ++r) {
        tokens.push_back(
            static_cast<int>(items[i].prompt[items[i].offset + r]));
        state_indices.push_back(sidx);
        positions.push_back(static_cast<std::uint32_t>(items[i].offset + r));
      }
      if (items[i].offset + items[i].rows == items[i].prompt.size()) {
        finish_slot[i] = finish_states.size();
        finish_states.push_back(sidx);
        finish_rows.push_back(static_cast<std::uint32_t>(tokens.size() - 1u));
      }
    }

    std::vector<std::vector<float>> out_logits;
    engine_->PrefillBatchMulti(states, tokens, state_indices, positions,
                               finish_states, finish_rows, &out_logits);
    std::string drain_error;
    if (!engine_->Drain(&drain_error)) {
      throw std::runtime_error("Hy4 batched prefill drain failed: " +
                               drain_error);
    }
    TextPrefillBatchStep step;
    step.items.resize(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& hy4 = *row_states[i];
      const bool finished = finish_slot[i] < finish_states.size();
      hy4.set_position(items[i].offset + items[i].rows);
      hy4.mark_valid();
      if (finished) hy4.set_logits(std::move(out_logits[finish_slot[i]]));
      step.items[i] = {.consumed_tokens = items[i].rows,
                       .decode_ready = finished};
    }
    return step;
  }

  // A constrained request whose only modifier is the grammar still samples
  // the masked argmax, and the speculative verify reproduces that row by row.
  static bool ConstraintOnly(const sampling::SamplingConfig& cfg) {
    // On by default: a constrained request decodes greedily once the grammar's
    // mask is applied, so verifying its drafts against the masked argmax is
    // exact. A request that asked for reasoning is excluded — its stream
    // outside the grammar is the template's, not the constraint's. The live
    // switch turns the path off without a restart (set it on both ranks).
    if (Hy4FileExists("/tmp/hy4-no-constrained-spec")) {
      return false;
    }
    return static_cast<bool>(cfg.constraint) && !cfg.reasoning_budget &&
           !cfg.reasoning_enabled && cfg.temperature == 0.0F &&
           !cfg.penalties_enabled();
  }

  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      const sampling::SamplerState& sampler, std::size_t) const override {
    std::uint32_t width = SpeculativeWidth();
    const auto& cfg = sampler.config();
    const auto& hy4 = RequireState(state);
    // Step 21: single-stream adaptive Spec-K for stochastic sampling based on
    // rolling accepted tokens per round. Scoped to uses_random_sampling() so
    // greedy trajectories stay 100% untouched while open-ended sampled streams
    // (< 2.0 accepted/round) narrow K from 6 -> 4 (or 3) to save DFly2 rounds
    // and verify rows, periodically probing full width every 16 rounds.
    if (cfg.uses_random_sampling() && cfg.constraint == nullptr &&
        Step30SampledTreeEnabled() && !Hy4FileExists("/tmp/hy4-spec-k")) {
      // Step 30 Track 2: compact Top-4 root fanout tree (`TIGHT_1.0`, default
      // max_nodes=5, k=3) keeps MoE verify near the T<=5 bandwidth floor while
      // capturing depth-1/2 stochastic probability mass when tokens split.
      width = std::min<std::uint32_t>(width, SampledTreeKCap());
    } else if (cfg.uses_random_sampling() && Step21AdaptKEnabled() &&
               width >= 5u && !Hy4FileExists("/tmp/hy4-spec-k") &&
               hy4.spec_rounds() >= 6u && (hy4.spec_rounds() & 15u) != 0u) {
      const std::uint32_t acc_milli = hy4.ema_accepted_milli();
      if (acc_milli < 1200u) {
        width = std::min<std::uint32_t>(width, 3u);
      } else if (acc_milli < 2000u) {
        width = std::min<std::uint32_t>(width, 4u);
      }
      // Step 25 verified negative result: extending adaptive Spec-K to bare
      // greedy (narrowing K=6 -> 2 on low-acceptance prose like 48K story)
      // measured -1.0% slower (28.63 vs 28.91 tok/s: T=3 and T=7 share the
      // same T<=8 weight-bandwidth verify floor) AND changed the greedy hash
      // across the verify T-regime boundary, so greedy stays fixed at K=6.
    }
    const bool bare_greedy =
        !cfg.uses_random_sampling() && !cfg.logprobs.has_value() &&
        cfg.can_use_unmodified_argmax() && !sampler.ForcedToken().has_value();
    const bool legacy_ok =
        bare_greedy ||
        (!cfg.uses_random_sampling() && !cfg.logprobs.has_value() &&
         ConstraintOnly(cfg) && !sampler.ForcedToken().has_value());
    const bool constrained_disabled =
        cfg.constraint != nullptr &&
        Hy4FileExists("/tmp/hy4-no-constrained-spec");
    const bool step18_ok = Step18SpecEnabled() && !constrained_disabled;
    const bool spec_ok = legacy_ok || step18_ok;
    if (hy4.pending() >= 0) {
      if (max_tokens == 0) return std::nullopt;
      if (!spec_ok || width == 0 || max_tokens == 1 ||
          sampler.ForcedToken().has_value()) {
        return std::uint32_t{0};
      }
      return std::min<std::uint32_t>(
          width, static_cast<std::uint32_t>(max_tokens - 1));
    }
    if (!spec_ok || width == 0 || max_tokens < 3 ||
        sampler.ForcedToken().has_value()) {
      return std::nullopt;
    }
    return width;
  }

  // Speculative decode step: bare-greedy requests verify via GPU argmax +
  // DFly2 tree-spec; sampled, penalized, constrained (including reasoning /
  // budget), and logprobs requests verify via exact SamplerState on rank 0
  // (synced to rank 1 on TP2), preserving 100% lossless token and RNG parity.
  [[nodiscard]] TextDecodeStep DecodeStepPlanned(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler,
      std::optional<std::uint32_t> plan) const override {
    auto& hy4 = RequireState(state);
    const std::uint32_t width = SpeculativeWidth();
    const auto& cfg = sampler.config();
    const bool bare_greedy =
        !cfg.uses_random_sampling() && !cfg.logprobs.has_value() &&
        cfg.can_use_unmodified_argmax() && !sampler.ForcedToken().has_value();
    const bool legacy_ok =
        bare_greedy ||
        (!cfg.uses_random_sampling() && !cfg.logprobs.has_value() &&
         ConstraintOnly(cfg) && !sampler.ForcedToken().has_value());
    const bool constrained_disabled =
        cfg.constraint != nullptr &&
        Hy4FileExists("/tmp/hy4-no-constrained-spec");
    const bool step18_ok = Step18SpecEnabled() && !constrained_disabled;
    const bool spec_ok = legacy_ok || step18_ok;
    const bool use_sampler_verify = step18_ok && !bare_greedy;
    // The previous cycle leaves the corrected token as pending together with
    // the trunk hidden row of the last consumed token. Pair them directly so
    // the next cycle is one batched target pass rather than feed + draft +
    // verify. Only the first cycle after prefill still has to sample a token
    // from the prompt logits.
    std::optional<TextDecodeSelection> first;
    std::int32_t pending = hy4.pending();
    // A pending token inherited from the previous cycle was already emitted as
    // that cycle's corrected token. Only a token freshly sampled from the
    // prompt logits still has to be added to this step's output.
    const bool emit_pending = pending < 0;
    // A cycle emits the corrected token plus up to `plan` accepted drafts. At
    // the start it also emits the freshly sampled token, so a request with
    // fewer tokens left must shorten the proposal block instead of
    // overrunning the server's token budget.
    const std::uint32_t reserve = emit_pending ? 2U : 1U;
    const bool need_fallback =
        !spec_ok || max_tokens < reserve ||
        (emit_pending && (width == 0 || !plan || *plan == 0 ||
                          max_tokens <= reserve ||
                          sampler.ForcedToken().has_value())) ||
        (!emit_pending && max_tokens == 1 &&
         !engine_->HasSpecHidden(hy4.engine_state())) ||
        // A masked or sampled cycle must never let the engine pick `first`
        // from its own bare argmax, which only the no-saved-row path does.
        (!bare_greedy && !engine_->HasSpecHidden(hy4.engine_state()));
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[pending] step enter pending=%d pos=%zu emit=%d fallback=%d\n",
                   static_cast<int>(pending), hy4.position(),
                   emit_pending ? 1 : 0, need_fallback ? 1 : 0);
    }
    if (need_fallback) {
      if (hy4.pending() >= 0 && max_tokens > 0) {
        const auto p = static_cast<TextRunnerToken>(hy4.pending());
        hy4.set_pending(-1);
        Advance(state, p);
      }
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (hy4.position() >= engine_->Context()) {
      hy4.set_pending(-1);
      return {.selections = {}, .stop = true};
    }
    std::uint32_t plan_width = 0;
    if (max_tokens > reserve && !sampler.ForcedToken().has_value()) {
      const std::uint32_t cap =
          static_cast<std::uint32_t>(max_tokens - reserve);
      plan_width = plan ? std::min<std::uint32_t>(*plan, cap)
                        : std::min<std::uint32_t>(width, cap);
      const std::size_t ctx_room =
          engine_->Context() > hy4.position() + 1
              ? engine_->Context() - hy4.position() - 1
              : 0;
      plan_width =
          std::min<std::uint32_t>(plan_width, static_cast<std::uint32_t>(ctx_room));
    }
    // Step 26 Track 2: the zero-DFly2 PLD bypass may verify a longer linear
    // chain than the plan width, but only while the request really has room
    // for it: it must keep its reserve, never be token-forced, and stay inside
    // the context. Anything else falls back to pld_max_k = 0 (plan width).
    std::uint32_t pld_max_k = 0u;
    if (Step26PldEnabled() && max_tokens > reserve &&
        !sampler.ForcedToken().has_value() && plan_width > 0) {
      const std::uint32_t cap =
          static_cast<std::uint32_t>(max_tokens - reserve);
      const std::size_t ctx_room =
          engine_->Context() > hy4.position() + 1
              ? engine_->Context() - hy4.position() - 1
              : 0;
      pld_max_k = std::min<std::uint32_t>(
          {15u, cap, static_cast<std::uint32_t>(ctx_room)});
    }
    const bool is_rank0 = engine_->WorldSize() <= 1 || engine_->Rank() == 0;
    std::optional<sampling::SamplerState> working;
    std::vector<sampling::TokenLogprobs> row_logprobs;
    if (use_sampler_verify) {
      working.emplace(sampler);
    }
    // Step 30 Track 2: a freely sampling session may draft an exact Top-4 root
    // fanout, whose head packet is 16 floats per root row instead of the
    // Top-2 packet's 8. Rank 0 decides the live hatch and `SyncRank0Flag`
    // agrees it on TP2 before the draft stage, so an asymmetric
    // `/tmp/hy4-no-step30-sampled-tree` can never desynchronise a collective.
    // Greedy (`!use_sampler_verify`) and grammar (`cfg.constraint`) cycles skip
    // the sync entirely: zero extra RDMA and zero impact on their hashes.
    bool sampled_tree = false;
    if (use_sampler_verify && cfg.uses_random_sampling() &&
        cfg.constraint == nullptr) {
      sampled_tree = engine_->SyncRank0Flag(Step30SampledTreeEnabled());
    }
    if (emit_pending) {
      auto sampled =
          SelectNext(state, use_sampler_verify ? *working : sampler);
      if (sampled.stop) {
        if (use_sampler_verify && is_rank0) {
          sampler.CopyDrawStateFrom(*working);
        }
        return {.selections = {},
                .stop = true,
                .terminal_logprobs = std::move(sampled.logprobs)};
      }
      pending = static_cast<std::int32_t>(sampled.token);
      if (use_sampler_verify) {
        working->Accept(sampled.token);
      }
      first = std::move(sampled);
    } else {
      hy4.set_pending(-1);
    }
    std::uint32_t accepted = 0;
    Hy4Engine::ConstraintPicker picker;
    const Hy4Engine::ConstraintPicker* picker_ptr = nullptr;
    Hy4Engine::SampleVerifier verifier;
    const Hy4Engine::SampleVerifier* verifier_ptr = nullptr;
    if (use_sampler_verify) {
      verifier.sample_row = [&](std::span<const float> row_logits,
                                bool* is_stop) -> int {
        const auto tok = static_cast<std::int32_t>(working->Sample(row_logits));
        if (cfg.logprobs.has_value()) {
          if (auto lp = sampling::CollectLogprobs(row_logits, tok,
                                                  cfg.logprobs)) {
            row_logprobs.push_back(std::move(*lp));
          }
        }
        if (is_stop != nullptr) {
          *is_stop = hy4.stop_at_eos() && tokenizer_->IsStopToken(tok);
        }
        return tok;
      };
      verifier.accept_token = [&](int tok) {
        working->Accept(static_cast<sampling::TokenId>(tok));
      };
      verifier.has_constraint = cfg.constraint != nullptr;
      verifier.sampled_tree = sampled_tree;
      verifier.random_sampling = cfg.uses_random_sampling();
      if (verifier.has_constraint) {
        const std::size_t vocab_size = engine_->config().vocab_size;
        const auto stop_at_eos = hy4.stop_at_eos();
        const auto filter_forced = [this, vocab_size, stop_at_eos](
                                       const sampling::SamplerState& st,
                                       std::uint32_t limit) {
          std::vector<int> out;
          if (limit == 0u) return out;
          const auto forced = st.DraftGrammarTokens(limit);
          out.reserve(forced.size());
          for (const auto tok : forced) {
            if (tok >= vocab_size) break;
            if (stop_at_eos &&
                tokenizer_->IsStopToken(static_cast<std::int32_t>(tok))) {
              break;
            }
            out.push_back(static_cast<int>(tok));
          }
          return out;
        };
        verifier.draft_forced = [&, filter_forced](std::uint32_t limit) {
          return filter_forced(*working, limit);
        };
        verifier.repair_drafts = [&, vocab_size, stop_at_eos, filter_forced](
                                     std::vector<int>& drafts,
                                     std::uint32_t limit) -> bool {
          auto walk = *working;
          std::size_t valid = 0;
          for (; valid < drafts.size() && valid < limit; ++valid) {
            const int tok = drafts[valid];
            if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size ||
                !walk.AllowsToken(static_cast<sampling::TokenId>(tok))) {
              break;
            }
            walk.Accept(static_cast<sampling::TokenId>(tok));
            if (stop_at_eos && tokenizer_->IsStopToken(tok)) {
              ++valid;
              break;
            }
          }
          const bool truncated = valid < drafts.size();
          if (truncated) drafts.resize(valid);
          bool extended = false;
          if (drafts.size() < limit &&
              !(stop_at_eos && !drafts.empty() &&
                tokenizer_->IsStopToken(drafts.back()))) {
            const auto tail = filter_forced(
                walk, static_cast<std::uint32_t>(limit - drafts.size()));
            if (!tail.empty()) {
              drafts.insert(drafts.end(), tail.begin(), tail.end());
              extended = true;
            }
          }
          return truncated || extended;
        };
        verifier.repair_tree = [&, vocab_size, stop_at_eos, filter_forced](
                                   std::vector<int>& tokens,
                                   std::vector<std::int32_t>& parents,
                                   std::uint32_t limit) -> bool {
          if (tokens.empty() || tokens.size() != parents.size()) return false;
          const std::size_t m = tokens.size();
          // Walk primary path (first child at each depth).
          std::vector<int> primary;
          primary.reserve(limit);
          auto walk = *working;
          bool primary_hit_illegal = false;
          bool primary_hit_stop = false;
          std::size_t cur = 0;
          while (primary.size() < limit) {
            std::size_t child = m;
            for (std::size_t u = cur + 1; u < m; ++u) {
              if (parents[u] == static_cast<std::int32_t>(cur)) {
                child = u;
                break;
              }
            }
            if (child == m) break;
            const int tok = tokens[child];
            if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size ||
                !walk.AllowsToken(static_cast<sampling::TokenId>(tok))) {
              primary_hit_illegal = true;
              break;
            }
            primary.push_back(tok);
            walk.Accept(static_cast<sampling::TokenId>(tok));
            cur = child;
            if (stop_at_eos && tokenizer_->IsStopToken(tok)) {
              primary_hit_stop = true;
              break;
            }
          }
          std::vector<int> tail;
          if (!primary_hit_stop && primary.size() < limit) {
            tail = filter_forced(
                walk, static_cast<std::uint32_t>(limit - primary.size()));
          }
          if (primary_hit_illegal || !tail.empty()) {
            const int anchor = tokens[0];
            tokens.clear();
            parents.clear();
            tokens.push_back(anchor);
            parents.push_back(-1);
            for (const int tok : primary) {
              parents.push_back(static_cast<std::int32_t>(tokens.size() - 1));
              tokens.push_back(tok);
            }
            for (const int tok : tail) {
              parents.push_back(static_cast<std::int32_t>(tokens.size() - 1));
              tokens.push_back(tok);
            }
            return true;
          }
          // Primary path is legal and unextendable; prune any illegal branches.
          std::vector<std::optional<sampling::SamplerState>> node_states(m);
          std::vector<std::int32_t> remap(m, -1);
          std::vector<int> new_tokens;
          std::vector<std::int32_t> new_parents;
          new_tokens.reserve(m);
          new_parents.reserve(m);
          node_states[0].emplace(*working);
          remap[0] = 0;
          new_tokens.push_back(tokens[0]);
          new_parents.push_back(-1);
          bool pruned = false;
          for (std::size_t u = 1; u < m; ++u) {
            const std::int32_t p = parents[u];
            if (p < 0 || static_cast<std::size_t>(p) >= u || remap[p] < 0) {
              pruned = true;
              continue;
            }
            const int tok = tokens[u];
            if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size ||
                !node_states[p]->AllowsToken(
                    static_cast<sampling::TokenId>(tok))) {
              pruned = true;
              continue;
            }
            remap[u] = static_cast<std::int32_t>(new_tokens.size());
            new_tokens.push_back(tok);
            new_parents.push_back(remap[p]);
            node_states[u].emplace(*node_states[p]);
            node_states[u]->Accept(static_cast<sampling::TokenId>(tok));
          }
          if (!pruned) return false;
          tokens = std::move(new_tokens);
          parents = std::move(new_parents);
          return true;
        };
      }
      verifier_ptr = &verifier;
    } else {
      const auto& constraint_state = sampler.constraint_state();
      if (ConstraintOnly(cfg) &&
          !cfg.constraint->InReasoning(constraint_state) &&
          !cfg.constraint->AtStart(constraint_state)) {
        const auto& constraint = *cfg.constraint;
        const auto start = constraint_state;
        const auto& grammar = *constraint.grammar;
        const auto& vocabulary = *constraint.vocabulary;
        picker = [start, &grammar, &vocabulary, &constraint](
                     std::span<const int> prefix,
                     std::span<const float> row_logits) {
          auto state = start;
          for (const int token : prefix) {
            state = vocabulary.Accept(grammar, state,
                                      static_cast<std::uint32_t>(token));
          }
          // TokenConstraint caches the mask per grammar state, and consecutive
          // cycles usually revisit the same handful of states.
          const auto mask = constraint.Allowed(state);
          int best = -1;
          float best_value = -std::numeric_limits<float>::infinity();
          for (std::size_t i = 0; i < row_logits.size(); ++i) {
            if ((*mask)[i] != 0 && row_logits[i] > best_value) {
              best_value = row_logits[i];
              best = static_cast<int>(i);
            }
          }
          return best;
        };
        picker_ptr = &picker;
      }
    }
    int synced_pending = static_cast<int>(pending);
    std::uint32_t drafted = 0;
    auto emitted = engine_->SpeculativeDecode(
        hy4.engine_state(), static_cast<int>(pending), plan_width, &accepted,
        picker_ptr, emit_pending, &synced_pending, verifier_ptr, pld_max_k,
        &drafted);
    if (use_sampler_verify && is_rank0) {
      sampler.CopyDrawStateFrom(*working);
    }
    if (emitted.empty()) {
      throw std::runtime_error("Hy4 speculative step emitted no token");
    }
    TextDecodeStep step;
    if (emit_pending) {
      if (first.has_value() &&
          first->token != static_cast<TextRunnerToken>(synced_pending)) {
        const bool stop =
            hy4.stop_at_eos() && tokenizer_->IsStopToken(synced_pending);
        first->stop = stop;
        first->token = static_cast<TextRunnerToken>(synced_pending);
        first->piece =
            stop ? std::string{} : tokenizer_->DecodeTokenCopy(synced_pending);
      }
      step.selections.push_back(std::move(*first));
    }
    for (std::size_t i = 0; i < emitted.size(); ++i) {
      const auto tok = static_cast<TextRunnerToken>(emitted[i]);
      const bool stop = hy4.stop_at_eos() && tokenizer_->IsStopToken(tok);
      std::optional<sampling::TokenLogprobs> lp;
      if (use_sampler_verify && cfg.logprobs.has_value() && is_rank0 &&
          i < row_logprobs.size()) {
        lp = std::move(row_logprobs[i]);
      }
      if (stop) {
        // The serve loop rejects stop selections inside a step: only the
        // step's stop flag may end the request, and the stop token is not
        // emitted.
        step.stop = true;
        step.terminal_logprobs = std::move(lp);
        break;
      }
      TextDecodeSelection sel;
      sel.token = tok;
      sel.piece = tokenizer_->DecodeTokenCopy(tok);
      sel.logprobs = std::move(lp);
      step.selections.push_back(std::move(sel));
    }
    // The engine reports what the draft stage actually proposed: a PLD bypass
    // chain can be longer than plan_width (up to 15) and an early-stopped DFly2
    // block can be shorter; fall back to plan_width when nothing was drafted so
    // a 0-draft DFly2 abort still feeds the acceptance EMA.
    const std::uint32_t proposed = drafted > 0 ? drafted : plan_width;
    step.draft_rounds = proposed > 0 ? 1 : 0;
    step.draft_tokens = proposed;
    step.draft_accepted_tokens = accepted;
    if (!step.stop) {
      hy4.note_spec_round(proposed, accepted);
    }
    if (step.stop) {
      hy4.set_pending(-1);
    } else {
      // The engine consumed every emitted token except the corrected last
      // one; the next cycle pairs it with the saved verify-row hidden state.
      hy4.set_pending(static_cast<std::int32_t>(step.selections.back().token));
    }
    hy4.set_logits({});
    // Keep the reported position within the executed-output history even when
    // a stop token cuts the step short. Normal cycles consume the pending
    // token plus the accepted drafts, exactly the emitted selections.
    const std::uint32_t consumed = std::min<std::uint32_t>(
        engine_->LastSpecCycleConsumed(),
        static_cast<std::uint32_t>(step.selections.size()) +
            (emit_pending ? 0U : 1U));
    const std::size_t new_pos = hy4.position() + consumed;
    hy4.set_position(new_pos);
    if (engine_->StateTokenCount(hy4.engine_state()) > new_pos) {
      engine_->ReconcilePosition(hy4.engine_state(), new_pos);
    }
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::string toks;
      for (const auto& sel : step.selections) {
        toks += std::to_string(sel.token);
        toks.push_back(',');
      }
      std::fprintf(stderr,
                   "[spec] pos=%zu emitted=%zu accepted=%u plan=%u pending=%d"
                   " emit_pending=%d stop=%d used=%u toks=%s\n",
                   hy4.position(), step.selections.size(), accepted, plan_width,
                   static_cast<int>(pending), emit_pending ? 1 : 0,
                   step.stop ? 1 : 0,
                   static_cast<unsigned>(engine_->LastSpecCycleConsumed()),
                   toks.c_str());
    }
    hy4.mark_valid();
    std::string drain_error;
    if (!engine_->Drain(&drain_error)) {
      throw std::runtime_error("Hy4 decode drain failed: " + drain_error);
    }
    return step;
  }

  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2) return std::nullopt;
    // Width 0 is still a planned batch: one lookahead row per member with no
    // drafter. Keeping it as a value (not nullopt) tells TP2 to use the same
    // one-row instruction on both ranks instead of per-member MTP plans.
    std::uint32_t width = BatchSpecWidth();
    if (Step14SpecEnabled() && !HasBatchSpecOverride()) {
      width = decodes.size() <= 2 ? 4u : 3u;
      bool all_warmed = true;
      std::uint32_t max_ema = 0u;
      for (const auto& decode : decodes) {
        const auto& hy4 = RequireState(decode.state.get());
        if (hy4.spec_rounds() < 4u) {
          all_warmed = false;
          break;
        }
        max_ema = std::max(max_ema, hy4.ema_accept_pm());
      }
      if (all_warmed) {
        if (decodes.size() >= 3 && max_ema < 140u) {
          width = ((++batch_probe_tick_ & 15u) == 0u) ? 2u : 0u;
        } else if (max_ema < 180u) {
          width = std::min<std::uint32_t>(width, 2u);
        }
      }
    }
    const bool step18_batch = Step18BatchEnabled();
    for (const auto& decode : decodes) {
      const auto& cfg = decode.sampler.get().config();
      if (step18_batch) {
        if (cfg.constraint != nullptr &&
            Hy4FileExists("/tmp/hy4-no-constrained-spec")) {
          return std::nullopt;
        }
        continue;
      }
      if (cfg.uses_random_sampling() || cfg.logprobs.has_value() ||
          (!cfg.can_use_unmodified_argmax() && !ConstraintOnly(cfg)) ||
          decode.sampler.get().ForcedToken().has_value()) {
        return std::nullopt;
      }
    }
    return width;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    return RunDecodeBatch(decodes, nullptr);
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatchPlanned(
      std::span<const TextRunnerDecode> decodes,
      std::optional<std::uint32_t> plan) const override {
    return RunDecodeBatch(decodes, &plan);
  }

  struct BatchSpecItem {
    Hy4TextRunnerState* hy4{nullptr};
    std::size_t index{0};
    int first{0};
    bool emit_pending{false};
    bool skip{false};
    std::optional<TextDecodeSelection> first_sel;
    std::vector<int> drafts;
    std::uint32_t drafts_wanted{0};
    std::size_t base{0};
    std::size_t row0{0};
    bool bare_greedy{false};
    bool constrained{false};
    bool sampler_verify{false};
    Hy4Engine::ConstraintPicker picker;
    std::optional<sampling::SamplerState> working;
    std::vector<sampling::TokenLogprobs> row_logprobs;
    std::uint32_t accepted{0};
    std::int32_t corrected{-1};
    bool stopped{false};
    std::uint32_t tree_drafted{0};
  };

  [[nodiscard]] std::vector<TextDecodeStep> RunDecodeBatch(
      std::span<const TextRunnerDecode> decodes,
      const std::optional<std::uint32_t>* plan) const {
    std::vector<TextDecodeStep> steps(decodes.size());
    if (decodes.size() < 2) return TextModelRunner::DecodeBatch(decodes);
    const std::uint32_t width =
        plan != nullptr && plan->has_value() ? **plan : BatchSpecWidth();
    const bool step18_batch = Step18BatchEnabled();
    const bool step18_spec = Step18SpecEnabled();
    const bool is_rank0 = engine_->WorldSize() <= 1 || engine_->Rank() == 0;
    const auto fallback = [&]() {
      auto fallback_steps = TextModelRunner::DecodeBatch(decodes);
      for (auto& step : fallback_steps) {
        if (!step.failure) {
          step.execution_plan = {
              .kind = TextExecutionPlanKind::kBatched,
              .physical_width = static_cast<std::uint32_t>(decodes.size()),
          };
        }
      }
      return fallback_steps;
    };
    for (const auto& decode : decodes) {
      const auto& cfg = decode.sampler.get().config();
      if (step18_batch) {
        if (cfg.constraint != nullptr &&
            Hy4FileExists("/tmp/hy4-no-constrained-spec")) {
          return fallback();
        }
      } else {
        const bool constrained = ConstraintOnly(cfg);
        if (cfg.uses_random_sampling() || cfg.logprobs.has_value() ||
            (!cfg.can_use_unmodified_argmax() && !constrained) ||
            decode.sampler.get().ForcedToken().has_value()) {
          return fallback();
        }
        if (constrained) {
          // The picker's start state is the sampler's grammar position. At the
          // start or during the reasoning prefix the single-stream path leaves
          // the mask to the ordinary sampler, so this batch would have to mix
          // masked and unmasked rows; let the base path take that one cycle.
          const auto& state = decode.sampler.get().constraint_state();
          if (cfg.constraint->AtStart(state) ||
              cfg.constraint->InReasoning(state)) {
            return fallback();
          }
        }
      }
      auto& hy4 = RequireState(decode.state.get());
      const std::size_t reserve = hy4.pending() < 0 ? 2U : 1U;
      if (decode.max_tokens < reserve) return fallback();
    }

    // Step 27: the verify block spans up to 96 rows instead of 64, and from
    // six sessions on the width is dealt out per session instead of split
    // evenly: a session whose batched draft block keeps landing tokens earns
    // more rows than one whose block is rejected early. Both ranks take rank
    // 0's answer to the toggle so the two row plans stay identical.
    // Step 43 Track 43C and Step 44 fold their batch bits into the same single
    // SyncRank0Int so TP2 pays zero extra collectives.
    const int batch_v96_flags = engine_->SyncRank0Int(
        (Step27Verify96Enabled() ? 1 : 0) |
        (Step43AsymBatchEnabled() ? 2 : 0) |
        (Step44BatchKsEnabled() ? 4 : 0));
    const bool use_v96 = (batch_v96_flags & 1) != 0;
    const bool step43_asym =
        use_v96 && ((batch_v96_flags & 2) != 0) &&
        !HasBatchSpecOverride() && width > 0u;
    const bool step44_ks = step43_asym && ((batch_v96_flags & 4) != 0);
    const std::uint32_t max_verify_rows =
        use_v96 ? Hy4Engine::kMaxVerifyRows : 64u;
    const bool adaptive_verify_width =
        use_v96 && (step43_asym || decodes.size() >= 6);
    // Rank-symmetric: derived only from sampler config, never from an
    // unsynced /tmp sentinel, so both TP2 ranks agree on the floor.
    bool any_free_sampled_cfg = false;
    for (const auto& decode : decodes) {
      const auto& cfg = decode.sampler.get().config();
      if (cfg.uses_random_sampling() &&
          !decode.sampler.get().HasConstraint()) {
        any_free_sampled_cfg = true;
        break;
      }
    }
    const bool preserve_sampled_micro_tree =
        decodes.size() <= 4 && any_free_sampled_cfg;
    const std::uint32_t min_asym_cap = preserve_sampled_micro_tree ? 2u : 1u;
    const std::uint32_t max_per_item =
        max_verify_rows > decodes.size()
            ? static_cast<std::uint32_t>((max_verify_rows / decodes.size()) -
                                        1u)
            : 0u;
    std::vector<BatchSpecItem> items;
    items.reserve(decodes.size());
    batch_mark_ = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      auto& hy4 = RequireState(decodes[i].state.get());
      auto& req_sampler = decodes[i].sampler.get();
      const auto& cfg = req_sampler.config();
      BatchSpecItem item;
      item.hy4 = &hy4;
      item.index = i;
      item.bare_greedy = !cfg.uses_random_sampling() &&
                         !cfg.logprobs.has_value() &&
                         cfg.can_use_unmodified_argmax() &&
                         !req_sampler.ForcedToken().has_value();
      item.sampler_verify = step18_batch && !item.bare_greedy;
      if (item.sampler_verify) {
        item.working.emplace(req_sampler);
      }
      item.base = engine_->StateTokenCount(hy4.engine_state());
      if (item.base >= engine_->Context()) {
        steps[i].stop = true;
        steps[i].execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = static_cast<std::uint32_t>(decodes.size()),
        };
        hy4.set_pending(-1);
        item.skip = true;
        items.push_back(std::move(item));
        continue;
      }
      const std::int32_t pending = hy4.pending();
      item.emit_pending = pending < 0;
      if (item.emit_pending) {
        auto sampled = SelectNext(decodes[i].state.get(),
                                  item.sampler_verify ? *item.working
                                                      : req_sampler);
        if (sampled.stop) {
          if (item.sampler_verify && is_rank0) {
            req_sampler.CopyDrawStateFrom(*item.working);
          }
          steps[i].stop = true;
          steps[i].terminal_logprobs = std::move(sampled.logprobs);
          steps[i].execution_plan = {
              .kind = TextExecutionPlanKind::kBatched,
              .physical_width = static_cast<std::uint32_t>(decodes.size()),
          };
          item.skip = true;
          items.push_back(std::move(item));
          continue;
        }
        item.first = static_cast<int>(sampled.token);
        if (item.sampler_verify) {
          item.working->Accept(sampled.token);
        }
        item.first_sel = std::move(sampled);
      } else {
        item.first = static_cast<int>(pending);
        hy4.set_pending(-1);
      }
      if (!step18_batch && ConstraintOnly(cfg)) {
        const auto& constraint_state = req_sampler.constraint_state();
        const auto& constraint = *cfg.constraint;
        const auto start = constraint_state;
        const auto& grammar = *constraint.grammar;
        const auto& vocabulary = *constraint.vocabulary;
        item.constrained = true;
        item.picker = [start, &grammar, &vocabulary, &constraint](
                          std::span<const int> prefix,
                          std::span<const float> row_logits) {
          auto state = start;
          for (const int token : prefix) {
            state = vocabulary.Accept(
                grammar, state, static_cast<std::uint32_t>(token));
          }
          const auto mask = constraint.Allowed(state);
          int best = -1;
          float best_value = -std::numeric_limits<float>::infinity();
          for (std::size_t k = 0; k < row_logits.size(); ++k) {
            if ((*mask)[k] != 0 && row_logits[k] > best_value) {
              best_value = row_logits[k];
              best = static_cast<int>(k);
            }
          }
          return best;
        };
      }
      const std::uint32_t reserve = item.emit_pending ? 2U : 1U;
      std::uint32_t drafts_wanted = 0;
      const bool allow_item_draft =
          engine_->HasSpecHidden(hy4.engine_state()) &&
          !req_sampler.ForcedToken().has_value() &&
          (!item.sampler_verify || step18_spec);
      if (allow_item_draft && decodes[i].max_tokens > reserve) {
        const std::uint32_t ctx_room = static_cast<std::uint32_t>(
            engine_->Context() > item.base + 1
                ? engine_->Context() - item.base - 1
                : 0);
        // The adaptive cap reads this session's batched acceptance EMA: a
        // session that lands most of a wide block keeps it, one that lands
        // little gets a short block whose verify rows the others can use.
        if (step43_asym) {
          const std::uint32_t ema = hy4.batch_acc_milli();
          std::uint32_t row_cap = width;
          if (hy4.batch_rounds() < 2u) {
            row_cap = width;
          } else if (ema >= 760u) {
            row_cap =
                decodes.size() <= 2 ? 6u : (decodes.size() <= 4 ? 5u : 4u);
          } else if (step44_ks && decodes.size() <= 4 && ema >= 460u &&
                     ema < 760u) {
            row_cap = std::max<std::uint32_t>(width, 4u);
          } else if (ema >= 180u || hy4.batch_rounds() < 4u) {
            row_cap = width;
          } else if (ema >= 100u) {
            row_cap = std::min<std::uint32_t>(width, 2u);
          } else {
            row_cap =
                (((hy4.batch_rounds() + static_cast<std::uint32_t>(i)) & 7u) ==
                 0u)
                    ? 2u
                    : min_asym_cap;
          }
          drafts_wanted = std::min<std::uint32_t>(
              {max_per_item,
               static_cast<std::uint32_t>(decodes[i].max_tokens - reserve),
               ctx_room, row_cap});
        } else {
          std::uint32_t row_cap = max_per_item;
          if (adaptive_verify_width) {
            const std::uint32_t ema = hy4.batch_acc_milli();
            row_cap = ema >= 700u ? 6u
                      : ema >= 450u ? 4u
                      : ema >= 250u ? 3u
                                    : 2u;
          }
          drafts_wanted = std::min<std::uint32_t>(
              {width,
               static_cast<std::uint32_t>(decodes[i].max_tokens - reserve),
               ctx_room, row_cap});
        }
      }
      item.drafts_wanted = drafts_wanted;
      items.push_back(std::move(item));
    }
    // The block has to fit `max_verify_rows` after the adaptive widths are
    // dealt out. Trim the widest block first (ties: the lowest acceptance
    // EMA, then the highest index) so the sessions that land their drafts
    // keep them.
    if (adaptive_verify_width) {
      const std::uint32_t verify_budget =
          step43_asym
              ? (decodes.size() == 2
                     ? 14u
                     : (decodes.size() <= 4
                            ? 16u
                            : (decodes.size() <= 8
                                   ? std::min<std::uint32_t>(
                                         {max_verify_rows, 32u,
                                          static_cast<std::uint32_t>(
                                              decodes.size()) *
                                              (step44_ks ? 5u : 4u)})
                                   : max_verify_rows)))
              : max_verify_rows;
      std::uint32_t total_rows = 0;
      for (const auto& item : items) {
        if (!item.skip) total_rows += 1u + item.drafts_wanted;
      }
      while (total_rows > verify_budget) {
        std::size_t pick = items.size();
        for (std::size_t i = 0; i < items.size(); ++i) {
          const auto& item = items[i];
          if (item.skip || item.drafts_wanted == 0) continue;
          if (pick == items.size()) {
            pick = i;
            continue;
          }
          const auto& best = items[pick];
          if (item.drafts_wanted > best.drafts_wanted ||
              (item.drafts_wanted == best.drafts_wanted &&
               (item.hy4->batch_acc_milli() < best.hy4->batch_acc_milli() ||
                (item.hy4->batch_acc_milli() == best.hy4->batch_acc_milli() &&
                 item.index > best.index)))) {
            pick = i;
          }
        }
        if (pick == items.size()) break;
        --items[pick].drafts_wanted;
        --total_rows;
      }
    }
    MarkBatchPhase(0);

    // Step 20 P1.2 batched per-item zero-DFly2 grammar fast-forward: for any
    // constrained member whose active grammar already forces >= min(wanted, 4)
    // tokens, bypass DFly2 drafting for that item (and skip DraftBatchNext
    // entirely when all active items are satisfied). Both ranks run the same
    // deterministic DraftGrammarTokens() and sync Rank 0's live toggle once.
    const std::size_t batch_vocab_size = engine_->config().vocab_size;
    std::vector<std::vector<int>> batch_forced(items.size());
    bool any_forced_candidate = false;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& item = items[i];
      if (item.skip || item.drafts_wanted == 0) continue;
      const auto& base_sampler =
          item.working ? *item.working : decodes[item.index].sampler.get();
      if (!base_sampler.HasConstraint()) continue;
      const auto raw = base_sampler.DraftGrammarTokens(item.drafts_wanted);
      const bool stop_at_eos = item.hy4->stop_at_eos();
      std::vector<int> filtered;
      filtered.reserve(raw.size());
      for (const auto tok : raw) {
        if (tok >= batch_vocab_size) break;
        if (stop_at_eos &&
            tokenizer_->IsStopToken(static_cast<std::int32_t>(tok))) {
          break;
        }
        filtered.push_back(static_cast<int>(tok));
      }
      if (filtered.size() >= std::min<std::uint32_t>(item.drafts_wanted, 4u)) {
        batch_forced[i] = std::move(filtered);
        any_forced_candidate = true;
      }
    }
    const bool allow_batch_fast =
        any_forced_candidate && engine_->SyncRank0Flag(Step20GrammarEnabled());

    // One five-layer DFly2 pass drafts for every session in the batch that
    // wants proposals. The correction/head slot loop is batched across the
    // active sessions; per-session attention still reads its own target taps.
    std::vector<Hy4Engine::State*> draft_states;
    std::vector<int> draft_anchors;
    std::vector<std::uint32_t> draft_counts;
    std::vector<std::vector<int>> batch_draft_sets;
    std::vector<std::size_t> draft_items;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& item = items[i];
      if (item.skip || item.drafts_wanted == 0) continue;
      if (allow_batch_fast && !batch_forced[i].empty()) {
        item.drafts = std::move(batch_forced[i]);
        continue;
      }
      draft_items.push_back(i);
      draft_states.push_back(&item.hy4->engine_state());
      draft_anchors.push_back(item.first);
      draft_counts.push_back(item.drafts_wanted);
      batch_draft_sets.emplace_back();
    }

    // ---- Step 26 Track 2: hybrid batch PLD --------------------------------
    // Rank 0 probes each unconstrained member's suffix (session history first,
    // then the cross-session corpus) for a high-confidence continuation. ONE
    // 4-byte AllReduce publishes the outcome (0 = no PLD, 1 = some members hit,
    // 2 = every member hit) so rank 1 stays in lockstep with the DraftBatchNext
    // / SyncBatchSpec collectives even when /tmp/hy4-no-step26-batch-pld is set
    // on one rank only. Constrained members are skipped so grammar repair keeps
    // its simple shape.
    std::uint32_t base_total_rows = 0u;
    for (const auto& item : items) {
      if (!item.skip) base_total_rows += 1u + item.drafts_wanted;
    }
    const bool step26_batch_pld = Step26BatchPldEnabled();
    std::vector<std::vector<int>> batch_pld(items.size());
    std::vector<bool> batch_pld_hit(items.size(), false);
    int local_pld = 0;
    if (step26_batch_pld && is_rank0 && !draft_items.empty()) {
      bool all_hit = true;
      bool any_hit = false;
      const std::uint32_t pld_row_ceil =
          step43_asym ? (decodes.size() <= 4 ? 16u : max_verify_rows)
                      : max_verify_rows;
      std::uint32_t extra_pld_used = 0u;
      for (const std::size_t idx : draft_items) {
        auto& item = items[idx];
        // Step 18 batched cycles leave item.constrained false even for
        // json_schema / tool requests; the sampler still carries the grammar, so
        // ask it directly. Constrained members must stay on the grammar
        // fast-forward / repair path, never on a bare suffix continuation.
        if (item.constrained ||
            decodes[item.index].sampler.get().HasConstraint()) {
          all_hit = false;
          continue;
        }
        std::uint32_t pld_want = item.drafts_wanted;
        if (step43_asym) {
          const std::uint32_t reserve_i = item.emit_pending ? 2u : 1u;
          const std::uint32_t max_tok_room =
              decodes[item.index].max_tokens > reserve_i
                  ? static_cast<std::uint32_t>(
                        decodes[item.index].max_tokens - reserve_i)
                  : 0u;
          const std::uint32_t ctx_room_i = static_cast<std::uint32_t>(
              engine_->Context() > item.base + 1
                  ? engine_->Context() - item.base - 1
                  : 0);
          const std::uint32_t spare =
              (pld_row_ceil > base_total_rows + extra_pld_used)
                  ? (pld_row_ceil - (base_total_rows + extra_pld_used))
                  : 0u;
          const std::uint32_t pld_cap = decodes.size() <= 4 ? 7u : 5u;
          pld_want = std::min<std::uint32_t>(
              {pld_cap, max_per_item, max_tok_room, ctx_room_i,
               item.drafts_wanted + spare});
        }
        std::vector<int> cont;
        std::uint32_t mlen = 0u;
        bool unique = false;
        if (engine_->LookupBatchPld(item.hy4->engine_state(), item.first,
                                    pld_want, &cont, &mlen, &unique) &&
            cont.size() >= 2u) {
          if (step43_asym && cont.size() > item.drafts_wanted) {
            extra_pld_used +=
                static_cast<std::uint32_t>(cont.size() - item.drafts_wanted);
          }
          batch_pld[idx] = std::move(cont);
          batch_pld_hit[idx] = true;
          any_hit = true;
        } else {
          all_hit = false;
        }
      }
      if (!any_hit) all_hit = false;
      local_pld = all_hit ? 2 : (any_hit ? 1 : 0);
    }
    const int pld_decision =
        draft_items.empty() ? 0 : engine_->SyncRank0Int(local_pld);
    const bool skip_dfly_for_pld = pld_decision >= 2;
    const bool apply_partial_pld = pld_decision == 1;
    // The batch path keeps the whole draft block by default.  On 6x48K the
    // confidence cut fired on half the passes and left one draft behind; with
    // the full seven drafts the same boot went from 9.4 to 12.1 tok/s per
    // stream (turn p50 20.4 -> 19.2 s) while the single-stream path, where a
    // 2-row verify is cheaper, stays on its 0.20 cut.  The two paths therefore
    // read separate knobs: HY4_DFLY_BATCH_MIN_ACCEPT and
    // /tmp/hy4-dfly-batch-min-accept.
    const bool step6_policy_off =
        (std::getenv("HY4_NO_STEP6") != nullptr &&
         std::strcmp(std::getenv("HY4_NO_STEP6"), "0") != 0) ||
        (std::getenv("HY4_NO_STEP6_POLICY") != nullptr &&
         std::strcmp(std::getenv("HY4_NO_STEP6_POLICY"), "0") != 0) ||
        Hy4FileExists("/tmp/hy4-no-step6") ||
        Hy4FileExists("/tmp/hy4-no-step6-policy");
    float batch_min_accept = step6_policy_off ? 0.0F : 0.15F;
    if (const char* v = std::getenv("HY4_DFLY_BATCH_MIN_ACCEPT")) {
      batch_min_accept = std::strtof(v, nullptr);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-batch-min-accept", "r")) {
      float file_value = 0.0F;
      if (std::fscanf(f, "%f", &file_value) == 1) {
        batch_min_accept = file_value;
      }
      std::fclose(f);
    }
    // Step 28 Track 2: C=2..6 batched mini-tree speculative decoding.
    // Reuses the single 5-layer DFly2 backbone pass and fans out up to 12 total
    // frontier branches across C=2..6 sessions (`F = floor(12 / C)`), keeping
    // total target-verify rows <= 64. Both greedy and sampled sessions verify
    // bit-exactly; if no session branches, execution falls through to the
    // existing linear PrefillBatchRows path with zero overhead.
    bool batch_tree_candidate =
        !skip_dfly_for_pld && draft_states.size() >= 2u &&
        draft_states.size() <= 6u;
    bool batch_tree_has_vision = false;
    if (batch_tree_candidate) {
      std::size_t active_total = 0u;
      for (const auto& item : items) {
        if (item.skip) continue;
        ++active_total;
        if (engine_->StateHasVisionRope(item.hy4->engine_state())) {
          batch_tree_has_vision = true;
        }
        if (item.drafts_wanted < 2u || item.constrained ||
            decodes[item.index].sampler.get().HasConstraint() ||
            !engine_->PostImageTreeSafe(item.hy4->engine_state()) ||
            item.base + 16u > engine_->Context()) {
          batch_tree_candidate = false;
          break;
        }
      }
      if (active_total != draft_states.size()) batch_tree_candidate = false;
    }
    // Step 33 Track 3A: for a small freely-sampled batch (b = 2..4) prefer a
    // compact 5-node sampled micro-tree when the Step 28 batched tree is off.
    // ONE SyncRank0Int replaces the old SyncRank0Flag, adding zero collectives.
    bool any_free_sampled = false;
    for (const auto& item : items) {
      if (item.skip) continue;
      const auto& icfg = decodes[item.index].sampler.get().config();
      if (icfg.uses_random_sampling() &&
          !decodes[item.index].sampler.get().HasConstraint()) {
        any_free_sampled = true;
        break;
      }
    }
    const bool want_sampled_micro_tree =
        batch_tree_candidate && draft_states.size() >= 2u &&
        draft_states.size() <= 4u && any_free_sampled;
    bool use_sampled_micro_tree = false;
    bool use_batch_tree = false;
    if (batch_tree_candidate) {
      const int tree_mode_pick = engine_->SyncRank0Int(
          (!engine_->CanDflyBatchTree() ||
           (batch_tree_has_vision && !Step34VisionSpecEnabled()))
              ? 0
              : Step28BatchTreeEnabled()
                    ? 1
                    : (want_sampled_micro_tree &&
                       Step33BatchSampledTreeEnabled())
                          ? 2
                          : 0);
      use_batch_tree = tree_mode_pick > 0;
      use_sampled_micro_tree = (tree_mode_pick == 2);
    }

    bool batch_tp_synced = false;
    std::vector<Hy4Engine::DraftTree> batch_trees;
    bool run_tree_verify = false;
    if (use_batch_tree) {
      batch_trees.resize(draft_states.size());
      if (engine_->DraftBatchTrees(draft_states, draft_anchors, draft_counts,
                                   batch_trees, batch_min_accept,
                                   &batch_tp_synced,
                                   use_sampled_micro_tree)) {
        if (apply_partial_pld) {
          if (is_rank0) {
            for (std::size_t j = 0; j < draft_items.size(); ++j) {
              const std::size_t idx = draft_items[j];
              if (!batch_pld_hit[idx]) continue;
              auto& tr = batch_trees[j];
              tr.tokens = {draft_anchors[j]};
              tr.parents = {-1};
              const std::size_t per_sess_cap =
                  std::min<std::size_t>(15u, (64u / draft_states.size()) - 1u);
              const std::size_t lim = std::min<std::size_t>(
                  batch_pld[idx].size(),
                  std::min<std::size_t>(draft_counts[j], per_sess_cap));
              for (std::size_t p = 0; p < lim; ++p) {
                tr.tokens.push_back(batch_pld[idx][p]);
                tr.parents.push_back(static_cast<std::int32_t>(p));
              }
              tr.depths.resize(tr.tokens.size());
              tr.anc_packed.resize(tr.tokens.size());
              tr.depths[0] = 0u;
              tr.anc_packed[0] = 0ull;
              for (std::size_t u = 1; u < tr.tokens.size(); ++u) {
                tr.depths[u] = static_cast<std::uint32_t>(u);
                tr.anc_packed[u] = tr.anc_packed[u - 1] |
                                   (static_cast<std::uint64_t>(u) << (4u * u));
              }
              tr.max_depth = static_cast<std::uint32_t>(tr.tokens.size() - 1u);
              tr.has_branch = false;
            }
          }
          batch_tp_synced = false;
        }
        run_tree_verify = true;
      }
    }
    if (!run_tree_verify) {
      if (!skip_dfly_for_pld) {
        if (!draft_states.empty() &&
            engine_->DraftBatchNext(draft_states, draft_anchors, draft_counts,
                                    batch_draft_sets, batch_min_accept,
                                    &batch_tp_synced)) {
          for (std::size_t j = 0; j < draft_items.size(); ++j) {
            items[draft_items[j]].drafts = std::move(batch_draft_sets[j]);
          }
        }
        // Partial PLD: rank 0 overwrites only the hitting members' drafts, then
        // both ranks take the authoritative SyncBatchSpec broadcast.
        if (is_rank0 && apply_partial_pld) {
          for (const std::size_t idx : draft_items) {
            if (batch_pld_hit[idx]) {
              items[idx].drafts = std::move(batch_pld[idx]);
            }
          }
        }
      } else if (is_rank0) {
        // Every member hit: zero DFly2 work on both ranks, rank 0's PLD chains
        // are the drafts and SyncBatchSpec hands them to rank 1.
        for (const std::size_t idx : draft_items) {
          items[idx].drafts = std::move(batch_pld[idx]);
        }
      }
      if (!draft_items.empty() && (skip_dfly_for_pld || apply_partial_pld)) {
        batch_tp_synced = false;
      }
    }
    // Step 20 P1.2 batched grammar draft repair & forced-prefix extension.
    // Detect constrained members unconditionally on both ranks so live Step 20
    // toggles can never cause a SyncBatchSpec collective mismatch on TP2.
    {
      const std::size_t vocab_size = engine_->config().vocab_size;
      const bool repair_grammar = is_rank0 && Step20GrammarEnabled();
      bool any_constrained = false;
      for (std::size_t idx = 0; idx < items.size(); ++idx) {
        auto& item = items[idx];
        if (item.skip || item.drafts_wanted == 0) continue;
        const auto& base_sampler =
            item.working ? *item.working : decodes[item.index].sampler.get();
        if (!base_sampler.HasConstraint()) continue;
        any_constrained = true;
        if (!repair_grammar) continue;
        if (allow_batch_fast && !batch_forced[idx].empty()) continue;
        auto walk = base_sampler;
        const bool stop_at_eos = item.hy4->stop_at_eos();
        std::size_t valid = 0;
        for (; valid < item.drafts.size() && valid < item.drafts_wanted;
             ++valid) {
          const int tok = item.drafts[valid];
          if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size ||
              !walk.AllowsToken(static_cast<sampling::TokenId>(tok))) {
            break;
          }
          walk.Accept(static_cast<sampling::TokenId>(tok));
          if (stop_at_eos && tokenizer_->IsStopToken(tok)) {
            ++valid;
            break;
          }
        }
        item.drafts.resize(valid);
        if (item.drafts.size() < item.drafts_wanted &&
            !(stop_at_eos && !item.drafts.empty() &&
              tokenizer_->IsStopToken(item.drafts.back()))) {
          const auto forced = walk.DraftGrammarTokens(
              item.drafts_wanted - item.drafts.size());
          for (const auto tok : forced) {
            if (tok >= vocab_size) break;
            if (stop_at_eos &&
                tokenizer_->IsStopToken(static_cast<std::int32_t>(tok))) {
              break;
            }
            item.drafts.push_back(static_cast<int>(tok));
          }
        }
      }
      if (any_constrained) {
        batch_tp_synced = false;
      }
    }
    MarkBatchPhase(1);

    std::vector<int> firsts;
    std::vector<std::vector<int>> draft_sets;
    for (const auto& item : items) {
      if (item.skip) continue;
      firsts.push_back(item.first);
      draft_sets.push_back(item.drafts);
    }
    const bool skip_batch_sync =
        batch_tp_synced && draft_items.size() == firsts.size() &&
        !Hy4FileExists("/tmp/hy4-no-step13") &&
        !Hy4FileExists("/tmp/hy4-no-step13-dfly") &&
        (std::getenv("HY4_NO_STEP13") == nullptr ||
         std::strcmp(std::getenv("HY4_NO_STEP13"), "0") == 0) &&
        (std::getenv("HY4_NO_STEP13_DFLY") == nullptr ||
         std::strcmp(std::getenv("HY4_NO_STEP13_DFLY"), "0") == 0);
    if (run_tree_verify) {
      if (!firsts.empty() && !skip_batch_sync) {
        engine_->SyncBatchTrees(firsts, batch_trees);
        std::size_t next = 0;
        for (auto& item : items) {
          if (item.skip) continue;
          if (item.emit_pending && item.first_sel.has_value() &&
              item.first_sel->token !=
                  static_cast<TextRunnerToken>(firsts[next])) {
            const bool stop = item.hy4->stop_at_eos() &&
                              tokenizer_->IsStopToken(firsts[next]);
            item.first_sel->stop = stop;
            item.first_sel->token = static_cast<TextRunnerToken>(firsts[next]);
            item.first_sel->piece =
                stop ? std::string{} : tokenizer_->DecodeTokenCopy(firsts[next]);
          }
          item.first = firsts[next];
          ++next;
        }
      }
      bool any_has_branch = false;
      for (const auto& tr : batch_trees) {
        if (tr.has_branch) {
          any_has_branch = true;
          break;
        }
      }
      if (!any_has_branch) {
        // No session forked: fall straight into the linear PrefillBatchRows
        // path with zero tree-kernel launch overhead.
        std::size_t next = 0;
        for (auto& item : items) {
          if (item.skip) continue;
          const auto& tr = batch_trees[next++];
          item.drafts.clear();
          for (std::size_t u = 1; u < tr.tokens.size(); ++u) {
            item.drafts.push_back(tr.tokens[u]);
          }
        }
        run_tree_verify = false;
      }
    } else if (!firsts.empty() && !skip_batch_sync) {
      const std::uint32_t sync_max_drafts =
          step43_asym ? std::max<std::uint32_t>(width, 7u) : width;
      engine_->SyncBatchSpec(firsts, draft_sets, sync_max_drafts);
      std::size_t next = 0;
      for (auto& item : items) {
        if (item.skip) continue;
        if (item.emit_pending && item.first_sel.has_value() &&
            item.first_sel->token !=
                static_cast<TextRunnerToken>(firsts[next])) {
          const bool stop =
              item.hy4->stop_at_eos() && tokenizer_->IsStopToken(firsts[next]);
          item.first_sel->stop = stop;
          item.first_sel->token = static_cast<TextRunnerToken>(firsts[next]);
          item.first_sel->piece =
              stop ? std::string{} : tokenizer_->DecodeTokenCopy(firsts[next]);
        }
        item.first = firsts[next];
        item.drafts = std::move(draft_sets[next]);
        ++next;
      }
    }
    MarkBatchPhase(2);

    std::vector<Hy4Engine::State*> engine_states;
    std::vector<int> batch_tokens;
    std::vector<std::uint32_t> batch_state;
    std::vector<std::uint32_t> batch_pos;
    std::uint32_t active_count = 0;
    for (auto& item : items) {
      if (item.skip) continue;
      auto& engine_state = item.hy4->engine_state();
      const std::uint32_t sidx = active_count++;
      engine_states.push_back(&engine_state);
      if (run_tree_verify) {
        item.row0 = batch_tokens.size();
        const auto& tr = batch_trees[sidx];
        const std::uint32_t rows = static_cast<std::uint32_t>(tr.tokens.size());
        engine_->PrepareBatchSpecState(engine_state, rows);
        for (std::uint32_t u = 0; u < rows; ++u) {
          batch_tokens.push_back(tr.tokens[u]);
        }
      } else {
        item.row0 = batch_tokens.size();
        const std::uint32_t rows =
            static_cast<std::uint32_t>(1 + item.drafts.size());
        engine_->PrepareBatchSpecState(engine_state, rows);
        for (std::uint32_t r = 0; r < rows; ++r) {
          batch_tokens.push_back(r == 0 ? item.first : item.drafts[r - 1]);
          batch_state.push_back(sidx);
          batch_pos.push_back(static_cast<std::uint32_t>(item.base) + r);
        }
      }
    }

    if (active_count == 0) {
      for (auto& step : steps) {
        step.execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = static_cast<std::uint32_t>(decodes.size()),
        };
      }
      return steps;
    }

    const bool batch_constrained =
        std::any_of(items.begin(), items.end(), [](const BatchSpecItem& item) {
          return item.constrained && !item.skip;
        });
    const bool batch_sampler_verify =
        std::any_of(items.begin(), items.end(), [](const BatchSpecItem& item) {
          return item.sampler_verify && !item.skip;
        });
    const bool need_full_logits = batch_constrained || batch_sampler_verify;
    const bool step34_logits =
        need_full_logits &&
        engine_->SyncRank0Flag(Step34SubsetLogitsEnabled());
    // Rank-0-only constrained verification adds an extra synchronous H2D +
    // USB4 RDMA AllReduce + D2H decision broadcast after CPU mask evaluation,
    // which costs ~4.5 ms/cycle when `!batch_sampler_verify`; keep constrained-
    // only batches parallel across both ranks (with subset rows + pinned D2H
    // and 0 decision-sync RDMA) unless HY4_STEP34_R0_CONSTRAINED_VERIFY=1.
    const bool r0_constrained_opt_in = [] {
      const char* v = std::getenv("HY4_STEP34_R0_CONSTRAINED_VERIFY");
      return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    const bool batch_rank0_verify =
        batch_sampler_verify ||
        (step34_logits && batch_constrained && r0_constrained_opt_in);
    const bool rank0_only_logits =
        batch_rank0_verify && engine_->WorldSize() > 1;
    std::vector<std::uint32_t> logit_rows;
    if (step34_logits && Step34SubsetHeadGemmOptIn()) {
      if (run_tree_verify) {
        std::size_t a = 0;
        for (const auto& item : items) {
          if (item.skip) continue;
          const auto& tr = batch_trees[a++];
          if (!item.sampler_verify) continue;
          const std::uint32_t rows =
              static_cast<std::uint32_t>(tr.tokens.size());
          for (std::uint32_t u = 0u; u < rows; ++u) {
            logit_rows.push_back(
                static_cast<std::uint32_t>(item.row0) + u);
          }
        }
      } else {
        for (const auto& item : items) {
          if (item.skip) continue;
          if (!item.sampler_verify && !item.constrained) continue;
          const std::uint32_t rows =
              1u + static_cast<std::uint32_t>(item.drafts.size());
          for (std::uint32_t d = 0u; d < rows; ++d) {
            logit_rows.push_back(
                static_cast<std::uint32_t>(item.row0) + d);
          }
        }
      }
      std::sort(logit_rows.begin(), logit_rows.end());
      if (!logit_rows.empty() && logit_rows.size() < batch_tokens.size()) {
        engine_->SetNextVerifyLogitRows(logit_rows);
      }
    }
    std::vector<std::int32_t> argmax;
    if (run_tree_verify) {
      engine_->PrefillBatchTreeRows(engine_states, batch_trees, &argmax,
                                    need_full_logits, rank0_only_logits);
    } else {
      engine_->PrefillBatchRows(engine_states, batch_tokens, batch_state,
                                batch_pos, &argmax, need_full_logits, 0,
                                rank0_only_logits);
    }
    if (argmax.size() != batch_tokens.size()) {
      throw std::runtime_error("batched verify returned the wrong row count");
    }
    const std::size_t vocab = engine_->config().vocab_size;
    std::vector<float> batch_logits;
    if (run_tree_verify) {
      std::vector<std::vector<std::uint32_t>> tree_paths(active_count);
      if (!batch_sampler_verify) {
        std::size_t a = 0;
        for (auto& item : items) {
          if (item.skip) continue;
          const auto& tr = batch_trees[a];
          const std::uint32_t m = static_cast<std::uint32_t>(tr.tokens.size());
          auto& path = tree_paths[a];
          path = {0u};
          std::uint32_t cur_u = 0u;
          while (true) {
            const std::int32_t target_tok = argmax[item.row0 + cur_u];
            std::int32_t matched = -1;
            for (std::uint32_t u = cur_u + 1u; u < m; ++u) {
              if (tr.parents[u] == static_cast<std::int32_t>(cur_u) &&
                  tr.tokens[u] == target_tok) {
                matched = static_cast<std::int32_t>(u);
                break;
              }
            }
            if (matched < 0) break;
            cur_u = static_cast<std::uint32_t>(matched);
            path.push_back(cur_u);
          }
          const std::uint32_t acc = static_cast<std::uint32_t>(path.size() - 1u);
          item.accepted = acc;
          item.corrected = argmax[item.row0 + path.back()];
          item.stopped = false;
          item.tree_drafted = tr.max_depth;
          item.drafts.clear();
          for (std::uint32_t d = 1u; d <= acc; ++d) {
            item.drafts.push_back(tr.tokens[path[d]]);
          }
          ++a;
        }
      } else {
        std::vector<Hy4Engine::BatchTreeDecision> decisions(active_count);
        if (is_rank0) {
          std::vector<float> item_logits;
          std::size_t a = 0;
          for (auto& item : items) {
            if (item.skip) continue;
            const auto& tr = batch_trees[a];
            const std::uint32_t m =
                static_cast<std::uint32_t>(tr.tokens.size());
            auto& path = tree_paths[a];
            path = {0u};
            if (!item.sampler_verify) {
              std::uint32_t cur_u = 0u;
              while (true) {
                const std::int32_t target_tok = argmax[item.row0 + cur_u];
                std::int32_t matched = -1;
                for (std::uint32_t u = cur_u + 1u; u < m; ++u) {
                  if (tr.parents[u] == static_cast<std::int32_t>(cur_u) &&
                      tr.tokens[u] == target_tok) {
                    matched = static_cast<std::int32_t>(u);
                    break;
                  }
                }
                if (matched < 0) break;
                cur_u = static_cast<std::uint32_t>(matched);
                path.push_back(cur_u);
              }
              item.accepted = static_cast<std::uint32_t>(path.size() - 1u);
              item.corrected = argmax[item.row0 + path.back()];
              item.stopped = false;
            } else {
              item_logits.resize(static_cast<std::size_t>(m) * vocab);
              engine_->CopyBatchLogitsRange(item.row0, m, item_logits);
              auto& req_sampler = decodes[item.index].sampler.get();
              const auto& cfg = req_sampler.config();
              auto& working = *item.working;
              std::uint32_t cur_u = 0u;
              std::int32_t corr = -1;
              bool stop = false;
              while (true) {
                const std::span<const float> row_logits(
                    item_logits.data() + static_cast<std::size_t>(cur_u) * vocab,
                    vocab);
                const auto tok =
                    static_cast<std::int32_t>(working.Sample(row_logits));
                if (cfg.logprobs.has_value()) {
                  if (auto lp = sampling::CollectLogprobs(row_logits, tok,
                                                          cfg.logprobs)) {
                    item.row_logprobs.push_back(std::move(*lp));
                  }
                }
                if (item.hy4->stop_at_eos() && tokenizer_->IsStopToken(tok)) {
                  corr = tok;
                  stop = true;
                  break;
                }
                std::int32_t matched = -1;
                if (path.size() - 1u < item.drafts_wanted) {
                  for (std::uint32_t u = cur_u + 1u; u < m; ++u) {
                    if (tr.parents[u] == static_cast<std::int32_t>(cur_u) &&
                        tr.tokens[u] == tok) {
                      matched = static_cast<std::int32_t>(u);
                      break;
                    }
                  }
                }
                if (matched < 0) {
                  corr = tok;
                  break;
                }
                working.Accept(static_cast<sampling::TokenId>(tok));
                cur_u = static_cast<std::uint32_t>(matched);
                path.push_back(cur_u);
              }
              item.accepted = static_cast<std::uint32_t>(path.size() - 1u);
              item.corrected = corr;
              item.stopped = stop;
              req_sampler.CopyDrawStateFrom(working);
            }
            decisions[a].accepted = item.accepted;
            decisions[a].corrected = item.corrected;
            decisions[a].stopped = item.stopped;
            for (std::size_t d = 0; d < path.size() && d < 16u; ++d) {
              decisions[a].path_nodes[d] = path[d];
            }
            ++a;
          }
        }
        if (engine_->WorldSize() > 1) {
          engine_->SyncBatchTreeDecisions(decisions);
          if (!is_rank0) {
            std::size_t a = 0;
            for (auto& item : items) {
              if (item.skip) continue;
              const auto& tr = batch_trees[a];
              const std::uint32_t m =
                  static_cast<std::uint32_t>(tr.tokens.size());
              const std::uint32_t acc =
                  std::min<std::uint32_t>(decisions[a].accepted, 15u);
              item.accepted = acc;
              item.corrected = decisions[a].corrected;
              item.stopped = decisions[a].stopped;
              auto& path = tree_paths[a];
              path.resize(acc + 1u, 0u);
              for (std::uint32_t d = 0u; d <= acc; ++d) {
                path[d] = std::min<std::uint32_t>(decisions[a].path_nodes[d],
                                                  m - 1u);
              }
              ++a;
            }
          }
        }
        std::size_t a = 0;
        for (auto& item : items) {
          if (item.skip) continue;
          const auto& tr = batch_trees[a];
          const auto& path = tree_paths[a];
          item.tree_drafted = tr.max_depth;
          item.drafts.clear();
          for (std::uint32_t d = 1u; d < path.size(); ++d) {
            item.drafts.push_back(tr.tokens[path[d]]);
          }
          ++a;
        }
      }
      std::size_t a = 0;
      // Step 29 Track 3: one fused multi-session commit for every accepted
      // tree path (one KV compact + one indexer commit) instead of a serial
      // commit per session. The engine falls back to that loop when the fused
      // shape is not eligible, so the committed state is identical.
      std::vector<Hy4Engine::BatchTreeCommitItem> tree_commits;
      tree_commits.reserve(active_count);
      for (auto& item : items) {
        if (item.skip) continue;
        tree_commits.push_back(Hy4Engine::BatchTreeCommitItem{
            .sidx = static_cast<std::uint32_t>(a),
            .state = &item.hy4->engine_state(),
            .tree = &batch_trees[a],
            .path_nodes = tree_paths[a],
            .row0 = static_cast<std::uint32_t>(item.row0),
            .allow_corpus = !decodes[item.index]
                                 .sampler.get()
                                 .config()
                                 .uses_random_sampling(),
        });
        ++a;
      }
      engine_->CommitBatchTreeStates(tree_commits);
    } else if (batch_constrained && !batch_sampler_verify && !step34_logits) {
      batch_logits.resize(batch_tokens.size() * vocab);
      engine_->CopyBatchLogits(batch_tokens.size(), batch_logits);
    } else if (batch_rank0_verify) {
      if (is_rank0) {
        std::vector<float> item_logits;
        for (auto& item : items) {
          if (item.skip) continue;
          if (!item.sampler_verify) {
            if (item.constrained) {
              const std::size_t item_rows = 1u + item.drafts.size();
              item_logits.resize(item_rows * vocab);
              engine_->CopyBatchLogitsRange(item.row0, item_rows,
                                             item_logits);
              std::vector<int> prefix;
              if (item.emit_pending) prefix.push_back(item.first);
              const auto pick = [&](std::uint32_t row) {
                return item.picker(
                    prefix,
                    std::span<const float>(
                        item_logits.data() +
                            static_cast<std::size_t>(row) * vocab,
                        vocab));
              };
              std::uint32_t acc = 0;
              while (acc < item.drafts.size()) {
                const int masked = pick(acc);
                if (masked != item.drafts[acc]) break;
                prefix.push_back(masked);
                ++acc;
              }
              item.accepted = acc;
              item.corrected = pick(acc);
              item.stopped = false;
            } else {
              std::uint32_t acc = 0;
              while (acc < item.drafts.size() &&
                     argmax[item.row0 + acc] == item.drafts[acc]) {
                ++acc;
              }
              item.accepted = acc;
              item.corrected = argmax[item.row0 + acc];
              item.stopped = false;
            }
            continue;
          }
          const std::size_t item_rows = 1u + item.drafts.size();
          item_logits.resize(item_rows * vocab);
          engine_->CopyBatchLogitsRange(item.row0, item_rows, item_logits);
          auto& req_sampler = decodes[item.index].sampler.get();
          const auto& cfg = req_sampler.config();
          auto& working = *item.working;
          std::uint32_t acc = 0;
          std::int32_t corr = -1;
          bool stop = false;
          while (acc < item.drafts.size()) {
            const std::span<const float> row_logits(
                item_logits.data() + static_cast<std::size_t>(acc) * vocab,
                vocab);
            const auto tok =
                static_cast<std::int32_t>(working.Sample(row_logits));
            if (cfg.logprobs.has_value()) {
              if (auto lp = sampling::CollectLogprobs(row_logits, tok,
                                                      cfg.logprobs)) {
                item.row_logprobs.push_back(std::move(*lp));
              }
            }
            if (item.hy4->stop_at_eos() && tokenizer_->IsStopToken(tok)) {
              corr = tok;
              stop = true;
              break;
            }
            if (tok != item.drafts[acc]) {
              corr = tok;
              break;
            }
            working.Accept(static_cast<sampling::TokenId>(tok));
            ++acc;
          }
          if (!stop && corr < 0) {
            const std::span<const float> row_logits(
                item_logits.data() + static_cast<std::size_t>(acc) * vocab,
                vocab);
            const auto tok =
                static_cast<std::int32_t>(working.Sample(row_logits));
            if (cfg.logprobs.has_value()) {
              if (auto lp = sampling::CollectLogprobs(row_logits, tok,
                                                      cfg.logprobs)) {
                item.row_logprobs.push_back(std::move(*lp));
              }
            }
            corr = tok;
            stop = item.hy4->stop_at_eos() && tokenizer_->IsStopToken(tok);
          }
          item.accepted = acc;
          item.corrected = corr;
          item.stopped = stop;
          req_sampler.CopyDrawStateFrom(working);
        }
      }
      if (engine_->WorldSize() > 1) {
        std::vector<Hy4Engine::BatchVerifyDecision> decisions(active_count);
        if (is_rank0) {
          std::size_t a = 0;
          for (const auto& item : items) {
            if (item.skip) continue;
            decisions[a++] = {item.accepted, item.corrected, item.stopped};
          }
        }
        engine_->SyncBatchVerifyDecisions(decisions);
        if (!is_rank0) {
          std::size_t a = 0;
          for (auto& item : items) {
            if (item.skip) continue;
            item.accepted = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(item.drafts.size()),
                decisions[a].accepted);
            item.corrected = decisions[a].corrected;
            item.stopped = decisions[a].stopped;
            ++a;
          }
        }
      }
    }
    if (batch_rank0_verify && batch_constrained && !batch_sampler_verify) {
      // Both ranks check the replayed decision, so an impossible picker
      // result fails symmetrically after the broadcast rather than
      // stranding rank 1 at the next collective.
      for (const auto& item : items) {
        if (!item.skip && item.corrected < 0) {
          throw std::runtime_error(
              "batch constraint picker returned no token");
        }
      }
    }
    MarkBatchPhase(3);

    for (auto& item : items) {
      if (item.skip) {
        steps[item.index].execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = active_count,
        };
        continue;
      }
      auto& hy4 = *item.hy4;
      auto& engine_state = hy4.engine_state();
      std::uint32_t accepted = 0;
      std::int32_t corrected = -1;
      if (batch_rank0_verify || run_tree_verify) {
        accepted = item.accepted;
        corrected = item.corrected;
        if (corrected < 0) {
          throw std::runtime_error("batch sample verifier returned no token");
        }
      } else {
        std::vector<int> prefix;
        if (item.constrained && item.emit_pending) {
          prefix.push_back(item.first);
        }
        std::vector<float> item_logits;
        if (item.constrained && step34_logits) {
          const std::size_t item_rows = 1u + item.drafts.size();
          item_logits.resize(item_rows * vocab);
          engine_->CopyBatchLogitsRange(item.row0, item_rows, item_logits);
        }
        const auto pick = [&](std::uint32_t local_row) {
          const float* base_ptr =
              step34_logits
                  ? (item_logits.data() +
                     static_cast<std::size_t>(local_row) * vocab)
                  : (batch_logits.data() +
                     static_cast<std::size_t>(item.row0 + local_row) * vocab);
          return item.picker(prefix, std::span<const float>(base_ptr, vocab));
        };
        if (item.constrained) {
          while (accepted < item.drafts.size()) {
            const int masked = pick(accepted);
            if (masked != item.drafts[accepted]) break;
            prefix.push_back(masked);
            ++accepted;
          }
        } else {
          while (accepted < item.drafts.size() &&
                 argmax[item.row0 + accepted] == item.drafts[accepted]) {
            ++accepted;
          }
        }
        corrected = item.constrained ? pick(accepted)
                                     : argmax[item.row0 + accepted];
        if (item.constrained && corrected < 0) {
          throw std::runtime_error("batch constraint picker returned no token");
        }
      }
      if (Hy4FileExists("/tmp/hy4-dfly-accept")) {
        std::fprintf(stderr, "[dfly-accept] drafts=%zu accepted=%u\n",
                     item.drafts.size(), accepted);
      }
      // Step 26 Track 2: streak/cooldown bookkeeping identical to the
      // single-stream path (Rank 0 only, every member, PLD hit or not).
      if (is_rank0 && step26_batch_pld) {
        engine_->NoteBatchPldOutcome(engine_state, batch_pld_hit[item.index],
                                     accepted);
      }
      const std::size_t keep = item.base + 1 + accepted;
      if (!run_tree_verify) {
        engine_->CommitBatchSpecState(
            engine_state, keep, accepted,
            !decodes[item.index]
                 .sampler.get()
                 .config()
                 .uses_random_sampling());
        engine_->SaveBatchSpecRow(
            engine_state, static_cast<std::uint32_t>(item.row0 + accepted));
      }

      auto& step = steps[item.index];
      const auto& cfg = decodes[item.index].sampler.get().config();
      const bool want_lp =
          item.sampler_verify && cfg.logprobs.has_value() && is_rank0;
      if (item.emit_pending && item.first_sel.has_value()) {
        step.selections.push_back(std::move(*item.first_sel));
      }
      bool stopped = false;
      for (std::uint32_t j = 0; j < accepted; ++j) {
        const int tok = item.drafts[j];
        std::optional<sampling::TokenLogprobs> lp;
        if (want_lp && j < item.row_logprobs.size()) {
          lp = std::move(item.row_logprobs[j]);
        }
        if (hy4.stop_at_eos() && tokenizer_->IsStopToken(tok)) {
          stopped = true;
          step.terminal_logprobs = std::move(lp);
          break;
        }
        TextDecodeSelection sel;
        sel.token = static_cast<TextRunnerToken>(tok);
        sel.piece = tokenizer_->DecodeTokenCopy(tok);
        sel.logprobs = std::move(lp);
        step.selections.push_back(std::move(sel));
      }
      if (!stopped) {
        std::optional<sampling::TokenLogprobs> lp;
        if (want_lp && accepted < item.row_logprobs.size()) {
          lp = std::move(item.row_logprobs[accepted]);
        }
        if (item.stopped ||
            (hy4.stop_at_eos() && tokenizer_->IsStopToken(corrected))) {
          stopped = true;
          step.terminal_logprobs = std::move(lp);
        } else {
          TextDecodeSelection sel;
          sel.token = static_cast<TextRunnerToken>(corrected);
          sel.piece = tokenizer_->DecodeTokenCopy(corrected);
          sel.logprobs = std::move(lp);
          step.selections.push_back(std::move(sel));
        }
      }
      step.stop = stopped;
      if (stopped) {
        hy4.set_pending(-1);
      } else {
        hy4.set_pending(corrected);
      }
      hy4.set_logits({});
      // The position counts the tokens in the engine's history. As in the
      // single-stream cycle, the corrected token stays pending until the
      // next cycle feeds it, and a stop token inside the drafts leaves the
      // rest of the committed block out as well. Counting the pending token
      // put the position one row past the history, so every capture of a
      // batch-generated frontier read a token row that does not exist.
      const std::uint32_t consumed = std::min<std::uint32_t>(
          1u + accepted,
          static_cast<std::uint32_t>(step.selections.size()) +
              (item.emit_pending ? 0u : 1u));
      if (item.base + consumed < keep) {
        engine_->ReconcilePosition(engine_state, item.base + consumed);
      }
      hy4.set_position(hy4.position() + consumed);
      hy4.mark_valid();
      const std::uint32_t drafted_count =
          run_tree_verify ? item.tree_drafted
                          : static_cast<std::uint32_t>(item.drafts.size());
      step.draft_rounds = drafted_count == 0 ? 0 : 1;
      step.draft_tokens = drafted_count;
      step.draft_accepted_tokens = accepted;
      if (!stopped) {
        hy4.note_spec_round(item.drafts_wanted, accepted);
      }
      // Step 27: this session's batched acceptance EMA, which the adaptive
      // verify width reads next cycle. The chain length is the real proposal
      // count (a PLD bypass or a DFly2 early stop can differ from the plan);
      // both ranks commit the same block, so both update identically.
      if (use_v96 && drafted_count > 0u) {
        hy4.update_batch_acc_milli(accepted, drafted_count);
        hy4.note_batch_round();
      }
      step.execution_plan = {
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = active_count,
      };
    }

    std::string drain_error;
    if (!engine_->Drain(&drain_error)) {
      throw std::runtime_error("Hy4 batch speculative drain failed: " +
                               drain_error);
    }
    NoteBatchTiming();
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    const auto& hy4 = dynamic_cast<const Hy4TextRunnerState&>(state);
    return hy4.capture_position_override().value_or(hy4.position());
  }

  [[nodiscard]] bool BeginTpOperation(std::uint64_t index,
                                      std::string* error) const override {
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[tp] begin scope %llu\n",
                   static_cast<unsigned long long>(index));
    }
    return engine_->BeginTpOperation(index, error);
  }
  [[nodiscard]] bool EndTpOperation(std::uint64_t index,
                                    std::string* error) const override {
    return engine_->EndTpOperation(index, error);
  }

 private:
  // Step 43 Track 43A: publish the decoded vocabulary pieces, control/stop
  // validity mask and raw BPE encoder to the engine once at load. The engine
  // gates every lookup live on its own Step 43 toggles; the table itself is
  // immutable and built once. Guarded with `requires` so the runner builds
  // both before and after the engine side lands.
  void InitVocabByteTable() {
    if (tokenizer_ == nullptr || engine_ == nullptr) return;
    const std::size_t vocab = tokenizer_->GetVocabSize();
    std::vector<std::string> pieces(vocab);
    std::vector<std::uint8_t> valid_mask(vocab, 1u);
    for (std::size_t id = 0; id < vocab; ++id) {
      pieces[id] =
          tokenizer_->DecodeTokenCopy(static_cast<std::uint32_t>(id));
      if (pieces[id].empty() || pieces[id].size() > 64u ||
          pieces[id].find('\0') != std::string::npos ||
          tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(id))) {
        valid_mask[id] = 0u;
      }
    }
    const auto mask_control = [&](const std::string& ctrl) {
      if (ctrl.empty()) return;
      const auto ids = tokenizer_->Encode(
          ctrl, {.add_bos = false, .add_eos = false,
                 .parse_special_tokens = true});
      for (const auto tok : ids) {
        if (static_cast<std::size_t>(tok) < vocab) valid_mask[tok] = 0u;
      }
    };
    mask_control(dialect_.think_begin);
    mask_control(dialect_.think_end);
    mask_control(dialect_.tools.calls_open);
    mask_control("<|im_start|>");
    mask_control("<|im_end|>");
    mask_control("<|endoftext|>");
    auto* tok = tokenizer_.get();
    auto raw_encode = [tok](std::string_view sv) -> std::vector<int> {
      const auto ids = tok->Encode(
          std::string(sv),
          {.add_bos = false, .add_eos = false, .parse_special_tokens = false});
      return std::vector<int>(ids.begin(), ids.end());
    };
    auto install = [](auto* engine, std::span<const std::string> p,
                      std::span<const std::uint8_t> v,
                      std::function<std::vector<int>(std::string_view)> f) {
      if constexpr (requires {
                      engine->SetVocabPieces(p, v, std::move(f));
                    }) {
        engine->SetVocabPieces(p, v, std::move(f));
      }
    };
    install(engine_.get(), pieces, valid_mask, std::move(raw_encode));
  }

  [[nodiscard]] bool InPassRingSafe(std::size_t end,
                                    std::size_t boundary) const {
    const std::size_t swa_win =
        std::max<std::size_t>(1, engine_->config().sliding_window);
    const std::size_t swa_rows = engine_->SwaRows();
    const std::size_t kpool =
        std::max<std::size_t>(1, engine_->config().indexer_kpool);
    const std::size_t idx_rows = engine_->IndexerRingRows();
    if (swa_rows <= swa_win || (end - boundary) > (swa_rows - swa_win)) {
      return false;
    }
    if (idx_rows <= kpool || (end - boundary) > (idx_rows - kpool)) {
      return false;
    }
    return true;
  }

  std::shared_ptr<Hy4Engine> engine_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  cache::Identity identity_;
  Hy4ChatDialect dialect_;

  // Host time of the phases of a batched decode cycle (RunDecodeBatch),
  // logged every kBatchTimingBatches cycles while /tmp/hy4-batch-timing
  // exists. The two ranks run the same cycle; a phase that is longer on
  // one rank is where the other waits at their next exchange.
  static constexpr std::uint32_t kBatchTimingBatches = 64;
  mutable double batch_phase_ms_[5] = {};
  mutable std::uint32_t batch_timing_batches_{0};
  mutable std::uint32_t batch_probe_tick_{0};
  mutable std::chrono::steady_clock::time_point batch_mark_{};

  // A phase's time per cycle, over the cycles about to be reported.
  [[nodiscard]] static std::string PerCycle(double total_ms) {
    const double per = total_ms / static_cast<double>(kBatchTimingBatches);
    char text[32];
    std::snprintf(text, sizeof(text), "%.3f", per);
    return text;
  }

  // Ends the cycle's timing: adds the last phase and reports when due.
  void NoteBatchTiming() const {
    batch_phase_ms_[4] +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - batch_mark_)
            .count();
    if (++batch_timing_batches_ < kBatchTimingBatches) return;
    batch_timing_batches_ = 0;
    if (Hy4FileExists("/tmp/hy4-batch-timing")) {
      server::Logger::Info(
          "hy4", "event=batch_timing cycles=" +
                     std::to_string(kBatchTimingBatches) +
                     " select_ms=" + PerCycle(batch_phase_ms_[0]) +
                     " draft_ms=" + PerCycle(batch_phase_ms_[1]) +
                     " sync_ms=" + PerCycle(batch_phase_ms_[2]) +
                     " verify_ms=" + PerCycle(batch_phase_ms_[3]) +
                     " commit_ms=" + PerCycle(batch_phase_ms_[4]));
    }
    for (auto& ms : batch_phase_ms_) ms = 0.0;
  }

  // The phase `index` ends now: its time is kept and the next starts.
  void MarkBatchPhase(int index) const {
    const auto now = std::chrono::steady_clock::now();
    batch_phase_ms_[index] +=
        std::chrono::duration<double, std::milli>(now - batch_mark_)
            .count();
    batch_mark_ = now;
  }
};

std::shared_ptr<ext::TextModelRunner> CreateHy4TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const std::uint32_t world = std::max<std::uint32_t>(1, options.tp.world_size);
  const std::uint32_t rank = options.tp.rank;
  std::shared_ptr<qwen38_flash_next::rocm::Communicator> communicator;
  if (world > 1) {
#ifdef GUFO_ENABLE_TP2_RDMA
    std::string tp_error;
    communicator = qwen38_flash_next::rocm::CreateIbrverbsCommunicator(
        qwen38_flash_next::rocm::IbrverbsConfig{
            .rank = rank,
            .world_size = world,
            .bootstrap_host = options.tp.bootstrap_host,
            .bootstrap_port = options.tp.bootstrap_port,
            .device_index = static_cast<int>(options.tp.hip_device),
            .rdma_device = options.tp.rdma_device,
            .rdma_port = options.tp.rdma_port,
            .gid_index = options.tp.gid_index,
        },
        &tp_error);
    if (communicator == nullptr) {
      if (error) *error = "creating the TP2 RDMA communicator: " + tp_error;
      return nullptr;
    }
#else
    if (error) *error = "this build has no TP2 RDMA support";
    return nullptr;
#endif
  }
  auto engine = std::make_shared<Hy4Engine>(
      options.model_path, rank, world, options.max_context, 0, 0, communicator,
      options.vision_model_path, options.vision_max_pixels);
  try {
    engine->Load();
    engine->PrepareVisionForServing();
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return nullptr;
  }
  std::string tokenizer_error;
  auto tokenizer = tokenization::QwenTokenizer::CreateFromGguf(
      *engine->reader_for_tokenizer(), &tokenizer_error);
  if (!tokenizer) {
    if (error) *error = "tokenizer: " + tokenizer_error;
    return nullptr;
  }
  // Step 26 Track 1B: a Q8_0 GPU KV cache writes a different row image, so
  // its checkpoints get their own layout (6) and a distinct numerics id
  // suffix.  Toggling HY4_NO_STEP26_KVQ8 therefore never mixes a Q8 file into
  // an FP16 boot's lookup (or the other way round).
  const bool q8_kv = engine->Q8KvEnabled();
  std::string identity = "hy4-flash;abi=" + std::string(kStateAbi) +
                         ";num=" + std::string(kNumericsId) +
                         (q8_kv ? "-q8kv" : "") +
                         ";layout=" +
                         std::to_string(Hy4CacheAdapter::LayoutVersionFor(
                             *engine)) +
                         ";chunk=" + std::to_string(engine->ChunkTokens()) +
                         ";ctx=" + std::to_string(engine->Context()) +
                         ";layers=" + std::to_string(engine->RunLayers()) +
                         ";model=" + options.model_path;
  RegisterHy4ToolDialects();
  cache::Identity bytes(identity.begin(), identity.end());
  return std::make_shared<Hy4TextRunner>(std::move(engine), std::move(tokenizer),
                                         std::move(bytes));
}

}  // namespace gufo::models::hy4_flash
