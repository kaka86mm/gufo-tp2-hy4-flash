# Hy4-Flash quality checks

There are no benchmark scores on this page, because we have not run any. What
follows is what we actually test, and what it would catch. If you need MMLU,
GPQA or a comparison against llama.cpp for `hy_v4_flash`, that work does not
exist yet and we are not going to guess at numbers.

## Exactness

Two properties, both checked on every acceptance run.

**Speculation does not change the answer.** A greedy request with logprobs (no
speculation) and the same request with MTP drafts produce the same tokens: the
harness runs both and compares the text. We also compare each of them cold
against disk-restored. As of build `b17-fe993e31`, plain and speculative agree
and both agree with their restored counterparts, on prompts of 7,000 and 8,192
tokens (seeds 2000, 2100, 2101).

**A fixed prompt produces a fixed hash.** With `temperature 0`, a 4,350-token
prompt and 64 generated tokens hash to `6f6094b2c58153a6`. That hash has held
across eight builds and two settings of the draft width, and it is the first
thing we check when a kernel changes: a different hash means we moved the model,
not only its speed.

## Retrieval at length

A single passcode sits at 50% depth of a long filler prompt. It is asked back,
then the request repeats so the second run restores from the disk cache:

| Prompt | Cold | Restored |
| --- | --- | --- |
| 115K-class (136,450 tokens) | pass | pass |
| 430K-class (509,950 tokens) | pass | pass |

Earlier builds were also checked at 128K and 511K prompts; all passed. This is a
crude probe, not a long-context benchmark: it says the model can find one exact
string, not that it reasons over a 500K-token document.

## The API surface

49 checks against the running pair, all passing on `b17-fe993e31`:

- 30 text checks: chat with and without thinking, `reasoning.budget_tokens`,
  streaming, `logprobs` and `stop`, prompt-injection resistance, `json_object`
  and a strict `json_schema`, tool calls (none/required/named, streaming,
  multi-turn, parallel), `/v1/completions`, `/v1/responses` (text, tool call,
  function call output, input tokens), `/v1/messages` (thinking, tool use, tool
  result, streaming, count tokens), prefix and disk cache reuse, and error
  handling.
- 19 image checks: PNG/JPEG/BMP/GIF colours, OCR of "HELLO HY4 2026", `detail`
  token counts, two-image positional reference, prefix cache across turns, a
  same-size different image (no stale answer), an image plus a tool call, an
  image plus a strict schema, image streaming, a 2048² image that crosses the
  prefetch chunk boundary, eight images at once, a ninth refused, a 4096-class
  token budget, an image in a system message rejected, `/v1/responses`
  `input_image`, and `/v1/messages` base64 plus `count_tokens`.

## The vision tower

`hy4_vision_check` encodes a fixed 160 x 128 pattern on the GPU and
`check_vit_parity.py` computes the same picture with a numpy/torch reference
built from the sidecar's tensors. On `b17`:

| Measure | Value |
| --- | --- |
| Cosine similarity, all rows | 0.9999856 |
| Cosine, content rows | 0.9999856 |
| Learned newline rows | bit-exact (max diff 0) |
| Non-finite values | 0 |

The reference follows the kernel stage by stage (bf16 rounding at each buffer
boundary), so a cosine that drops below 0.9995 means the two drifted apart.

## Agent loops

Seven scenarios run through real agent harnesses rather than by hand, and are
judged on the files they leave behind:

| Scenario | Judged on |
| --- | --- |
| `pi`, read a CSV and write the anomaly | file content equals `osaka 990` |
| `pi`, read a chart | prints `520` |
| `pi`, transcribe a screenshot and write it | file holds the two error lines |
| `pi`, fix a failing test with bash/read/edit | the test passes afterwards |
| `pi`, continue a session whose history holds the picture | answers `520` |
| `codex`, create and run a small script | `out.txt` equals `55` |
| `codex`, two images in one prompt | prints `520` and `4131` |

All seven pass. They cover the chat-completions path with tools and the
responses path with `apply_patch`, which are the two ways an agent talks to us.

## Not measured

- Public benchmark scores, or any comparison with another engine.
- Human evaluation of answer quality. The only qualitative look was the
  tool-calling and image scenarios above, plus reading the outputs while
  debugging.
- Sampling behaviour beyond `temperature 0`; we do not check distributional
  equivalence between plain and speculative decoding for `temperature > 0`.
- Multi-turn image conversations longer than two turns, or images beyond eight
  per request.
