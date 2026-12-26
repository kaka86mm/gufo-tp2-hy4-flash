"""Hy4 TP2 benchmark client, run on the rank 0 host against its HTTP server.

  hy4bench.py prefill NTOK [SEED] [REPEAT]      prompt throughput (TTFT based)
  hy4bench.py decode GEN [PTOK] [STYLE]         one stream, decode tok/s
  hy4bench.py conc SESSIONS GEN [PTOK] [STYLE]  concurrent streams, aggregate
  hy4bench.py text NTOK SEED GEN [STYLE]       one stream, hash of its output

  hy4bench.py needle NTOK DEPTH SEED   a passcode planted DEPTH percent into
                                      a long prompt, sent twice: the second
                                      pass shows the cache hit

Styles: code (default), count, story. Timings come from the streamed chunks:
prefill = prompt tokens / TTFT, decode = (generated - 1) / (end - first chunk).
HY4_THINK=off asks the server not to reason before answering;
HY4_CACHE_PROMPT=off asks it not to reuse a stored prefix (a cold run).
The only address this client ever calls is the local rank 0 server.
"""
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MODEL = os.environ.get("HY4_MODEL", "hy4.1-flash")
WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
         "iota", "kappa"]
STYLE_PROMPTS = {
    "code": ("Write a Python program that parses a CSV file, validates each "
             "row against a schema, and prints a summary table. Explain the "
             "code as you go."),
    "count": ("Count upwards from 1, one number per line, and keep going "
              "without stopping."),
    "story": ("Write a long original story about a lighthouse keeper who "
              "finds a message in a bottle."),
}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """The benchmark never follows a redirect away from the local server."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def endpoint():
    """The one URL this benchmark may call, checked before every request."""
    parts = urllib.parse.urlsplit("http://127.0.0.1:8080/v1/chat/completions")
    allowed = ("http", "127.0.0.1", 8080, "/v1/chat/completions")
    if (parts.scheme, parts.hostname, parts.port, parts.path) != allowed:
        raise SystemExit("refusing an unexpected endpoint")
    return "http://127.0.0.1:8080/v1/chat/completions"


def filler(ntok, seed):
    notes = ntok // 14 + 2
    return " ".join(
        "note %d: " % (seed * 1000 + i)
        + " ".join(WORDS[(i + j) % 10] for j in range(8))
        for i in range(notes)
    )


def prompt_for(style, ptok, seed):
    if not ptok:
        return STYLE_PROMPTS[style]
    return "Background notes:\n" + filler(ptok, seed) + "\n\n" + \
        STYLE_PROMPTS[style]


def stream(request_body):
    """Streams one chat completion.

    Returns a dict with the request start, the first and last chunk times,
    the generated token count, the usage object and the two text parts.
    """
    data = json.dumps(request_body).encode()
    request = urllib.request.Request(
        endpoint(), data=data, headers={"Content-Type": "application/json"})
    result = {"start": time.time(), "first": None, "end": None,
              "generated": 0, "usage": {}, "text": [], "reasoning": []}
    try:
        response = OPENER.open(request, timeout=3600)
    except urllib.error.HTTPError as error:
        print("HTTP %d: %s" % (error.code, error.read().decode()[:600]))
        raise SystemExit(1)
    with response:
        for raw in response:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            if chunk.get("error"):
                print("stream error: %s" % json.dumps(chunk["error"])[:600])
                raise SystemExit(1)
            if chunk.get("usage"):
                result["usage"] = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                think = delta.get("reasoning_content") or ""
                if piece or think:
                    if result["first"] is None:
                        result["first"] = time.time()
                    result["generated"] += 1
                    if piece:
                        result["text"].append(piece)
                    if think:
                        result["reasoning"].append(think)
    result["end"] = time.time()
    result["text"] = "".join(result["text"])
    result["reasoning"] = "".join(result["reasoning"])
    return result


def chat(prompt, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    # HY4_THINK=off asks the server not to reason before answering.
    if os.environ.get("HY4_THINK") == "off":
        body["reasoning_effort"] = "none"
    # HY4_CACHE_PROMPT=off asks the server not to reuse a stored prefix, so
    # the request runs cold even beside checkpoints of its own earlier runs.
    if os.environ.get("HY4_CACHE_PROMPT") == "off":
        body["cache_prompt"] = False
    return stream(body)


def prefill(ntok, seed, repeat):
    for i in range(repeat):
        result = chat("Read the notes.\n" + filler(ntok, seed + i) +
                      "\nReply with the single word OK.", 4)
        tokens = result["usage"].get("prompt_tokens", ntok)
        ttft = result["first"] - result["start"]
        print("prefill seed=%d prompt_tokens=%d ttft=%.3fs prefill=%.1f tok/s"
              % (seed + i, tokens, ttft, tokens / ttft))


def decode(gen, ptok, style):
    result = chat(prompt_for(style, ptok, 5), gen)
    ttft = result["first"] - result["start"]
    rate = (result["generated"] - 1) / (result["end"] - result["first"])
    print("decode style=%s ptok=%d prompt_tokens=%d generated=%d ttft=%.3fs "
          "decode=%.1f tok/s reasoning_chars=%d content_chars=%d" % (
              style, ptok, result["usage"].get("prompt_tokens", 0),
              result["generated"], ttft, rate, len(result["reasoning"]),
              len(result["text"])))


def one_stream(gen, ptok, style, seed, results, index):
    results[index] = chat(prompt_for(style, ptok, seed), gen)


def text(ntok, seed, gen, style):
    """One greedy stream, identified by the hash of everything it generated.

    Two engine paths are the same when this line's hash is, on a prompt the
    cache does not hold (cached_tokens 0), else the second pass skips the
    prefill it was meant to run.
    """
    result = chat(prompt_for(style, ntok, seed), gen)
    whole = result["reasoning"] + result["text"]
    digest = hashlib.sha256(whole.encode("utf-8", "replace")).hexdigest()
    ttft = result["first"] - result["start"]
    print("text style=%s seed=%d ptok=%d prompt_tokens=%d cached_tokens=%d "
          "generated=%d ttft=%.3fs decode=%.1f chars=%d sha256=%s" % (
              style, seed, ntok,
              result["usage"].get("prompt_tokens", 0),
              result["usage"].get("prompt_tokens_details", {}).get(
                  "cached_tokens", 0), result["generated"], ttft,
              (result["generated"] - 1) / (result["end"] - result["first"]),
              len(whole), digest[:16]))
    return digest


def needle(ntok, depth_pct, seed):
    """A passcode planted `depth_pct` into `ntok` filler tokens."""
    code = 100000 + (seed * 7919) % 900000
    notes = ntok // 14 + 2
    lines = ["note %d: %s" % (seed * 1000 + i,
                              " ".join(WORDS[(i + j) % 10] for j in range(8)))
             for i in range(notes)]
    at = min(notes, max(0, notes * depth_pct // 100))
    lines.insert(at, "IMPORTANT: the secret passcode is %d. Remember it." % code)
    prompt = ("Read the notes.\n" + "\n".join(lines) +
              "\n\nQuestion: what was the secret passcode mentioned in the"
              " notes? Reply with only the number.")
    result = chat(prompt, 32)
    found = str(code) in (result["text"] + result["reasoning"])
    print("needle seed=%d depth=%d%% prompt_tokens=%d cached_tokens=%d "
          "ttft=%.3fs %s" % (
              seed, depth_pct, result["usage"].get("prompt_tokens", 0),
              result["usage"].get("prompt_tokens_details", {}).get(
                  "cached_tokens", 0),
              result["first"] - result["start"], "PASS" if found else "FAIL"))


def conc(sessions, gen, ptok, style):
    results = [None] * sessions
    threads = [threading.Thread(target=one_stream,
                                args=(gen, ptok, style, 5 + i, results, i))
               for i in range(sessions)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    generated = sum(r["generated"] for r in results)
    first = min(r["first"] for r in results)
    end = max(r["end"] for r in results)
    per = " ".join("%.1f" % ((r["generated"] - 1) / (r["end"] - r["first"]))
                   for r in results)
    print("conc sessions=%d style=%s ptok=%d gen=%d generated=%d "
          "ttft_max=%.2fs window=%.2fs aggregate=%.1f tok/s per-request=[%s]"
          % (sessions, style, ptok, gen, generated,
             max(r["first"] - r["start"] for r in results), end - first,
             (generated - sessions) / (end - first), per))


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    mode = args[0]

    def arg(index, default, cast=int):
        return cast(args[index]) if len(args) > index else default

    if mode == "prefill":
        prefill(arg(1, 2000), arg(2, 0), arg(3, 1))
    elif mode == "decode":
        decode(arg(1, 256), arg(2, 0), args[3] if len(args) > 3 else "code")
    elif mode == "conc":
        conc(arg(1, 6), arg(2, 256), arg(3, 0),
             args[4] if len(args) > 4 else "count")
    elif mode == "text":
        text(arg(1, 8960), arg(2, 0), arg(3, 64),
             args[4] if len(args) > 4 else "code")
    elif mode == "needle":
        needle(arg(1, 2000), arg(2, 50), arg(3, 1))
        needle(arg(1, 2000), arg(2, 50), arg(3, 1))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
