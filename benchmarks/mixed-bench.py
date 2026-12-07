#!/usr/bin/env python3
"""Mixed prefill/decode fixtures for hy4-flash TP2, run on the rank 0 host.

  mixed-bench.py parallel DECODERS GEN PTOK [SEED] [--json PATH] [--label NAME]
      DECODERS greedy streams (54-token prompt, as hy4bench decode/conc) run
      while one cold PTOK prompt prefills. Both sides are measured over the
      prefill's own window from per-token timestamps; the decoders are
      cancelled when the prefill ends.

  mixed-bench.py short PTOK [SEED] [--json PATH] [--label NAME]
      One cold PTOK prompt prefills; 6 s in, three 54-token requests are sent
      one after another, 1 s apart. Reports each one's TTFT (the arrival
      latency a short request is owed while a long prompt is in flight).

  mixed-bench.py suite LABEL [--json-dir DIR]
      The whole acceptance in one pair of boots: parallel 32K, parallel 128K,
      short 128K, the greedy hash request, decode and conc 6 (the last three
      through hy4bench.py so the numbers are the same code). Writes one JSON.

Every mode prints one line and, with --json/--json-dir, writes a record a
later autonomous loop can use as its reward: build, prompt, seed, both sides'
rates, TTFTs, hash, and how many mixed passes the server logged meanwhile.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import hy4bench as H

LOG = os.environ.get("HY4_R0_LOG", "/tmp/hy4-tp2-r0.log")


def build_id():
    """The build the pair runs: the serving binary, else the launcher's path."""
    try:
        out = subprocess.run(["pgrep", "-af", "gufo serve"], capture_output=True,
                             text=True).stdout.splitlines()
        for line in out:
            parts = line.split()
            if len(parts) > 1 and "/builds/" in parts[1]:
                return os.path.basename(os.path.dirname(parts[1]))
    except Exception:
        pass
    candidates = (
        os.path.join(BENCH_DIR, "..", "ops", "env.sh"),
        os.path.join(BENCH_DIR, "..", "ops", "hy4-tp2.sh"),
        os.path.expanduser("~/hy4-tp2.sh"),
    )
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    for key in ("HY4_BIN_R0=", "BIN_R0="):
                        if key in line and not line.lstrip().startswith("#"):
                            val = line.split(key, 1)[1].strip().strip('"').strip("'")
                            return os.path.basename(os.path.dirname(val)) or "local"
        except OSError:
            continue
    return "local"


def mixed_passes():
    """`event=mixed_pass` lines the server has written so far."""
    try:
        with open(LOG, "r", encoding="utf-8", errors="replace") as f:
            return [line.strip() for line in f if "event=mixed_pass" in line]
    except OSError:
        return []


def cold_prefill_body(ptok, seed):
    return {"model": H.MODEL,
            "messages": [{"role": "user", "content":
                          "Read the notes.\n" + H.filler(ptok, seed) +
                          "\nReply with the single word OK."}],
            "max_tokens": 4, "temperature": 0, "stream": True,
            "cache_prompt": False,
            "stream_options": {"include_usage": True}}


def decoder(index, gen, results, stop):
    prompt = H.prompt_for("code", 0, 5 + index)
    body = {"model": H.MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": gen, "temperature": 0, "stream": True}
    if os.environ.get("HY4_THINK") == "off":
        body["reasoning_effort"] = "none"
    request = urllib.request.Request(
        H.endpoint(), data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    stamps = []
    try:
        response = H.OPENER.open(request, timeout=3600)
        with response:
            for raw in response:
                if stop.is_set():
                    break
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
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if (delta.get("content") or
                            delta.get("reasoning_content")):
                        stamps.append(time.time())
    except Exception as error:  # a cancelled stream closes mid-read
        results[index] = (stamps, repr(error))
        return
    results[index] = (stamps, None)


def run_parallel(decoders, gen, ptok, seed):
    results = [None] * decoders
    stop = threading.Event()
    threads = [threading.Thread(target=decoder, args=(i, gen, results, stop))
               for i in range(decoders)]
    for thread in threads:
        thread.start()
    time.sleep(3.0)
    before = len(mixed_passes())
    start = time.time()
    cold = H.stream(cold_prefill_body(ptok, seed))
    end = time.time()
    stop.set()
    for thread in threads:
        thread.join(timeout=60)
    after = len(mixed_passes())
    tokens = cold["usage"].get("prompt_tokens", 0)
    window = end - start
    rates = [sum(1 for t in stamps if start <= t <= end) / window
             for stamps, _ in results]
    return {
        "mode": "parallel",
        "build": build_id(),
        "decoders": decoders,
        "gen": gen,
        "ptok": ptok,
        "seed": seed,
        "prompt_tokens": tokens,
        "cached_tokens": cold["usage"].get("prompt_tokens_details", {}).get(
            "cached_tokens", 0),
        "prefill_window_s": round(window, 2),
        "prefill_tps": round(tokens / window, 1),
        "decoder_tps_each": [round(r, 2) for r in rates],
        "decoder_tps_total": round(sum(rates), 2),
        "mixed_passes": after - before,
        "mixed_pass_lines": mixed_passes()[-3:],
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_short(ptok, seed):
    prefill = {}
    before = len(mixed_passes())
    worker = threading.Thread(target=lambda: prefill.update(
        body=H.stream(cold_prefill_body(ptok, seed))))
    worker.start()
    time.sleep(6.0)
    ttfts = []
    for i in range(3):
        result = H.stream({
            "model": H.MODEL,
            "messages": [{"role": "user", "content":
                          H.prompt_for("code", 0, 20 + seed % 7 + i)}],
            "max_tokens": 8, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}})
        ttfts.append(round(result["first"] - result["start"], 3))
        time.sleep(1.0)
    worker.join()
    body = prefill["body"]
    tokens = body["usage"].get("prompt_tokens", 0)
    total = body["end"] - body["start"]
    return {
        "mode": "short",
        "build": build_id(),
        "ptok": ptok,
        "seed": seed,
        "prompt_tokens": tokens,
        "cached_tokens": body["usage"].get("prompt_tokens_details", {}).get(
            "cached_tokens", 0),
        "prefill_window_s": round(total, 2),
        "prefill_tps": round(tokens / total, 1),
        "short_ttft_s": ttfts,
        "mixed_passes": len(mixed_passes()) - before,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def bench_line(*args):
    """One hy4bench.py run, returned verbatim."""
    out = subprocess.run([sys.executable, os.path.join(BENCH_DIR, "hy4bench.py"),
                          *args], capture_output=True, text=True,
                         env={**os.environ}, cwd=BENCH_DIR)
    return (out.stdout.strip().splitlines() or [""])[-1]


def run_suite(label):
    record = {"mode": "suite", "build": build_id(),
              "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    record["parallel_32k"] = run_parallel(5, 3000, 32000, 9501)
    record["parallel_128k"] = run_parallel(5, 3000, 128000, 9311)
    record["short_128k"] = run_short(128000, 7601)
    text = bench_line("text", "4096", "11", "64", "code")
    record["hash_line"] = text
    record["hash"] = text.split("sha256=")[-1] if "sha256=" in text else ""
    record["hash_cached_tokens"] = (text.split("cached_tokens=")[1].split()[0]
                                    if "cached_tokens=" in text else "")
    record["decode_line"] = bench_line("decode", "256", "0", "code")
    record["conc_line"] = bench_line("conc", "6", "512", "0", "code")
    return record


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    json_path = None
    json_dir = None
    label = "fixture"
    rest = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--json":
            json_path = args[index + 1]
            index += 2
        elif arg == "--json-dir":
            json_dir = args[index + 1]
            index += 2
        elif arg == "--label":
            label = args[index + 1]
            index += 2
        else:
            rest.append(arg)
            index += 1
    mode = rest[0]
    if mode == "suite":
        label = rest[1] if len(rest) > 1 else label
        record = run_suite(label)
    elif mode == "short":
        ptok = int(rest[1])
        seed = int(rest[2]) if len(rest) > 2 else 7601
        record = run_short(ptok, seed)
    else:
        if mode == "parallel":
            rest = rest[1:]
        decoders = int(rest[0])
        gen = int(rest[1])
        ptok = int(rest[2])
        seed = int(rest[3]) if len(rest) > 3 else 9311
        record = run_parallel(decoders, gen, ptok, seed)
    record["label"] = label
    if mode == "parallel" or mode not in ("suite", "short"):
        print("mixed decoders=%d gen=%d prefill_ptok=%d prompt_tokens=%d "
              "cached=%d prefill_window=%.1fs prefill=%.1f tok/s "
              "decoders_total=%.1f tok/s per_stream=[%s] mixed_passes=%d" % (
                  record["decoders"], record["gen"], record["ptok"],
                  record["prompt_tokens"], record["cached_tokens"],
                  record["prefill_window_s"], record["prefill_tps"],
                  record["decoder_tps_total"],
                  " ".join("%.1f" % r for r in record["decoder_tps_each"]),
                  record["mixed_passes"]))
    elif mode == "short":
        print("mixed short prefill_ptok=%d prompt_tokens=%d cached=%d "
              "prefill=%.1f tok/s ttft=[%s]" % (
                  record["ptok"], record["prompt_tokens"],
                  record["cached_tokens"], record["prefill_tps"],
                  " ".join("%.2fs" % t for t in record["short_ttft_s"])))
    else:
        p32, p128, s = record["parallel_32k"], record["parallel_128k"], record["short_128k"]
        print("suite build=%s\n"
              "  32K  prefill=%.1f tok/s per_stream=[%s] total=%.1f\n"
              "  128K prefill=%.1f tok/s per_stream=[%s] total=%.1f\n"
              "  short 128K ttft=[%s]\n"
              "  hash=%s cached=%s\n  %s\n  %s" % (
                  record["build"], p32["prefill_tps"],
                  " ".join("%.1f" % r for r in p32["decoder_tps_each"]),
                  p32["decoder_tps_total"], p128["prefill_tps"],
                  " ".join("%.1f" % r for r in p128["decoder_tps_each"]),
                  p128["decoder_tps_total"],
                  " ".join("%.2fs" % t for t in s["short_ttft_s"]),
                  record["hash"], record["hash_cached_tokens"],
                  record["decode_line"], record["conc_line"]))
    if json_path is None and json_dir is not None:
        os.makedirs(json_dir, exist_ok=True)
        json_path = os.path.join(json_dir, "%s-%s.json" % (
            label, record["measured_at"].replace(":", "").replace("+", "-")))
    if json_path is not None:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print("json %s" % json_path)


if __name__ == "__main__":
    main()
