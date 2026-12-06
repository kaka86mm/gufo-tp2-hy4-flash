#!/usr/bin/env python3
"""Fixed hy4-flash TP2 baseline: the same requests, parsed into one row.

Every optimisation is compared with `baseline.py --tag before` and again with
`--tag after`, so the numbers come from the same client, the same prompt
styles and the same warm/cold discipline.

  decode  512 code    one stream, 512 greedy tokens from a 54-token prompt
  decode  512 story   the same on the slower style
  conc    6 x 512     six sessions, aggregate tokens per second
  prefill 32K cold    a seed the cache has not seen, so nothing is restored
  text    4350 greedy 64 tokens, whose sha256 shows any numeric drift

Run it on rank 0's host. Writes results/baseline-<tag>.log and prints a table.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

WORK = os.environ.get("HY4_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
CLIENT = os.path.join(WORK, "hy4bench.py")


def run(arguments, env_extra=None, timeout=1200):
    env = dict(os.environ)
    env["HY4_THINK"] = "off"
    if env_extra:
        env.update(env_extra)
    started = time.time()
    proc = subprocess.run([sys.executable, CLIENT] + arguments, cwd=WORK,
                          capture_output=True, text=True, timeout=timeout, env=env)
    return proc.stdout + proc.stderr, time.time() - started


def field(text, name, cast=float):
    match = re.search(rf"\b{name}=([-0-9.]+)", text)
    return cast(match.group(1)) if match else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="run")
    parser.add_argument("--skip-slow", action="store_true")
    parser.add_argument("--conc", default="6",
                        help="comma-separated session counts for the "
                             "concurrency row (cannot exceed --sessions)")
    args = parser.parse_args()

    rows = []
    log = []

    def record(name, value, unit, detail=""):
        rows.append((name, value, unit, detail))
        print(f"  {name:<26} {value:>10} {unit}  {detail}", flush=True)

    out, _ = run(["decode", "512", "0", "code"])
    log.append(out)
    record("decode code", field(out, "decode") or 0.0, "tok/s", out.strip()[-60:])

    out, _ = run(["decode", "512", "0", "story"])
    log.append(out)
    record("decode story", field(out, "decode") or 0.0, "tok/s")

    for sessions in args.conc.split(","):
        out, _ = run(["conc", sessions.strip(), "512", "0", "code"])
        log.append(out)
        per = re.search(r"per-request=\[([^\]]+)\]", out)
        record(f"conc {sessions.strip()}", field(out, "aggregate") or 0.0,
               "tok/s", f"per-request=[{per.group(1) if per else '?'}]")

    # A seed the cache has not seen keeps the prefill cold on every run.
    seed = int(time.time()) % 900 + 100
    out, _ = run(["prefill", "32000", str(seed), "1"])
    log.append(out)
    record("prefill 32K cold", field(out, "prefill") or 0.0, "tok/s",
           f"seed={seed}")

    out, _ = run(["text", "4096", "11", "64", "code"])
    log.append(out)
    digest = re.search(r"sha256=([0-9a-f]+)", out)
    record("greedy text sha256", 0.0, "", digest.group(1) if digest else "missing")

    binaries = {}
    hosts_spec = os.environ.get("HY4_HOSTS", "")
    for item in [s.strip() for s in hosts_spec.split(",") if s.strip()]:
        if ":" in item:
            host, path = item.split(":", 1)
            try:
                listed = subprocess.run(["ssh", host, f"ls -t {path} | head -1"],
                                        capture_output=True, text=True, timeout=30)
                binaries[host] = listed.stdout.strip()
            except Exception as exception:  # noqa: BLE001 - reported, not raised
                binaries[host] = f"? ({exception})"

    results_dir = os.path.join(WORK, "results")
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"baseline-{args.tag}.log")
    with open(path, "w") as handle:
        handle.write(f"tag={args.tag} time={time.strftime('%F %T')}\n")
        handle.write(f"binaries={json.dumps(binaries)}\n")
        for name, value, unit, detail in rows:
            handle.write(f"{name}\t{value}\t{unit}\t{detail}\n")
        handle.write("\n--- raw ---\n")
        handle.write("\n".join(log))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
