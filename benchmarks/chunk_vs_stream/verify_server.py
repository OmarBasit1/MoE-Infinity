"""Correctness gates for exp2, run against a live api_server_v2 instance.

1. Greedy equivalence: same prompt, temperature=0, against each running
   server config must produce identical completions (chunking / phase
   exclusivity must not change results).
2. ignore_eos: max_tokens=32, ignore_eos=true must return exactly 32
   completion tokens.

Usage: python verify_server.py <mode-label> [--port 8000] [--host 127.0.0.1]
Run once per server config (plain / chunked / phase_exclusive), then compare
the printed completions by hand (or pipe through `diff`) across the three
invocations.
"""

import argparse
import json
import urllib.request

MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
PROMPT = (
    "Write a short Python function that returns the nth Fibonacci number "
    "using memoization. Explain briefly how it works."
)


def post(host: str, port: int, path: str, body: dict) -> dict:
    url = f"http://{host}:{port}{path}"
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    greedy = post(
        args.host,
        args.port,
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": PROMPT,
            "max_tokens": 64,
            "temperature": 0,
        },
    )
    text = greedy["choices"][0]["text"]
    print(f"[{args.label}] greedy completion ({len(text)} chars):")
    print(text)
    print()

    ignore_eos = post(
        args.host,
        args.port,
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": PROMPT,
            "max_tokens": 32,
            "temperature": 0,
            "ignore_eos": True,
        },
    )
    usage = ignore_eos["usage"]
    completion_tokens = usage["completion_tokens"]
    status = "OK" if completion_tokens == 32 else "FAIL"
    print(
        f"[{args.label}] ignore_eos check: completion_tokens={completion_tokens} "
        f"(expected 32) -> {status}"
    )


if __name__ == "__main__":
    main()
