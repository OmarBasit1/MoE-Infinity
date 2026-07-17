"""Summarize the chunked / phase-exclusive / plain scheduling matrix.

Reads the vllm-bench-serve result JSONs in results/, joins in mean PCIe H2D
bandwidth from the dmon CSVs, and prints one comparison table. Saturated runs
(duration >> num_prompts/qps) are flagged: their latency numbers reflect queue
blowup, not scheduling behavior. Mirrors exp1's analyze.py.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

METRIC_KEYS = [
    "mean_ttft_ms", "p50_ttft_ms", "p90_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "p50_tpot_ms", "p99_tpot_ms",
    "p99_itl_ms",
    "request_throughput", "output_throughput",
    "completed", "duration",
]

MODES = ("plain", "chunked", "phase_exclusive")


def mean_rxpci(dmon_csv: Path) -> float | None:
    """Mean PCIe H2D throughput (MB/s) over the run from nvidia-smi dmon output."""
    if not dmon_csv.exists():
        return None
    header_cols, vals = None, []
    for line in dmon_csv.read_text().splitlines():
        if line.startswith("#") and "rxpci" in line and header_cols is None:
            header_cols = line.lstrip("#").split()
        elif not line.startswith("#") and header_cols:
            parts = line.split()
            if len(parts) == len(header_cols):
                try:
                    vals.append(float(parts[header_cols.index("rxpci")]))
                except (ValueError, IndexError):
                    pass
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", default="/export3/obasit/ClusterMoE/experiments/exp2_moe_infinity")
    args = parser.parse_args()
    exp = Path(args.exp_dir)

    mode_pattern = "|".join(MODES)
    rows = []
    for path in sorted(exp.glob("results/*.json")):
        data = json.loads(path.read_text())
        m = re.match(rf"({mode_pattern})_(.+)\.json", path.name)
        if not m:
            continue
        mode, tag = m.groups()
        row = {"mode": mode, "tag": tag}
        for key in METRIC_KEYS:
            row[key] = data.get(key)
        if tag.endswith("qps"):
            qps = float(tag[:-3])
            expected = row["completed"] / qps if row.get("completed") else None
            row["saturated"] = row["duration"] / expected > 1.2 if expected else None
        else:
            row["saturated"] = None  # probe: duration has no offered-load baseline
        row["rxpci_MBps"] = mean_rxpci(exp / "monitor" / f"dmon_{mode}_{tag}.csv")
        rows.append(row)

    if not rows:
        print("no results found")
        return

    df = pd.DataFrame(rows).sort_values(["mode", "tag"])
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.1f}")

    probes = df[df.tag == "probe"]
    if not probes.empty:
        print("== Capacity probes (rate=inf, concurrency 16) ==")
        print(probes[["mode", "request_throughput", "output_throughput",
                      "mean_tpot_ms", "completed"]].to_string(index=False))
        print()

    sweep = df[df.tag != "probe"]
    if not sweep.empty:
        print("== QPS sweep ==")
        cols = ["mode", "tag", "saturated",
                "mean_ttft_ms", "p50_ttft_ms", "p99_ttft_ms",
                "mean_tpot_ms", "p99_tpot_ms", "p99_itl_ms",
                "request_throughput", "rxpci_MBps", "completed"]
        print(sweep[[c for c in cols if c in sweep.columns]].to_string(index=False))
        print()
        # The hypothesis test: chunked/phase_exclusive minus plain decode latency
        pivot = sweep[sweep.saturated == False].pivot_table(  # noqa: E712
            index=["tag"], columns="mode",
            values=["mean_tpot_ms", "p99_itl_ms", "mean_ttft_ms"])
        if not pivot.empty and "plain" in set(sweep["mode"]):
            print("== Deltas vs plain continuous batching (unsaturated runs only) ==")
            for metric in ["mean_tpot_ms", "p99_itl_ms", "mean_ttft_ms"]:
                if metric in pivot.columns.get_level_values(0):
                    sub = pivot[metric].dropna()
                    if "plain" in sub.columns:
                        for mode in ("chunked", "phase_exclusive"):
                            if mode not in sub.columns:
                                continue
                            delta = (sub[mode] - sub["plain"]) / sub["plain"] * 100
                            for idx, val in delta.items():
                                print(f"  {metric:15s} {idx}: {mode} is {val:+.1f}% vs plain")


if __name__ == "__main__":
    main()
