"""Summary of run_upmem_config_rules.sh: one row per model × DPU count × config rule.

usage: summarize_config_rules.py <results directory>
Reads <directory>/<model>/d<N>/s1024/<rule>/report.json and writes <directory>/summary.csv.
Times are the means of the warm requests (request 1 on), in seconds. The eight time parts leave
out the time no timer covers (Python between calls), so they add up to a little less than the TTFT.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

RULES = ("optimal", "fastest", "smallest", "load_inclusive", "fully")
# 시간 항목: 요청 하나의 breakdown, transfers에서
PARTS = {
    "pim": lambda breakdown, transfers: breakdown["kernel_ms"],
    "h2d_weight": lambda breakdown, transfers: transfers["upload_wall_ms"],
    "h2d_activation": lambda breakdown, transfers: breakdown["h2d_ms"],
    "d2h_output": lambda breakdown, transfers: breakdown["d2h_ms"],
    "cpu_reduction": lambda breakdown, transfers: breakdown["reduction_ms"],
    "cpu_layout": lambda breakdown, transfers: breakdown["host_layout_ms"],
    "cpu_data_packing": lambda breakdown, transfers: transfers["pack_wall_ms"],
    "cpu_other_ops": lambda breakdown, transfers: breakdown["cpu_ms"],
}

results = Path(sys.argv[1])
rows = []
for path in sorted(results.glob("*/d*/s*/*/report.json"),
                   key=lambda path: (path.parts[-5], -int(path.parts[-4][1:]), RULES.index(path.parts[-2]))):
    report = json.loads(path.read_text())
    model_compile = report["compile"]["model_compile"]
    prefill = model_compile["phases"]["prefill"]
    layout = model_compile["memory"]["phases"]["prefill"]
    warm = report["requests"][1:]

    def warm_mean(value):
        return statistics.mean(value(request) for request in warm)

    rows.append({
        "model": path.parts[-5], "units": report["units"], "rule": path.parts[-2],
        "plan": prefill["plan"], "slots": layout["slots"], "groups": layout["groups"],
        "mram_bytes_per_dpu": layout["bytes"],
        "weight_bytes_per_dpu_per_layer": sum(kernel_class["kernels_per_layer"] * kernel_class["selected"]["footprint"]["weight"]
                                              for kernel_class in prefill["kernel_classes"]),
        "single_kernel_ms_per_layer": round(sum(kernel_class["kernels_per_layer"] * kernel_class["selected"]["execution_ms"]
                                                for kernel_class in prefill["kernel_classes"]), 3),
        "tuning_s": round(prefill["tuning_ms"] / 1000, 1),
        "cold_ttft_s": round(report["cold_ttft_ms"] / 1000, 3),
        "warm_ttft_mean_s": round(report["warm_ttft_ms"]["mean"] / 1000, 3),
        "warm_ttft_min_s": round(report["warm_ttft_ms"]["min"] / 1000, 3),
        "warm_ttft_max_s": round(report["warm_ttft_ms"]["max"] / 1000, 3),
        **{f"warm_{part}_s": round(warm_mean(lambda request: value(request["breakdown"], request["transfers"])) / 1000, 3)
           for part, value in PARTS.items()},
        "warm_cpu_data_packing_background_overlapped_s": round(
            warm_mean(lambda request: request["transfers"]["background_pack_ms"]) / 1000, 3),
        "warm_weight_gb": round(warm_mean(lambda request: request["transfers"]["weight_bytes"]) / 1e9, 3),
        "first_token_id": report["requests"][0]["token_id"],
        "same_token_every_request": all(request["token_id"] == report["requests"][0]["token_id"]
                                        for request in report["requests"]),
    })

if rows:
    with open(results / "summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print((results / "summary.csv").read_text())
