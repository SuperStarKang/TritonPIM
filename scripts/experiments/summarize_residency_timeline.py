"""Summary of run_upmem_residency_timeline.sh: one row per measurement, the means over the warm requests.

usage: summarize_residency_timeline.py <model result directory> <measurement> [<measurement> ...]
Reads <directory>/<measurement>/report.json and writes <directory>/summary.csv.
"""

import csv
import json
import statistics
import sys
from pathlib import Path


base = Path(sys.argv[1])
rows = []
for measurement in sys.argv[2:]:
    report = json.loads((base / measurement / "report.json").read_text())
    model_compile = report["compile"]["model_compile"]
    layout = model_compile["memory"]["phases"]["prefill"]
    classes = model_compile["phases"]["prefill"]["kernel_classes"]
    # 요청 0은 cold, 1부터 warm
    warm = report["requests"][1:]

    def warm_mean(value):
        return statistics.mean(value(request) for request in warm)

    rows.append({
        "measurement": measurement,
        "plan": model_compile["phases"]["prefill"]["plan"],
        "slots": layout["slots"],
        "groups": layout["groups"],
        "prefetch": model_compile["prefetch"],
        "weight_upload": model_compile["weight_upload"],
        "weight_bytes_per_dpu_per_layer": sum(kernel_class["kernels_per_layer"]
                                              * kernel_class["selected"]["footprint"]["weight"]
                                              for kernel_class in classes),
        "kernel_classes": len(classes),
        "cold_ttft_s": report["cold_ttft_ms"] / 1000,
        "warm_ttft_mean_s": report["warm_ttft_ms"]["mean"] / 1000,
        "warm_ttft_min_s": report["warm_ttft_ms"]["min"] / 1000,
        "warm_ttft_max_s": report["warm_ttft_ms"]["max"] / 1000,
        "warm_weight_gb": warm_mean(lambda request: request["transfers"]["weight_bytes"]) / 1e9,
        "warm_weight_uploads": warm_mean(lambda request: request["transfers"]["weight_uploads"]),
        "warm_pack_wall_s": warm_mean(lambda request: request["transfers"]["pack_wall_ms"]) / 1000,
        "warm_upload_wall_s": warm_mean(lambda request: request["transfers"]["upload_wall_ms"]) / 1000,
        "warm_background_pack_s": warm_mean(lambda request: request["transfers"]["background_pack_ms"]) / 1000,
        "warm_kernel_s": warm_mean(lambda request: request["breakdown"]["kernel_ms"]) / 1000,
        "warm_cpu_s": warm_mean(lambda request: request["breakdown"]["cpu_ms"]) / 1000,
        "first_token_id": report["requests"][0]["token_id"],
        "same_token_every_request": all(request["token_id"] == report["requests"][0]["token_id"]
                                        for request in report["requests"]),
    })

with open(base / "summary.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({name: f"{value:.3f}" if isinstance(value, float) else value for name, value in row.items()})
print(f"wrote {base / 'summary.csv'}")
