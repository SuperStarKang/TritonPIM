"""Summary of run_upmem_decode_rules.sh: one row per model × DPU count × decode rule.

usage: summarize_decode_rules.py <results directory>
Reads <directory>/<model>/d<N>/s<prompt>_n<new>/<rule>/report.json and writes <directory>/summary.csv.
Decode step times are the mean of the executed steps after the first (benchmark_model_llama_generate's
decode_step_breakdown), in milliseconds. step_other_ms holds the time no timer covers (with the rest of the
invoke and program loads), so the step parts add up to step_ms. same_tokens_as_optimal compares the generated token IDs
with the optimal rule of the same model, DPU count and lengths.
"""

import csv
import json
import sys
from pathlib import Path

RULES = ("optimal", "fastest", "smallest", "load_inclusive")
# step 하나의 시간 항목: decode_step_breakdown에서
PARTS = {
    "pim": ("kernel_ms",),
    "h2d_weight": ("weight_upload_ms",),
    "h2d_activation": ("h2d_ms",),
    "d2h_output": ("d2h_ms",),
    "cpu_reduction": ("reduction_ms",),
    "cpu_layout": ("host_layout_ms",),
    "cpu_other_ops": ("cpu_ms",),
    "kv_push": ("kv_push_ms",),
    "other": ("other_ms", "invoke_outside_native_ms", "program_load_ms"),
}

results = Path(sys.argv[1])
paths = sorted(results.glob("*/d*/s*_n*/*/report.json"),
               key=lambda path: (path.parts[-5], -int(path.parts[-4][1:]), path.parts[-3], RULES.index(path.parts[-2])))
reports = {(path.parts[-5], path.parts[-4], path.parts[-3], path.parts[-2]): json.loads(path.read_text())
           for path in paths}
rows = []
for (model, units, lengths, rule), report in reports.items():
    decode = report["compile"]["phases"]["decode"]
    layout = report["compile"]["memory"]["phases"]["decode"]
    breakdown = report["decode_step_breakdown"]
    optimal = reports.get((model, units, lengths, "optimal"))
    rows.append({
        "model": model, "units": report["units"], "prompt_tokens": report["prompt_tokens"],
        "new_tokens": report["max_new_tokens"], "run_steps": report["run_steps"], "decode_rule": rule,
        "decode_plan": decode["plan"], "decode_slots": layout["slots"], "decode_groups": layout["groups"],
        "decode_mram_bytes_per_dpu": layout["bytes"],
        "decode_weight_bytes_per_dpu_per_layer": sum(kernel_class["kernels_per_layer"]
                                                     * kernel_class["selected"]["footprint"]["weight"]
                                                     for kernel_class in decode["kernel_classes"]),
        "decode_single_kernel_ms_per_layer": round(sum(kernel_class["kernels_per_layer"]
                                                       * kernel_class["selected"]["execution_ms"]
                                                       for kernel_class in decode["kernel_classes"]), 3),
        "decode_tuning_s": round(decode["tuning_ms"] / 1000, 1),
        "device_kv_bytes": report["device_kv_bytes"],
        "first_token_ms": round(report["first_token_ms"], 1),
        "first_step_ms": round(report["first_step_ms"], 1),
        "step_ms": round(breakdown["step_ms"], 1),
        "step_ms_median": round(report["step_ms_median_after_first"], 1),
        **{f"step_{part}_ms": round(sum(breakdown[name] for name in names), 1) for part, names in PARTS.items()},
        "weight_pushes": report["transfers"]["weight_pushes"],
        "same_tokens_as_optimal": "" if optimal is None else report["token_ids"] == optimal["token_ids"],
        "first_token_ids": " ".join(str(token) for token in report["token_ids"][:8]),
    })

if rows:
    with open(results / "summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print((results / "summary.csv").read_text())
