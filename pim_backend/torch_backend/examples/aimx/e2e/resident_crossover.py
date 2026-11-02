"""Reloaded vs resident prefill cost per layer against the repeats R, from a finished run's autotune cache.

compile_model picks, for one request that runs the phase R times, the cheaper of two plans
(model_compile.select_configs):
  reloaded  R * (E + U)   one layer fits one unit with the scratch
  resident  R * E + U     all layers fit one unit with the scratch
This script analyzes layer 0 as compile_model does, reads the measured candidates from --cache
(nothing is measured when the cache is the run's own), and solves both plans apart for every
packing choice and R = 1..--max-repeats. For every R it writes the best choice of each plan:
its time, sum E, sum U and slot bytes, the winner, and the crossover R* = U_res / (E_rel + U_rel - E_res)
of those two choices (resident wins from R* on while the choices stay the same).

  python resident_crossover.py --checkpoint ~/models/Llama-2-7b-hf --seq 256 --fpgas 4 \
      --cache ~/results/prefill/llama2/f4/s256/autotune_cache.json --csv crossover.csv
"""

import argparse
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_common import write_csv
from llama_workloads import KV_MODES, LlamaAimxLayer, load_llama, position_embeddings

import torch

from torch_backend._autotuner import SearchBudget, target_spec
from torch_backend.model_compile import tune_phase


def best_plan(counts, candidates, capacity_bytes, *, layers, repeats, resident_layers, uploads):
    """select_configs for one plan: (time_ms, slot, input, output, {key: candidate}) or None."""
    frontier = [(0, 0, 0, 0.0, {})]
    for key, count in counts.items():
        extended = [(slot + count * (candidate.footprint.weight + candidate.footprint.state),
                     max(largest_input, candidate.footprint.input),
                     max(largest_output, candidate.footprint.output),
                     elapsed + count * (repeats * candidate.execution_ms + uploads * candidate.upload_ms),
                     {**chosen, key: candidate})
                    for slot, largest_input, largest_output, elapsed, chosen in frontier
                    for candidate in candidates[key]]
        extended.sort(key=lambda option: (option[3], option[0]))
        frontier = []
        for option in extended:
            if not any(all(kept[axis] <= option[axis] for axis in range(3)) for kept in frontier):
                frontier.append(option)
    feasible = [option for option in frontier
                if resident_layers * option[0] + option[1] + option[2] <= capacity_bytes]
    return feasible[0] if feasible else None


def packing_counts(tuned):
    """(separated labels, {key: kernels per layer}) for every packing choice, as select_phase."""
    packed_classes = [kernel_class for kernel_class in tuned["classes"] if kernel_class.origin is not None]
    choices = []
    for decision in product((True, False), repeat=len(packed_classes)):
        separated = {kernel_class.key for kernel_class, packed in zip(packed_classes, decision) if not packed}
        counts = {}
        for kernel_class in tuned["classes"]:
            for part in (tuned["members"][kernel_class.key][0] if kernel_class.key in separated
                         else [kernel_class]):
                counts[part.key] = counts.get(part.key, 0) + part.count
        choices.append(([key.label() for key in separated], counts))
    return choices


def main():
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--fpgas", type=int, required=True)
    parser.add_argument("--base-fpga", type=int, default=0)
    parser.add_argument("--cache", required=True, help="the run's autotune_cache.json")
    parser.add_argument("--max-benchmarks", type=int, default=50)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--qk-heads", type=int, default=1)
    parser.add_argument("--pv-heads", type=int, default=1)
    parser.add_argument("--kv", choices=KV_MODES, default="share")
    parser.add_argument("--max-repeats", type=int, default=10)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()

    with torch.no_grad():
        _, model = load_llama(args.checkpoint)
        cosine, sine = position_embeddings(model, args.seq)
        layer = LlamaAimxLayer(model.model.layers[0], cosine, sine,
                               args.qk_heads, args.pv_heads, args.kv).eval()
        hidden = model.config.hidden_size
        del model
        spec = target_spec("aimx", num_units=args.fpgas, base_fpga=args.base_fpga)
        # compile_model의 기본값과 같은 budget. run의 cache면 측정 없이 후보를 읽는다.
        tuned = tune_phase("prefill", (layer,), (torch.zeros(1, args.seq, hidden),), spec, None,
                           cache_path=args.cache,
                           search_budget=SearchBudget(max_generations=10, max_benchmarks=args.max_benchmarks),
                           warmup=1, repeat=3, seed=0, packing=True)
    # prefill만 compile하므로 cache 영역이 없다 (compile_model의 capacity_bytes와 같다).
    capacity_bytes = spec.common_profile.banks_per_unit * spec.common_profile.bank_capacity_limit_bytes
    choices = packing_counts(tuned)

    rows = []
    for repeats in range(1, args.max_repeats + 1):
        plans = {}
        for name, resident_layers, uploads in (("reloaded", 1, repeats), ("resident", args.layers, 1)):
            options = []
            for separated, counts in choices:
                option = best_plan(counts, tuned["candidates"], capacity_bytes, layers=args.layers,
                                   repeats=repeats, resident_layers=resident_layers, uploads=uploads)
                if option is not None:
                    chosen = option[4]
                    options.append({
                        "ms": option[3], "slot_bytes": option[0],
                        "E": sum(count * chosen[key].execution_ms for key, count in counts.items()),
                        "U": sum(count * chosen[key].upload_ms for key, count in counts.items()),
                        "separated": " ".join(separated)})
            plans[name] = min(options, key=lambda option: option["ms"]) if options else None
        reloaded, resident = plans["reloaded"], plans["resident"]
        row = {"R": repeats}
        for name, plan in plans.items():
            for field in ("ms", "E", "U", "slot_bytes", "separated"):
                row[f"{name}_{field}"] = "" if plan is None else plan[field]
        if resident is None:
            row["winner"] = "reloaded"
            row["crossover_R"] = ""
        else:
            # 동점이면 reloaded를 먼저 풀어 그대로 둔다 (select_configs와 같은 순서)
            row["winner"] = "resident" if resident["ms"] < reloaded["ms"] else "reloaded"
            gain = reloaded["E"] + reloaded["U"] - resident["E"]
            row["crossover_R"] = resident["U"] / gain if gain > 0 else "never"
        rows.append(row)
        print(f"R={repeats} reloaded={row['reloaded_ms']} resident={row['resident_ms']} "
              f"winner={row['winner']} R*={row['crossover_R']}", flush=True)
    write_csv(args.csv, rows)
    print(f"csv={args.csv} capacity={capacity_bytes} layers={args.layers}", flush=True)


if __name__ == "__main__":
    main()
