"""Llama-family greedy decode on AiMX with the key/value cache resident: tokens and step time.

The Hugging Face model prefills the prompt on the CPU; its keys after RoPE and its values
fill the host caches, which are then written to the FPGAs once. Every decode step runs the
first --layers decoder layers (llama_decode.LlamaAimxDecodeLayer) on AiMX while the cache
stays there; new positions go to the FPGAs tail at a time. The same layers on the CPU give
the reference tokens. The final norm and lm_head run on the CPU in FP32.

Two AiMX runs: free (its own argmax feeds the next step) and teacher-forced (the CPU tokens
feed every step). With few layers the logits are nearly flat, so one small difference flips
the argmax and a free run diverges for good; the forced run compares every step on the same
inputs: argmax agreement and the relative L2 of the logits.

--steps N runs only the first N decode steps (CPU reference, free and teacher-forced runs) while
the cache capacity and the compiled repeats still follow --new-tokens, for a quick look at the
same compiled session.

--no-concat never concatenates weights (FX packing rule 2): GEMMs sharing their input, q/k/v
and gate/up, stay separate GEMMs. When the weights do not fit one unit every step uploads them
again, and concatenated weights would be rebuilt with torch.cat at every upload.

--keep-packed packs every weight group before the first step and keeps its host image
(PIMSession.prepack; prepack_ms and prepack_host_bytes are printed), so every step only uploads
them: no pack, no pack wait and no torch.cat per step. The host then holds all the decode weights
in AiMX layout besides the checkpoint; with one weight group the image is given back once uploaded.

--variant turns residency and FX packing on or off (experiment_common.VARIANTS). Without
residency (base, P) every layer uploads its weights at every step and the cache stays on the
host, sent with the GEMMs that read it.

--rule picks the config selection (experiment_common.RULES): optimal (default), or only the
fastest (E), the smallest (weight + state bytes) or the smallest E + U measured config of every kernel class.

Every step of the free run is split as a UPMEM benchmark_model_llama_generate.py step into
<report-dir>/step_breakdown.csv: one row per step and mean_after_first (the first step also
sends the prompt cache and checks the cache layout once), step_ms in PIM-LLM's items h2d
(weight pack + push, runs waiting for a background pack, desc_h2d, h2d, h2d_const), pim (invoke), d2h and
cpu (the rest, the cache push included as on UPMEM), their shares, then every breakdown item as detail_* (they add up to
step_ms), then the parts of detail_weight_upload_ms outside that sum: weight_concat_ms (torch.cat),
weight_pack_ms (packing or waiting for a background pack), weight_push_ms (uploading) and
entry_pack_ms, entry_upload_ms (the upload of a single weight group, the setup that the config
selection leaves out), then the paper's parts as part_* (experiment_common.time_parts, the same
names as UPMEM's; they add up to step_ms). gemm.csv (weight GEMVs) and attention.csv (QK and PV on the resident cache) have
one row per PIM kernel, summed over the layers and averaged over the steps after the first, with
partition_wall_ms, the kernel call with the Python around the stub (PartitionTimer, the range of
compile_model's E, as UPMEM's partition wall). step_breakdown.csv also has pim_partition_ms and
cpu_partition_ms, the PIM and CPU partitions of the decode layers.
compile_report.json is compile_model's report: the selected configs and the estimated request time.

  python benchmark_decode.py --checkpoint ~/models/Llama-2-7b-hf --prompt-file ../../upmem/e2e/prompt.txt \
      --prompt-tokens 1024 --new-tokens 33 --layers 4 --report-dir decode_report
"""

import argparse
import copy
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_common import (
    RULES, SLOTS, VARIANTS, PartitionTimer, add_device_arguments, slot_totals, time_parts, kernel_records,
    kernel_rows, write_csv,
)
from llama_decode import (
    LlamaAimxDecodeLayer, decode_inputs, decode_kv_inputs, flush_tokens, generate, prefill_caches,
)
from llama_workloads import load_llama

import torch
from triton.backends.pim.residency import KEY, VALUE

from torch_backend import compile_model
from torch_backend._autotuner import DEFAULT_CACHE_PATH


def run_layers(layers, *inputs):
    for layer in layers:
        inputs = layer(*inputs)
    return inputs


def main():
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_device_arguments(parser, DEFAULT_CACHE_PATH)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--new-tokens", type=int, default=33, help="generated tokens, the prefill's included")
    parser.add_argument("--steps", type=int, default=0,
                        help="decode steps to run (0: all, --new-tokens - 1); the cache capacity and the "
                             "compiled repeats still follow --new-tokens")
    parser.add_argument("--no-concat", action="store_true",
                        help="never concatenate weights (FX packing rule 2); with more weight groups than "
                             "one every step would rebuild them with torch.cat")
    parser.add_argument("--keep-packed", action="store_true",
                        help="pack every weight group before the first step and keep it; steps only upload")
    parser.add_argument("--layers", type=int, default=0, help="first decoder layers to run (0: all)")
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="all",
                        help="base | S (weights and key/value cache resident) | P (FX packing) | all")
    parser.add_argument("--rule", choices=RULES, default="optimal",
                        help="config selection: optimal | fastest | smallest | load_inclusive (per kernel class)")
    parser.add_argument("--no-prefetch", action="store_true",
                        help="pack every weight group when it is entered, not while the previous group computes")
    args = parser.parse_args()
    if args.new_tokens < 3:
        parser.error("--new-tokens must include at least two decode steps: the first is reported apart")
    if args.steps and not 2 <= args.steps < args.new_tokens:
        parser.error("--steps must be at least 2 (the first is reported apart) and below --new-tokens")
    # 실제로 생성하는 token 수 (prefill의 token 포함). cache capacity와 compile은 --new-tokens를 따른다.
    run_tokens = args.steps + 1 if args.steps else args.new_tokens
    args.report_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_llama(args.checkpoint)
    if args.layers:
        model.model.layers = model.model.layers[:args.layers]
        model.config.num_hidden_layers = args.layers
    input_ids = tokenizer(args.prompt_file.read_text(), return_tensors="pt", truncation=True,
                          max_length=args.prompt_tokens)["input_ids"]
    if input_ids.shape[1] != args.prompt_tokens:
        parser.error(f"the prompt has {input_ids.shape[1]} tokens; --prompt-tokens is {args.prompt_tokens}")
    # stationary가 아니면 cache는 host에 남고, decode layer가 매 step 그 cache를 operand로 보낸다.
    stationary, packing = VARIANTS[args.variant]
    capacity = args.prompt_tokens + args.new_tokens
    tail = 16
    if stationary:
        tail = flush_tokens(model.config, args.fpgas)
        capacity = math.ceil(capacity / tail) * tail
    norm = copy.deepcopy(model.model.norm).float()
    lm_head = copy.deepcopy(model.lm_head).float()

    def head(hidden):
        return lm_head(norm(hidden))

    with torch.no_grad():
        token, caches = prefill_caches(model, input_ids, capacity)
        layers = [LlamaAimxDecodeLayer(layer, index, tail).eval()
                  for index, layer in enumerate(model.model.layers)]
        # CPU 기준: 같은 layer를 eager로 돌린다. store는 할 일이 없다.
        reference_tokens, reference_logits, reference_ms = generate(
            model, token, copy.deepcopy(caches), args.prompt_tokens, run_tokens, tail,
            lambda *inputs: run_layers(layers, *inputs), lambda *store: None, head)
        example = decode_inputs(model, model.model.embed_tokens(token.reshape(1, 1)).float(),
                                args.prompt_tokens, args.prompt_tokens, caches, tail)
    print(f"layers={len(layers)} capacity={capacity} tail={tail} cpu tokens={reference_tokens} "
          f"cpu step ms median={statistics.median(reference_ms):.1f}", flush=True)

    compiled = compile_model(
        {"decode": (layers, example)}, target="aimx", units=args.fpgas,
        kv_inputs={"decode": decode_kv_inputs} if stationary else None,
        repeats={"decode": args.new_tokens - 1},
        runtime_options={"base_fpga": args.base_fpga},
        cache_path=args.cache, max_benchmarks=args.max_benchmarks,
        stationary=stationary, packing=packing, concat=not args.no_concat, keep_packed=args.keep_packed,
        prefetch=not args.no_prefetch,
        fastest_only=args.rule == "fastest", smallest_only=args.rule == "smallest",
        load_inclusive_only=args.rule == "load_inclusive",
    )
    (args.report_dir / "compile_report.json").write_text(json.dumps(compiled.report, indent=2) + "\n",
                                                          encoding="utf-8")
    memory = compiled.session.memory
    print(f"kv_bytes_per_fpga={memory.kv_bytes} bytes_per_fpga={memory.bytes_per_unit} "
          f"capacity={memory.capacity_bytes}", flush=True)
    for kernel in compiled.session.plans["decode"][0].kernels:
        print(f"  kernel {kernel.name} mnk={tuple(kernel.shape)} x{kernel.instance_count} kv={kernel.kv} "
              f"p_b={kernel.p_b} rounds={kernel.batch_rounds} config={kernel.config.key()}", flush=True)

    with compiled.session as session:
        if args.keep_packed:
            session.prepack()
            print(f"prepack_ms={session.totals['prepack_ms']:.1f} "
                  f"prepack_host_bytes={session.totals['prepack_host_bytes']}", flush=True)
        if stationary:
            for layer, (key_cache, value_cache) in enumerate(caches):
                session.write_kv(layer, KEY, key_cache, 0, args.prompt_tokens)
                session.write_kv(layer, VALUE, value_cache, 0, args.prompt_tokens)

        def store(layer, cache, start, stop):
            if stationary:
                session.write_kv(layer, KEY, cache[0], start, stop)
                session.write_kv(layer, VALUE, cache[1], start, stop)

        kernels = kernel_records(session.plans["decode"][0])
        step_layers_ms = []
        step_counters = []

        def counters():
            # Python dict만 읽으므로 step 시간에 native 호출을 더하지 않는다.
            return session.stats(native=False)

        timer = PartitionTimer(session.plans["decode"])

        def run_decode(*inputs):
            timer.reset()
            before = counters()
            start = time.perf_counter_ns()
            outputs = session.run_model("decode", *inputs)
            step_layers_ms.append((time.perf_counter_ns() - start) / 1e6)
            after = counters()
            # kv_push_ms: 이전 step 끝에 store한 위치를 이 step의 첫 cache kernel 앞에서 보낸 시간
            step_counters.append({
                **{name: after[name] - before[name]
                   for name in ("pack_wall_ms", "upload_wall_ms", "pack_wait_ms", "kv_push_ms", "run_wall_ms",
                                "concat_ms", "entry_pack_ms", "entry_upload_ms")},
                "breakdown": {key: {field: value - before["breakdown"][key][field]
                                    for field, value in record.items() if field != "jobs"}
                              for key, record in after["breakdown"].items()},
                **timer.record(),
            })
            return outputs

        prompt_caches = copy.deepcopy(caches)
        with torch.no_grad():
            tokens, _, step_ms = generate(
                model, token, caches, args.prompt_tokens, run_tokens, tail, run_decode, store, head)
        totals = session.stats(native=False)
        # 같은 session으로 처음부터 다시: prompt 위치만 다시 보내고 CPU 토큰을 입력으로 쓴다.
        if stationary:
            for layer, (key_cache, value_cache) in enumerate(prompt_caches):
                session.write_kv(layer, KEY, key_cache, 0, capacity)
                session.write_kv(layer, VALUE, value_cache, 0, capacity)
        with torch.no_grad():
            forced_tokens, forced_logits, _ = generate(
                model, token, prompt_caches, args.prompt_tokens, run_tokens, tail,
                lambda *inputs: session.run_model("decode", *inputs), store, head, forced=reference_tokens)

    matches = [left == right for left, right in zip(tokens, reference_tokens)]
    print(f"aimx tokens={tokens}", flush=True)
    print(f"free: match={sum(matches)}/{len(matches)} first_mismatch="
          f"{matches.index(False) if False in matches else None}", flush=True)
    forced_matches = [left == right for left, right in zip(forced_tokens, reference_tokens)]
    errors = [((got - reference).norm() / reference.norm()).item()
              for got, reference in zip(forced_logits, reference_logits)]
    print(f"forced: argmax match={sum(forced_matches)}/{len(forced_matches)} logits rel_l2 "
          f"median={statistics.median(errors):.4%} max={max(errors):.4%}", flush=True)
    print(f"aimx text: {tokenizer.decode(tokens)!r}", flush=True)
    print(f"cpu  text: {tokenizer.decode(reference_tokens)!r}", flush=True)
    # 첫 step은 cache 전체 전송과 배치 대조를 포함한다.
    print(f"aimx step ms: first={step_ms[0]:.1f} median_after={statistics.median(step_ms[1:] or step_ms):.1f} "
          f"kv_bytes={totals['kv_bytes']} kv_push_ms={totals['kv_push_ms']:.1f}", flush=True)

    rows = []
    for index, (ms, layers_ms, counter) in enumerate(zip(step_ms, step_layers_ms, step_counters, strict=True)):
        run = slot_totals(list(counter["breakdown"].values()))
        # 더하면 step_ms다. cpu_outside_layers는 embedding, host cache 쓰기와 store, norm/lm_head/argmax.
        detail = {
            "cpu_outside_layers_ms": ms - layers_ms,
            "weight_upload_ms": counter["pack_wall_ms"] + counter["upload_wall_ms"],
            # run이 같은 .so를 쓰는 background pack 호출을 기다린 시간
            "pack_wait_ms": counter["pack_wait_ms"],
            "kv_push_ms": counter["kv_push_ms"],
            **{f"run_{name}_ms": run[name] for name in SLOTS},
            "run_other_ms": run["other"],
        }
        detail["cpu_layers_ms"] = (layers_ms - detail["weight_upload_ms"] - detail["pack_wait_ms"]
                                   - detail["kv_push_ms"] - counter["run_wall_ms"])
        items = {"h2d_ms": (detail["weight_upload_ms"] + detail["pack_wait_ms"] + run["desc_h2d"] + run["h2d"]
                            + run["h2d_const"]),
                 "pim_ms": run["invoke"], "d2h_ms": run["d2h"]}
        items["cpu_ms"] = ms - sum(items.values())
        items.update({name.replace("_ms", "_pct"): 100 * value / ms for name, value in list(items.items())})
        rows.append({"step": index, "position": args.prompt_tokens + index, "step_ms": ms, "layers_ms": layers_ms,
                     **items, **{"detail_" + name: value for name, value in detail.items()},
                     **{"part_" + name: value for name, value in
                        time_parts(counter, run, detail["cpu_outside_layers_ms"] + detail["cpu_layers_ms"]).items()},
                     # detail_weight_upload_ms 안의 torch.cat 시간이라 detail 합에는 따로 더하지 않는다
                     "weight_concat_ms": counter["concat_ms"],
                     # detail_weight_upload_ms를 pack(기다린 시간 포함)과 push로 나눈 값, 그중 group이 하나인
                     # phase에 들어갈 때의 값이라 detail 합에는 더하지 않는다
                     "weight_pack_ms": counter["pack_wall_ms"], "weight_push_ms": counter["upload_wall_ms"],
                     "entry_pack_ms": counter["entry_pack_ms"], "entry_upload_ms": counter["entry_upload_ms"],
                     # PIM과 CPU partition의 wall (PartitionTimer). layer 구간 안의 시간이라 위 합과 따로 둔다.
                     "pim_partition_ms": counter["pim_partition_ms"], "cpu_partition_ms": counter["cpu_partition_ms"]})
    names = [name for name in rows[0] if name not in ("step", "position")]
    rows.append({"step": "mean_after_first", "position": "",
                 **{name: statistics.mean(row[name] for row in rows[1:]) for name in names}})
    write_csv(args.report_dir / "step_breakdown.csv", rows)
    # 첫 step은 prompt cache 전송과 배치 대조를 포함하므로 뺀 step 평균이다.
    breakdowns = [counter["breakdown"] for counter in step_counters[1:]]
    write_csv(args.report_dir / "gemm.csv", kernel_rows(kernels, "weight", breakdowns, step_counters[1:]))
    write_csv(args.report_dir / "attention.csv", kernel_rows(kernels, "activation", breakdowns, step_counters[1:]))
    print(f"csv={args.report_dir} (step_breakdown.csv, gemm.csv, attention.csv)", flush=True)


if __name__ == "__main__":
    main()
