"""Llama-family prefill through the first --layers decoder layers on AiMX: TTFT and per-layer time.

One request = tokenize -> embed -> layers on AiMX -> norm -> lm_head (CPU) -> argmax. The reference
runs the same layers in HF FP32, so the first token is compared for any --layers.
compile_model tunes one layer and compiles every layer with its configs: P-1 if every layer
fits, otherwise the first slots keep one layer each and the rest share the last slot.
--qk-heads/--pv-heads/--kv as
layer/benchmark_layer.py. --seq is the prompt length in tokens. --variant turns weight
residency and FX packing on or off (experiment_common.VARIANTS; all = both on). --rule picks the
config selection (experiment_common.RULES): optimal (default), or per kernel class only the fastest (E),
the smallest or the one with the smallest E + U. --prefill-repeats is R of the config selection, as in
UPMEM run_upmem.py. --keep-packed packs every weight group before the first request and keeps it
(PIMSession.prepack, prepack_ms and prepack_host_bytes in the report), so a request only pushes the groups.

Besides report.json, <report-dir>/forward_breakdown.csv has one row per request (iter 0 is the
first request), warm_mean and warm_median (per column) of the later requests, with
group0_load_ms (group 0's pack + push, inside h2d) and ttft_without_group0_load_ms, in the columns of the UPMEM
run_upmem.py CSV: first_token_ms (embedding to the first token, without tokenization) in the
items h2d (weight pack + push, runs waiting for a background pack, desc_h2d, h2d, h2d_const), pim (invoke), d2h
and cpu (the rest), their
shares, then every breakdown item as detail_* (they add up to ttft_ms), then the paper's parts as
part_* (experiment_common.time_parts, the same names as UPMEM's; they add up to ttft_ms). gemm.csv (weight GEMMs)
and attention.csv (QK^T and PV) have one row per PIM kernel, summed over the layers and averaged
over the later requests (the first request with --repeat 0): calls, wall time and its native slots, and
partition_wall_ms, the kernel call with the Python around the stub (PartitionTimer, the range of
compile_model's E, as UPMEM's partition wall). forward_breakdown.csv also has pim_partition_ms and
cpu_partition_ms, the PIM and CPU partitions of the layers.

  python benchmark_e2e.py --checkpoint ~/models/Llama-2-7b-hf --prompt-file ../../upmem/e2e/prompt.txt \
      --layers 4 --seq 512
"""

import argparse
import copy
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_common import (
    RULES, SLOTS, VARIANTS, PartitionTimer, add_device_arguments, compile_session, memory_record, print_request,
    request_breakdown, time_parts, kernel_records, kernel_rows, write_csv,
)
from llama_workloads import (
    KV_MODES, SEQUENCE, LlamaAimxLayer, load_llama, position_embeddings, prompt_ids, reference_layer,
)

import torch

from torch_backend._autotuner import DEFAULT_CACHE_PATH


def main():
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_device_arguments(parser, DEFAULT_CACHE_PATH)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--seq", type=int, default=SEQUENCE, help="prompt tokens")
    parser.add_argument("--qk-heads", type=int, default=1)
    parser.add_argument("--pv-heads", type=int, default=1)
    parser.add_argument("--kv", choices=KV_MODES, default="share")
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="all",
                        help="base | S (weights resident) | P (FX packing) | all")
    parser.add_argument("--rule", choices=RULES, default="optimal",
                        help="config selection: optimal | fastest | smallest | load_inclusive (per kernel class)")
    parser.add_argument("--repeat", type=int, default=3, help="requests after the first")
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--no-prefetch", action="store_true",
                        help="pack every weight group when it is entered, not while the previous group computes")
    # config 선택에서 한 번 올린 weight를 쓰는 prefill 실행 횟수 (UPMEM upmem_workloads.py와 같은 인자, 기본값)
    parser.add_argument("--prefill-repeats", type=int, default=1)
    parser.add_argument("--keep-packed", action="store_true",
                        help="pack every weight group before the first request and keep it; requests only push")
    args = parser.parse_args()
    report_dir = args.report_dir or Path(__file__).resolve().with_name(
        f"report_{args.checkpoint.name}_l{args.layers}_s{args.seq}_{args.kv}"
        f"_qk{args.qk_heads}_pv{args.pv_heads}_f{args.fpgas}_{args.variant}")
    report_dir.mkdir(parents=True, exist_ok=True)
    prompt = args.prompt_file.read_text(encoding="utf-8")

    with torch.no_grad():
        tokenizer, model = load_llama(args.checkpoint)
        cosine, sine = position_embeddings(model, args.seq)
        # lm_head와 최종 norm은 CPU에서 FP32로 계산한다 (lm_head 32000 x 4096, 0.5 GB).
        norm = copy.deepcopy(model.model.norm).float()
        lm_head = copy.deepcopy(model.lm_head).float()
        layers = model.model.layers[:args.layers]

        reference = model.model.embed_tokens(prompt_ids(tokenizer, prompt, args.seq)).float()
        for layer in layers:
            reference = reference_layer(layer, reference, cosine, sine)
        # slice와 loop 변수가 HF layer를 붙잡지 않게 한다. 아래에서 Identity로 바꾸면 바로 해제된다.
        del layers, layer
        reference_logits = lm_head(norm(reference[:, -1, :]))
        reference_token = reference_logits.argmax(dim=-1).item()
        print(f"reference layers={args.layers} token={reference_token} "
              f"{tokenizer.decode([reference_token])!r}", flush=True)

        # HF layer는 BF16 operand를 만든 뒤 바로 놓아 host memory에 한 벌만 둔다.
        blocks = []
        for index in range(args.layers):
            blocks.append(LlamaAimxLayer(model.model.layers[index], cosine, sine,
                                         args.qk_heads, args.pv_heads, args.kv).eval())
            model.model.layers[index] = torch.nn.Identity()

        start = time.perf_counter_ns()
        stationary, packing = VARIANTS[args.variant]
        session, config_report = compile_session(
            blocks, (torch.zeros(1, args.seq, model.config.hidden_size),), args,
            stationary=stationary, packing=packing, prefetch=not args.no_prefetch,
            keep_packed=args.keep_packed, prefill_repeats=args.prefill_repeats, rule=args.rule)
        compile_ms = (time.perf_counter_ns() - start) / 1e6
        # plan이 필요한 weight를 직접 참조한다. packing으로 대체된 원본(q/k/v, gate/up)을 해제한다.
        del blocks
        kernels = kernel_records(session.plans["prefill"][0])
        weight_kernels = {kernel["name"] for kernel in kernels if kernel["kind"] == "weight"}
        memory = session.memory
        prefill = memory.phases["prefill"]
        print(f"compile_ms={compile_ms:.1f} layers={args.layers} slots={prefill.slots} groups={prefill.groups} "
              f"bytes_per_fpga={memory.bytes_per_unit} capacity={memory.capacity_bytes}", flush=True)
        for kernel_class in config_report["phases"]["prefill"]["kernel_classes"]:
            print(f"  {kernel_class['label']}: config={tuple(kernel_class['selected']['config'].values())}", flush=True)

        calls = []
        with session:
            if args.keep_packed:
                session.prepack()
            # session open이 slot마다 descriptor chain을 만들어 올린다 (요청 밖의 준비 비용).
            chain_build_ms = session.stats()["chain_build_ms"]
            print(f"session_open_ms={session.open_ms:.1f} chain_build_ms={chain_build_ms:.1f} "
                  f"prepack_ms={session.totals['prepack_ms']:.1f} "
                  f"prepack_host_bytes={session.totals['prepack_host_bytes']}", flush=True)
            timer = PartitionTimer(session.plans["prefill"])
            for phase, count in (("first", 1), ("sample", args.repeat)):
                for step in range(count):
                    timer.reset()
                    before = session.stats()
                    start = time.perf_counter_ns()
                    input_ids = prompt_ids(tokenizer, prompt, args.seq)
                    tokenized_at = time.perf_counter_ns()
                    embedded = model.model.embed_tokens(input_ids).float()
                    embedded_at = time.perf_counter_ns()
                    hidden = session.run_model("prefill", embedded)
                    layers_at = time.perf_counter_ns()
                    logits = lm_head(norm(hidden[:, -1, :]))
                    token = logits.argmax(dim=-1).item()
                    end = time.perf_counter_ns()
                    ttft_ms = (end - start) / 1e6
                    call = {
                        "phase": phase, "ttft_ms": ttft_ms,
                        "tokenization_ms": (tokenized_at - start) / 1e6,
                        "embedding_ms": (embedded_at - tokenized_at) / 1e6,
                        "lm_head_ms": (end - layers_at) / 1e6,
                        **request_breakdown(before, session.stats(), weight_kernels, (layers_at - embedded_at) / 1e6),
                        "token": token, "token_matches_reference": token == reference_token,
                        "logits_cosine": torch.nn.functional.cosine_similarity(
                            logits.flatten().double(), reference_logits.flatten().double(), dim=0).item(),
                        **timer.record(),
                    }
                    call["per_layer_ms"] = call["layers_ms"] / args.layers
                    call["parts"] = time_parts(call, call["phases"]["run"],
                                               call["tokenization_ms"] + call["embedding_ms"] + call["lm_head_ms"]
                                               + call["kinds"]["cpu_ms"])
                    call["ttft_without_group0_load_ms"] = ttft_ms - call["group0_load_ms"]
                    calls.append(call)
                    print_request(f"{phase}={step} ttft_ms={ttft_ms:.1f} "
                                  f"ttft_without_group0_load_ms={call['ttft_without_group0_load_ms']:.1f} "
                                  f"per_layer_ms={call['per_layer_ms']:.1f} "
                                  f"token={token} matches={call['token_matches_reference']} "
                                  f"logits_cosine={call['logits_cosine']:.6f}", call)
            # slot buffer는 첫 실행에서 할당되므로 요청이 끝난 뒤 읽는다.
            memory_table = session.memory_table()

    summary = {}
    # --repeat 0이면 단일 요청만 잰다
    samples = [call for call in calls if call["phase"] == "sample"]
    if samples:
        summary = {name: statistics.median(call[name] for call in samples)
                   for name in ("ttft_ms", "layers_ms", "per_layer_ms")}
        summary["kinds"] = {name: statistics.median(call["kinds"][name] for call in samples)
                            for name in samples[0]["kinds"]}
        print(f"summary ttft_ms={summary['ttft_ms']:.1f} per_layer_ms={summary['per_layer_ms']:.1f} "
              f"slots={prefill.slots} groups={prefill.groups}", flush=True)
    # 단일 요청: 첫 요청이 group 0을 포함한 모든 weight 업로드를 한다
    first = next(call for call in calls if call["phase"] == "first")
    summary["first"] = {name: first[name] for name in
                        ("ttft_ms", "group0_load_ms", "ttft_without_group0_load_ms", "layers_ms",
                         "pack_wall_ms", "background_pack_ms", "upload_wall_ms", "weight_uploads",
                         "entry_pack_ms", "entry_upload_ms")}
    print(f"first ttft_ms={first['ttft_ms']:.1f} group0_load_ms={first['group0_load_ms']:.1f} "
          f"ttft_without_group0_load_ms={first['ttft_without_group0_load_ms']:.1f} "
          f"pack_wall_ms={first['pack_wall_ms']:.1f} background_pack_ms={first['background_pack_ms']:.1f} "
          f"upload_wall_ms={first['upload_wall_ms']:.1f} weight_uploads={first['weight_uploads']} "
          f"entry_pack_ms={first['entry_pack_ms']:.1f} entry_upload_ms={first['entry_upload_ms']:.1f} "
          f"slots={prefill.slots} groups={prefill.groups}", flush=True)

    report = {
        "checkpoint": str(args.checkpoint), "layers": args.layers, "fpgas": args.fpgas,
        "base_fpga": args.base_fpga, "sequence": args.seq, "config_source": "autotune",
        "qk_heads": args.qk_heads, "pv_heads": args.pv_heads, "kv": args.kv,
        "variant": args.variant, "stationary": stationary, "packing": packing,
        "prefill_repeats": args.prefill_repeats, "keep_packed": args.keep_packed,
        "reference": {"token": reference_token, "token_text": tokenizer.decode([reference_token])},
        "compile_ms": compile_ms, "session_open_ms": session.open_ms, "session_close_ms": session.close_ms,
        "chain_build_ms": chain_build_ms,
        "prepack_ms": session.totals["prepack_ms"], "prepack_host_bytes": session.totals["prepack_host_bytes"],
        "memory": memory_record(memory),
        "config_report": config_report, "memory_table": memory_table, "kernels": kernels,
        "calls": calls, "summary": summary,
    }
    (report_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    rows = []
    for index, call in enumerate(calls):
        run = call["phases"]["run"]
        # 더하면 ttft_ms다. run_* 는 run 호출의 native 칸(FPGA thread 평균), cpu_layers는 layer 구간의 PIM 호출 밖.
        detail = {
            "tokenization_ms": call["tokenization_ms"],
            "embedding_ms": call["embedding_ms"],
            "weight_upload_ms": call["pack_wall_ms"] + call["upload_wall_ms"],
            # run이 같은 .so를 쓰는 background pack 호출을 기다린 시간
            "pack_wait_ms": call["pack_wait_ms"],
            **{f"run_{name}_ms": run[name] for name in SLOTS},
            "run_other_ms": run["other"],
            "cpu_layers_ms": call["kinds"]["cpu_ms"],
            "lm_head_ms": call["lm_head_ms"],
        }
        first_token_ms = call["ttft_ms"] - call["tokenization_ms"]
        items = {"h2d_ms": (detail["weight_upload_ms"] + detail["pack_wait_ms"] + run["desc_h2d"] + run["h2d"]
                            + run["h2d_const"]),
                 "pim_ms": run["invoke"], "d2h_ms": run["d2h"]}
        items["cpu_ms"] = first_token_ms - sum(items.values())
        items.update({name.replace("_ms", "_pct"): 100 * value / first_token_ms for name, value in list(items.items())})
        # group0_load_ms(group 0의 pack + push)는 detail_weight_upload_ms와 h2d_ms에 들어 있다.
        rows.append({"iter": index, "phase": call["phase"], "seq": args.seq, "ttft_ms": call["ttft_ms"],
                     "group0_load_ms": call["group0_load_ms"],
                     "ttft_without_group0_load_ms": call["ttft_without_group0_load_ms"],
                     "first_token_ms": first_token_ms, "layers_ms": call["layers_ms"], **items,
                     **{"detail_" + name: value for name, value in detail.items()},
                     **{"part_" + name: value for name, value in call["parts"].items()},
                     # PIM과 CPU partition의 wall (PartitionTimer). layer 구간 안의 시간이라 위 합과 따로 둔다.
                     "pim_partition_ms": call["pim_partition_ms"], "cpu_partition_ms": call["cpu_partition_ms"]})
    if samples:
        names = [name for name in rows[0] if name not in ("iter", "phase", "seq")]
        sample_rows = rows[1:]
        rows.append({"iter": "warm_mean", "phase": "sample", "seq": args.seq,
                     **{name: statistics.mean(row[name] for row in sample_rows) for name in names}})
        # 열마다 따로 고른 중앙값이므로 이 행의 detail_* 합은 ttft_ms와 맞지 않을 수 있다.
        rows.append({"iter": "warm_median", "phase": "sample", "seq": args.seq,
                     **{name: statistics.median(row[name] for row in sample_rows) for name in names}})
    # weight GEMM(q/k/v/o, gate/up/down)과 attention의 activation GEMM(QK^T, PV)을 나눠 둔다.
    # 이후 요청이 없으면(--repeat 0) 첫 요청으로 쓴다.
    breakdowns = [call["breakdown"] for call in samples or calls]
    partitions = samples or calls
    write_csv(report_dir / "gemm.csv", kernel_rows(kernels, "weight", breakdowns, partitions))
    write_csv(report_dir / "attention.csv", kernel_rows(kernels, "activation", breakdowns, partitions))
    write_csv(report_dir / "forward_breakdown.csv", rows)
    print(f"report={report_dir / 'report.json'} (+ forward_breakdown.csv, gemm.csv, attention.csv)", flush=True)


if __name__ == "__main__":
    main()
