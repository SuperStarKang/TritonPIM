"""Layers sharing memory areas of the key/value cache on AiMX: QK and SV against torch BF16.

Every layer computes, per query head h reading KV head h // group, q[h] @ K_layer[h // group]^T
and S[h] @ V_layer[h // group]. The compiler packs the heads of one FPGA into one GEMM over
their columns (fx_packing rules (4), (5)); the layers share the rows of one memory area, every
layer reading its own columns.

Steps: write every layer's whole cache and compare; overwrite the last --append tokens of every
layer on the host, write only those and compare again. Each comparison is relative L2 against
torch.mm on the same BF16 inputs. The next layer's cache must give a large error: the check tells
the layers apart. Sharing changes the bytes, so the script prints them next to the expected values.

  python verify_kv_layout.py --fpgas 1 --base-fpga 1 --layers 8 --kv-heads 4 --positions 2048
  python verify_kv_layout.py --fpgas 1 --base-fpga 1 --layers 8 --heads 4 --kv-heads 1 --positions 1024
"""

import argparse

from experiment_common import add_device_arguments

import torch
from triton.backends.pim.residency import KEY, VALUE

from torch_backend import compile_model
from torch_backend._autotuner import DEFAULT_CACHE_PATH


def scores_of(query, cache, group):
    return torch.cat([torch.mm(query[head].reshape(1, query.shape[1]), cache[head // group].t())
                      for head in range(query.shape[0])])


def context_of(probability, cache, group):
    return torch.cat([torch.mm(probability[head].reshape(1, probability.shape[1]), cache[head // group])
                      for head in range(probability.shape[0])])


class CacheLayer(torch.nn.Module):
    def __init__(self, index, group):
        super().__init__()
        self.index = index
        self.group = group

    def forward(self, query, probability, caches, scores, contexts):
        key_cache, value_cache = caches[self.index]
        return (query, probability, caches, scores + (scores_of(query, key_cache, self.group),),
                contexts + (context_of(probability, value_cache, self.group),))


def cache_inputs(index, layer_inputs):
    key_cache, value_cache = layer_inputs[2][index]
    return {KEY: key_cache, VALUE: value_cache}


def relative_l2(got, reference):
    return ((got.float() - reference.float()).norm() / reference.float().norm()).item()


def report(label, session, inputs, group, before):
    query, probability, caches, _, _ = inputs
    *_, scores, contexts = session.run_model("decode", *inputs)
    for name, outputs, references in (
            ("qk", scores, [scores_of(query, key_cache, group) for key_cache, _ in caches]),
            ("pv", contexts, [context_of(probability, value_cache, group) for _, value_cache in caches])):
        own = [relative_l2(output, reference) for output, reference in zip(outputs, references)]
        other = [relative_l2(output, references[(layer + 1) % len(references)])
                 for layer, output in enumerate(outputs)]
        print(f"{label}: {name} rel_l2 own={[f'{value:.4%}' for value in own]}", flush=True)
        print(f"{label}: {name} rel_l2 next_layer={[f'{value:.4%}' for value in other]}", flush=True)
    totals = session.stats(native=False)
    print(f"{label}: kv_bytes={totals['kv_bytes'] - before[0]} kv_push_ms={totals['kv_push_ms'] - before[1]:.2f}",
          flush=True)
    return totals["kv_bytes"], totals["kv_push_ms"]


def main():
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_device_arguments(parser, DEFAULT_CACHE_PATH)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--positions", type=int, default=2048, help="cache capacity C")
    parser.add_argument("--heads", type=int, default=0, help="query heads (0: as many as KV heads)")
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--append", type=int, default=16, help="tokens rewritten in the second step")
    args = parser.parse_args()
    heads = args.heads or args.kv_heads
    if args.kv_heads % args.fpgas or heads % args.kv_heads:
        parser.error("kv-heads must split evenly over the FPGAs, heads over the KV heads")
    group = heads // args.kv_heads

    generator = torch.Generator().manual_seed(0)
    shape = (args.kv_heads, args.positions, args.head_dim)
    caches = tuple((torch.randn(shape, generator=generator).bfloat16(),
                    torch.randn(shape, generator=generator).bfloat16()) for _ in range(args.layers))
    query = torch.randn((heads, args.head_dim), generator=generator).bfloat16()
    probability = torch.softmax(torch.randn((heads, args.positions), generator=generator), dim=-1).bfloat16()
    inputs = (query, probability, caches, (), ())
    compiled = compile_model(
        {"decode": ([CacheLayer(index, group).eval() for index in range(args.layers)], inputs)},
        target="aimx", units=args.fpgas,
        kv_inputs={"decode": cache_inputs},
        runtime_options={"base_fpga": args.base_fpga},
        cache_path=args.cache, max_benchmarks=args.max_benchmarks,
    )
    memory = compiled.session.memory
    print(f"kv_bytes_per_fpga={memory.kv_bytes} kv_base={memory.kv_base} capacity={memory.capacity_bytes}",
          flush=True)
    for plan in compiled.session.plans["decode"]:
        for kernel in plan.kernels:
            entry = memory.entries[("kv", plan.index, kernel.kv[1])]
            print(f"  layer {plan.index} {kernel.kv[1]} mnk={tuple(kernel.shape)} x{kernel.instance_count} "
                  f"windows={kernel.kv_windows} area_offset={entry.offset} "
                  f"start_offset={kernel.entries[kernel.kv_slot].offset - entry.offset} "
                  f"config={kernel.config.key()}", flush=True)

    with compiled.session as session:
        for layer, (key_cache, value_cache) in enumerate(caches):
            session.write_kv(layer, KEY, key_cache, 0, args.positions)
            session.write_kv(layer, VALUE, value_cache, 0, args.positions)
        before = report("whole cache", session, inputs, group, (0, 0.0))

        # 모든 layer의 마지막 token만 host에서 바꾸고 그 token만 쓴다.
        start = args.positions - args.append
        tokens = (args.kv_heads, args.append, args.head_dim)
        for layer, (key_cache, value_cache) in enumerate(caches):
            key_cache[:, start:] = torch.randn(tokens, generator=generator).bfloat16()
            value_cache[:, start:] = torch.randn(tokens, generator=generator).bfloat16()
            session.write_kv(layer, KEY, key_cache, start, args.positions)
            session.write_kv(layer, VALUE, value_cache, start, args.positions)
        report(f"append {args.append}", session, inputs, group, before)


if __name__ == "__main__":
    main()
