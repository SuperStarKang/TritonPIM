"""Shared by the gemm/, layer/ and e2e/ experiments: config selection and the request breakdown.

Models (layer/, e2e/) compile with compile_model: one layer is tuned with its weights
resident and every layer uses those configs. A GEMM alone (gemm/) chooses its config by
  analytical  the first heuristic seed (autotuner/space.py) that passes the constraints; no measurement
  autotune    measured search over the torch.compile path (A, B and C staged every launch)
"""

import csv
from dataclasses import asdict
from functools import partial
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch_backend import compile_model
from torch_backend._autotuner import ConstraintEngine, heuristic_seeds
from torch_backend.model import PIMKernel
from triton.backends.pim.driver import _STAGE_NAMES


# gemm/ 의 config 선택 방법
CONFIG_SOURCES = ("analytical", "autotune")
SLOTS = _STAGE_NAMES["aimx"]
# native 칸을 묶은 시간. setup은 device buffer 할당과 descriptor 생성이다.
SLOT_GROUPS = {
    "transfer": ("desc_h2d", "h2d", "h2d_const", "d2h"),
    "layout": ("layout_in", "layout_out"),
    "compute": ("invoke",),
    "setup": ("alloc", "build"),
}
# ablation 구성 -> (stationary, packing). base는 GEMM마다 호출 하나에 weight·activation(·KV)을 매번 보낸다.
#   stationary  weight를 slot에 남기고 KV cache를 장치에 둔다
#   packing     FX packing (①②③)과 같은 모양 GEMM의 instance 묶음
VARIANTS = {"base": (False, False), "S": (True, False), "P": (False, True), "all": (True, True)}
# config 선택 규칙 (compile_model). optimal은 기본 선택(capacity 안에서 E와 weight upload를 함께 본 최소 시간),
# fastest는 kernel class마다 실행 시간 E가 가장 짧은 config, smallest는 weight + state bytes가 가장 작은 config,
# load_inclusive는 E + U(weight push)가 가장 작은 config만 둔다.
RULES = ("optimal", "fastest", "smallest", "load_inclusive")


def analytical_config(problem, spec, space):
    engine = ConstraintEngine(problem, spec)
    for config in heuristic_seeds(problem, spec, space, engine):
        if engine.valid(config):
            return config
    raise ValueError(f"({problem.M},{problem.N},{problem.K}): no heuristic seed passes the constraints")


def compile_session(layers, example_inputs, args, *, stationary=True, packing=True, prefetch=True,
                    keep_packed=False, prefill_repeats=3, rule="optimal"):
    """compile_model on the experiment's FPGAs: the unopened session and its config report.

    prefill_repeats is R of the selection (select_configs): the prefill runs that share one weight upload.
    keep_packed keeps every weight group's host copy (PIMSession.prepack packs them before the requests).
    rule is one of RULES."""
    compiled = compile_model(
        {"prefill": (layers, example_inputs)}, target="aimx", units=args.fpgas,
        repeats={"prefill": prefill_repeats},
        runtime_options={"base_fpga": args.base_fpga},
        cache_path=args.cache, max_benchmarks=args.max_benchmarks,
        stationary=stationary, packing=packing, prefetch=prefetch, keep_packed=keep_packed,
        fastest_only=rule == "fastest", smallest_only=rule == "smallest",
        load_inclusive_only=rule == "load_inclusive",
    )
    return compiled.session, compiled.report


def memory_record(memory):
    """The session's memory plan for a report: slots and groups of the prefill phase, bytes."""
    prefill = memory.phases["prefill"]
    return {"slots": prefill.slots, "groups": prefill.groups, "slot_of_layer": prefill.slot_of_layer,
            "bytes_per_fpga": memory.bytes_per_unit, "capacity_bytes": memory.capacity_bytes}


def add_device_arguments(parser, cache_path):
    parser.add_argument("--fpgas", type=int, default=2)
    parser.add_argument("--base-fpga", type=int, default=0)
    parser.add_argument("--cache", default=cache_path, help="autotune cache JSON")
    parser.add_argument("--max-benchmarks", type=int, default=50, help="autotune: per GEMM or kernel class")


def kernel_records(plan):
    return [{
        "name": kernel.name, "kind": "weight" if any(kernel.weight_mask) else "activation",
        "mnk": list(kernel.shape), "instances": kernel.instance_count, "p_b": kernel.p_b,
        "batch_rounds": kernel.batch_rounds, "mnk_rounds": list(kernel.mnk_rounds),
        "config": asdict(kernel.config),
        # 0 블록까지 포함해 PIM이 실제로 계산하는 연산 수
        "executed_operations": 2 * kernel.shape[0] * kernel.shape[1] * kernel.shape[2] * kernel.instance_count,
    } for kernel in plan.kernels]


class PartitionTimer:
    """Wall time of every top-level partition of the layers, as UPMEM's upmem_workloads.PartitionTimer.

    A PIM partition is one kernel call with the Python around the stub (its inputs made contiguous,
    its outputs allocated): the range that compile_model's E measures. A CPU partition is the CPU ops
    between kernels. Partitions keep their submodule name, which is the same in every layer, so the
    totals sum over the layers. reset() before every request or decode step."""

    def __init__(self, plans):
        self.partitions = {}
        for plan in plans:
            for name, module in plan.graph.named_children():
                kernels = [child for child in module.modules() if isinstance(child, PIMKernel)]
                if len(kernels) > 1:
                    raise ValueError(f"layer {plan.index} {name} holds {len(kernels)} PIM kernels")
                module.register_forward_pre_hook(self.start)
                module.register_forward_hook(partial(self.stop, name, kernels[0].name if kernels else None))

    def reset(self):
        self.partitions = {}

    def start(self, module, args):
        self.started = time.perf_counter_ns()

    def stop(self, name, kernel, module, args, output):
        record = self.partitions.setdefault(name, {"kernel": kernel, "calls": 0, "wall_ms": 0.0})
        record["calls"] += 1
        record["wall_ms"] += (time.perf_counter_ns() - self.started) / 1e6

    def record(self):
        """Since reset: the PIM partition wall, the CPU partition wall and {kernel: partition wall}."""
        kernel_walls = {}
        for record in self.partitions.values():
            if record["kernel"] is not None:
                kernel_walls[record["kernel"]] = kernel_walls.get(record["kernel"], 0.0) + record["wall_ms"]
        return {"pim_partition_ms": sum(kernel_walls.values()),
                "cpu_partition_ms": sum(record["wall_ms"] for record in self.partitions.values()
                                        if record["kernel"] is None),
                "kernel_partition_ms": kernel_walls}


def kernel_rows(kernels, kind, breakdowns, partitions):
    """One row per kernel of kind (kernel_records): the mean over breakdowns (each a request's or a
    step's "run:<kernel>" records, summed over the layers) of its calls, wall time and native slots,
    and over partitions (PartitionTimer.record of the same requests or steps) of its partition wall."""
    rows = []
    for kernel in kernels:
        if kernel["kind"] != kind:
            continue
        m, n, k = kernel["mnk"]
        row = {"kernel": kernel["name"], "m": m, "n": n, "k": k, "instances": kernel["instances"]}
        for field in ("calls", "wall_ms", *SLOTS):
            row[field] = statistics.mean(breakdown["run:" + kernel["name"]][field] for breakdown in breakdowns)
        # native 칸 밖: ctypes 호출, lock, stub 안의 측정되지 않은 구간
        row["other_ms"] = row["wall_ms"] - sum(row[name] for name in SLOTS)
        # stub 호출(wall_ms)에 앞뒤 Python 처리를 더한 kernel 호출 전체. compile_model의 E와 같은 범위다.
        row["partition_wall_ms"] = statistics.mean(record["kernel_partition_ms"][kernel["name"]]
                                                   for record in partitions)
        rows.append(row)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: f"{value:.3f}" if isinstance(value, float) else value
                             for name, value in row.items()})


def slot_totals(records):
    totals = {field: sum(record[field] for record in records) for field in ("wall_ms", *SLOTS)}
    totals["other"] = totals["wall_ms"] - sum(totals[name] for name in SLOTS)
    for group, names in SLOT_GROUPS.items():
        totals[group] = sum(totals[name] for name in names)
    return totals


def time_parts(walls, run, host_op_ms):
    """A request or a decode step in the paper's parts, the same names as UPMEM's part_* columns:
    walls holds its session wall counters, run the slot sums of its PIM calls (slot_totals) and
    host_op_ms the time outside the PIM calls, weight loads and cache pushes; they add up to the
    request (step). AiMX has no split-K reduction slot."""
    return {
        "pim_kernel_ms": run["invoke"],
        # run이 background pack을 기다린 시간도 weight 배치에 넣는다
        "weight_layout_ms": walls["pack_wall_ms"] + walls["pack_wait_ms"],
        "weight_h2d_ms": walls["upload_wall_ms"],
        "input_layout_ms": run["layout_in"],
        # descriptor DMA는 kernel 호출마다 입력과 함께 보낸다
        "input_h2d_ms": run["desc_h2d"] + run["h2d"],
        "kv_h2d_ms": walls["kv_push_ms"],
        "d2h_ms": run["d2h"],
        "output_layout_ms": run["layout_out"],
        "host_op_ms": host_op_ms,
        # 출력을 0으로 시작하는 상수 업로드(h2d_const)는 UPMEM의 buffer_init처럼 준비로 본다
        "setup_ms": run["alloc"] + run["build"] + run["h2d_const"],
        # run 호출의 native 칸 밖: ctypes 호출, lock, stub 안의 측정되지 않은 구간
        "other_ms": walls["run_wall_ms"] - sum(run[name] for name in SLOTS),
    }


def request_breakdown(before, after, weight_kernels, layers_ms):
    """One request from two session.stats(): counters, PIM wall, slot sums and the weight/activation/CPU split."""
    breakdown = {key: {field: value - before["breakdown"][key][field]
                       for field, value in record.items() if field != "jobs"}
                 for key, record in after["breakdown"].items()}
    wall = {name: after[name] - before[name]
            for name in ("pack_wall_ms", "upload_wall_ms", "pack_wait_ms", "kv_push_ms", "run_wall_ms")}
    phases = {kind: slot_totals([record for key, record in breakdown.items() if key.startswith(kind + ":")])
              for kind in ("run",)}
    weight_run_ms = sum(record["wall_ms"] for key, record in breakdown.items()
                        if key.startswith("run:") and key.removeprefix("run:") in weight_kernels)
    # weight의 pack(run이 background pack을 기다린 시간 포함)과 업로드는 weight를 올리는 비용이므로
    # weight GEMM에 넣는다.
    kinds = {
        "weight_gemm_ms": weight_run_ms + wall["pack_wall_ms"] + wall["upload_wall_ms"] + wall["pack_wait_ms"],
        "activation_gemm_ms": wall["run_wall_ms"] - weight_run_ms,
        "cpu_ms": layers_ms - sum(wall.values()),
    }
    return {
        **{name: after[name] - before[name]
           for name in ("weight_uploads", "weight_bytes", "invocations", "background_pack_ms",
                        "entry_pack_ms", "entry_upload_ms")},
        # 이번 요청이 group 0을 올렸다면 그 pack + push 시간. 요청 시간에서 빼면 group 0이 미리
        # 상주한 경우의 시간이 된다.
        "group0_load_ms": (after["group0_pack_ms"] - before["group0_pack_ms"]
                           + after["group0_upload_ms"] - before["group0_upload_ms"]),
        "layers_ms": layers_ms, **wall, "kinds": kinds, "phases": phases, "breakdown": breakdown,
    }


def print_request(label, record):
    print(f"{label} layers_ms={record['layers_ms']:.1f} weight_uploads={record['weight_uploads']} "
          f"weight_bytes={record['weight_bytes']} group0_load_ms={record['group0_load_ms']:.1f} "
          f"invocations={record['invocations']}", flush=True)
    print("  kinds   " + " ".join(f"{name}={value:.1f}" for name, value in record["kinds"].items()), flush=True)
    for kind, totals in record["phases"].items():
        print(f"  {kind:<7} " + " ".join(f"{name}={value:.1f}" for name, value in totals.items()), flush=True)
