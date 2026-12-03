"""Model compile time: tiling configs of one layer, then every layer compiled with them.

compile_model analyzes the first layer into kernel classes (after GEMM packing),
measures each class with its weights (or the key/value cache it reads) already
resident, chooses the packing, one measured config per class and the layer groups
together (select_configs), and compiles every layer with those configs without allocating
the device. plan_memory then fits as many layer slots as one unit holds: every layer
keeps its own slot if all fit; otherwise layer i takes slot i mod slots and the
layers of one group are uploaded together, overwriting only the weights. The
returned session allocates, binds and runs at runtime.
"""

from collections import Counter
import ctypes
from itertools import product
from dataclasses import asdict, dataclass, replace
import math
import multiprocessing
from multiprocessing.connection import wait
import time

import torch

import triton.backends.pim.driver as pim_driver
from triton.backends.pim.residency import KEY
from triton.backends.pim.runtime import PIMSession

from ._autotuner import (
    DEFAULT_CACHE_PATH, ConstraintEngine, PIMBenchmarkResult, PIMConfig, PIMConfigCache,
    SearchBudget, TuningRecord, build_config_space,
    pim_hierarchy, target_model, target_spec, tune,
)
from .config import PIMTorchConfig
from .model_policy import (
    Footprint, KernelClass, analyze_layer, max_kernel_rounds, kernel_constraint, kernel_key,
)
from .template import TORCH_GEMM_TEMPLATE_VERSION


class KernelModule(torch.nn.Module):
    """One kernel class alone: a weight GEMM, or its independent activation GEMM instances.

    A key/value cache class takes the cache first, [instances, positions, width], and
    instance i reads cache[i], or its transpose, as its cache operand.
    """

    def __init__(self, key, weights):
        super().__init__()
        self.key = key
        for operand, weight in enumerate(weights):
            if weight is not None:
                self.register_buffer(f"weight_{operand}", weight)

    def _gemm(self, left, right):
        if self.key.op == "aten.bmm.default":
            return torch.bmm(left, right)
        if self.key.input_dtype == "int8":
            return torch._int_mm(left, right)
        return torch.mm(left, right)

    def forward(self, *inputs):
        if self.key.has_weights:
            activation, = inputs
            left = self.weight_0 if self.key.weight_mask[0] else activation
            right = self.weight_1 if self.key.weight_mask[1] else activation
            return self._gemm(left, right)
        if self.key.op == "aten.bmm.default":
            return self._gemm(*inputs)
        if self.key.has_kv:
            cache, *others = inputs
            windows = [cache[instance] for instance in range(self.key.instances)]
            if self.key.kv_transposed:
                windows = [window.t() for window in windows]
            if self.key.kv_mask[0]:
                return tuple(self._gemm(window, other) for window, other in zip(windows, others))
            return tuple(self._gemm(other, window) for window, other in zip(windows, others))
        return tuple(self._gemm(inputs[index], inputs[index + 1])
                     for index in range(0, len(inputs), 2))


def random_tensor(dtype_name, shape):
    # 측정값(E, U, footprint)은 값이 아니라 shape과 dtype으로 정해진다.
    dtype = getattr(torch, dtype_name)
    if dtype == torch.int8:
        return torch.randint(-8, 8, shape, dtype=dtype)
    return torch.randn(*shape, dtype=dtype)


def kernel_inputs(key):
    m, n, k = key.mnk

    def tensor(*shape):
        return random_tensor(key.input_dtype, shape)

    if key.has_weights:
        return (tensor(m, k) if key.weight_mask[1] else tensor(k, n),)
    if key.op == "aten.bmm.default":
        return (tensor(key.instances, m, k), tensor(key.instances, k, n))
    if key.has_kv:
        # cache operand가 (rows, cols)이면 cache의 head 하나는 그것이거나(전치면) 그 전치다.
        (rows, cols), other = ((m, k), (k, n)) if key.kv_mask[0] else ((k, n), (m, k))
        if key.kv_transposed:
            rows, cols = cols, rows
        return (tensor(key.instances, rows, cols),) + tuple(tensor(*other) for _ in range(key.instances))
    return tuple(operand for _ in range(key.instances) for operand in (tensor(m, k), tensor(k, n)))


# 한 후보의 warm-up과 측정이 각각 적어도 도는 시간(ms). kernel의 처음 호출은 전송이 느려서, 1 ms 안팎의 짧은
# kernel은 warm-up 1번이면 E가 모델 안 시간보다 크다(2026-12-03 AiMX f2 decode cache kernel 1.6~1.9배).
# 수십 ms인 kernel은 warm-up 1번으로 충분해 횟수만 돈다.
MIN_WARMUP_MS = 20.0
MIN_MEASURE_MS = 20.0


def measure_kernel(key, weights, session, config, *, warmup, repeat):
    """E with the weights (or the key/value cache) already resident, U of one weight push,
    and measured footprint.

    U is the push alone: the pack (host layout of the weights) depends only on the weights
    and the config, so it is done once before the requests (keep_packed). The timings keep
    weight_pack and weight_push apart, and weight_upload is the whole enter_layer as before.

    E is the wall of the median call after the warm-up. Both the warm-up and the measured calls run
    at least warmup and repeat times and at least MIN_WARMUP_MS and MIN_MEASURE_MS, so a short kernel
    runs more calls and a long one only warmup and repeat.

    session is open; the prepared kernel is released afterwards and the units stay allocated.
    The cache is not written: E does not depend on its values.
    """
    module = KernelModule(key, weights).eval()
    inputs = kernel_inputs(key)

    def configure(gemms, spec):
        # module은 이미 class의 kernel 모양이라 다시 묶지 않는다. cache kernel만 rule (4)/(5)로 묶는다.
        return {gemm.node: PIMTorchConfig(spec=spec, config=config, pack=key.has_kv) for gemm in gemms}

    # 후보마다 새로 컴파일한다. dynamo가 앞 후보의 컴파일 결과를 돌려주지 않게 한다.
    torch._dynamo.reset()
    with torch.no_grad():
        plan, = session.prepare(
            {"kernel": ([module], inputs, configure)},
            kv_inputs={"kernel": lambda index, inputs: {KEY: inputs[0]}} if key.has_kv else None,
        )["kernel"]
        kernel, = plan.kernels
        # packing이 측정할 kernel의 shape를 바꾸지 않았는지 확인한다.
        if (tuple(kernel.shape), kernel.instance_count) != (key.mnk, key.instances):
            raise ValueError(f"{key.label()}: the measured module became kernel "
                             f"{tuple(kernel.shape)} x{kernel.instance_count}")
        requirement, = session.requirements([plan])
        # kernel library의 native 단계 시간. host 함수에 들어갈 때 0으로 되돌리므로 마지막 호출의 값이다.
        stage_names = pim_driver._STAGE_NAMES[session.spec.common_profile.target]
        native = (ctypes.c_double * len(stage_names)).in_dll(kernel.library, "pim_timing_ms")
        start = time.perf_counter_ns()
        session.enter_layer(plan)
        upload_ms = (time.perf_counter_ns() - start) / 1e6
        # loader가 enter_layer 안에서 pack과 push를 따로 잰 값. release가 loader를 지우므로 지금 읽는다.
        pack_ms, push_ms = session.loader.totals["pack_wall_ms"], session.loader.totals["upload_wall_ms"]
        warmed_ms = 0.0
        calls = 0
        while calls < warmup or warmed_ms < MIN_WARMUP_MS:
            start = time.perf_counter_ns()
            session.run_model("kernel", *inputs)
            warmed_ms += (time.perf_counter_ns() - start) / 1e6
            calls += 1
        # session은 kernel마다 device 호출 시간(UPMEM은 program 적재 제외)을 쌓는다. torch/Python 호출을
        # 뺀 이 구간을 total과 따로 남긴다 (ATiM time evaluator가 재는 함수 호출 구간).
        kernel_times = session.kernel_times[kernel.name, tuple(kernel.shape)]
        samples = []
        while len(samples) < repeat or sum(wall_ms for wall_ms, _ in samples) < MIN_MEASURE_MS:
            invoked = kernel_times["invoke_ms"]
            start = time.perf_counter_ns()
            session.run_model("kernel", *inputs)
            wall_ms = (time.perf_counter_ns() - start) / 1e6
            samples.append((wall_ms, tuple(zip(stage_names, native)) + (("invoke", kernel_times["invoke_ms"] - invoked),)))
    session.release()
    # wall time이 중앙값인 반복의 native 시간을 함께 기록한다 (단계 시간과 total이 같은 호출이 되도록).
    total_ms, stage_ms = sorted(samples)[len(samples) // 2]
    return PIMBenchmarkResult(
        total_ms=total_ms,
        correctness=None,
        timings=(("weight_upload", upload_ms), ("weight_pack", pack_ms), ("weight_push", push_ms)) + stage_ms,
        # cache class는 cache 영역 bytes를 다섯째로 더한다 (Footprint.kv).
        physical_allocations=((requirement.weight_bytes, requirement.state_bytes,
                               requirement.input_bytes, requirement.output_bytes)
                              + ((requirement.kv_bytes,) if key.has_kv else ()),),
    )


def _measure_worker(connection, key, weight_shapes, spec, warmup, repeat):
    weights = tuple(None if shape is None else random_tensor(key.input_dtype, shape)
                    for shape in weight_shapes)
    with PIMSession(spec) as session:
        while (config := connection.recv()) is not None:
            connection.send(measure_kernel(key, weights, session, config,
                                          warmup=warmup, repeat=repeat))


class KernelMeasurer:
    """Measure the candidates of one class in one process that keeps the units allocated.

    The device is opened once per process, not once per candidate. A runtime failure
    ends the process; that candidate is recorded as failed (correctness=False, exit
    code in timings) and the next candidate starts a new process.
    """

    def __init__(self, kernel_class, spec, *, warmup, repeat):
        weight_shapes = tuple(None if weight is None else tuple(weight.shape)
                              for weight in kernel_class.weights)
        self.args = (kernel_class.key, weight_shapes, spec, warmup, repeat)
        self.process = None

    def _start(self):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_measure_worker, args=(child, *self.args))
        self.process.start()
        child.close()

    def measure(self, config):
        if self.process is None:
            self._start()
        self.connection.send(config)
        # 결과가 오거나 측정 프로세스가 끝날 때까지 기다린다.
        ready = wait([self.connection, self.process.sentinel])
        if self.connection in ready:
            return self.connection.recv()
        self.process.join()
        print(f"\n[model compile] candidate {config.key()} failed: measurement process "
              f"exit code {self.process.exitcode}", flush=True)
        result = PIMBenchmarkResult(total_ms=math.inf, correctness=False,
                                    timings=(("exit_code", self.process.exitcode),))
        self.process = None
        return result

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        if self.process is not None:
            self.connection.send(None)
            self.process.join()
        return False


@dataclass(frozen=True)
class Candidate:
    config: PIMConfig
    execution_ms: float
    upload_ms: float
    footprint: Footprint


def cache_version(key):
    # E, U, footprint는 배치와 무관하다. kernel class가 다르면 같은 (M,N,K)여도 측정 대상이 다르다.
    mask = "".join(str(int(flag)) for flag in key.weight_mask)
    version = f"{TORCH_GEMM_TEMPLATE_VERSION}|model|{key.op}|w{mask}|x{key.instances}"
    # cache를 읽는 class는 같은 (M,N,K)의 activation class와 다른 것을 잰다 (cache 전송 없음).
    if key.has_kv:
        version += "|kv" + "".join(str(int(flag)) for flag in key.kv_mask) + ("t" if key.kv_transposed else "")
    return version


def memory_layout(slot_bytes, pinned_bytes, scratch_bytes, capacity_bytes, *, layers, stationary, max_slots,
                  even_groups):
    """The slots and groups plan_memory gives one phase (_plan_phase), or None if one layer does not fit.

    slot_bytes is what one layer puts in a slot (weight + state of the kernels that do not read the
    key/value cache), pinned_bytes the state of its cache kernels, which every layer keeps outside
    the slots, and scratch_bytes the largest input plus the largest output.
    """
    fixed = layers * pinned_bytes + scratch_bytes
    if stationary and (max_slots is None or max_slots >= layers) and layers * slot_bytes + fixed <= capacity_bytes:
        return layers, 1
    if slot_bytes + fixed > capacity_bytes:
        return None
    slots = (capacity_bytes - fixed) // slot_bytes
    if max_slots is not None:
        slots = min(slots, max_slots)
    if even_groups:
        slots = max(count for count in range(1, min(slots, layers) + 1) if layers % count == 0)
    if not stationary:
        slots = 1
    return slots, -(-layers // slots)


def select_configs(classes, candidates, capacity_bytes, *, layers, repeats, stationary=True, fully_resident=False,
                   max_slots=None, even_groups=False):
    """One measured candidate per class and the layer groups with the shortest time of the phase in one request.

    classes maps a kernel class key to its kernel count in the layer; one request runs the phase
    R = repeats times (prefill once, decode once per generated token after the first). A choice
    x has, per layer, the execution time E with its weights resident, the push time U (unit
    weight bytes x the push time per byte, tune_phase), the slot bytes, the cache-kernel state
    and the scratch. When every layer fits the unit (one group, memory_layout), the weights stay
    and no run pushes them: their push when the phase is entered is setup, which the runtime
    records apart (GroupLoader entry_*). Otherwise plan_memory fills the unit with groups of
    layers and every run pushes every group again. Over one request of the phase,

        T(x) = R * L * E          one group
             = R * L * (E + U)    more groups

    stationary False puts every layer in one slot; fully_resident allows only one group: the
    fastest choice that keeps every layer in the unit. T only grows with each of E, U, the slot
    bytes, the cache-kernel state, the input and the output, so the search keeps every partial
    choice that no other choice beats in all six together (multiple-choice knapsack) and
    evaluates T on what is left.
    Returns (T / L in ms, slot_bytes, scratch_bytes, {key: candidate}, slots, groups, n) or None,
    n the pushes of every weight in one request (R with more groups, else 0).
    """
    # (E, U, slot bytes, cache kernel state, 최대 input, 최대 output, 고른 후보), 모두 layer 하나
    frontier = [(0.0, 0.0, 0, 0, 0, 0, {})]
    for key, count in classes.items():
        extended = [(execution + count * candidate.execution_ms,
                     upload + count * candidate.upload_ms,
                     slot + count * (candidate.footprint.weight
                                     + (0 if key.has_kv else candidate.footprint.state)),
                     pinned + (count * candidate.footprint.state if key.has_kv else 0),
                     max(largest_input, candidate.footprint.input),
                     max(largest_output, candidate.footprint.output),
                     {**chosen, key: candidate})
                    for execution, upload, slot, pinned, largest_input, largest_output, chosen in frontier
                    for candidate in candidates[key]]
        extended.sort(key=lambda option: option[:6])
        frontier = []
        for option in extended:
            # 여섯 축 모두 같거나 작은 선택이 이미 있으면 이 선택은 T도 더 작아질 수 없다.
            if not any(all(kept[axis] <= option[axis] for axis in range(6)) for kept in frontier):
                frontier.append(option)
    best = None
    feasible = 0
    for execution, upload, slot, pinned, largest_input, largest_output, chosen in frontier:
        layout = memory_layout(slot, pinned, largest_input + largest_output, capacity_bytes, layers=layers,
                               stationary=stationary, max_slots=max_slots, even_groups=even_groups)
        if layout is None or (fully_resident and layout[1] > 1):
            continue
        feasible += 1
        slots, groups = layout
        pushes = repeats * (groups > 1)
        request_ms = repeats * layers * execution + pushes * layers * upload
        if best is None or request_ms < best[0]:
            best = (request_ms, slot, largest_input + largest_output, chosen, slots, groups, pushes)
    if best is None:
        print(f"[model compile]   frontier {len(frontier)}, feasible 0, smallest one-layer "
              f"{min(option[2] + layers * option[3] + option[4] + option[5] for option in frontier)} B "
              f"> {capacity_bytes} B", flush=True)
        return None
    request_ms, slot, scratch, chosen, slots, groups, pushes = best
    print(f"[model compile]   frontier {len(frontier)}, feasible {feasible}, best {request_ms:.1f} ms "
          f"({repeats} runs, {groups} groups of {slots} slots, {pushes} pushes of every weight), "
          f"slot {slot} B + scratch {scratch} B, capacity {capacity_bytes} B", flush=True)
    return request_ms / layers, slot, scratch, chosen, slots, groups, pushes


def fitted_configs(key, spec, cache):
    """Cached best configs of similar shapes in the same class context, fitted to this shape.

    Each keeps its blocks, groups and partitions; every tile grows or shrinks so the
    Execution Tiles cover this problem in one M/N/K round.
    """
    problem = key.problem
    configs = []
    for config in cache.lookup_similar(problem, spec, limit=4):
        hierarchy = pim_hierarchy(problem, config)
        partitions = (config.p_m, config.p_n, config.p_k)
        tiles = [math.ceil(groups / partition)
                 for groups, partition in zip(hierarchy.total_groups, partitions)]
        configs.append(replace(config, tile_m=tiles[0], tile_n=tiles[1], tile_k=tiles[2]))
    return tuple(configs)


def widened_configs(kernel_class, spec, cache_path):
    """Cached best configs of the GEMMs a packed class concatenated, widened along its axis.

    Each keeps its blocks, groups, partitions and M/N/K rounds; only the tile on the
    packed axis grows until the Execution Tiles cover the packed extent.
    """
    if kernel_class.origin is None:
        return ()
    axis, shapes, instances = kernel_class.origin
    key = kernel_class.key
    index = "mnk".index(axis)
    block_m = target_model(spec).block(key.problem)[0]
    configs = []
    for mnk in dict.fromkeys(shapes):
        member = replace(key, mnk=mnk, instances=instances)
        config = PIMConfigCache(cache_path, template_version=cache_version(member)).lookup(
            member.problem, target_model(spec).kernel_target(member.problem))
        # member class를 잰 적이 없으면 넓힐 config가 없다. M이 작은 member는 Block m(=batch)이 달라 넓히지 않는다.
        if config is None or config.block_m != block_m:
            continue
        hierarchy = pim_hierarchy(member.problem, config)
        groups = math.ceil(key.mnk[index] / hierarchy.block_group_extent[index])
        partitions = (config.p_m, config.p_n, config.p_k)[index]
        tile = math.ceil(groups / (partitions * hierarchy.rounds[index]))
        configs.append(replace(config, **{f"tile_{axis}": tile}))
    return tuple(configs)


def member_classes(kernel_class):
    """Classes the GEMMs of a packed class form when they are not packed, and which class
    each original GEMM then belongs to."""
    axis, shapes, instances = kernel_class.origin
    members = {}
    assignment = {}
    for sources in kernel_class.kernel_sources:
        if axis == "n":
            # member마다 원래 GEMM 하나이고, 이어 붙인 weight(fx_packing.ConcatenatedWeight)의 part 하나를 쓴다.
            parts = []
            for index, (source, mnk) in enumerate(zip(sources, shapes, strict=True)):
                weights = tuple(None if weight is None else weight.parts[index]
                                for weight in kernel_class.weights)
                parts.append(((source,), mnk, weights))
        else:
            # 원래 GEMM들이 instance로 묶인 kernel 하나가 된다.
            parts = [(sources, shapes[0], kernel_class.weights)]
        for part_sources, mnk, weights in parts:
            key = replace(kernel_class.key, mnk=mnk, instances=instances)
            if key not in members:
                members[key] = KernelClass(key, 0, weights, None, [])
            members[key].count += 1
            members[key].kernel_sources.append(part_sources)
            for source in part_sources:
                assignment[source] = key
    return list(members.values()), assignment


def kernel_config_space(key, spec):
    problem = key.problem
    # target이 k를 device로 나눌 수 없으면 seed도 k를 나누지 않는다. instance들이 unit을
    # 나눠 한 batch round에 함께 돌도록 instance 하나가 채울 unit 수를 정한다.
    split_k = target_model(spec).mapping_reason(problem, (1, 1, 2)) is None
    # instance가 unit보다 많으면(AiMX 2 FPGA의 head kernel) instance 하나는 unit 하나를 쓴다.
    overrides = {"partition_axes": (True, True, split_k),
                 "instance_units": max(1, spec.common_profile.num_units // key.instances)}
    if key.has_weights or key.has_kv:
        overrides["initial_round_patterns"] = ((1, 1, 1),)
    return build_config_space(problem, spec, **overrides)


def tune_kernel_class(kernel_class, spec, *, cache_path, search_budget, warmup, repeat, seed, fixed=None):
    """Measured candidates of one class that satisfy the model-kernel constraints.

    fixed is a config given for the class: nothing is searched, and that config, measured
    once (or read from the cache), is the only candidate.
    """
    key = kernel_class.key
    problem = key.problem
    # 이 class가 compile될 target(AiMX GEMM batch)으로 탐색하고 기록한다 (select_layer_config와 같은 key).
    spec = target_model(spec).kernel_target(problem, key.kv_transposed)
    constraint = kernel_constraint(key, max_kernel_rounds(problem, spec), spec)
    cache = PIMConfigCache(cache_path, template_version=cache_version(key))
    # cache에는 다른 제약으로 잰 기록도 있을 수 있으므로 지금 제약으로 다시 거른다.
    engine = ConstraintEngine(problem, spec, constraint=constraint)
    if fixed is not None:
        reason = engine.check(fixed)
        if reason is not None:
            raise ValueError(f"{key.label()}: config {fixed.key()} violates the model-kernel constraints: {reason}")
        print(f"[model compile] fixed {key.label()} config={fixed.key()}", flush=True)
        # select_configs가 packing과 memory plan을 고르려면 이 config의 E, U, footprint가 필요하다.
        if fixed.key() not in cache.measured_results(problem, spec):
            with KernelMeasurer(kernel_class, spec, warmup=warmup, repeat=repeat) as measurer:
                record = TuningRecord(fixed, None, measurer.measure(fixed))
            cache.store(problem, spec, record, [record])
    else:
        # packing member의 config를 넓힌 후보, 같은 context의 비슷한 shape config를 이 shape에 맞춘 후보
        # cache kernel은 상주 cache에 padding이 없는 config가 있어야 한다(kernel_constraint). target이 하나를 낸다.
        resident = (target_model(spec).resident_operand_config(problem, key.kv_mask.index(True),
                                                               key.kv_transposed, key.instances)
                    if key.has_kv else None)
        initial = tuple({config.key(): config for config in (
            widened_configs(kernel_class, spec, cache_path) + fitted_configs(key, spec, cache)
            + (() if resident is None else (resident,)))}.values())

        print(f"[model compile] tune {key.label()} initial={[config.key() for config in initial]}", flush=True)
        # cache에 있는 후보만 쓰면 측정 프로세스를 띄우지 않는다(measure가 처음 불릴 때 띄운다).
        with KernelMeasurer(kernel_class, spec, warmup=warmup, repeat=repeat) as measurer:
            tune(problem, spec, lambda problem, target, config: measurer.measure(config),
                 space=kernel_config_space(key, spec), cache=cache, budget=search_budget, seed=seed,
                 verbose=True, constraint=constraint, initial=initial,
                 # weight class는 select_configs가 E와 함께 보는 slot bytes(weight + state)의 Pareto front도 탐색한다
                 secondary=(lambda record: sum(record.result.physical_allocations[0][:2]))
                 if key.has_weights else None)
            # cache hit이면 tune은 탐색하지 않는다. 아직 재지 않은 initial 후보는 여기서 재서 기록에 더한다.
            measured = cache.measured_results(problem, spec)
            added = [TuningRecord(config, None, measurer.measure(config))
                     for config in initial if config.key() not in measured and engine.valid(config)]
        if added:
            config, result = cache.lookup_result(problem, spec)
            best = min([TuningRecord(config, None, result)] + [record for record in added if record.result.ok],
                       key=lambda record: record.result.total_ms)
            cache.store(problem, spec, best, added)
    candidates = []
    for values, record in cache.measured_results(problem, spec).items():
        config = PIMConfig(*values)
        # 측정 프로세스가 실패한 후보(correctness=False)는 고르지 않는다.
        if record["correctness"] is False or not engine.valid(config):
            continue
        # config가 정해져 있으면 cache의 다른 기록은 후보가 아니다.
        if fixed is not None and config != fixed:
            continue
        timings = dict(record["timings"])
        allocations = record["physical_allocations"][0]
        # U는 push만이다 (tune_phase가 bytes에 비례하는 값으로 바꾼다). weight_push가 없는 예전 기록(U에
        # pack이 든 weight_upload뿐)은 KeyError로 멈춘다.
        candidates.append(Candidate(config, record["total_ms"], timings["weight_push"],
                                    Footprint(*allocations) if key.has_kv else Footprint(*allocations, kv=0)))
    if not candidates:
        raise ValueError(f"{key.label()}: no measured config satisfies the model-kernel constraints")
    return candidates


@dataclass
class CompiledModel:
    session: PIMSession
    report: dict


def tune_phase(phase, layers, example_inputs, spec, kv, *, cache_path, search_budget, warmup, repeat,
               seed, packing, configs):
    """Kernel classes of the first layer of one phase and the measured candidates of every class.

    kv is the first layer's {KEY/VALUE: cache input} or None (build_layer_plan). configs maps
    a class label to its fixed config (tune_kernel_class), or is None to tune every class.
    """
    start = time.perf_counter_ns()
    classes, assignment = analyze_layer(layers[0], example_inputs, spec, kv, packing)
    analysis_ms = (time.perf_counter_ns() - start) / 1e6
    print(f"[model compile] {phase}: kernel_classes={len(classes)}", flush=True)

    start = time.perf_counter_ns()
    candidates = {}
    # tune한 class (member 포함), tune한 순서
    tuned = []

    def measure_class(kernel_class):
        candidates[kernel_class.key] = tune_kernel_class(
            kernel_class, spec, cache_path=cache_path, search_budget=search_budget,
            warmup=warmup, repeat=repeat, seed=seed,
            # cache kernel의 config는 target의 cache 규칙이 정한다(resident_operand_config).
            fixed=None if configs is None or kernel_class.key.has_kv else configs[kernel_class.key.label()])

    def tune_once(kernel_class):
        if kernel_class.key not in candidates:
            tuned.append(kernel_class)
            measure_class(kernel_class)

    members = {}
    for kernel_class in classes:
        # member를 먼저 재야 packed class가 member config를 넓혀 탐색을 시작한다(widened_configs).
        if kernel_class.origin is not None:
            members[kernel_class.key] = member_classes(kernel_class)
            for member in members[kernel_class.key][0]:
                tune_once(member)
        tune_once(kernel_class)
    # 뒤에 tune한 class의 결과는 앞 class의 initial 후보(fitted_configs, widened_configs)가 된다. 후보 수가
    # 더 늘지 않을 때까지 다시 돈다(cache hit이라 탐색 없이 새 initial 후보만 잰다). 그래야 어느 규칙으로
    # 실행해도, 몇 번째 실행이든 같은 후보에서 고른다.
    while configs is None:
        counts = [len(candidates[kernel_class.key]) for kernel_class in tuned]
        for kernel_class in tuned:
            measure_class(kernel_class)
        if [len(candidates[kernel_class.key]) for kernel_class in tuned] == counts:
            break
    # U를 "unit당 weight bytes × bytes당 push 시간"으로 바꾼다. 측정한 U는 kernel 하나를 따로 보낸 시간이라 push
    # 한 번의 고정 시간이 들어 있고, 실행은 layer group의 weight를 한 번에 보내므로 kernel마다 더하면 그 시간을 여러
    # 번 센다. bytes당 시간은 이 phase의 weight 후보 전체에서 맞춘 기울기다: class마다 고정 시간이 달라 class
    # 평균을 빼고 맞춘다. 고정 시간은 group 하나를 보내는 시간에 비해 작아 선택에 넣지 않는다.
    # config가 정해져 있으면 class마다 후보가 하나라 맞출 수 없어 측정한 U를 그대로 둔다.
    if configs is None:
        points = [(candidate.footprint.weight - sum(c.footprint.weight for c in group) / len(group),
                   candidate.upload_ms - sum(c.upload_ms for c in group) / len(group))
                  for key, group in candidates.items() if key.has_weights for candidate in group]
        if points:
            ms_per_byte = sum(x * y for x, y in points) / sum(x * x for x, _ in points)
            print(f"[model compile] {phase}: weight push {ms_per_byte * 1e6:.3f} ms per MB per unit "
                  f"({len(points)} candidates)", flush=True)
            for key, group in candidates.items():
                if key.has_weights:
                    candidates[key] = [replace(candidate, upload_ms=candidate.footprint.weight * ms_per_byte)
                                       for candidate in group]
    return {"classes": classes, "assignment": assignment, "members": members, "candidates": candidates,
            "analysis_ms": analysis_ms, "tuning_ms": (time.perf_counter_ns() - start) / 1e6}


def kv_bytes_bound(tuned, layers, spec):
    """Per-unit cache bytes of the phase's layers under its largest measured cache candidates.

    The cache sits below every phase area, so the configs are chosen for what is left
    after this bound; the memory table then places the bytes the chosen configs need.
    Layers that share a memory area count once.
    """
    model = target_model(spec)
    return sum(
        math.ceil(layers / model.kv_layers_per_area(kernel_class.key.problem, kernel_class.key.kv_transposed))
        * kernel_class.count * max(candidate.footprint.kv for candidate in tuned["candidates"][kernel_class.key])
        for kernel_class in tuned["classes"] if kernel_class.key.has_kv)


def print_selection(phase, classes, candidates, selected, capacity_bytes, *, layers, repeats, slots, groups,
                    pushes):
    """Print the fastest measured candidate of every class next to the selected one.

    When they differ, the last line puts the fastest in place of the selected one and gives
    the unit bytes at the selected slot count and the time per layer it would change: since
    the selection is the fastest choice that fits, the fastest either overflows the unit or
    costs more time over the request (its pushes), or both.
    """

    def slot(candidate):
        return candidate.footprint.weight + candidate.footprint.state

    def request_ms(candidate):
        return repeats * candidate.execution_ms + pushes * candidate.upload_ms

    def describe(candidate):
        config = candidate.config
        return (f"E {candidate.execution_ms:9.3f} ms U {candidate.upload_ms:8.3f} ms "
                f"{repeats}E+{pushes}U {request_ms(candidate):9.2f} ms slot {slot(candidate)} B "
                f"in {candidate.footprint.input} B out {candidate.footprint.output} B "
                f"G=({config.group_m},{config.group_n},{config.group_k}) "
                f"T=({config.tile_m},{config.tile_n},{config.tile_k}) "
                f"P=({config.p_m},{config.p_n},{config.p_k})")

    def unit_bytes(chosen):
        # memory_layout과 같은 배치: slot마다 cache를 읽지 않는 kernel, layer마다 cache kernel의 state, scratch 하나
        return (slots * sum(kernel_class.count * (chosen[kernel_class.key].footprint.weight
                                                  + (0 if kernel_class.key.has_kv
                                                     else chosen[kernel_class.key].footprint.state))
                            for kernel_class in classes)
                + layers * sum(kernel_class.count * chosen[kernel_class.key].footprint.state
                               for kernel_class in classes if kernel_class.key.has_kv)
                + max(candidate.footprint.input for candidate in chosen.values())
                + max(candidate.footprint.output for candidate in chosen.values()))

    print(f"[model compile] {phase}: {groups} groups of {slots} slots, {repeats} runs, {pushes} pushes of every "
          f"weight, {unit_bytes(selected)} B <= {capacity_bytes} B", flush=True)
    for kernel_class in classes:
        key = kernel_class.key
        chosen = selected[key]
        fastest = min(candidates[key], key=lambda candidate: candidate.execution_ms)
        # E와 slot bytes 둘 다에서 다른 후보에 밀리지 않는 후보 (tuning의 secondary가 good으로 보는 front)
        front = [candidate for candidate in candidates[key]
                 if not any(other.execution_ms <= candidate.execution_ms and slot(other) <= slot(candidate)
                            and (other.execution_ms, slot(other)) != (candidate.execution_ms, slot(candidate))
                            for other in candidates[key])]
        print(f"[model compile]   {key.label()} x{kernel_class.count}/layer: {len(candidates[key])} candidates, "
              f"(E, slot) front {len(front)}", flush=True)
        print(f"[model compile]     fastest  {describe(fastest)}", flush=True)
        print(f"[model compile]     selected {describe(chosen)}", flush=True)
        if fastest is chosen:
            continue
        # 고른 후보 자리에 가장 빠른 후보를 넣었을 때, 같은 slot 수에서 unit 하나에 필요한 bytes
        swapped = unit_bytes({**selected, key: fastest})
        print(f"[model compile]     fastest instead: {swapped} B "
              f"{'<=' if swapped <= capacity_bytes else '>'} {capacity_bytes} B, "
              f"{kernel_class.count * (request_ms(fastest) - request_ms(chosen)):+.2f} ms per layer", flush=True)


def select_phase(phase, tuned, capacity_bytes, *, layers, repeats, stationary, concat,
                 fastest_only, smallest_only, load_inclusive_only, fully_resident, max_slots, even_groups):
    """Packing, one config per class and the layer groups for the layers of one phase.

    capacity_bytes is what one unit has for the phase area (below the key/value cache
    once a phase reads it); one request runs the phase repeats times (select_configs).
    max_slots and even_groups are plan_memory's (memory_layout). concat False keeps every class of
    concatenated weights (fx_packing rule (2)) separated. fastest_only keeps, for every
    class, only the measured candidate with the shortest execution time (the report's
    fastest), so the selection decides only the packing and the memory plan. smallest_only
    keeps the measured candidate with the fewest weight and state bytes (then the fewest
    input and output bytes, then the shortest execution time). load_inclusive_only keeps the
    measured candidate with the smallest execution time plus push time, E + U. fully_resident
    keeps every candidate and selects the shortest execution time that keeps all layers in
    the unit (select_configs).
    """
    if fastest_only + smallest_only + load_inclusive_only + fully_resident > 1:
        raise ValueError("fastest_only, smallest_only, load_inclusive_only and fully_resident each select "
                         "another way; pass one")
    start = time.perf_counter_ns()
    classes = tuned["classes"]
    members = tuned["members"]
    candidates = tuned["candidates"]
    if fastest_only:
        selectable = {key: [min(measured, key=lambda candidate: candidate.execution_ms)]
                      for key, measured in candidates.items()}
    elif load_inclusive_only:
        selectable = {key: [min(measured, key=lambda candidate: candidate.execution_ms + candidate.upload_ms)]
                      for key, measured in candidates.items()}
    elif smallest_only:
        selectable = {key: [min(measured, key=lambda candidate: (
                          candidate.footprint.weight + candidate.footprint.state,
                          candidate.footprint.input + candidate.footprint.output, candidate.execution_ms))]
                      for key, measured in candidates.items()}
    else:
        selectable = candidates
    assignment = dict(tuned["assignment"])
    packed_classes = [kernel_class for kernel_class in classes if kernel_class.origin is not None]
    # concat False면 weight를 이어 붙인 class(규칙 ②, 축 n)는 나눈 쪽만 고른다.
    options = [(False,) if not concat and kernel_class.origin[0] == "n" else (True, False)
               for kernel_class in packed_classes]
    best = None
    packing = []
    for decision in product(*options):
        separated = {kernel_class.key for kernel_class, packed in zip(packed_classes, decision)
                     if not packed}
        # member key가 packing하지 않은 다른 class와 같으면(q/k/v member와 o) 한 class로 합친다.
        parts = {}
        for kernel_class in classes:
            for part in (members[kernel_class.key][0] if kernel_class.key in separated
                         else [kernel_class]):
                parts.setdefault(part.key, []).append(part)
        counts = {key: sum(part.count for part in group) for key, group in parts.items()}
        selection = select_configs(counts, selectable, capacity_bytes, layers=layers, repeats=repeats,
                                   stationary=stationary, fully_resident=fully_resident, max_slots=max_slots,
                                   even_groups=even_groups)
        packing.append({"separated": [key.label() for key in separated],
                        "layer_ms": None if selection is None else selection[0],
                        "slot_bytes": None if selection is None else selection[1],
                        "scratch_bytes": None if selection is None else selection[2],
                        "slots": None if selection is None else selection[4],
                        "groups": None if selection is None else selection[5]})
        print(f"[model compile] {phase}: separate={[key.label() for key in separated]} -> "
              + ("no layer fits one unit" if selection is None else
                 f"{repeats} runs {selection[0]:.1f} ms/layer ({selection[5]} groups of {selection[4]} slots), "
                 f"slot {selection[1]} B, scratch {selection[2]} B"),
              flush=True)
        if selection is not None and (best is None or selection[0] < best[0][0]):
            best = (selection, separated, parts)
    if best is None:
        fitted = f"all {layers} layers" if fully_resident else "one layer"
        raise ValueError(f"{phase}: no choice of measured configs fits {fitted} in {capacity_bytes} bytes")
    (_, _, _, selected, slots, groups, pushes), separated_keys, parts = best
    separate = set()
    for key in separated_keys:
        member_assignment = members[key][1]
        separate.update(member_assignment)
        assignment.update(member_assignment)
    classes = [KernelClass(key, sum(part.count for part in group), group[0].weights, group[0].origin,
                          [sources for part in group for sources in part.kernel_sources])
               for key, group in parts.items()]
    print_selection(phase, classes, candidates, selected, capacity_bytes, layers=layers, repeats=repeats,
                    slots=slots, groups=groups, pushes=pushes)
    # resident: 모든 layer가 자기 slot에 남는다 (group 하나). reloaded: group들이 slot을 번갈아 쓴다.
    return {"selected": selected, "assignment": assignment, "separate": separate,
            "plan": "resident" if groups == 1 else "reloaded", "slots": slots, "groups": groups,
            "pushes": pushes, "layer_ms": best[0][0],
            "classes": classes, "candidates": candidates, "packing": packing, "repeats": repeats,
            "analysis_ms": tuned["analysis_ms"], "tuning_ms": tuned["tuning_ms"],
            "selection_ms": (time.perf_counter_ns() - start) / 1e6}


def compile_model(phases, *, target, units, kv_inputs=None, repeats=None, runtime_options=None,
                  cache_path=DEFAULT_CACHE_PATH, max_benchmarks=20, max_generations=10,
                  warmup=1, repeat=3, seed=0, packing=True, stationary=True, concat=True,
                  keep_packed=False, prefetch=True, configs=None, fastest_only=False, smallest_only=False,
                  load_inclusive_only=False, fully_resident=False, rule_phases=None, max_slots=None,
                  even_groups=False, weight_upload="group"):
    """Compile time of a model whose layers share one structure in every phase; the session runs it.

    phases maps each phase name, in execution order, to (layers, example_inputs). kv_inputs
    maps a phase to kv(index, inputs) -> {KEY/VALUE: tensor}, the host key/value cache
    among the inputs of layer index; the GEMMs reading one head of it read the device
    cache in place (PIMSession.compile, write_kv). Without kv_inputs the cache stays on
    the host. repeats maps every phase to the times one request runs it (decode:
    generated tokens - 1); None runs every phase once. Every phase overlays one area
    from offset 0 and the cache sits at the top of the unit; the phases before the
    first one that reads the cache run before it is written and are chosen for the
    whole unit, the others for what the cache leaves:
    1. analyze the first layer of every phase into kernel classes
    2. tune every class with its weights (or cache) resident; a packed class also tunes
       its members
    3. reserve the cache under the largest measured cache candidates (kv_bytes_bound)
    4. for every pack/separate choice of the packed classes, select_configs picks one
       candidate per class and the layer groups plan_memory gives it; the choice with the
       smallest time of the phase in one request wins (E, and U when the layers need more
       groups than one, weighed by the repeats; the push when a phase is entered is setup)
    5. compile every layer of every phase with those configs; plan_memory places them
    packing False compiles every GEMM as its own kernel (PIMSession.compile). stationary False
    uploads every layer's weights each time it runs (one shared slot, reloaded plan only) and
    keeps the cache on the host, so it takes no kv_inputs. concat False never concatenates
    weights (fx_packing rule (2)): when the weights are uploaded at every run (more groups than
    one), concatenated weights are rebuilt with torch.cat at every upload. keep_packed keeps
    the host image of every layer group once packed, so a group entered again is only
    uploaded (PIMSession.compile); the host holds the phase's weight bytes. prefetch False
    packs every layer group when it is entered instead of while the previous group (or the
    previous phase) computes (PIMSession.compile). configs maps a
    kernel class label (KernelKey.label) to the config of that class: step 2 then measures
    that config once instead of tuning, and a class missing from it raises KeyError.
    fastest_only gives step 4 only the shortest-execution candidate of every class, smallest_only
    only the candidate with the fewest weight bytes, load_inclusive_only only the candidate with
    the smallest E + U, fully_resident the shortest execution time that keeps every layer of the
    phase resident in one unit, without weighing the upload
    (select_phase); rule_phases, if given, names the phases they apply to (the others keep the
    default selection). max_slots bounds the slots of every phase, the layers of one group,
    and even_groups gives every group the same number of layers (plan_memory). weight_upload "kernel" (stationary False only) uploads every kernel's
    weights right before it runs instead of a group at layer entry (PIMSession.compile).
    Step 2 measures a candidate after at least warmup calls and MIN_WARMUP_MS and takes the call with
    the median wall of at least repeat calls and MIN_MEASURE_MS as E (measure_kernel).
    """
    if not stationary and kv_inputs is not None:
        raise ValueError("stationary=False keeps the key/value cache on the host; pass no kv_inputs")
    if not stationary and fully_resident:
        raise ValueError("fully_resident keeps every layer's weights resident; it needs stationary=True")
    spec = target_spec(target, num_units=units, **(runtime_options or {}))
    print(f"[model compile] target={target} units={units} phases={list(phases)}", flush=True)
    search_budget = SearchBudget(max_generations=max_generations, max_benchmarks=max_benchmarks)
    tuned = {phase: tune_phase(phase, tuple(layers), example_inputs, spec,
                               None if kv_inputs is None or phase not in kv_inputs
                               else kv_inputs[phase](0, example_inputs),
                               cache_path=cache_path, search_budget=search_budget,
                               warmup=warmup, repeat=repeat, seed=seed, packing=packing, configs=configs)
             for phase, (layers, example_inputs) in phases.items()}
    kv_bounds = {phase: kv_bytes_bound(tuned[phase], len(tuple(layers)), spec) for phase, (layers, _) in phases.items()}
    kv_bytes = max(kv_bounds.values())
    unit_bytes = spec.common_profile.banks_per_unit * spec.common_profile.bank_capacity_limit_bytes
    # plan_memory와 같은 규칙: cache를 처음 읽는 phase부터 cache 아래 영역만 쓴다.
    first_reader = next((index for index, phase in enumerate(phases) if kv_bounds[phase]), len(phases))
    capacity_bytes = {phase: unit_bytes - (kv_bytes if index >= first_reader else 0)
                      for index, phase in enumerate(phases)}
    print(f"[model compile] key/value cache bound {kv_bytes} bytes per unit; phase areas "
          f"{capacity_bytes}", flush=True)
    if rule_phases is not None and not set(rule_phases) <= set(phases):
        raise ValueError(f"rule_phases {rule_phases} are not all phases of {list(phases)}")
    ruled = set(phases) if rule_phases is None else set(rule_phases)
    choices = {phase: select_phase(phase, tuned[phase], capacity_bytes[phase], layers=len(tuple(layers)),
                                   repeats=1 if repeats is None else repeats[phase], stationary=stationary,
                                   concat=concat, fastest_only=fastest_only and phase in ruled,
                                   smallest_only=smallest_only and phase in ruled,
                                   load_inclusive_only=load_inclusive_only and phase in ruled,
                                   fully_resident=fully_resident and phase in ruled,
                                   max_slots=max_slots, even_groups=even_groups)
               for phase, (layers, _) in phases.items()}

    def configure_with(choice):
        # 모든 layer의 GEMM 이름이 분석한 layer와 같다. 없는 이름은 KeyError로 드러난다.
        def configure(gemms, spec):
            return {gemm.node: PIMTorchConfig(spec=spec,
                                              config=choice["selected"][choice["assignment"][gemm.node]].config,
                                              pack=gemm.node not in choice["separate"])
                    for gemm in gemms}
        return configure

    start = time.perf_counter_ns()
    session = PIMSession(spec)
    torch._dynamo.reset()
    session.compile({phase: (layers, example_inputs, configure_with(choices[phase]))
                     for phase, (layers, example_inputs) in phases.items()}, kv_inputs=kv_inputs,
                    packing=packing, stationary=stationary, keep_packed=keep_packed, prefetch=prefetch,
                    max_slots=max_slots, even_groups=even_groups, weight_upload=weight_upload)
    for phase, plans in session.plans.items():
        classes = choices[phase]["classes"]
        # packing 판단을 반영한 layer가 측정한 class와 같은 kernel들로 나뉘었는지 확인한다.
        compiled = Counter(kernel_key(kernel) for kernel in plans[0].kernels)
        expected = Counter({kernel_class.key: kernel_class.count for kernel_class in classes})
        if compiled != expected:
            raise ValueError(f"{phase}: layer 0 compiled into kernels {dict(compiled)}; "
                             f"the tuned classes are {expected}")
        analyzed = [(tuple(kernel.shape), kernel.instance_count, tuple(kernel.weight_mask))
                    for kernel in plans[0].kernels]
        for plan in plans[1:]:
            kernels = [(tuple(kernel.shape), kernel.instance_count, tuple(kernel.weight_mask))
                      for kernel in plan.kernels]
            if kernels != analyzed:
                raise ValueError(f"{phase}: layer {plan.index} has kernels {kernels}; "
                                 f"the analyzed layer has {analyzed}")
    compile_ms = (time.perf_counter_ns() - start) / 1e6
    memory = session.memory
    for phase, layout in memory.phases.items():
        print(f"[model compile] {phase}: slots={layout.slots} groups={layout.groups} bytes={layout.bytes} "
              f"analysis_ms={choices[phase]['analysis_ms']:.1f} tuning_ms={choices[phase]['tuning_ms']:.1f}",
              flush=True)
    print(f"[model compile] kv_bytes={memory.kv_bytes} kv_base={memory.kv_base} bytes_per_unit={memory.bytes_per_unit} "
          f"capacity={memory.capacity_bytes} compile_ms={compile_ms:.1f}", flush=True)

    def phase_report(phase, layers):
        choice = choices[phase]
        selected = choice["selected"]

        def candidate_report(candidate):
            return {"config": asdict(candidate.config), "execution_ms": candidate.execution_ms,
                    # 선택이 쓴 U: unit당 weight bytes × bytes당 push 시간 (tune_phase). pack은 빠진다.
                    "first_upload_ms": candidate.upload_ms, "footprint": asdict(candidate.footprint)}

        return {
            "layers": len(layers), "repeats": choice["repeats"], "plan": choice["plan"],
            # select_configs가 본 배치와 시간: group 수, slot 수, 요청 하나에서 weight 전체를 보내는 횟수 n,
            # 요청 하나의 예측 시간 T (phase 진입 push와 CPU 시간 제외)
            "slots": choice["slots"], "groups": choice["groups"], "pushes": choice["pushes"],
            "estimated_request_ms": len(layers) * choice["layer_ms"],
            # 한 번 실행할 때 weight 상주 실행 시간만 더한 값. weight 업로드와 CPU 시간은 들어가지 않는다.
            "estimated_execution_ms": len(layers) * sum(
                kernel_class.count * selected[kernel_class.key].execution_ms
                for kernel_class in choice["classes"]),
            "analysis_ms": choice["analysis_ms"], "tuning_ms": choice["tuning_ms"],
            "selection_ms": choice["selection_ms"],
            "packing": choice["packing"],
            "kernel_classes": [{
                "label": kernel_class.key.label(),
                "mnk": list(kernel_class.key.mnk), "op": kernel_class.key.op,
                "weight_mask": list(kernel_class.key.weight_mask),
                "instances": kernel_class.key.instances,
                "kernels_per_layer": kernel_class.count,
                "measured": len(choice["candidates"][kernel_class.key]),
                "selected": candidate_report(selected[kernel_class.key]),
                # E가 가장 짧은 측정 후보. select_configs는 upload와 용량 때문에 다른 후보를 고를 수 있다.
                "fastest": candidate_report(min(choice["candidates"][kernel_class.key],
                                                key=lambda candidate: candidate.execution_ms)),
            } for kernel_class in choice["classes"]],
        }

    report = {
        "target": target, "units": units, "spec": asdict(spec),
        "packing": packing, "stationary": stationary, "concat": concat, "keep_packed": keep_packed,
        "prefetch": prefetch,
        "fixed_configs": configs is not None,
        "fastest_only": fastest_only, "smallest_only": smallest_only, "load_inclusive_only": load_inclusive_only,
        "fully_resident": fully_resident,
        "rule_phases": None if rule_phases is None else list(rule_phases), "max_slots": max_slots,
        "even_groups": even_groups, "weight_upload": weight_upload,
        "memory": {"kv_bytes": memory.kv_bytes, "kv_base": memory.kv_base, "kv_bytes_bound": kv_bytes,
                   "phase_capacity_bytes": capacity_bytes,
                   "kv_regions": [{"layer": entry.layer, "kind": entry.kind, "offset": entry.offset,
                                   "bytes": entry.bytes}
                                  for key, entry in memory.entries.items() if key[0] == "kv"],
                   "bytes_per_unit": memory.bytes_per_unit,
                   "capacity_bytes": memory.capacity_bytes,
                   "phases": {phase: {"slots": layout.slots, "groups": layout.groups,
                                      "slot_of_layer": layout.slot_of_layer,
                                      "group_of_layer": layout.group_of_layer,
                                      "slot_bytes": list(layout.slot_bytes),
                                      "scratch_bytes": layout.scratch_bytes, "bytes": layout.bytes}
                              for phase, layout in memory.phases.items()}},
        "compile_ms": compile_ms,
        "phases": {phase: phase_report(phase, layers) for phase, (layers, _) in phases.items()},
    }
    return CompiledModel(session, report)
