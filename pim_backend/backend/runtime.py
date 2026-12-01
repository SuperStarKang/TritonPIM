"""Vendor-neutral lifecycle of a compiled model: its device, memory table and layers.

PIMSession owns the whole model. At compile time it builds the LayerPlans of every
phase, plans one memory table for all units and cuts it into regions; at open it
allocates the units and the regions and binds every kernel at its table addresses;
at run time it enters phases and layer groups, queues and flushes key/value cache
writes and runs the kernels. Every transfer is a run of memory-table entries read with
the table's host column, sent by the Device ABI (pim_device.h) that every target's
native runtime implements under the same names; the session calls it itself. A Device
does only what differs between targets: the generated code of a kernel (link, bind,
pack, run) and its counters.
"""

from bisect import bisect_right
from contextlib import ExitStack
from contextvars import ContextVar
import ctypes
from dataclasses import dataclass, replace
import importlib
from itertools import accumulate
from threading import RLock, Thread, get_ident
import time
from typing import Protocol

from .residency import (
    INPUT, OUTPUT, STATE, WEIGHT, HostCopy, KernelRequirement, OperandRequirement, UnitResources, plan_memory,
)


current_invocation = ContextVar("pim_invocation", default=None)
current_session = ContextVar("pim_session", default=None)
# UPMEM DPU 집합은 프로세스 전역이다. session과 직접 launch가 동시에 쓰지 않게 한다.
resident_lock = RLock()


@dataclass(frozen=True)
class Region:
    """Device memory of the table offsets [start, start + bytes) on one unit.

    va and pa are the device addresses of offset start; host is the host shadow of the
    region (AiMX), None if the target keeps none. handle is the target's allocation.
    """

    start: int
    bytes: int
    va: int
    pa: int
    host: int | None = None
    handle: object = None


class Device(Protocol):
    """Target part of a PIMSession: the generated code of its kernels.

    alignment rounds every operand's bytes in the memory table; region_limit bounds the
    bytes of one region; first_unit is the device number of unit 0. library is the
    target's native runtime; it implements the Device ABI (pim_device.h), which the
    session calls itself to open the units, create the regions and host images and push
    memory-table entries. The session sets num_units when it opens.

      link(kernel, ...)            compile: load the kernel's generated code, set kernel.operands
                                   (kernel_operands reads the Kernel ABI operand table)
      place(kernel)                compile: what the target fixes from kernel.entries before open
      bind(plan, kernel)           open: the kernel's native handle at its table addresses
      kv_rows(plans)               compile: {KEY/VALUE: bytes of one cache row} (plan_memory
                                   kv_row_bytes), None without a cache kernel; it also sets
                                   kernel.kv_order and kv_flush_positions (write_kv ranges are
                                   its multiples, or None for any range)
      kv_placements(plans)         compile: {(layer, KEY/VALUE): KVPlacement} if layers share
                                   memory areas of the key/value cache (plan_memory
                                   kv_placements), else None
      enter_phase(phase, send)     entering a phase: what the target does before the phase runs
                                   (UPMEM loads the phase program; AiMX, kernel by kernel, builds
                                   its descriptor chains on the host and calls send(entries,
                                   {entry: host column}, HostCopy); the memory table sends them and
                                   gives the copy back, which returns their host pages)
      scratch_bytes()              open, after bind: bytes of the host scratch that every kernel
                                   lays its inputs out in and gathers its outputs into (0 if the
                                   target has none); the session keeps it in the memory table
      pack(key, start, stop)       lay the weights of layer group key in the table range
                                   [start, stop) out in host memory it allocates; returns
                                   (handle, {entry: host column}) and writes no table column;
                                   touches no device (it may run while kernels compute)
      drop(handle)                 free the host memory of one pack; only the memory table calls
                                   it, when no row points into that memory any more
      prepare_kv(kernel, cache, start, stop)
                                   {row number: host column} of the kv_row entries that hold cache
                                   positions [start, stop); the session puts the columns in the
                                   memory table (MemoryTable.point) and sends those rows
      run(kernel, ...)             one kernel call; returns its times in ms
      free()                       release the bound kernels, keep the units
      stats(native)                counters; native=False reads Python counters only
    """

    alignment: int
    region_limit: int
    first_unit: int
    library: ctypes.CDLL
    num_units: int

    def link(self, kernel, bundle, entry, launcher, arguments, physical_inputs): ...
    def kv_rows(self, plans): ...
    def kv_placements(self, plans): ...
    def place(self, kernel): ...
    def bind(self, plan, kernel): ...
    def enter_phase(self, phase, send): ...
    def scratch_bytes(self) -> int: ...
    def pack(self, key, start, stop): ...
    def drop(self, handle): ...
    def prepare_kv(self, kernel, cache, start, stop): ...
    def run(self, kernel, matrices, output) -> dict: ...
    def free(self): ...
    def stats(self, native=True) -> dict: ...


class DeviceRow(ctypes.Structure):
    # pim_device.h의 pim_device_row와 같은 배치
    _fields_ = [("offset", ctypes.c_uint64), ("start", ctypes.c_uint64), ("bytes", ctypes.c_uint64),
                ("hosts", ctypes.c_void_p)]


def device_functions(library):
    """Declare the Device ABI (pim_device.h) on a target's native runtime."""
    uint32, uint64, pointer = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
    signatures = {
        "pim_device_open": ([uint32, uint32], uint32),
        "pim_device_close": ([], None),
        "pim_device_region_create": ([uint32, uint64, uint64, uint64, ctypes.POINTER(uint64),
                                      ctypes.POINTER(uint64), ctypes.POINTER(pointer)], pointer),
        "pim_device_region_destroy": ([pointer], None),
        "pim_device_image_create": ([uint64], pointer),
        "pim_device_image_destroy": ([pointer, uint64], None),
        "pim_device_push": ([ctypes.POINTER(DeviceRow), ctypes.c_size_t], uint64),
    }
    for name, (arguments, returns) in signatures.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = returns


def kernel_operands(kernel, library):
    """Memory-table kind and per-unit bytes of every operand of a kernel's generated code.

    Kernel ABI: the generated code exports pim_kernel_operand_count and, per operand,
    pim_kernel_operand_bytes (per unit), _argument (the host argument that fills it, -1
    for none), _output (1 if the kernel writes it back to the host) and _state (0 none; 1 the
    kernel keeps it between runs, laid out on the host and sent when its phase is entered;
    2 kept on the device only). An argument is a GEMM operand
    (kernel.pointer_operands): the one that reads the key/value cache is KEY/VALUE, a
    weight is WEIGHT and any other is INPUT.
    """
    count = ctypes.c_uint32.in_dll(library, "pim_kernel_operand_count").value
    columns = [tuple((ctypes.c_int64 * count).in_dll(library, f"pim_kernel_operand_{name}"))
               for name in ("bytes", "argument", "output", "state")]
    operands = []
    for size, argument, output, state in zip(*columns):
        operand = kernel.pointer_operands.get(argument)
        if kernel.kv is not None and operand == kernel.kv[0]:
            kind = kernel.kv[1]
        elif operand in (0, 1) and kernel.weight_mask[operand]:
            kind = WEIGHT
        elif state:
            kind = STATE
        elif output:
            kind = OUTPUT
        else:
            kind = INPUT
        operands.append((kind, size))
    if kernel.kv is not None and [kind for kind, _ in operands].count(kernel.kv[1]) != 1:
        raise ValueError(f"{kernel.name}: exactly one operand must read the {kernel.kv[1]} cache; "
                         f"the generated code has {operands}")
    return tuple(operands)


# target 이름 -> (module, Device class)
DEVICES = {"upmem": (".upmem_device", "UPMEMDevice"), "aimx": (".aimx_device", "AiMXDevice")}


def create_device(spec, session) -> Device:
    target = spec.common_profile.target
    if target not in DEVICES:
        raise NotImplementedError(f"{target}: the model path has no device")
    module, name = DEVICES[target]
    device = getattr(importlib.import_module(module, __package__), name)(spec, session)
    device_functions(device.library)
    return device


# GroupLoader가 누적하는 통계 이름. session이 통계를 합칠 때도 같은 이름을 쓴다.
GROUP_LOAD_STATS = ("weight_uploads", "pack_wall_ms", "background_pack_ms", "upload_wall_ms",
                    "group0_pack_ms", "group0_upload_ms", "entry_pack_ms", "entry_upload_ms")


def group_order(memory):
    """(phase, group) keys in the order one request enters them."""
    return [(phase, group) for phase, layout in memory.phases.items()
            for group in range(layout.groups)]


class GroupLoader:
    """Upload the weights of one layer group when the group is entered, for one request.

    The loader keeps no state of the weights: which rows are on the device and which have a
    host copy is in the memory table, which the loader reads and the session updates. The
    loader decides only the order and the time. order lists the (phase, group) keys in the
    order a request enters them. rows(key) are a group's weight rows and packable(key) the
    rows one pack lays out together ([] when push packs the group region by region).
    pack(key, rows) lays rows that the table marks packing out in host memory; it never
    touches the device, so it runs on a background thread while the previous group computes
    (computation and transfers to one device cannot overlap). push(key) uploads the group and
    release(key) frees its host copy. Entering a key whose rows are on the device does
    nothing; otherwise it takes the host copy (waiting in the table for the background pack,
    or packing now), pushes and releases it, then starts packing the next key of order; the
    last group of a phase is followed by the first group of the next phase, whose push then
    overwrites the previous phase. The last phase runs again and again (one decode step per
    generated token), so its last group is followed by its own first group. The first key
    has nothing to hide behind, so its pack and push are also accumulated apart (group0_*),
    to be subtracted from a request time. A phase with one group is pushed only when it is
    entered (the first request, or after another phase overwrote it) and then stays; its pack
    and push are also accumulated apart (entry_*), the setup that the selection leaves out
    (model_compile.select_configs). prefetch False packs every group when it is
    entered, with nothing in the background. keep holds every host copy instead of releasing
    it, so a group entered again is only pushed; its host copies stay until close (the
    phase's weight bytes). A model of one phase and one group is the exception: its weights
    stay on the device once pushed, so its copy is released even with keep. record(lane,
    start_ns, end_ns, **fields) takes the start and end
    (perf_counter_ns) of every pack and push for the timeline (PIMSession.record).
    """

    def __init__(self, memory, rows, packable, order, pack, push, release, record, prefetch=True, keep=False):
        self.memory = memory
        self.rows = rows
        self.packable = packable
        self.order = order
        # 마지막 phase의 첫 group. 마지막 phase의 마지막 group 다음에 다시 들어간다.
        self.repeat_from = next(key for key in order if key[0] == order[-1][0])
        self.single_group_phases = {phase for phase, _ in order if (phase, 1) not in order}
        self.pack = pack
        self.push = push
        self.release = release
        self.record = record
        self.prefetch_next = prefetch
        self.keep = keep
        # 다음 group을 pack하는 background 작업: (group, 그 행들, thread, 결과). pack 상태는 memory table에 있다.
        self.prefetch = None
        # weight_uploads는 group 업로드 횟수다. pack_wall_ms는 요청 경로에서 pack에 쓴 시간
        # (직접 pack하거나 background pack을 기다린 시간), background_pack_ms는 실행과 겹쳐 돈
        # pack 시간, upload_wall_ms는 push 시간이다.
        self.totals = dict.fromkeys(GROUP_LOAD_STATS, 0)

    def _start_prefetch(self, key, rows):
        result = {}
        phase, group = key
        # thread를 띄우기 전에 표에 먼저 배치 중으로 적어, 같은 행을 두 번 pack하지 않는다.
        self.memory.begin_pack(rows)

        def work():
            start = time.perf_counter_ns()
            self.pack(key, rows)
            stop = time.perf_counter_ns()
            result["ms"] = (stop - start) / 1e6
            self.record("pack_background", start, stop, phase=phase, group=group)

        thread = Thread(target=work, name=f"pim-pack-{phase}-group{group}")
        thread.start()
        self.prefetch = (key, rows, thread, result)

    def _join_prefetch(self):
        """Wait in the table until the background pack laid its rows out; returns its key."""
        key, rows, thread, result = self.prefetch
        self.memory.wait_packed(rows, thread.is_alive)
        thread.join()
        self.prefetch = None
        self.totals["background_pack_ms"] += result["ms"]
        return key

    def enter(self, key):
        if self.memory.on_device(self.rows(key)):
            return
        start = time.perf_counter_ns()
        rows = self.packable(key)
        # main thread의 pack 구간이 background pack을 기다린 것인지 타임라인에 남긴다. 이 group을 미리 pack하는
        # 중이면 늘 기다리고, 다른 group을 pack하는 중이면 이 group에 보관 중인 host 사본이 없을 때만 기다린다.
        waited_background = self.prefetch is not None and (
            self.prefetch[0] == key or not (rows and self.memory.packed(rows)))
        if waited_background:
            prefetched = self._join_prefetch()
            if prefetched != key:
                self.release(prefetched)
        if rows and not self.memory.packed(rows):
            self.memory.begin_pack(rows)
            self.pack(key, rows)
        packed_at = time.perf_counter_ns()
        self.push(key)
        pushed_at = time.perf_counter_ns()
        pack_ms = (packed_at - start) / 1e6
        upload_ms = (pushed_at - packed_at) / 1e6
        self.record("pack_main", start, packed_at, phase=key[0], group=key[1],
                    waited_background=waited_background)
        self.record("upload", packed_at, pushed_at, phase=key[0], group=key[1])
        # host 사본은 해제한다. 같은 group에 다시 들어가면 다시 pack한다. key가 하나뿐이면 그 weight는 close까지
        # 장치에 남아 다시 올릴 일이 없으므로 keep이어도 놓는다.
        if not self.keep or len(self.order) == 1:
            self.release(key)
        self.totals["pack_wall_ms"] += pack_ms
        self.totals["upload_wall_ms"] += upload_ms
        self.totals["weight_uploads"] += 1
        if key == self.order[0]:
            self.totals["group0_pack_ms"] += pack_ms
            self.totals["group0_upload_ms"] += upload_ms
        if key[0] in self.single_group_phases:
            self.totals["entry_pack_ms"] += pack_ms
            self.totals["entry_upload_ms"] += upload_ms
        if not self.prefetch_next:
            return
        # 이 group이 실행되는 동안 실행 순서의 다음 group을 host에서 미리 pack한다.
        # host 사본이 이미 있거나 pack할 행이 없는 group은 pack하지 않는다.
        position = self.order.index(key)
        if position + 1 < len(self.order):
            following = self.order[position + 1]
        elif key != self.repeat_from:
            following = self.repeat_from
        else:
            return
        following_rows = self.packable(following)
        if following_rows and not self.memory.packed(following_rows):
            self._start_prefetch(following, following_rows)

    def close(self):
        """Finish a background pack and free every host copy of the order's groups; call before
        freeing its kernels."""
        if self.prefetch is not None:
            self._join_prefetch()
        for key in self.order:
            self.release(key)


class CompileInvocation:
    """The compile of one kernel: the Triton launch inside it gives its bundle to the device
    instead of running."""

    def __init__(self, session, kernel, physical_inputs):
        self.session = session
        self.kernel = kernel
        self.physical_inputs = physical_inputs

    def __enter__(self):
        if current_invocation.get() is not None:
            raise RuntimeError("nested PIM compilation invocation")
        self.token = current_invocation.set(self)
        return self

    def __exit__(self, exception_type, exception, traceback):
        current_invocation.reset(self.token)
        return False

    def launch(self, launcher, bundle, entry, grid, arguments):
        kernel = self.kernel
        host_arguments = [arguments[index] for index in launcher.arg_indices]
        # 포인터 인자가 어느 GEMM operand인지: 0/1은 입력, 2는 출력. 포인터 값은 실행마다 채운다.
        kernel.scalar_arguments = []
        kernel.pointer_operands = {}
        for index, (argument, pointer) in enumerate(zip(host_arguments, launcher.arg_is_pointer)):
            if pointer:
                matches = [operand for operand, tensor in enumerate(self.physical_inputs)
                           if tensor.data_ptr() == argument.data_ptr()]
                kernel.pointer_operands[index] = matches[0] if matches else 2
                kernel.scalar_arguments.append(None)
            else:
                kernel.scalar_arguments.append(ctypes.c_int32(int(argument)))
        # host 함수는 kernel 인자 뒤에 grid 세 값을 받는다 (driver의 일반 launch와 같다).
        kernel.scalar_arguments.extend(ctypes.c_int32(size) for size in grid)
        self.session.device.link(kernel, bundle, entry, launcher, host_arguments, self.physical_inputs)


class PIMSession:
    """One compiled model and the device resources it runs on, until close.

    compile() prepares the Torch blocks of every phase before open; entering the
    session then allocates the units and binds them. prepare() does both inside an
    open session. run_model(phase, ...) executes the layers of one phase in order.
    write_kv() queues token positions of a host key/value cache for the device regions
    that the kernels of a layer read in place.
    """

    def __init__(self, spec):
        self.spec = spec
        self.device = None
        # 생명주기: new → compiled → idle → closed
        self.state = "new"
        self.open_ms = 0.0
        self.close_ms = 0.0
        # phase -> 그 phase의 LayerPlan들 (실행 순서)
        self.plans = {}
        self.memory = None
        # (phase, group) -> 그 group의 layer plan들 (실행 순서)
        self.plans_of_group = {}
        # (phase, group) -> 그 group의 weight 행 (offset 순서)
        self.group_rows = {}
        # table을 자른 region들의 (시작 offset, bytes)와 (region 번호, unit) -> Region
        self.chunks = []
        self.regions = {}
        self.loader = None
        # weight 항목 -> operand의 실제 bytes (항목 bytes는 alignment로 올린 값이다). weight 전송은
        # 이만큼만 보낸다. host 열이 가리키는 배치는 operand 크기만큼만 있을 수 있다(AiMX 공유 pool).
        self.operand_bytes = {}
        # state가 장치에 올라가 있는 phase
        self.loaded_phase = None
        # kernel -> [(host cache, start, stop)]: cache를 읽는 다음 실행 전에 보낼 위치
        self.kv_pending = {}
        # (kernel 이름, (M, N, K)) -> 호출 수와 ms 항목. 같은 이름·shape의 layer들이 합쳐진다.
        self.kernel_times = {}
        # "group": layer group에 들어갈 때 그 group의 weight를 올린다. "kernel": kernel을 실행하기
        # 직전에 그 kernel의 weight만 pack해서 올린다 (compile의 weight_upload).
        self.weight_upload = "group"
        # 타임라인: pack, 업로드, program 적재마다 {"lane", "start_ns", "end_ns", ...} (record)
        self.timeline = []
        # release한 모델까지 합친 통계. kv_push_ms는 대기 위치를 반영하고 보낸 시간이다.
        # weight_bytes와 kv_bytes는 pim_device_push가 보낸 bytes(unit 합), weight_pushes는 group 업로드
        # 수, resource_opens/closes는 장치를 열고 닫은 수다. prepack_ms는 요청 전에 모든 group을 pack한 시간,
        # prepack_host_bytes는 그때 host 사본이 차지한 bytes다 (MemoryTable.host_bytes).
        self.totals = {"kv_push_ms": 0.0, "weight_bytes": 0, "kv_bytes": 0, "state_bytes": 0, "weight_pushes": 0,
                       "resource_opens": 0, "resource_closes": 0, "prepack_ms": 0.0, "prepack_host_bytes": 0,
                       **dict.fromkeys(GROUP_LOAD_STATS, 0)}
        self.kv_table = {}

    def _all_plans(self):
        return tuple(plan for plans in self.plans.values() for plan in plans)

    def __enter__(self):
        if self.state not in ("new", "compiled") or current_session.get() is not None:
            raise RuntimeError("a PIMSession must be opened once and cannot be nested")
        start = time.perf_counter_ns()
        if self.device is None:
            self.device = create_device(self.spec, self)
        with ExitStack() as cleanup:
            # 직접 launch(driver.PIMLauncher)가 session이 연 장치를 함께 쓰지 않게 한다.
            cleanup.enter_context(resident_lock)
            self.device.num_units = self.device.library.pim_device_open(
                self.device.first_unit, self.spec.common_profile.num_units)
            self.totals["resource_opens"] += 1
            cleanup.callback(self._close_device)
            # 장치를 놓기 전에 kernel과 region을 먼저 해제한다.
            cleanup.callback(self._free_model)
            if self.state == "compiled":
                # compile time의 artifact와 배치는 그 unit 수를 전제로 만들었다.
                compiled_units = self.spec.common_profile.num_units
                if self.device.num_units != compiled_units:
                    raise ValueError(
                        f"the model was compiled for {compiled_units} units; "
                        f"{self.device.num_units} were allocated")
                self._bind()
            token = current_session.set(self)
            cleanup.callback(current_session.reset, token)
            self.cleanup = cleanup.pop_all()
        self.thread = get_ident()
        self.num_units = self.device.num_units
        self.spec = replace(self.spec, common_profile=replace(
            self.spec.common_profile, num_units=self.num_units))
        self.device.spec = self.spec
        self.state = "idle"
        self.open_ms = (time.perf_counter_ns() - start) / 1e6
        return self

    def compile(self, phases, *, kv_inputs=None, packing=True, stationary=True, keep_packed=False,
                prefetch=True, max_slots=None, even_groups=False, weight_upload="group"):
        """Compile time: prepare the Torch blocks of every phase without allocating device resources.

        phases maps each phase name, in execution order, to (layers, example_inputs,
        configure). kv_inputs maps a phase to kv(index, inputs) -> {KEY/VALUE: tensor}:
        the inputs of layer index that are its host key/value cache, [kv_heads, positions,
        head_dim]; a GEMM operand that is one KV head of it, cache[h], or its transpose reads
        the device cache region in place instead of being sent (write_kv fills the region).
        packing False compiles every GEMM as its own kernel (no FX packing, no instance
        batching; GEMMs that read the device cache stay grouped). stationary False puts all
        layers of a phase in one slot, so every layer uploads its weights when it is entered,
        and the cache must stay on the host (no kv_inputs). keep_packed keeps the host image
        of every layer group once packed, so a group entered again is only uploaded
        (GroupLoader keep). prefetch False packs every layer group when it is entered instead
        of while the previous group computes (GroupLoader prefetch). max_slots bounds the slots
        of every phase (layers per group, plan_memory); even_groups gives every group of a phase
        the same number of layers (plan_memory). weight_upload "kernel" (stationary False
        only) uploads no group when a layer is entered: every kernel packs and uploads its own
        weights right before it runs (run_kernel). The session keeps the
        compiled plans; entering it allocates the units, checks their count against the spec
        and binds the compiled kernels.
        """
        if self.state != "new" or self.device is not None:
            raise RuntimeError("compile a PIMSession once, before opening it")
        if weight_upload not in ("group", "kernel"):
            raise ValueError(f"weight_upload must be 'group' or 'kernel', not {weight_upload!r}")
        if weight_upload == "kernel" and stationary:
            raise ValueError("weight_upload='kernel' uploads every kernel's weights before it runs; "
                             "it needs stationary=False")
        self.weight_upload = weight_upload
        self.device = create_device(self.spec, self)
        self._build(phases, kv_inputs, packing, stationary, keep_packed, prefetch, max_slots, even_groups)
        self.state = "compiled"
        return self.plans

    def prepare(self, phases, *, kv_inputs=None):
        """Export and prepare the Torch blocks of every phase on the session's allocated resources.

        configure(gemms, spec) maps original FX GEMM names to PIMTorchConfig.
        CPU preparation outputs supply the next block's positional inputs.
        kv_inputs is as in compile().
        """
        self._check_owner()
        self._build(phases, kv_inputs, True, True, False, True, None, False)
        self._bind()
        return self.plans

    def _build(self, phases, kv_inputs, packing, stationary, keep_packed, prefetch, max_slots, even_groups):
        """Export, configure, compile and place the layers of every phase; no device access."""
        if not stationary and kv_inputs is not None:
            raise ValueError("stationary=False keeps the key/value cache on the host; pass no kv_inputs")
        if self.memory is not None:
            raise RuntimeError("prepare one model per session; release() the previous one")
        import torch

        from torch_backend.fx_analysis import analyze_fx_gemms
        from torch_backend.model import build_layer_plan

        self.plans = {}
        with torch.no_grad():
            for phase, (layers, example_inputs, configure) in phases.items():
                layers = tuple(layers)
                if not layers:
                    raise ValueError(f"{phase}: a model phase requires at least one layer")
                plans = []
                for index, layer in enumerate(layers):
                    exported = torch.export.export(layer, example_inputs)
                    plan = build_layer_plan(
                        exported, example_inputs,
                        configs=configure(analyze_fx_gemms(exported, allow_bmm=True), self.spec),
                        index=index, spec=self.spec, packing=packing,
                        kv=(None if kv_inputs is None or phase not in kv_inputs
                            else kv_inputs[phase](index, example_inputs)),
                    )
                    plan.phase = phase
                    plan.plan_model(self.spec, self)
                    outputs = plan.compile_cpu()
                    plans.append(plan)
                    example_inputs = outputs if isinstance(outputs, tuple) else (outputs,)
                self.plans[phase] = tuple(plans)

        profile = self.spec.common_profile
        all_plans = list(self._all_plans())
        self.memory = plan_memory(
            UnitResources(profile.num_units, profile.banks_per_unit * profile.bank_capacity_limit_bytes),
            {phase: self.requirements(plans) for phase, plans in self.plans.items()},
            shared_slot=not stationary, kv_row_bytes=self.device.kv_rows(all_plans),
            kv_placements=self.device.kv_placements(all_plans), max_slots=max_slots, even_groups=even_groups)
        self._place(keep_packed, prefetch)

    def requirements(self, plans):
        """Per-unit bytes of every kernel operand, rounded up to the device alignment."""
        alignment = self.device.alignment
        return [
            KernelRequirement(plan.index, kernel.name, tuple(
                OperandRequirement(index, kind, -(-size // alignment) * alignment)
                for index, (kind, size) in enumerate(kernel.operands)))
            for plan in plans for kernel in plan.kernels
        ]

    def _place(self, keep_packed, prefetch):
        """Compile time: table entries of every kernel, layer groups, regions."""
        memory = self.memory
        for plan in self._all_plans():
            layout = memory.phases[plan.phase]
            group = layout.group_of_layer[plan.index]
            self.plans_of_group.setdefault((plan.phase, group), []).append(plan)
            for kernel in plan.kernels:
                kernel.entries = tuple(memory.entries[(plan.phase, plan.index, kernel.name, index)]
                                       for index in range(len(kernel.operands)))
                self.operand_bytes.update((entry, size) for entry, (kind, size) in zip(kernel.entries, kernel.operands)
                                         if kind == WEIGHT)
                self.device.place(kernel)
            plan.weight_bytes_per_unit = sum(size for kernel in plan.kernels
                                             for kind, size in kernel.operands if kind == WEIGHT)
            plan.backend_plan = {
                "phase": plan.phase,
                "slot": layout.slot_of_layer[plan.index],
                "group": group,
                "weight_bytes": plan.weight_bytes_per_unit,
                "state_bytes": sum(size for kernel in plan.kernels
                                   for kind, size in kernel.operands if kind == STATE),
                "scratch_bytes": layout.scratch_bytes,
                "bytes_per_unit": memory.bytes_per_unit,
            }
        self.group_rows = {key: self._weight_entries(key, 0, memory.capacity_bytes) for key in group_order(memory)}
        # 상주가 없는 배치(shared_slot)는 layer마다 그 자리에서 pack하고 올린다.
        self.loader = GroupLoader(memory, self._group_rows, self._packable, group_order(memory), self._pack,
                                  self._push_group, self._release_group, self.record,
                                  prefetch=prefetch and not memory.shared_slot, keep=keep_packed)
        self.chunks = self._chunks()

    def _chunks(self):
        """Regions of the table, each at most the device's region_limit bytes.

        A region may end only where no buffer of any phase and no cache entry continues, so
        every buffer lies in one region. The phase areas and the cache are cut apart unless
        a phase area reaches into the cache range (a phase run before the cache is written).
        """
        memory = self.memory
        limit = self.device.region_limit
        # phase마다 영역 끝과 조각(slot weight, slot state, cache kernel state, scratch) 경계
        phases = [(layout.bytes, {0, *accumulate((*layout.slot_weight_bytes, *layout.slot_state_bytes,
                                                    *layout.kv_kernel_state_bytes, layout.scratch_bytes))})
                  for layout in memory.phases.values()]
        entries = [entry for key, entry in memory.entries.items() if key[0] == "kv"]
        phase_end = max(end for end, _ in phases)
        if not memory.kv_bytes:
            spans = [(0, phase_end)]
        elif memory.kv_base < phase_end:
            spans = [(0, memory.capacity_bytes)]
        else:
            spans = [(0, phase_end), (memory.kv_base, memory.capacity_bytes)]
        cuts = sorted(set().union(*(edges for _, edges in phases),
                                  (edge for entry in entries for edge in (entry.offset, entry.offset + entry.bytes)),
                                  (edge for span in spans for edge in span)))

        def allowed(cut):
            return (all(cut >= end or cut in edges for end, edges in phases)
                    and not any(entry.offset < cut < entry.offset + entry.bytes for entry in entries))

        chunks = []
        for begin, end in spans:
            start = begin
            while start < end:
                reachable = [cut for cut in cuts if start < cut <= min(start + limit, end) and allowed(cut)]
                if not reachable:
                    raise ValueError(f"the memory table from offset {start} holds a buffer larger than one "
                                     f"region ({limit} bytes)")
                chunks.append((start, max(reachable) - start))
                start = max(reachable)
        return chunks

    def _bind(self):
        """Open: allocate the regions on every unit, bind every kernel, load the first phase's state."""
        library = self.device.library
        self.regions = {}
        for unit in range(self.device.num_units):
            for index, (start, size) in enumerate(self.chunks):
                va, pa, host = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_void_p()
                handle = library.pim_device_region_create(unit, start, size, self.device.alignment,
                                                         ctypes.byref(va), ctypes.byref(pa), ctypes.byref(host))
                self.regions[(index, unit)] = Region(start, size, va.value, pa.value, host.value, handle)
        for plan in self._all_plans():
            for kernel in plan.kernels:
                self.device.bind(plan, kernel)
        scratch_bytes = self.device.scratch_bytes()
        if scratch_bytes:
            self.memory.scratch = (library.pim_device_image_create(scratch_bytes), scratch_bytes)
        self._load_phase(next(iter(self.memory.phases)))

    def region(self, entry, unit):
        """The Region holding a table entry on one unit."""
        index = bisect_right([start for start, _ in self.chunks], entry.offset) - 1
        return self.regions[(index, unit)]

    def address(self, entry, unit, field="va"):
        """va, pa or host (shadow) address of a table entry on one unit."""
        region = self.region(entry, unit)
        return getattr(region, field) + entry.offset - region.start

    def _load_phase(self, phase):
        # phase 영역은 offset 0부터 겹쳐 쓰므로, phase가 바뀌면 target이 그 phase를 준비한다.
        # host 열을 채운 state 항목(AiMX descriptor chain)은 target이 _push_state로 보낸다.
        # 그 영역에 있던 다른 phase의 행은 memory table에서 장치에 없는 것으로 바뀐다.
        start = time.perf_counter_ns()
        self.memory.enter_phase(phase)
        self.device.enter_phase(phase, self._push_state)
        self.record("program_load", start, time.perf_counter_ns(), phase=phase)
        self.loaded_phase = phase

    def _push_state(self, rows, columns, copy):
        """Send state rows that the device laid out on the host (AiMX descriptor chains) as one host
        copy: the table holds their host column until the push ends, then gives the copy back."""
        self.memory.begin_pack(rows)
        self.memory.finish_pack(rows, columns, copy)
        self.memory.begin_push(rows)
        self.totals["state_bytes"] += self._push([(row, 0, row.bytes) for row in rows])
        self.memory.finish_push(rows)
        self.memory.release(rows)

    def run_model(self, phase, *inputs, after_layer=None):
        """Chain the prepared blocks of one phase; tuple outputs become the next block's inputs.

        after_layer(index, outputs), if given, runs after every layer, before the next.
        """
        self._check_owner()
        if phase not in self.plans:
            raise RuntimeError(f"phase {phase!r} is not prepared; prepared: {list(self.plans)}")
        if phase != self.loaded_phase:
            self._load_phase(phase)
        for plan in self.plans[phase]:
            self.enter_layer(plan)
            outputs = plan.run_model(*inputs)
            if after_layer is not None:
                after_layer(plan.index, outputs)
            inputs = outputs if isinstance(outputs, tuple) else (outputs,)
        return outputs

    def enter_layer(self, plan):
        """Upload the layer's group when it changes (the pack usually finished during the previous group).

        With weight_upload "kernel" nothing is uploaded here; run_kernel uploads every kernel's weights."""
        if self.weight_upload == "group":
            self.loader.enter((plan.phase, self.memory.phases[plan.phase].group_of_layer[plan.index]))

    def prepack(self):
        """Before the first request: lay every layer group's weights out on the host and keep them, so
        entering a group only pushes it, as compile_model's U assumes. Needs keep_packed and group
        uploads; the copies stay until release or close (a model of one group gives its copy back
        once pushed, GroupLoader)."""
        self._check_owner()
        if not self.loader.keep or self.weight_upload != "group":
            raise RuntimeError("prepack keeps every group's host copy: compile with keep_packed=True "
                               "and weight_upload='group'")
        start = time.perf_counter_ns()
        for key in group_order(self.memory):
            for piece in self._pieces(key):
                packing_at = time.perf_counter_ns()
                self.memory.begin_pack(piece)
                self._pack(key, piece)
                self.record("prepack", packing_at, time.perf_counter_ns(), phase=key[0], group=key[1])
        self.totals["prepack_ms"] += (time.perf_counter_ns() - start) / 1e6
        self.totals["prepack_host_bytes"] = self.memory.host_bytes(self.operand_bytes)

    def record(self, lane, start_ns, end_ns, **fields):
        """One timeline event: start and end in perf_counter_ns (CLOCK_MONOTONIC on Linux, the same
        clock on every thread). A background pack thread appends too; list.append is atomic."""
        self.timeline.append({"lane": lane, "start_ns": start_ns, "end_ns": end_ns, **fields})

    def _upload_kernel(self, kernel):
        """weight_upload "kernel": pack the kernel's weight entries on the host, upload and free them."""
        weights = [entry for entry in kernel.entries if entry.kind == WEIGHT]
        if not weights:
            return
        key = (weights[0].phase, weights[0].group)
        # 이 kernel의 weight 항목만 담는 table 구간. 같은 layer의 다른 kernel 항목은 구간 밖에 있다.
        rows = self._weight_entries(key, min(entry.offset for entry in weights),
                                    max(entry.offset + entry.bytes for entry in weights))
        start = time.perf_counter_ns()
        self.memory.begin_pack(rows)
        self._pack(key, rows)
        packed_at = time.perf_counter_ns()
        self._push_weights(rows)
        pushed_at = time.perf_counter_ns()
        self.memory.release(rows)
        self.totals["pack_wall_ms"] += (packed_at - start) / 1e6
        self.totals["upload_wall_ms"] += (pushed_at - packed_at) / 1e6
        self.totals["weight_uploads"] += 1
        self.totals["weight_pushes"] += 1
        layer = weights[0].layer
        self.record("pack_main", start, packed_at, phase=key[0], group=key[1], layer=layer, kernel=kernel.name,
                    waited_background=False)
        self.record("upload", packed_at, pushed_at, phase=key[0], group=key[1], layer=layer, kernel=kernel.name)

    def _weight_entries(self, key, start, stop):
        """The WEIGHT entries of layer group key in the table range [start, stop), by offset."""
        phase, group = key
        return sorted({entry for entry in self.memory.entries.values()
                       if entry.kind == WEIGHT and entry.phase == phase and entry.group == group
                       and start <= entry.offset < stop}, key=lambda entry: entry.offset)

    def _group_rows(self, key):
        """GroupLoader rows: every weight row of a layer group; _place gathers them once, since the
        loader asks on every layer."""
        return self.group_rows[key]

    def _packable(self, key):
        """GroupLoader packable: the weight rows of a group that one pack lays out together.

        A phase's only group that spans several regions holds every layer's weights, so
        _push_group packs it one region at a time instead and the host holds one region of
        it, not the whole phase ([] here). A group within one region is packed whole.
        """
        rows = self._group_rows(key)
        if (rows and self.memory.phases[key[0]].groups == 1
                and not any(chunk <= rows[0].offset and rows[-1].offset + rows[-1].bytes <= chunk + size
                            for chunk, size in self.chunks)):
            return []
        return rows

    def _pieces(self, key):
        """The weight rows of a group as one pack lays them out: the whole group (_packable), or, for a
        phase's only group that spans regions, its rows in every region."""
        rows = self._packable(key)
        if rows:
            return [rows]
        return [piece for start, size in self.chunks if (piece := self._weight_entries(key, start, start + size))]

    def _pack(self, key, rows):
        """GroupLoader pack: lay rows that the table marks packing out on the host, then give the
        table their host column and the host memory that holds them (the table frees it).

        It may run on a background thread while kernels compute; it never touches the device.
        """
        handle, columns = self.device.pack(key, rows[0].offset, rows[-1].offset + rows[-1].bytes)
        self.memory.finish_pack(rows, columns, HostCopy(handle, self.device.drop))

    def _push_group(self, key):
        """GroupLoader push: send a group's weight rows with their host column."""
        rows = self._packable(key)
        if rows:
            self._push_weights(rows)
        else:
            # 유일한 group이 region 여럿에 걸친다. prepack한 조각은 보내기만 하고, 아니면 region마다
            # pack → push → 해제해 host에 region 하나만 둔다. weight 항목은 region을 넘지 않는다.
            for piece in self._pieces(key):
                if self.memory.packed(piece):
                    self._push_weights(piece)
                    continue
                self.memory.begin_pack(piece)
                self._pack(key, piece)
                self._push_weights(piece)
                self.memory.release(piece)
        self.totals["weight_pushes"] += 1

    def _push_weights(self, rows):
        self.memory.begin_push(rows)
        self.totals["weight_bytes"] += self._push([(entry, 0, self.operand_bytes[entry]) for entry in rows])
        self.memory.finish_push(rows)

    def _release_group(self, key):
        """GroupLoader release: free the host copy of a group (pushed, kept or prefetched and unused)."""
        for piece in self._pieces(key):
            if self.memory.packed(piece):
                self.memory.release(piece)

    def _push(self, rows):
        """Send rows (entry, start, bytes): bytes [start, start + bytes) of a memory-table entry on
        every unit, read from the entry's host column. Returns the bytes sent (unit sum)."""
        if not rows:
            return 0
        units = self.device.num_units
        array = (DeviceRow * len(rows))()
        for row, (entry, start, size) in zip(array, rows):
            hosts = self.memory.hosts[entry]
            if hosts.numel() != units:
                raise ValueError(f"host column of {entry} has {hosts.numel()} units; the session has {units}")
            row.offset, row.start, row.bytes, row.hosts = entry.offset, start, size, hosts.data_ptr()
        return self.device.library.pim_device_push(array, len(rows))

    def write_kv(self, layer, kind, cache, start, stop):
        """Queue positions [start, stop) of a host cache for the device region of (layer, kind).

        cache is the whole host cache of that layer and kind, [kv_heads, positions, head_dim],
        as the kv_inputs of compile() return it; instance i of a kernel reads the columns
        kernel.kv_windows[i] of its token-row view (residency.token_rows), or their transpose
        (residency.token_columns). Right before the next run of a kernel that reads the cache, the device prepares the
        host column of the rows that hold every queued range (device.prepare_kv) and the session
        sends those rows; cache must keep the positions until then.
        """
        self._check_owner()
        kernels = [kernel for plans in self.plans.values() for plan in plans if plan.index == layer
                   for kernel in plan.kernels if kernel.kv is not None and kernel.kv[1] == kind]
        if not kernels:
            raise ValueError(f"no kernel of layer {layer} reads the {kind} cache")
        for kernel in kernels:
            operand, _, transposed = kernel.kv
            m, n, k = kernel.shape
            rows, cols = (m, k) if operand == 0 else (k, n)
            positions, head_dim = cache.shape[1:]
            # 전치면 B의 행이 head 원소, 열이 window의 모든 head의 token이다 (residency.token_columns).
            shapes = {(head_dim, (window_stop - window_start) // head_dim * positions) if transposed
                      else (positions, window_stop - window_start)
                      for window_start, window_stop in kernel.kv_windows}
            if (shapes != {(rows, cols)}
                    or max(window_stop for _, window_stop in kernel.kv_windows) > cache.shape[0] * head_dim):
                raise ValueError(f"{kernel.name}: cache {tuple(cache.shape)} with windows {kernel.kv_windows} "
                                 f"does not match operand {operand} of (M, N, K) = {kernel.shape}")
            if not 0 <= start < stop <= positions:
                raise ValueError(f"positions [{start}, {stop}) are outside the cache of {positions}")
            # target의 flush 위치 수 단위로만 보낸다. 나머지 위치는 host에 남는다(호출자가 계산).
            flush = self.device.kv_flush_positions
            if flush is not None and (start % flush or stop % flush):
                raise ValueError(f"positions [{start}, {stop}) are not whole flushes of {flush} positions "
                                 f"(design/KVCache_Common.md §5)")
            self.kv_pending.setdefault(kernel, []).append((cache, start, stop))

    def compile_invocation(self, kernel, physical_inputs):
        return CompileInvocation(self, kernel, physical_inputs)

    def run_kernel(self, kernel, matrices, output):
        times = self.kernel_times.setdefault((kernel.name, tuple(kernel.shape)),
                                             {"calls": 0, "invoke_ms": 0.0, "kv_push_ms": 0.0})
        if kernel.kv is not None and self.kv_pending:
            # cache를 읽는 kernel이 처음 돌기 전에, 모든 layer의 대기 위치를 담은 줄을 그 host 열에서 보낸다.
            # 영역을 공유하는 layer들의 줄은 offset이 같으므로 한 번만 보낸다.
            start = time.perf_counter_ns()
            columns = {}
            for pending, writes in self.kv_pending.items():
                layer = pending.entries[0].layer
                for cache, write_start, write_stop in writes:
                    for row, column in self.device.prepare_kv(pending, cache, write_start, write_stop).items():
                        entry = self.memory.entries[("kv_row", layer, pending.kv[1], row)]
                        columns[entry.offset] = (entry, column)
            self.kv_pending.clear()
            rows = [columns[offset] for offset in sorted(columns)]
            self.memory.point(dict(rows))
            self.totals["kv_bytes"] += self._push([(entry, 0, entry.bytes) for entry, _ in rows])
            push_ms = (time.perf_counter_ns() - start) / 1e6
            self.totals["kv_push_ms"] += push_ms
            times["kv_push_ms"] += push_ms
        if self.weight_upload == "kernel":
            self._upload_kernel(kernel)
        self.memory.use_scratch(kernel.name)
        for name, milliseconds in self.device.run(kernel, matrices, output).items():
            times[name] = times.get(name, 0.0) + milliseconds
        self.memory.leave_scratch()
        times["calls"] += 1

    def release(self):
        """Release the prepared layers and keep the units allocated; prepare() can follow."""
        self._check_owner()
        self._free_model()

    def _free_model(self):
        # background pack이 kernel의 host 자원을 쓰고 있을 수 있으므로 loader를 먼저 닫는다. 닫으면 memory
        # table이 남은 host 사본을 모두 해제한다.
        if self.loader is not None:
            self.loader.close()
            for name, value in self.loader.totals.items():
                self.totals[name] += value
        if self.memory is not None and self.memory.scratch is not None:
            self.device.library.pim_device_image_destroy(*self.memory.scratch)
        self.device.free()
        # context가 region 안의 buffer를 가리키므로 kernel을 먼저 해제한다.
        for region in self.regions.values():
            self.device.library.pim_device_region_destroy(region.handle)
        self.plans = {}
        self.memory = None
        self.plans_of_group = {}
        self.group_rows = {}
        self.operand_bytes = {}
        self.chunks = []
        self.regions = {}
        self.loader = None
        self.loaded_phase = None
        self.kv_pending = {}
        self.kernel_times = {}

    def reserve_kv(self, layer_id, shape, dtype):
        """Reserve CPU KV storage once; sequence capacity is the penultimate axis."""
        import torch

        self._check_owner()
        if len(shape) < 2 or min(shape) < 1:
            raise ValueError("KV storage requires positive shape and sequence/feature axes")
        if layer_id in self.kv_table:
            raise ValueError("KV storage is already reserved for this layer")
        self.kv_table[layer_id] = {
            "key": torch.empty(shape, dtype=dtype),
            "value": torch.empty(shape, dtype=dtype),
            "capacity": shape[-2],
            "length": 0,
        }

    def append_kv(self, layer_id, key, value):
        cache = self.kv_table[layer_id]
        end = cache["length"] + key.shape[-2]
        if end > cache["capacity"]:
            raise ValueError("KV append exceeds the reserved sequence capacity")
        cache["key"][..., cache["length"]:end, :].copy_(key)
        cache["value"][..., cache["length"]:end, :].copy_(value)
        cache["length"] = end

    def kv_view(self, layer_id):
        cache = self.kv_table[layer_id]
        return (cache["key"][..., :cache["length"], :],
                cache["value"][..., :cache["length"], :])

    def _check_owner(self):
        if current_session.get() is not self or get_ident() != self.thread:
            raise RuntimeError("PIMSession must be used by its owning thread and context")

    def memory_table(self, units=None):
        """One row per table entry and unit (every unit if units is None) with its device address."""
        self._check_owner()
        return [{"unit": unit, "kind": entry.kind, "phase": entry.phase, "layer": entry.layer,
                 "kernel": entry.kernel, "operand": entry.operand, "slot": entry.slot, "group": entry.group,
                 "offset": entry.offset, "bytes": entry.bytes, "address": self.address(entry, unit, "pa")}
                for unit in (range(self.device.num_units) if units is None else units)
                for entry in self.memory.entries.values()]

    def _close_device(self):
        self.device.library.pim_device_close()
        self.totals["resource_closes"] += 1

    def stats(self, native=True):
        """Counters of the session and its device; native=False reads no native statistics."""
        if self.device is None:
            raise RuntimeError("PIMSession has not been opened")
        if self.state != "closed":
            self._check_owner()
        totals = {**self.device.stats(native), **self.totals}
        if self.loader is not None:
            for name, value in self.loader.totals.items():
                totals[name] += value
        return totals

    def close(self):
        if self.state == "closed":
            return
        self._check_owner()
        start = time.perf_counter_ns()
        self.cleanup.close()
        self.close_ms = (time.perf_counter_ns() - start) / 1e6
        self.state = "closed"
        self.kv_table.clear()

    def __exit__(self, exception_type, exception, traceback):
        self.close()
        return False
