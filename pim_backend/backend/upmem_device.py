"""UPMEM device of a PIMSession: phase programs and the generated host code of kernels.

Compile time (link, place) builds the model host and the DPU body of every kernel and
gives the kernel its kind, the number of its body in the program of its phase; kernels
with the same body share it. The session opens the DPU set and its regions through the
Device ABI of libupmem_runtime.so (pim_device.h); bind() creates the native kernel handles
on it with the kind and the MRAM addresses of the kernel's table entries; the generated
host sends the kind and the MRAM offsets (address - MRAM_BASE) in the metadata header of
every launch. The first enter_phase builds
one DPU program per phase, and enter_phase loads the program of the phase, so running a
kernel loads nothing. Every DPU has the same MRAM layout, so a region is the table range
itself at MRAM_BASE + offset and needs no allocation. Programs live in IRAM, so the MRAM
table holds no state.

pack lays a group's weights out in host images it allocates with the Device ABI, one per
kernel, and hands them to the memory table, which frees them (drop) when no row points into
them; the host column of a weight entry points every DPU at its block, so DPUs that hold the
same weights share one block. Kernel inputs and outputs are laid out in the memory table's
host scratch, one buffer for every kernel. The native kernel allocates no host memory.

The key/value cache (kv_rows, design/KVCache_Common.md §7): an instance of a cache kernel
takes the DPUs of its head group, and position p is on DPU p mod (DPUs per head) as row
p ÷ (DPUs per head) of that DPU's tile, for K and V alike: both tiles are [position,
head_dim] in host order (QK a matvec over K, SV a vecmat over V). Every row has a table
entry at the same MRAM offset on every DPU, whose host column points each DPU at the host
cache row it keeps there, so a flush of (DPUs per head) positions sends one row of every
cache matrix to every DPU straight from the host cache.
"""

import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time

from triton.runtime.cache import get_cache_manager

from .compiler import _run_translate
from .residency import (
    INPUT as INPUT_KIND, KEY, OUTPUT as OUTPUT_KIND, VALUE, WEIGHT as WEIGHT_KIND,
)
from .runtime import kernel_operands
from .upmem_artifact import (
    INPUT, KV, MRAM_BASE, OUTPUT, WEIGHT, Binding, TransferStats, _build_phase_program,
)


# memory table 종류 -> upmem_model binding 역할 (upmem_resident.h)
KIND_ROLES = {WEIGHT_KIND: WEIGHT, INPUT_KIND: INPUT, OUTPUT_KIND: OUTPUT, KEY: KV, VALUE: KV}

# upmem_model.h UPMEM_MODEL_PACK: weight를 pool에 배치만 하고 보내지 않는다.
PACK = 2


def _build_model_host(bundle, runtime_path):
    from .driver import _upmem_host_flags

    source = _run_translate(bundle["target_ir"], "--upmem-to-model-host")
    directory = Path(__file__).resolve().parent
    key = hashlib.sha256((source + runtime_path
                          + (directory / "upmem_model.h").read_text()).encode()).hexdigest()
    cache = get_cache_manager(key)
    path = cache.get_file("model_host.so")
    if path is not None:
        return path
    with tempfile.TemporaryDirectory() as build_dir:
        cpp = Path(build_dir, "model.cpp")
        library = Path(build_dir, "model_host.so")
        cpp.write_text(source)
        subprocess.check_call([
            "g++", "-O2", "-std=c++17", "-fPIC", "-shared", "-fopenmp",
            f"-I{directory}", str(cpp), *_upmem_host_flags(), runtime_path,
            "-Wl,-rpath," + str(Path(runtime_path).parent), "-o", str(library),
        ])
        return cache.put(library.read_bytes(), "model_host.so", binary=True)


class UPMEMDevice:
    # MRAM symbol은 8 bytes 배수다 (upmem_artifact). region 하나가 MRAM 전체를 덮을 수 있다.
    alignment = 8
    # DPU 집합은 번호를 골라 잡지 않는다.
    first_unit = 0

    def __init__(self, spec, session):
        from .driver import _build_upmem_runtime

        self.spec = spec
        self.session = session
        profile = spec.common_profile
        self.region_limit = profile.banks_per_unit * profile.bank_capacity_limit_bytes
        self.path = _build_upmem_runtime()
        self.library = ctypes.CDLL(self.path)
        pointer = ctypes.c_void_p
        uint = ctypes.c_uint32
        uints = ctypes.POINTER(uint)
        signatures = {
            "upmem_runtime_load": ([ctypes.c_char_p], ctypes.c_int),
            "upmem_model_create": ([uint, uint, uint, uints, uints, uints, uints, uints,
                                    ctypes.POINTER(ctypes.c_uint64), uints, uint, uint, uint], pointer),
            "upmem_model_arguments": ([pointer, ctypes.POINTER(pointer), uint], None),
            "upmem_model_stats": ([pointer, ctypes.POINTER(TransferStats)], None),
            "upmem_model_mapping": ([pointer, uints], None),
            "upmem_model_close": ([pointer], None),
            "upmem_model_scratch_bytes": ([pointer], ctypes.c_uint64),
            "upmem_model_weight_bytes": ([pointer], ctypes.c_uint64),
            "upmem_model_pools_acquire": ([pointer, pointer, pointer], None),
            "upmem_model_unit_hosts": ([pointer, uint, pointer], None),
        }
        for name, (arguments, returns) in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = returns
        self.num_units = 0
        # handle을 가진 kernel
        self.kernels = []
        # 해제한 kernel handle의 native 전송 통계 (release한 모델까지 합친다)
        self.closed = {name: 0 for name, _ in TransferStats._fields_}
        # program_load_ms는 phase 진입 시 IRAM program 적재 시간, invoke_ms는 host pool 준비부터
        # 입력 전송·실행·출력 회수까지 native 호출 시간이다.
        self.totals = {"program_loads": 0, "device_compiles": 0, "program_load_ms": 0.0, "invoke_ms": 0.0}
        # phase -> DPU body 원본 목록 (번호가 kind)과 그 tasklet 수. place가 채운다.
        self.phase_bodies = {}
        self.phase_tasklets = {}
        # phase -> DPU program 경로. 처음 enter_phase가 모든 phase를 build한다.
        self.programs = {}
        # key/value cache 배치 (kv_rows): flush 위치 수(head 하나의 DPU 수)와 DPU당 줄 수
        self.kv_flush_positions = None
        self.kv_device_rows = None
        # cache kernel -> (host cache 주소, 줄마다 DPU별 host 주소 [줄, DPU]). 요청마다 cache가 바뀌면 다시 채운다.
        self.kv_hosts = {}

    def link(self, kernel, bundle, entry, launcher, arguments, physical_inputs):
        kernel.bundle = bundle
        kernel.library = ctypes.CDLL(_build_model_host(bundle, self.path))
        kernel.function = getattr(kernel.library, entry)
        kernel.function.argtypes = [ctypes.c_void_p] + [
            ctypes.c_void_p if pointer else ctypes.c_int32
            for pointer in launcher.arg_is_pointer
        ] + [ctypes.c_int32] * 3
        kernel.function.restype = None
        # memory table 종류와 unit당 bytes (생성 model host의 operand 표). 입력·출력 scratch는 모든
        # kernel이 같은 영역을 처음부터 쓰고, cache operand는 그 layer의 KEY/VALUE 영역을 읽는다.
        kernel.operands = kernel_operands(kernel, kernel.library)
        # operand 표의 순서가 생성 host의 binding 번호이고, metadata 머리의 주소 순서다.
        kernel.bindings = tuple(Binding(size, KIND_ROLES[kind]) for kind, size in kernel.operands)
        # phase program에 들어갈 DPU body. binding의 MRAM 주소는 metadata 머리로 받는다.
        kernel.device_source = _run_translate(bundle["target_ir"], "--upmem-to-model-device")

    def kv_rows(self, plans):
        """Bytes of one key/value cache row, or None without a cache kernel.

        A cache kernel instance takes the devices of its head group along the position axis
        (UPMEMModel.resident_operand_config): position p is on device p mod devices, as row
        p ÷ devices of that device's tile (width 1, design/KVCache_Common.md §7). The kernel
        computes over its rows in device order, so a device's positions are its one Execution
        Tile; kv_row_positions[r] is the position of kernel row r and kv_position_rows the
        inverse (PIMKernel.forward reorders the inputs and outputs that run along positions).
        A flush is devices positions: one row of every cache matrix on every DPU."""
        import torch

        kernels = [kernel for plan in plans for kernel in plan.kernels if kernel.kv is not None]
        if not kernels:
            return None
        layouts = set()
        for kernel in kernels:
            _, kind, transposed = kernel.kv
            config = kernel.config
            _, n, k = kernel.shape
            # GEMV 문제의 m은 출력, k는 축소 축이다. 전치 cache operand(QK)면 n이, 아니면(SV) k가 위치다.
            positions, devices = (n, config.p_m) if transposed else (k, config.p_k)
            size, = (size for operand_kind, size in kernel.operands if operand_kind == kind)
            layouts.add((positions, devices, size))
        if len(layouts) != 1:
            raise ValueError(f"cache kernels keep different layouts (positions, devices, bytes per unit): "
                             f"{sorted(layouts)}")
        positions, devices, size = layouts.pop()
        rows = positions // devices
        if positions % devices or size % rows:
            raise ValueError(f"a cache of {positions} positions over {devices} devices with {size} bytes per "
                             f"unit is not whole rows")
        # kernel 행 r = device × rows + j가 위치 j × devices + device다.
        row_positions = torch.arange(positions).reshape(rows, devices).t().reshape(-1)
        position_rows = torch.argsort(row_positions)
        for kernel in kernels:
            kernel.kv_row_positions = row_positions
            kernel.kv_position_rows = position_rows
        self.kv_flush_positions = devices
        self.kv_device_rows = rows
        return {KEY: size // rows, VALUE: size // rows}

    def kv_placements(self, plans):
        return None

    def place(self, kernel):
        """Give the kernel its body in the program of its phase (kind) and the MRAM addresses
        of its table entries."""
        phase = kernel.entries[0].phase
        bodies = self.phase_bodies.setdefault(phase, [])
        if kernel.device_source not in bodies:
            bodies.append(kernel.device_source)
        kernel.kind = bodies.index(kernel.device_source)
        # program 하나는 -DNR_TASKLETS 하나로 build한다.
        tasklets = self.phase_tasklets.setdefault(phase, kernel.bundle["nr_tasklets"])
        if tasklets != kernel.bundle["nr_tasklets"]:
            raise ValueError(f"{phase}: kernel {kernel.name} uses {kernel.bundle['nr_tasklets']} tasklets, "
                             f"the other kernels of the phase {tasklets}")
        kernel.addresses = tuple(MRAM_BASE + entry.offset for entry in kernel.entries)

    def bind(self, plan, kernel):
        uint = ctypes.c_uint32
        pool_count = uint.in_dll(kernel.library, "pim_model_pool_count").value
        pool_bytes = (ctypes.c_uint64 * pool_count).in_dll(kernel.library, "pim_model_pool_bytes")
        pool_bindings = (uint * pool_count).in_dll(kernel.library, "pim_model_pool_bindings")
        mapping = (uint * 3).in_dll(kernel.library, "pim_model_device_mapping")
        metadata_bytes = uint.in_dll(kernel.library, "pim_model_metadata_bytes").value
        config = kernel.config
        kernel.handle = self.library.upmem_model_create(
            kernel.kind, kernel.instance_count, kernel.p_b,
            (uint * 3)(config.p_m, config.p_n, config.p_k), mapping,
            (uint * 3)(*(binding.role for binding in kernel.bindings)),
            (uint * 3)(*kernel.addresses),
            (uint * 3)(*(binding.size for binding in kernel.bindings)),
            pool_bytes, pool_bindings, pool_count, metadata_bytes, len(kernel.scalar_arguments),
        )
        self.kernels.append(kernel)
        kernel.arguments = (ctypes.c_void_p * (kernel.instance_count * len(kernel.scalar_arguments)))()
        kernel.physical_mapping = (uint * self.num_units)()
        self.library.upmem_model_mapping(kernel.handle, kernel.physical_mapping)

    def enter_phase(self, phase, send):
        """Load the DPU program of the phase; UPMEM has no state to send. The first call builds the
        programs of every phase, so running the model compiles nothing. The session enters the first
        phase at open, before any transfer, so transfers always reach DPUs with a program loaded."""
        if not self.programs:
            self.programs = {name: _build_phase_program(bodies, self.phase_tasklets[name], stats=self.totals)
                             for name, bodies in self.phase_bodies.items()}
        start = time.perf_counter_ns()
        self.totals["program_loads"] += self.library.upmem_runtime_load(self.programs[phase].encode())
        self.totals["program_load_ms"] += (time.perf_counter_ns() - start) / 1e6

    def scratch_bytes(self):
        """Host scratch bytes: the largest input and output layout of a bound kernel."""
        return max(self.library.upmem_model_scratch_bytes(kernel.handle) for kernel in self.kernels)

    def pack(self, key, start, stop):
        """Lay the weights of the group's kernels in the table range [start, stop) out in one host
        image per kernel (Device ABI) and read the host column of their weight entries.

        PACK calls only fill host memory (no DPU access), so this may run while DPUs compute.
        Returns ([(image, bytes)], {entry: host column}); the memory table frees the images (drop).
        """
        import torch

        images = []
        columns = {}
        for plan in self.session.plans_of_group[key]:
            for kernel in plan.kernels:
                weights = [(index, entry) for index, (binding, entry) in enumerate(zip(kernel.bindings, kernel.entries))
                           if binding.role == WEIGHT and start <= entry.offset < stop]
                if not weights:
                    continue
                size = self.library.upmem_model_weight_bytes(kernel.handle)
                image = self.library.pim_device_image_create(size)
                images.append((image, size))
                self.library.upmem_model_pools_acquire(kernel.handle, self.session.memory.scratch[0], image)
                self._invoke(kernel, kernel.preparation_matrices, kernel.preparation_output,
                             upload_weights=PACK)
                for index, entry in weights:
                    column = torch.zeros(self.num_units, dtype=torch.int64)
                    self.library.upmem_model_unit_hosts(kernel.handle, index, column.data_ptr())
                    columns[entry] = column
        return images, columns

    def drop(self, images):
        for image, size in images:
            self.library.pim_device_image_destroy(image, size)

    def _invoke(self, kernel, matrices, output, *, upload_weights=0):
        argument_count = len(kernel.scalar_arguments)
        for instance in range(kernel.instance_count):
            tensors = (*matrices[instance], output[instance])
            for argument, operand in kernel.pointer_operands.items():
                kernel.arguments[instance * argument_count + argument] = tensors[operand].data_ptr()
        self.library.upmem_model_arguments(kernel.handle, kernel.arguments, int(upload_weights))
        kernel.function(kernel.handle, *kernel.scalar_arguments)

    def _kv_hosts(self, kernel, cache):
        """Point the host column of every row entry of the kernel's cache at the host cache: on
        DPU d, row j holds position j × devices + (its device) of its instance's KV head."""
        import torch

        memory = self.session.memory
        positions, head_dim = cache.shape[1:]
        if not cache.is_contiguous():
            raise ValueError(f"{kernel.name}: the cache rows point into the host cache, which must be contiguous")
        if any(stop - start != head_dim for start, stop in kernel.kv_windows):
            raise ValueError(f"{kernel.name}: a cache kernel instance reads one KV head; "
                             f"windows {kernel.kv_windows}")
        row_bytes = head_dim * cache.element_size()
        entry = next(entry for entry, (kind, _) in zip(kernel.entries, kernel.operands) if kind == kernel.kv[1])
        if memory.entries[("kv_row", entry.layer, kernel.kv[1], 0)].bytes != row_bytes:
            raise ValueError(f"{kernel.name}: a device row is {memory.entries[('kv_row', entry.layer, kernel.kv[1], 0)].bytes} "
                             f"bytes; a host cache row is {head_dim} x {cache.element_size()} bytes")
        devices = self.kv_flush_positions
        mapping = torch.tensor(list(kernel.physical_mapping), dtype=torch.int64)
        active = mapping != 0xFFFFFFFF
        # 논리 DPU 번호 = instance × devices + device (upmem_bind_instances). 쓰지 않는 DPU는 0을 가리킨다.
        logical = torch.where(active, mapping, 0)
        heads = torch.tensor([start // head_dim for start, _ in kernel.kv_windows], dtype=torch.int64)
        first = cache.data_ptr() + (heads[logical // devices] * positions + logical % devices) * row_bytes
        rows = torch.arange(self.kv_device_rows, dtype=torch.int64)
        columns = torch.where(active, first + rows[:, None] * devices * row_bytes, 0)
        for row in range(self.kv_device_rows):
            memory.hosts[memory.entries[("kv_row", entry.layer, kernel.kv[1], row)]] = columns[row]
        self.kv_hosts[kernel] = (cache.data_ptr(), columns)

    def prepare_kv(self, kernel, cache, start, stop):
        """The rows of positions [start, stop), whole flushes; their host column points at the
        host cache, so nothing is copied."""
        if kernel not in self.kv_hosts or self.kv_hosts[kernel][0] != cache.data_ptr():
            self._kv_hosts(kernel, cache)
        devices = self.kv_flush_positions
        return range(start // devices, stop // devices)

    def run(self, kernel, matrices, output):
        start = time.perf_counter_ns()
        # 입력·출력은 memory table의 host scratch에 놓는다. 실행은 weight를 배치하지 않으므로 weight 버퍼는 넘기지 않는다.
        self.library.upmem_model_pools_acquire(kernel.handle, self.session.memory.scratch[0], None)
        self._invoke(kernel, matrices, output)
        invoke_ms = (time.perf_counter_ns() - start) / 1e6
        self.totals["invoke_ms"] += invoke_ms
        return {"invoke_ms": invoke_ms}

    def _native(self):
        totals = dict(self.closed)
        for kernel in self.kernels:
            stats = TransferStats()
            self.library.upmem_model_stats(kernel.handle, ctypes.byref(stats))
            for name in totals:
                totals[name] += getattr(stats, name)
        return totals

    def free(self):
        self.closed = self._native()
        for kernel in self.kernels:
            self.library.upmem_model_close(kernel.handle)
        self.kernels.clear()
        self.phase_bodies.clear()
        self.phase_tasklets.clear()
        self.programs.clear()
        self.kv_hosts.clear()

    def stats(self, native=True):
        # program_loads는 native 계수가 아니라 Python 계수(실제로 적재한 횟수)를 쓴다.
        return {**(self._native() if native else {}), **self.totals}
