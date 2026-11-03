"""UPMEM device of a PIMSession: kernel programs and their generated host code.

Compile time (link, place) builds the model host of every kernel and links its DPU
program at the MRAM addresses of the memory table without the DPUs. The session opens
the DPU set and its regions through the Device ABI of libupmem_runtime.so (pim_device.h);
bind() creates the native kernel handles on it. Every DPU has the same MRAM layout, so a
region is the table range itself at MRAM_BASE + offset and needs no allocation. Programs
live in IRAM, so the MRAM table holds no state.

pack lays a group's weights out in the kernels' host pools; the host column of a weight
entry points every DPU at its pool block, so DPUs that hold the same weights share one
block. The key/value cache has one host copy of the range [kv_base, capacity) per DPU;
the host column of a cache entry points every DPU into its copy.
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
    INPUT as INPUT_KIND, KEY, OUTPUT as OUTPUT_KIND, VALUE, WEIGHT as WEIGHT_KIND, token_rows,
)
from .runtime import kernel_operands
from .upmem_artifact import (
    INPUT, KV, MRAM_BASE, OUTPUT, WEIGHT, Binding, TransferStats, _build_program,
)


# memory table 종류 -> upmem_model binding 역할 (upmem_resident.h)
KIND_ROLES = {WEIGHT_KIND: WEIGHT, INPUT_KIND: INPUT, OUTPUT_KIND: OUTPUT, KEY: KV, VALUE: KV}

# upmem_model.h UPMEM_MODEL_PACK: weight를 pool에 배치만 하고 보내지 않는다.
PACK = 2
# upmem_model.h UPMEM_MODEL_KV_WRITE: cache operand의 위치 범위만 host 사본에 쓴다.
KV_WRITE = 3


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
            "upmem_model_create": ([uint, uint, uints, uints, uints, uints, uints,
                                    ctypes.POINTER(ctypes.c_uint64), uint, uint, uint], pointer),
            "upmem_model_arguments": ([pointer, ctypes.POINTER(pointer), uint], None),
            "upmem_model_stats": ([pointer, ctypes.POINTER(TransferStats)], None),
            "upmem_model_mapping": ([pointer, uints], None),
            "upmem_model_close": ([pointer], None),
            "upmem_model_pools_acquire": ([pointer], None),
            "upmem_model_pools_release": ([pointer], None),
            "upmem_model_unit_hosts": ([pointer, uint, pointer], None),
            "upmem_model_kv_write": ([pointer, pointer, ctypes.c_uint64, ctypes.c_uint64, uint,
                                      ctypes.c_int64, ctypes.c_int64, ctypes.c_int64], None),
            "upmem_model_kv_written": ([pointer, ctypes.POINTER(ctypes.c_uint64),
                                        ctypes.POINTER(ctypes.c_uint64)], None),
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
        # program_load_ms는 kernel 실행 전 IRAM program 적재 시간, invoke_ms는 host pool 준비부터
        # 입력 전송·실행·출력 회수까지 native 호출 시간이다.
        self.totals = {"program_loads": 0, "device_compiles": 0, "program_load_ms": 0.0, "invoke_ms": 0.0}
        # key/value cache의 host 사본: DPU마다 MRAM [kv_base, capacity)에 있어야 할 bytes를 잇달아 둔
        # pim_device_image. 처음 쓸 때 만든다.
        self.kv_shadow = None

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
        # binding = operand 표의 MRAM symbol과 upmem_model 역할. 순서가 생성 host의 binding 번호다.
        symbols = (ctypes.c_char_p * len(kernel.operands)).in_dll(kernel.library, "pim_kernel_operand_symbol")
        kernel.bindings = tuple(Binding(symbol.decode(), size, KIND_ROLES[kind])
                                for symbol, (kind, size) in zip(symbols, kernel.operands))

    def place(self, kernel):
        """Link the kernel's DPU program at the MRAM addresses of its table entries."""
        kernel.addresses = {binding.symbol: MRAM_BASE + entry.offset
                            for binding, entry in zip(kernel.bindings, kernel.entries)}
        kernel.program = _build_program(kernel.bundle, kernel.addresses, stats=self.totals)

    def bind(self, plan, kernel):
        uint = ctypes.c_uint32
        pool_count = uint.in_dll(kernel.library, "pim_model_pool_count").value
        pool_bytes = (ctypes.c_uint64 * pool_count).in_dll(kernel.library, "pim_model_pool_bytes")
        mapping = (uint * 3).in_dll(kernel.library, "pim_model_device_mapping")
        metadata_bytes = uint.in_dll(kernel.library, "pim_model_metadata_bytes").value
        config = kernel.config
        kernel.handle = self.library.upmem_model_create(
            kernel.instance_count, kernel.p_b,
            (uint * 3)(config.p_m, config.p_n, config.p_k), mapping,
            (uint * 3)(*(binding.role for binding in kernel.bindings)),
            (uint * 3)(*(kernel.addresses[binding.symbol] for binding in kernel.bindings)),
            (uint * 3)(*(binding.size for binding in kernel.bindings)),
            pool_bytes, pool_count, metadata_bytes, len(kernel.scalar_arguments),
        )
        # 처음 묶는 kernel의 program을 적재해 둔다. 전송은 늘 program이 적재된 DPU에 한다
        # (이전에는 group 전송 직전에 그 group 첫 kernel의 program을 적재했다).
        if not self.kernels:
            self._load_program(kernel)
        self.kernels.append(kernel)
        kernel.arguments = (ctypes.c_void_p * (kernel.instance_count * len(kernel.scalar_arguments)))()
        kernel.physical_mapping = (uint * self.num_units)()
        self.library.upmem_model_mapping(kernel.handle, kernel.physical_mapping)

    def enter_phase(self, phase):
        """UPMEM keeps no state in MRAM; run() loads each kernel's program."""

    def pack(self, key, start, stop):
        """Lay the weights of the group's kernels in the table range [start, stop) out in their pools
        and fill the host column of their weight entries.

        PACK calls only fill host pools (no DPU access), so this may run while DPUs compute.
        Returns the kernels whose pools hold the layout, for drop.
        """
        import torch

        hosts = self.session.memory.hosts
        kernels = []
        for plan in self.session.plans_of_group[key]:
            for kernel in plan.kernels:
                weights = [(index, entry) for index, (binding, entry) in enumerate(zip(kernel.bindings, kernel.entries))
                           if binding.role == WEIGHT and start <= entry.offset < stop]
                if not weights:
                    continue
                self.library.upmem_model_pools_acquire(kernel.handle)
                self._invoke(kernel, kernel.preparation_matrices, kernel.preparation_output,
                             upload_weights=PACK)
                for index, entry in weights:
                    column = torch.zeros(self.num_units, dtype=torch.int64)
                    self.library.upmem_model_unit_hosts(kernel.handle, index, column.data_ptr())
                    hosts[entry] = column
                kernels.append(kernel)
        return kernels

    def drop(self, packed):
        for kernel in packed:
            self.library.upmem_model_pools_release(kernel.handle)

    def _load_program(self, kernel):
        self.totals["program_loads"] += self.library.upmem_runtime_load(kernel.program.encode())

    def _invoke(self, kernel, matrices, output, *, upload_weights=0):
        argument_count = len(kernel.scalar_arguments)
        for instance in range(kernel.instance_count):
            tensors = (*matrices[instance], output[instance])
            for argument, operand in kernel.pointer_operands.items():
                kernel.arguments[instance * argument_count + argument] = tensors[operand].data_ptr()
        self.library.upmem_model_arguments(kernel.handle, kernel.arguments, int(upload_weights))
        kernel.function(kernel.handle, *kernel.scalar_arguments)

    def _kv_shadow(self):
        """The cache's host copy; the first call creates it and points the host column of every
        cache entry into it (DPU d at d * kv_bytes + entry offset - kv_base)."""
        import torch

        if self.kv_shadow is None:
            memory = self.session.memory
            self.kv_shadow = self.library.pim_device_image_create(self.num_units * memory.kv_bytes)
            rows = torch.arange(self.num_units, dtype=torch.int64) * memory.kv_bytes + self.kv_shadow
            for key, entry in memory.entries.items():
                if key[0] == "kv":
                    memory.hosts[entry] = rows + (entry.offset - memory.kv_base)
        return self.kv_shadow

    def write_kv(self, kernel, cache, start, stop):
        """Write positions [start, stop) of the host cache into the cache's host copy with the
        kernel's generated code (KV_WRITE); returns the byte span it wrote in the cache entry."""
        memory = self.session.memory
        shadow = self._kv_shadow()
        operand = next(entry for entry, (kind, _) in zip(kernel.entries, kernel.operands) if kind == kernel.kv[1])
        entry = memory.entries[("kv", operand.layer, operand.kind)]
        # kernel은 cache operand를 연속 배치로 compile했다 (PIMKernel.prepare). 위치는 window의 행,
        # 전치 operand에서는 열이다.
        windows = [token_rows(cache, slice(None), *window) for window in kernel.kv_windows]
        operands = [(window.t() if kernel.kv[2] else window).contiguous() for window in windows]
        self.library.upmem_model_kv_write(kernel.handle, shadow, memory.kv_bytes, entry.offset - memory.kv_base,
                                          int(kernel.kv[2]), operands[0].shape[1], start, stop)
        # 다른 operand는 KV_WRITE에서 읽지 않는다. 같은 window를 넘긴다.
        self._invoke(kernel, tuple((operand, operand) for operand in operands), kernel.preparation_output,
                     upload_weights=KV_WRITE)
        first, last = ctypes.c_uint64(), ctypes.c_uint64()
        self.library.upmem_model_kv_written(kernel.handle, ctypes.byref(first), ctypes.byref(last))
        return [(entry, first.value, last.value)] if first.value < last.value else []

    def run(self, kernel, matrices, output):
        start = time.perf_counter_ns()
        self.library.upmem_model_pools_acquire(kernel.handle)
        acquired = time.perf_counter_ns()
        self._load_program(kernel)
        loaded = time.perf_counter_ns()
        self._invoke(kernel, matrices, output)
        end = time.perf_counter_ns()
        # 이번 실행의 host pool(입력 배치, 출력 회수)을 놓는다. 다음 실행이 다시 잡는다.
        self.library.upmem_model_pools_release(kernel.handle)
        load_ms = (loaded - acquired) / 1e6
        invoke_ms = (end - loaded + acquired - start) / 1e6
        self.totals["program_load_ms"] += load_ms
        self.totals["invoke_ms"] += invoke_ms
        return {"program_load_ms": load_ms, "invoke_ms": invoke_ms}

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
        if self.kv_shadow is not None:
            self.library.pim_device_image_destroy(self.kv_shadow, self.num_units * self.session.memory.kv_bytes)
            self.kv_shadow = None

    def stats(self, native=True):
        # program_loads는 native 계수가 아니라 Python 계수(실제로 적재한 횟수)를 쓴다.
        return {**(self._native() if native else {}), **self.totals}
