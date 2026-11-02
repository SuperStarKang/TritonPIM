"""UPMEM device of a PIMSession: the DPU set, kernel programs and MRAM transfers.

Compile time (link, place) builds the model host of every kernel and links its DPU
program at the MRAM addresses of the memory table without the DPUs. open() allocates
the DPU set and bind() creates the native kernel handles on it. Every DPU has the same
MRAM layout, so a region is the table range itself at MRAM_BASE + offset and needs no
allocation. Programs live in IRAM, so the MRAM table holds no state.
"""

from contextlib import ExitStack
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time

from triton.runtime.cache import get_cache_manager

from .compiler import _run_translate
from .residency import INPUT as INPUT_KIND, OUTPUT as OUTPUT_KIND, WEIGHT as WEIGHT_KIND, token_rows
from .runtime import Region, resident_lock
from .upmem_artifact import (
    INPUT, KV, MRAM_BASE, OUTPUT, WEIGHT, TransferStats, _artifact_bindings, _build_program, _staging_layout,
)


# binding role -> memory table 종류
ROLE_KINDS = {WEIGHT: WEIGHT_KIND, INPUT: INPUT_KIND, OUTPUT: OUTPUT_KIND}

# upmem_model.h UPMEM_MODEL_PACK: weight를 pool에 배치만 하고 보내지 않는다.
PACK = 2
# upmem_model.h UPMEM_MODEL_KV_PACK: 고른 job의 key/value cache operand만 pool에 배치한다.
KV_PACK = 3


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


def _positions_on_rows(kernel):
    """Whether the cache positions run along the rows of the GEMV matrix of kernel.

    A cache kernel is a GEMV (execution.gemm_problem): its matrix is the left operand, or the
    transpose of the right one. An operand that is the transpose of the cache window swaps
    rows and columns once more.
    """
    operand, _, transposed = kernel.kv
    return (operand == 0) != transposed


class UPMEMDevice:
    # MRAM symbol은 8 bytes 배수다 (upmem_artifact). region 하나가 MRAM 전체를 덮을 수 있다.
    alignment = 8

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
            "upmem_session_open": ([uint], None),
            "upmem_session_close": ([], None),
            "upmem_session_num_units": ([], uint),
            "upmem_runtime_load": ([ctypes.c_char_p], ctypes.c_int),
            "upmem_model_create": ([uint, uint, uints, uints, uints, uints, uints,
                                    ctypes.POINTER(ctypes.c_uint64), uint, uint, uint], pointer),
            "upmem_model_arguments": ([pointer, ctypes.POINTER(pointer), uint], None),
            "upmem_model_stats": ([pointer, ctypes.POINTER(TransferStats)], None),
            "upmem_model_mapping": ([pointer, uints], None),
            "upmem_model_close": ([pointer], None),
            "upmem_model_pools_acquire": ([pointer], None),
            "upmem_model_pools_release": ([pointer], None),
            "upmem_model_group_create": ([uint, uint], pointer),
            "upmem_model_group_add": ([pointer, pointer], None),
            "upmem_model_group_push": ([pointer], None),
            "upmem_model_group_stats": ([pointer, ctypes.POINTER(TransferStats)], None),
            "upmem_model_group_close": ([pointer], None),
            "upmem_model_kv_select": ([pointer, uints, uint], None),
            "upmem_model_kv_gather": ([pointer, uint, pointer], None),
            "upmem_model_kv_push_region": ([pointer, uint, pointer, uint, uint], None),
        }
        for name, (arguments, returns) in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = returns
        self.num_units = 0
        self.cleanup = None
        # handle을 가진 kernel
        self.kernels = []
        # 해제한 kernel handle과 group 표의 native 전송 통계 (release한 모델까지 합친다)
        self.closed = {name: 0 for name, _ in TransferStats._fields_}
        # program_load_ms는 kernel 실행 전 IRAM program 적재 시간, invoke_ms는 host pool 준비부터
        # 입력 전송·실행·출력 회수까지 native 호출 시간이다. kv_layout_check_ms는 host 배치식을 생성
        # pack과 한 번 대조한 시간이다.
        self.totals = {"resource_opens": 0, "resource_closes": 0, "program_loads": 0, "device_compiles": 0,
                       "weight_pushes": 0, "program_load_ms": 0.0, "invoke_ms": 0.0, "kv_layout_check_ms": 0.0}
        # [DPU, kv_bytes] int8: DPU마다 MRAM [kv_base, capacity)에 있어야 할 bytes. 처음 쓸 때 만든다.
        self.kv_image = None
        # 다음 push_kv가 보낼 image 안 byte 구간 [first, last)과 전송에 쓸 kernel handle
        self.kv_spans = []
        self.kv_handle = None

    def open(self):
        if self.cleanup is not None or self.totals["resource_opens"]:
            raise RuntimeError("UPMEM device cannot be opened twice")
        with ExitStack() as cleanup:
            cleanup.enter_context(resident_lock)
            self.library.upmem_session_open(self.spec.common_profile.num_units)
            self.num_units = self.library.upmem_session_num_units()
            self.totals["resource_opens"] += 1
            cleanup.callback(self._release_resources)
            self.cleanup = cleanup.pop_all()

    def _release_resources(self):
        self.library.upmem_session_close()
        self.totals["resource_closes"] += 1

    def close(self):
        if self.cleanup is not None:
            self.cleanup.close()
            self.cleanup = None

    def link(self, kernel, bundle, entry, launcher, arguments, physical_inputs):
        config = kernel.config
        kernel.bindings = _artifact_bindings(
            bundle["target_ir"], arguments, physical_inputs,
            kernel.weight_mask, config.p_m * config.p_n * config.p_k,
            None if kernel.kv is None else kernel.kv[0],
        )
        kernel.bundle = bundle
        if kernel.kv is not None:
            symbol, = [binding.symbol for binding in kernel.bindings if binding.role == KV]
            # (tile, unit buffer shape): 생성 host 코드가 cache operand를 unit마다 배치하는 단위
            kernel.kv_staging = _staging_layout(bundle["target_ir"], symbol)
        kernel.library = ctypes.CDLL(_build_model_host(bundle, self.path))
        kernel.function = getattr(kernel.library, entry)
        kernel.function.argtypes = [ctypes.c_void_p] + [
            ctypes.c_void_p if pointer else ctypes.c_int32
            for pointer in launcher.arg_is_pointer
        ] + [ctypes.c_int32] * 3
        kernel.function.restype = None
        # memory table 종류와 unit당 bytes. 입력·출력 scratch는 모든 kernel이 같은 영역을 처음부터
        # 쓰고, cache operand는 그 layer의 KEY/VALUE 영역을 읽는다.
        kernel.operands = tuple((kernel.kv[1] if binding.role == KV else ROLE_KINDS[binding.role], binding.size)
                                for binding in kernel.bindings)

    def place(self, kernel):
        """Link the kernel's DPU program at the MRAM addresses of its table entries."""
        kernel.addresses = {binding.symbol: MRAM_BASE + entry.offset
                            for binding, entry in zip(kernel.bindings, kernel.entries)}
        kernel.program = _build_program(kernel.bundle, kernel.addresses, stats=self.totals)

    def region(self, unit, start, bytes):
        return Region(start, bytes, MRAM_BASE + start, MRAM_BASE + start)

    def bind(self, plan, kernel):
        import torch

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
        self.kernels.append(kernel)
        kernel.arguments = (ctypes.c_void_p * (kernel.instance_count * len(kernel.scalar_arguments)))()
        kernel.physical_mapping = (uint * self.num_units)()
        self.library.upmem_model_mapping(kernel.handle, kernel.physical_mapping)
        # cache operand의 unit 안 배치와 DPU마다 맡은 job (image 행 -> job image 행).
        # 생성 pack과의 대조는 처음 쓸 때 한다.
        kernel.kv_layout = None if kernel.kv is None else self._kv_layout(kernel)
        kernel.kv_jobs = None if kernel.kv is None else torch.tensor(list(kernel.physical_mapping), dtype=torch.long)
        kernel.kv_checked = False

    def load_state(self, phase):
        """UPMEM keeps no state in MRAM; run() loads each kernel's program."""

    def pack(self, key):
        """Lay the group's weights out in the kernel pools and build its block table.

        PACK calls only fill host pools (no DPU access), so this may run while DPUs compute.
        The table covers the group's weights, which are contiguous in MRAM.
        """
        plans = self.session.plans_of_group[key]
        kernels = [kernel for plan in plans for kernel in plan.kernels if any(kernel.weight_mask)]
        if not kernels:
            return None
        sizes = [binding.size for kernel in kernels for binding in kernel.bindings
                 if binding.role == WEIGHT]
        table = self.library.upmem_model_group_create(len(sizes), max(sizes))
        for kernel in kernels:
            self.library.upmem_model_pools_acquire(kernel.handle)
            self._invoke(kernel, kernel.preparation_matrices, kernel.preparation_output,
                         upload_weights=PACK)
            self.library.upmem_model_group_add(table, kernel.handle)
        return table, kernels, plans[0].kernels[0]

    def push(self, packed):
        if packed is None:
            return
        table, _, first = packed
        self._load_program(first)
        self.library.upmem_model_group_push(table)
        self.totals["weight_pushes"] += 1

    def drop(self, packed):
        if packed is None:
            return
        table, kernels, _ = packed
        stats = TransferStats()
        self.library.upmem_model_group_stats(table, ctypes.byref(stats))
        for name in self.closed:
            self.closed[name] += getattr(stats, name)
        self.library.upmem_model_group_close(table)
        for kernel in kernels:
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

    def _kv_layout(self, kernel):
        """Where every element of one unit's cache slot comes from.

        Returns (rows, cols): for each byte of the slot, its row and column in the unit's
        execution tile (UPMEMToHost tileIndex). With one M/N/K round, the unit at coordinates
        (c_m, c_k) holds rows c_m * R + rows and columns c_k * C + cols of the kernel matrix.
        """
        import torch

        (tile_rows, tile_cols), (rows, cols) = kernel.kv_staging
        config = kernel.config
        extent = config.execution_extent
        if (rows, cols) != (extent[0], extent[2]) or rows % tile_rows or cols % tile_cols or config.p_n != 1:
            raise ValueError(f"{kernel.name}: cache slot {rows}x{cols} tile {tile_rows}x{tile_cols} does not "
                             f"follow execution extent {extent} with p_n = 1")
        binding, = [binding for binding in kernel.bindings if binding.role == KV]
        if binding.size != rows * cols:
            raise ValueError(f"{kernel.name}: an INT8 cache slot of {rows}x{cols} needs {rows * cols} bytes, "
                             f"the binding has {binding.size}")
        row = torch.arange(rows).reshape(rows, 1).expand(rows, cols)
        col = torch.arange(cols).reshape(1, cols).expand(rows, cols)
        index = (((row // tile_rows) * (cols // tile_cols) + col // tile_cols) * (tile_rows * tile_cols)
                 + (row % tile_rows) * tile_cols + col % tile_cols).flatten()
        slot_rows = torch.empty(rows * cols, dtype=torch.long)
        slot_cols = torch.empty(rows * cols, dtype=torch.long)
        slot_rows[index] = row.flatten()
        slot_cols[index] = col.flatten()
        return slot_rows, slot_cols

    def _kv_images(self, kernel, cache, slot_bytes):
        """The slot_bytes of every job's cache slot from the host cache, [jobs, len(slot_bytes)] int8."""
        import torch

        slot_rows, slot_cols = kernel.kv_layout
        config = kernel.config
        rows, cols = kernel.kv_staging[1]
        # (p_m, 길이), (p_k, 길이): kernel 행렬 안의 행과 열
        matrix_rows = (torch.arange(config.p_m) * rows).reshape(-1, 1) + slot_rows[slot_bytes]
        matrix_cols = (torch.arange(config.p_k) * cols).reshape(-1, 1) + slot_cols[slot_bytes]
        positions, features = ((matrix_rows[:, None], matrix_cols[None]) if _positions_on_rows(kernel)
                               else (matrix_cols[None], matrix_rows[:, None]))
        positions, features = torch.broadcast_tensors(positions, features)
        # 모든 window의 폭이 같다 (PIMSession.write_kv가 확인한다).
        width = kernel.kv_windows[0][1] - kernel.kv_windows[0][0]
        # unit이 cache 끝을 넘어 맡는 자리는 생성 pack처럼 0이다.
        inside = (positions < cache.shape[1]) & (features < width)
        starts = torch.tensor([start for start, _ in kernel.kv_windows]).reshape(-1, 1, 1, 1)
        # token-row view의 열 c는 KV head c // head_dim의 c % head_dim번째 값이다.
        columns = starts + features.clamp(max=width - 1)
        head_dim = cache.shape[2]
        values = cache[columns // head_dim, positions.clamp(max=cache.shape[1] - 1), columns % head_dim]
        return torch.where(inside, values, torch.zeros((), dtype=cache.dtype)).reshape(-1, len(slot_bytes)).contiguous()

    def _kv_bytes(self, kernel, start, stop):
        """Bytes of a slot that hold positions [start, stop) in every unit; the whole slot if they span units."""
        import torch

        on_rows = _positions_on_rows(kernel)
        slot_rows, slot_cols = kernel.kv_layout
        extent = kernel.kv_staging[1][0 if on_rows else 1]
        if stop - start >= extent or start // extent != (stop - 1) // extent:
            return torch.arange(slot_rows.numel())
        # 모든 unit이 같은 배치이므로 unit 안 위치 번호가 같은 자리를 함께 쓴다. 그 위치를 맡지 않은
        # unit의 그 자리는 host cache의 현재 값을 다시 쓴다.
        local = slot_rows if on_rows else slot_cols
        return torch.nonzero((local >= start % extent) & (local <= (stop - 1) % extent)).flatten()

    def _check_kv_layout(self, kernel, cache):
        """Compare the host layout with the generated pack of every job; a mismatch raises."""
        import torch

        start = time.perf_counter_ns()
        jobs = kernel.p_b * kernel.config.p_m * kernel.config.p_n * kernel.config.p_k
        binding = next(index for index, binding in enumerate(kernel.bindings) if binding.role == KV)
        size = kernel.bindings[binding].size
        self.library.upmem_model_kv_select(kernel.handle, (ctypes.c_uint32 * jobs)(*range(jobs)), jobs)
        windows = [token_rows(cache, slice(None), *window) for window in kernel.kv_windows]
        # kernel은 cache operand를 연속 배치로 compile했다 (PIMKernel.prepare).
        operands = [(window.t() if kernel.kv[2] else window).contiguous() for window in windows]
        self.library.upmem_model_pools_acquire(kernel.handle)
        # 다른 operand는 KV_PACK에서 읽지 않는다. 같은 window를 넘긴다.
        self._invoke(kernel, tuple((operand, operand) for operand in operands), kernel.preparation_output,
                     upload_weights=KV_PACK)
        packed = torch.empty(jobs * size, dtype=torch.int8)
        self.library.upmem_model_kv_gather(kernel.handle, binding, packed.data_ptr())
        self.library.upmem_model_pools_release(kernel.handle)
        if not torch.equal(packed, self._kv_images(kernel, cache, torch.arange(size)).flatten()):
            raise ValueError(f"{kernel.name}: the host cache layout differs from the generated pack")
        self.totals["kv_layout_check_ms"] += (time.perf_counter_ns() - start) / 1e6

    def write_kv(self, kernel, cache, start, stop):
        """Write positions [start, stop) into the host image of the cache and note their byte span."""
        import torch

        memory = self.session.memory
        if self.kv_image is None:
            self.kv_image = torch.zeros((self.num_units, memory.kv_bytes), dtype=torch.int8)
        if not kernel.kv_checked:
            self._check_kv_layout(kernel, cache)
            kernel.kv_checked = True
        binding, = [binding for binding in kernel.bindings if binding.role == KV]
        # 이 kernel의 cache slot이 image 안에서 시작하는 byte
        base = kernel.addresses[binding.symbol] - MRAM_BASE - memory.kv_base
        slot_bytes = self._kv_bytes(kernel, start, stop)
        images = self._kv_images(kernel, cache, slot_bytes)
        # job이 없는 DPU(mapping = UINT32_MAX)는 이 kernel의 cache를 읽지 않으므로 그 행은 그대로 둔다
        units = torch.nonzero(kernel.kv_jobs < len(images)).flatten()
        self.kv_image[units[:, None], base + slot_bytes] = images[kernel.kv_jobs[units]]
        self.kv_spans.append((base + slot_bytes.min().item(), base + slot_bytes.max().item() + 1))
        self.kv_handle = kernel.handle

    def push_kv(self):
        """Send the written byte spans of the cache image, each to every DPU at the same MRAM offset."""
        memory = self.session.memory
        merged = []
        # 겹치거나 맞닿은 구간은 한 번에 보낸다.
        for first, last in sorted(self.kv_spans):
            if merged and first <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], last))
            else:
                merged.append((first, last))
        for first, last in merged:
            self.library.upmem_model_kv_push_region(
                self.kv_handle, MRAM_BASE + memory.kv_base + first, self.kv_image.data_ptr() + first,
                last - first, memory.kv_bytes)
        self.kv_spans = []

    def run(self, kernel, matrices, output):
        start = time.perf_counter_ns()
        self.library.upmem_model_pools_acquire(kernel.handle)
        acquired = time.perf_counter_ns()
        self._load_program(kernel)
        loaded = time.perf_counter_ns()
        self._invoke(kernel, matrices, output)
        end = time.perf_counter_ns()
        load_ms = (loaded - acquired) / 1e6
        invoke_ms = (end - loaded + acquired - start) / 1e6
        self.totals["program_load_ms"] += load_ms
        self.totals["invoke_ms"] += invoke_ms
        return {"program_load_ms": load_ms, "invoke_ms": invoke_ms}

    def exit_layer(self, plan):
        """다음 group이 같은 weight 영역을 덮어쓴다. 이번 요청에서 다시 돌지 않는 layer의 host pool을 놓는다."""
        for kernel in plan.kernels:
            self.library.upmem_model_pools_release(kernel.handle)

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
        self.kv_image = None
        self.kv_spans = []
        self.kv_handle = None

    def stats(self, native=True):
        # program_loads는 native 계수가 아니라 Python 계수(실제로 적재한 횟수)를 쓴다.
        return {**(self._native() if native else {}), **self.totals}
