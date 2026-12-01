"""AiMX device of a PIMSession: kernel contexts and their generated stubs.

Each kernel runs one model stub (--aimx-to-model-stub). Instances are batched over
FPGAs: job = batch slot * devices + device, and every job owns one context on
one FPGA. Run calls stage activations; weights are staged only by pack calls,
which write a group's weights into one host image per FPGA laid out like the
group's weight range; the host column of each weight entry points every FPGA at the
entry's place in its image. The session sends the entries with the Device ABI of the
resident runtime (pim_device.h) and drops the images (keep_packed keeps them, so the
group is not packed again); the group's layers then run without further uploads.
While a group runs, a background thread packs the next group: pack calls write host
memory only, since PIM computation and DMA to the same FPGA cannot overlap. Kernels
that open the same stub .so share its timing globals and call mutex, so a run holds
the .so's lock over its call and the read of its timing; the time it waits there for a
background pack call is counted as pack_wait_ms, not as the run.

A region is one pim_malloc per table range and FPGA (PIMSession._chunks), with a host
shadow of the same size where a buffer assembles its host copy at its table offset.
Kernels of the layers that share a slot in one phase share the context of the slot's
first layer, so its buffers and descriptor chain are built once. A kernel that reads
the key/value cache has its own context in every layer: its chain holds that layer's
cache address. Descriptor chains hold physical addresses and live in the phase area,
which the phases overlay, so entering a phase, kernel by kernel, builds its chains in the
region host shadows, has the session send them through their host column and gives their
host pages back: a run reads only the device copy (enter_phase).

A kernel that reads the key/value cache runs every instance in one round, instance i
alone on FPGA base + i, so its cache window stays at one address. Its cache operand
is a resident buffer at the layer's KEY/VALUE table entry, never staged by a run.
prepare_kv has the stub's own pack (upload 2 with a position range) write the positions
straight into the region's host shadow, in the kernel's group layout; the host column of
every kv_row entry points every FPGA of the kernel at that row in its region's shadow.
"""

import ctypes
import threading
import time

from .compiler import _run_translate
from .residency import KEY, VALUE, WEIGHT, HostCopy, KVPlacement
from .runtime import kernel_operands

# operand 시작 주소 정렬. data buffer는 16 KB 정렬이 필요하고(8 KB면 결과가 틀린다, batch 8 실측),
# PMM은 256 KB 정렬이 필요하다(AiMXDialect kPMMAlign). 모든 operand를 이 배수로 올리므로
# table의 offset은 모두 두 조건을 함께 만족한다.
OPERAND_ALIGNMENT = 256 * 1024
# vendor multi_mmap_drv(int size)가 2 GiB에서 overflow하므로 region(pim_malloc) 하나의 상한이다.
MAX_REGION_BYTES = 1023 * 2 * 1024 * 1024
BF16_BYTES = 2


class AiMXModelCall(ctypes.Structure):
    _fields_ = [
        ("contexts", ctypes.POINTER(ctypes.c_void_p)),
        ("fpgas", ctypes.POINTER(ctypes.c_int)),
        ("pointers", ctypes.POINTER(ctypes.c_void_p)),
        ("weights", ctypes.POINTER(ctypes.c_int)),
        ("instances", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("arguments", ctypes.c_uint32),
        ("upload", ctypes.c_int),
        ("batch_base", ctypes.c_uint32),
        ("pack_hosts", ctypes.POINTER(ctypes.c_void_p)),
        ("pack_vas", ctypes.POINTER(ctypes.c_uint64)),
        ("kv_lo", ctypes.c_int64),
        ("kv_hi", ctypes.c_int64),
        ("kv_col_lo", ctypes.c_int64),
        ("kv_col_hi", ctypes.c_int64),
        ("pack_shared", ctypes.POINTER(ctypes.c_void_p)),
        ("pack_pools", ctypes.POINTER(ctypes.c_void_p)),
        ("pack_pool_bytes", ctypes.POINTER(ctypes.c_uint64)),
    ]


class AiMXDevice:
    alignment = OPERAND_ALIGNMENT
    region_limit = MAX_REGION_BYTES
    # key/value cache는 layer마다 연속 영역이고 stub pack이 위치 범위를 쓴다. 범위 단위 제약이 없다.
    kv_flush_positions = None

    def __init__(self, spec, session):
        from .driver import _aimx_resident_runtime_path

        self.spec = spec
        self.session = session
        self.base_fpga = spec.runtime_config.base_fpga
        # unit u는 FPGA base_fpga + u다.
        self.first_unit = self.base_fpga
        self.library = ctypes.CDLL(_aimx_resident_runtime_path())
        signatures = {
            "aimx_model_create": ([ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
                                   ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(ctypes.c_uint64)],
                                  ctypes.c_void_p),
            "aimx_model_destroy": ([ctypes.c_void_p], None),
            "aimx_model_live_bytes": ([ctypes.c_void_p], ctypes.c_int64),
            "aimx_host_cache_clear": ([], None),
            "aimx_host_free": ([ctypes.c_void_p, ctypes.c_size_t], None),
            "aimx_host_cache_clear_thread": ([], None),
        }
        for name, (arguments, returns) in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = returns
        self.num_units = 0
        # context를 가진 kernel과 그 phase별 목록. slot을 공유하는 다른 layer의 kernel은 없다.
        self.kernels = []
        self.phase_kernels = {}
        # (phase, slot) -> context를 만드는 slot 첫 layer
        self.owners = {}
        # .so 경로 -> Lock. 같은 .so의 호출과 그 호출이 남긴 시간 읽기를 묶어, 그 사이에 background
        # pack 호출이 stub 전역을 지우거나 더하지 못하게 한다.
        self.library_locks = {}
        # session을 연 thread. 이 thread의 pack은 요청 경로, 다른 thread의 pack은 background다.
        self.owner_thread = None
        # chain_build_ms는 phase에 들어갈 때 descriptor chain을 만들어 올린 시간이다.
        # concat_ms는 요청 경로의 pack 안에서 ConcatenatedWeight(규칙 ②)를 torch.cat으로 만든 시간이다
        # (pack_wall_ms 안). background_concat_ms는 background pack의 같은 시간이다 (요청 경로 밖).
        # pack_wait_ms는 run이 같은 .so를 쓰는 background pack 호출을 기다린 시간이다 (run_wall_ms 밖).
        self.totals = {"invocations": 0, "run_wall_ms": 0.0, "chain_build_ms": 0.0,
                       "concat_ms": 0.0,
                       "background_concat_ms": 0.0, "pack_wait_ms": 0.0}
        # "run:mm" 처럼 kernel 이름마다 layer를 합친 호출 수, wall time, native 칸별 시간.
        self.breakdown = {}

    def link(self, kernel, bundle, entry, launcher, arguments, physical_inputs):
        from .driver import _STAGE_NAMES, _build_aimx_model_so

        if launcher.pim_target != "aimx":
            raise ValueError("AiMX model compilation received a different target")
        source = _run_translate(bundle["target_ir"], "--aimx-to-model-stub")
        path = _build_aimx_model_so(source, bundle["descriptors"])
        kernel.library = ctypes.CDLL(path)
        # 같은 .so를 연 kernel들은 stub 전역(pim_timing_ms, pim_invoke_count)과 함수 mutex를 함께 쓴다.
        kernel.library_lock = self.library_locks.setdefault(path, threading.Lock())
        kernel.function = getattr(kernel.library, entry)
        kernel.function.argtypes = [ctypes.POINTER(AiMXModelCall)] + [
            ctypes.c_void_p if pointer else ctypes.c_int32
            for pointer in launcher.arg_is_pointer
        ] + [ctypes.c_int32] * 3
        kernel.function.restype = None
        kernel.timing_names = _STAGE_NAMES["aimx"]
        kernel.last_native_ms = dict.fromkeys(kernel.timing_names, 0.0)
        kernel.last_pim_exec = 0

        library = kernel.library
        stub_arguments = ctypes.c_uint32.in_dll(library, "pim_model_argument_count").value
        if stub_arguments != len(arguments) + 3:
            raise RuntimeError(
                f"{kernel.name}: model stub takes {stub_arguments} arguments; the launcher "
                f"passes {len(arguments)} kernel arguments and 3 grid values")
        kernel.devices = ctypes.c_uint32.in_dll(library, "pim_model_device_count").value
        config = kernel.config
        if kernel.devices != config.p_m * config.p_n * config.p_k:
            raise RuntimeError(f"{kernel.name}: model stub devices differ from [p_m,p_n,p_k]")
        # weight와 cache operand는 실행(upload 0) 호출에서 stage하지 않는다.
        resident = tuple(weight or (kernel.kv is not None and kernel.kv[0] == operand)
                         for operand, weight in enumerate(kernel.weight_mask))
        kernel.argument_weights = tuple(
            int(index in kernel.pointer_operands and kernel.pointer_operands[index] < 2
                and resident[kernel.pointer_operands[index]])
            for index in range(len(kernel.scalar_arguments)))
        # memory table 종류와 bytes (stub의 operand 표, slot 순서): weight, key/value cache,
        # state(descriptor chain, PMM: 실행 사이에 남아야 한다), output(unstage로 비우는 buffer),
        # 나머지는 실행마다 다시 채우는 input(activation, 상수 등)
        kernel.operands = kernel_operands(kernel, library)
        slots = len(kernel.operands)
        # [useful_rows, useful_cols, physical_rows, physical_cols, row_groups, col_groups, transpose]
        layouts = tuple((ctypes.c_int64 * (slots * 7)).in_dll(library, "pim_kernel_operand_layout"))
        kernel.slot_layouts = tuple(layouts[slot * 7:slot * 7 + 7] for slot in range(slots))
        # cache operand를 담는 slot. layer의 KEY/VALUE 영역에 놓인다.
        kernel.kv_slot = None if kernel.kv is None else [kind for kind, _ in kernel.operands].index(kernel.kv[1])
        # slot마다 state 종류: 1 host에 배치하는 descriptor chain, 2 장치에만 있는 PMM
        kernel.state_kinds = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_kernel_operand_state"))

    def kv_rows(self, plans):
        """Bytes of one cache row: one B row."""
        rows = {}
        for plan in plans:
            for kernel in plan.kernels:
                if kernel.kv is None:
                    continue
                kind, _ = kernel.operands[kernel.kv_slot]
                row = kernel.slot_layouts[kernel.kv_slot][3] * BF16_BYTES
                if rows.setdefault(kind, row) != row:
                    raise ValueError(f"{kernel.name}: a {kind} cache row of {row} bytes; "
                                     f"another kernel has {rows[kind]}")
        return rows or None

    def kv_placements(self, plans):
        """Layers whose cache fits one B row share an area, K and V alike: layer i starts at
        column (i mod share) x Group n of the rows of area i // share."""
        kernels = [(plan.index, kernel) for plan in plans for kernel in plan.kernels if kernel.kv is not None]
        if not kernels:
            return None
        placements = {}
        shares = {}
        for layer, kernel in kernels:
            kind = kernel.kv[1]
            share = kernel.kv_layers_per_area
            if shares.setdefault(kind, share) != share:
                raise ValueError(f"the {kind} kernels of a model must share memory areas alike; "
                                 f"got {share} and {shares[kind]}")
            placements[layer, kind] = KVPlacement(
                (kind, layer // share), layer % share * kernel.slot_layouts[kernel.kv_slot][1] * BF16_BYTES)
        return placements

    def place(self, kernel):
        """AiMX binds addresses at open, when the regions exist."""

    def _address(self, entry, fpga, field):
        return self.session.address(entry, fpga - self.base_fpga, field)

    def _kv_shift(self, entry):
        """Bytes a cache operand starts after the start of its memory area; 0 for other operands."""
        if entry.kind not in (KEY, VALUE):
            return 0
        return entry.offset - self.session.memory.entries[("kv", entry.layer, entry.kind)].offset

    def bind(self, plan, kernel):
        """Contexts at the table addresses: the slot's first layer creates them, the other layers
        of the slot share them; a kernel that reads the cache has its own in every layer."""
        self.owner_thread = threading.get_ident()
        layout = self.session.memory.phases[plan.phase]
        owner = self.owners.setdefault((plan.phase, layout.slot_of_layer[plan.index]), plan)
        slot_kernel = kernel if kernel.kv is not None else owner.kernels[plan.kernels.index(kernel)]
        jobs = kernel.p_b * kernel.devices
        if jobs > self.num_units:
            raise ValueError(f"{kernel.name}: {jobs} jobs exceed {self.num_units} FPGAs")
        # instance i가 FPGA 하나를 혼자 쓰고 그 cache window 전체를 가진다.
        if kernel.kv is not None and (kernel.devices != 1 or kernel.batch_rounds != 1):
            raise ValueError(f"{kernel.name}: an AiMX cache kernel runs every instance on its own FPGA in "
                             f"one round; got {kernel.devices} devices per instance and {kernel.batch_rounds} rounds")
        arguments = len(kernel.scalar_arguments)
        entries = kernel.entries
        kernel.offsets = tuple(entry.offset for entry in entries)
        kernel.kv_entry = None if kernel.kv is None else entries[kernel.kv_slot]
        if slot_kernel is kernel:
            kernel.fpgas = (ctypes.c_int * jobs)(*(self.base_fpga + job for job in range(jobs)))
            kernel.contexts = (ctypes.c_void_p * jobs)(*(
                self.library.aimx_model_create(
                    fpga, len(entries),
                    (ctypes.c_uint64 * len(entries))(*(self._address(entry, fpga, "va") for entry in entries)),
                    (ctypes.c_int64 * len(entries))(*(entry.bytes for entry in entries)),
                    (ctypes.c_void_p * len(entries))(*(self._address(entry, fpga, "host") for entry in entries)),
                    (ctypes.c_uint64 * len(entries))(*(self._kv_shift(entry) for entry in entries)))
                for fpga in kernel.fpgas))
            self.kernels.append(kernel)
            self.phase_kernels.setdefault(plan.phase, []).append(kernel)
        else:
            # 같은 slot의 context(device buffer, descriptor chain)를 쓰므로 배치가 같아야 한다.
            if (kernel.operands, kernel.offsets, jobs) != (
                    slot_kernel.operands, slot_kernel.offsets, slot_kernel.p_b * slot_kernel.devices):
                raise ValueError(f"{kernel.name}: slot layout differs from {slot_kernel.name} "
                                 "of the shared memory slot")
            kernel.fpgas = slot_kernel.fpgas
            kernel.contexts = slot_kernel.contexts
        kernel.pointers = (ctypes.c_void_p * (kernel.instance_count * arguments))()
        kernel.weight_flags = (ctypes.c_int * arguments)(*kernel.argument_weights)
        kernel.call = AiMXModelCall(
            ctypes.cast(kernel.contexts, ctypes.POINTER(ctypes.c_void_p)),
            ctypes.cast(kernel.fpgas, ctypes.POINTER(ctypes.c_int)),
            ctypes.cast(kernel.pointers, ctypes.POINTER(ctypes.c_void_p)),
            ctypes.cast(kernel.weight_flags, ctypes.POINTER(ctypes.c_int)),
            kernel.instance_count, kernel.p_b, arguments, 0, 0, None, None,
        )
        self.breakdown.setdefault(f"run:{kernel.name}", {
            "calls": 0, "jobs": jobs, "wall_ms": 0.0, **dict.fromkeys(kernel.timing_names, 0.0)})

    def enter_phase(self, phase, send):
        """For each context of the phase: build its descriptor chains in the region host shadows and
        hand them to the session as one host copy, send(entries, {entry: host column}, copy); the
        memory table sends them and then gives the copy back, which returns their host pages
        (_release_chains), so the host holds the chains of one kernel at a time (no PIM operation
        runs). Chains whose records are patched again keep their pages (the stub decides)."""
        import torch

        for kernel in self.phase_kernels.get(phase, ()):
            start = time.perf_counter_ns()
            with kernel.library_lock:
                self._call(kernel, None, None, upload=3)
            # operand 표 state 1: stub이 host에 배치하는 chain. 2(PMM)는 장치에만 있다.
            chains = [entry for entry, state in zip(kernel.entries, kernel.state_kinds) if state == 1]
            columns = {}
            for entry in chains:
                column = torch.zeros(self.num_units, dtype=torch.int64)
                for fpga in kernel.fpgas:
                    column[fpga - self.base_fpga] = self._address(entry, fpga, "host")
                columns[entry] = column
            self.totals["chain_build_ms"] += (time.perf_counter_ns() - start) / 1e6
            # 보낼 chain이 없으면 table을 거칠 행이 없으므로 page만 돌려준다.
            if chains:
                send(chains, columns, HostCopy(kernel, self._release_chains))
            else:
                self._release_chains(kernel)

    def _release_chains(self, kernel):
        """Give the host pages of a kernel's descriptor chains back (stub upload 4)."""
        with kernel.library_lock:
            self._call(kernel, None, None, upload=4)

    def _call(self, kernel, matrices, output, upload):
        """One stub call; upload 0 runs the kernel, 2 packs its weights into kernel.pack_hosts,
        3 builds its descriptor chains in the region host shadows, 4 gives their host pages back.
        Chain calls (3, 4) read no tensor, so they pass no matrices and the kernel keeps its
        previous pointers."""
        arguments = len(kernel.scalar_arguments)
        if matrices is not None:
            for instance in range(kernel.instance_count):
                tensors = (*matrices[instance], output[instance])
                for argument, operand in kernel.pointer_operands.items():
                    kernel.pointers[instance * arguments + argument] = tensors[operand].data_ptr()
        # 함수 인자의 포인터는 instance 0이다. stub은 job 안에서 instance별 표를 쓴다.
        call_arguments = [
            ctypes.c_void_p(kernel.pointers[index]) if value is None else value
            for index, value in enumerate(kernel.scalar_arguments)
        ]
        kernel.call.upload = upload
        kernel.function(ctypes.byref(kernel.call), *call_arguments)

    def pack(self, key, start, stop):
        """Host layouts of the weights of one group in the table range [start, stop) and the host
        column of its weight entries. A slot's weights never cross a region, so a range that
        starts at a region start holds every kernel in or out whole.

        The stub lays a weight out in the job's image (one per FPGA, laid out like the range),
        or, for a stage shared over devices, once in a pool that every FPGA of the stage points
        at. Pack calls write host memory only, so this may run while other kernels compute.
        Returns ((images {FPGA: image}, image bytes, [(pool, bytes)]), {entry: host column}); the
        memory table frees the first part with drop.
        """
        import torch

        weights = {}
        for plan in self.session.plans_of_group[key]:
            for kernel in plan.kernels:
                for slot, (entry, (kind, _)) in enumerate(zip(kernel.entries, kernel.operands)):
                    if kind == WEIGHT and start <= entry.offset < stop:
                        weights.setdefault(kernel, []).append((slot, entry))
        # kernel이 image 안 자기 buffer 자리에 바로 조립한다. 아무도 쓰지 않는 정렬 간격은 보내지 않는다.
        images = {fpga: self.library.pim_device_image_create(stop - start)
                  for fpga in sorted({fpga for kernel in weights for fpga in kernel.fpgas})}
        pools = []
        columns = {}
        for kernel, entries in weights.items():
            jobs, slots = len(kernel.fpgas), len(kernel.operands)
            # stub은 weight buffer(VA v)를 host + (v - pack_va)에 쓴다. pack_va를 그 FPGA에서
            # table offset start가 있을 VA로 두면 image 안의 위치가 table offset - start가 된다.
            _, entry = entries[0]
            kernel.pack_hosts = (ctypes.c_void_p * jobs)(*(images[fpga] for fpga in kernel.fpgas))
            kernel.pack_vas = (ctypes.c_uint64 * jobs)(
                *(self._address(entry, fpga, "va") - entry.offset + start for fpga in kernel.fpgas))
            shared = (ctypes.c_void_p * (jobs * slots))()
            shared_pools = (ctypes.c_void_p * slots)()
            shared_bytes = (ctypes.c_uint64 * slots)()
            call = kernel.call
            call.pack_hosts = ctypes.cast(kernel.pack_hosts, ctypes.POINTER(ctypes.c_void_p))
            call.pack_vas = ctypes.cast(kernel.pack_vas, ctypes.POINTER(ctypes.c_uint64))
            call.pack_shared = ctypes.cast(shared, ctypes.POINTER(ctypes.c_void_p))
            call.pack_pools = ctypes.cast(shared_pools, ctypes.POINTER(ctypes.c_void_p))
            call.pack_pool_bytes = ctypes.cast(shared_bytes, ctypes.POINTER(ctypes.c_uint64))
            concat_start = time.perf_counter_ns()
            matrices = kernel.preparation_matrices
            concat_ms = (time.perf_counter_ns() - concat_start) / 1e6
            if threading.get_ident() == self.owner_thread:
                self.totals["concat_ms"] += concat_ms
            else:
                self.totals["background_concat_ms"] += concat_ms
            with kernel.library_lock:
                self._call(kernel, matrices, kernel.preparation_output, upload=2)
            call.pack_shared = call.pack_pools = call.pack_pool_bytes = None
            pools += [(shared_pools[index], shared_bytes[index]) for index in range(slots) if shared_pools[index]]
            for slot, entry in entries:
                column = torch.zeros(self.num_units, dtype=torch.int64)
                for job, fpga in enumerate(kernel.fpgas):
                    column[fpga - self.base_fpga] = (shared[job * slots + slot]
                                                     or images[fpga] + entry.offset - start)
                columns[entry] = column
        # 이 thread의 host 조립 buffer를 돌려준다. 다른 thread는 계속 kernel을 실행하고 있을 수 있다.
        self.library.aimx_host_cache_clear_thread()
        return (images, stop - start, pools), columns

    def scratch_bytes(self):
        """The stub stages inputs and outputs itself; the memory table holds no host scratch."""
        return 0

    def drop(self, packed):
        images, bytes, pools = packed
        for image in images.values():
            self.library.pim_device_image_destroy(image, bytes)
        for pool, size in pools:
            self.library.aimx_host_free(pool, size)

    def prepare_kv(self, kernel, cache, start, stop):
        """Write tokens [start, stop) of the host cache into the region host shadows with the
        stub's own pack; returns {B row: host column} of the rows that hold them, each FPGA of the
        kernel pointing at the row in its region's shadow. Tokens are rows of V. In K^T they are
        columns, and every Group that holds one is written whole: its other values are the same."""
        import torch

        useful_rows, useful_cols, group_rows, _, _, col_groups, transpose = kernel.slot_layouts[kernel.kv_slot]
        if kernel.kv[0] != 1 or transpose:
            raise ValueError(f"{kernel.name}: AiMX writes a cache that is the B operand of a GEMM, "
                             f"laid out in the order of the operand")
        _, n, k = kernel.shape
        if kernel.kv[2]:
            tokens = kernel.kv_group_tokens
            rows = range(k)
            columns = range(start // tokens * useful_cols, ((stop - 1) // tokens + 1) * useful_cols, useful_cols)
        else:
            rows = range(start, stop)
            columns = range(0, n, useful_cols)
        entry = kernel.kv_entry
        jobs = len(kernel.fpgas)
        regions = [self.session.region(entry, fpga - self.base_fpga) for fpga in kernel.fpgas]
        # pack은 VA v의 buffer를 host + (v - pack_va)에 쓴다. region의 shadow와 VA를 주면 shadow의 제자리다.
        kernel.pack_hosts = (ctypes.c_void_p * jobs)(*(region.host for region in regions))
        kernel.pack_vas = (ctypes.c_uint64 * jobs)(*(region.va for region in regions))
        call = kernel.call
        call.pack_hosts = ctypes.cast(kernel.pack_hosts, ctypes.POINTER(ctypes.c_void_p))
        call.pack_vas = ctypes.cast(kernel.pack_vas, ctypes.POINTER(ctypes.c_uint64))
        call.kv_lo, call.kv_hi = rows.start, rows.stop
        call.kv_col_lo, call.kv_col_hi = columns.start, columns.stop
        # pack은 cache operand(B)만 조립한다. A 자리에는 아무 tensor나 둔다. kernel은 cache operand를
        # 연속 배치로 compile했다 (PIMKernel.prepare).
        placeholder = torch.empty((1, 1), dtype=cache.dtype)
        matrices = tuple((placeholder, kernel.kv_operand(cache, instance))
                         for instance in range(kernel.instance_count))
        with kernel.library_lock:
            self._call(kernel, matrices, kernel.preparation_output, upload=2)
        call.kv_lo = call.kv_hi = call.kv_col_lo = call.kv_col_hi = 0
        memory = self.session.memory
        area = memory.entries[("kv", entry.layer, entry.kind)]
        row_bytes = memory.entries[("kv_row", entry.layer, entry.kind, 0)].bytes
        # FPGA마다 cache 영역이 시작하는 region host shadow 주소. 이 kernel이 쓰지 않는 FPGA는 0이다.
        first = torch.zeros(self.num_units, dtype=torch.int64)
        for fpga in kernel.fpgas:
            first[fpga - self.base_fpga] = self._address(area, fpga, "host")
        # stub의 panel 순서: (행 Group, 열 Group)마다 group_rows행 (AiMXToRuntimeStub.cpp의 stage)
        numbers = sorted({(row // useful_rows * col_groups + column // useful_cols) * group_rows + row % useful_rows
                          for column in columns for row in rows})
        return {number: torch.where(first != 0, first + number * row_bytes, 0) for number in numbers}

    def run(self, kernel, matrices, output):
        start = time.perf_counter_ns()
        # background pack이 같은 .so를 부르는 중이면 그 호출이 끝날 때까지 기다린다 (stub도 같은
        # 함수 호출을 mutex로 직렬화한다). 이 대기는 run 시간이 아니라 pack_wait_ms로 센다.
        with kernel.library_lock:
            called = time.perf_counter_ns()
            self._call(kernel, matrices, output, upload=0)
            wall_ms = (time.perf_counter_ns() - called) / 1e6
            # stub이 호출마다 0으로 두고 누적한 native 시간. FPGA thread마다 따로 재서 더하므로
            # 여러 FPGA가 동시에 일하면 합이 wall time보다 클 수 있다(device 시간의 합).
            # 다음 호출(background pack 포함)이 0으로 지우므로 lock을 놓기 전에 읽는다.
            timing = (ctypes.c_double * len(kernel.timing_names)).in_dll(kernel.library, "pim_timing_ms")
            kernel.last_native_ms = dict(zip(kernel.timing_names, timing))
            kernel.last_pim_exec = ctypes.c_uint64.in_dll(kernel.library, "pim_invoke_count").value
        self.totals["pack_wait_ms"] += (called - start) / 1e6
        record = self.breakdown[f"run:{kernel.name}"]
        record["calls"] += 1
        record["wall_ms"] += wall_ms
        # native는 FPGA thread 합이므로 job 수로 나눠 thread 평균으로 둔다. wall과 같은 척도다.
        for name, milliseconds in kernel.last_native_ms.items():
            record[name] += milliseconds / record["jobs"]
        self.totals["run_wall_ms"] += wall_ms
        self.totals["invocations"] += 1
        return {"invoke_ms": wall_ms}

    def free(self):
        for kernel in self.kernels:
            for context in kernel.contexts:
                self.library.aimx_model_destroy(context)
        self.kernels.clear()
        self.phase_kernels.clear()
        self.owners.clear()
        self.breakdown = {}
        # kernel 호출이 남긴 host 조립 buffer를 돌려준다. 측정 후보마다 새 DSO가 올라와도 쌓이지 않는다.
        self.library.aimx_host_cache_clear()

    def stats(self, native=True):
        totals = {"units": self.num_units, **self.totals,
                  "breakdown": {key: dict(record) for key, record in self.breakdown.items()}}
        if native:
            totals["live_bytes"] = sum(self.library.aimx_model_live_bytes(context)
                                       for kernel in self.kernels for context in kernel.contexts)
        return totals
