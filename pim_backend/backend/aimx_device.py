"""AiMX device of a PIMSession: FPGA regions, kernel contexts and their transfers.

Each kernel runs one model stub (--aimx-to-model-stub). Instances are batched over
FPGAs: job = batch slot * devices + device, and every job owns one context on
one FPGA. Run calls stage activations; weights are staged only by pack calls,
which write a group's weights into one host image per FPGA laid out like the
group's weight range. Entering the first layer of a group copies its images with
one transfer per (region, FPGA) and drops them (keep_packed keeps them, so the
group is not packed again); the group's layers then run without further uploads.
While a group runs, a background thread packs the next group: pack calls write host
memory only, since PIM computation and DMA to the same FPGA cannot overlap. The only
group of a phase (every layer resident) has nothing to overlap, so it is packed and
sent one region at a time with the same transfers, and the host holds one region's
image instead of the group's. Kernels that open the same stub .so share its timing
globals and call mutex, so a run holds the .so's lock over its call and the read of
its timing; the time it waits there for a background pack call is counted as
pack_wait_ms, not as the run.

A region is one pim_malloc per table range and FPGA (PIMSession._chunks), with a host
shadow of the same size where a buffer assembles its host copy at its table offset.
Kernels of the layers that share a slot in one phase share the context of the slot's
first layer, so its buffers and descriptor chain are built once. A kernel that reads
the key/value cache has its own context in every layer: its chain holds that layer's
cache address. Descriptor chains hold physical addresses and live in the phase area,
which the phases overlay, so entering a phase builds and uploads its chains
(load_state).

A kernel that reads the key/value cache runs every instance in one round, instance i
alone on FPGA base + i, so its cache window stays at one address. Its cache operand
is a resident buffer at the layer's KEY/VALUE table entry, never staged by a run.
write_kv assembles the written positions straight into the region's host shadow, in
the kernel's group layout (pim_model_slot_layout), and push_kv sends, per entry and
FPGA, the byte span they cover. The first write of a kernel checks that layout
against the stub's own pack once.
"""

import ctypes
import threading
import time

from .compiler import _run_translate
from .residency import INPUT, OUTPUT, STATE, WEIGHT, token_rows
from .runtime import Region

# operand 시작 주소 정렬. data buffer는 16 KB 정렬이 필요하고(8 KB면 결과가 틀린다, batch 8 실측),
# PMM은 256 KB 정렬이 필요하다(AiMXDialect kPMMAlign). 모든 operand를 이 배수로 올리므로
# table의 offset은 모두 두 조건을 함께 만족한다.
OPERAND_ALIGNMENT = 256 * 1024
# vendor multi_mmap_drv(int size)가 2 GiB에서 overflow하므로 region(pim_malloc) 하나의 상한이다.
MAX_REGION_BYTES = 1023 * 2 * 1024 * 1024


class AiMXModelRegion(ctypes.Structure):
    # aimx_runtime.h의 aimx_model_region과 같은 배치
    _fields_ = [
        ("fpga", ctypes.c_int),
        ("va", ctypes.c_uint64),
        ("pa", ctypes.c_uint64),
        ("bytes", ctypes.c_int64),
        ("host", ctypes.c_void_p),
    ]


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
    ]


class AiMXDevice:
    alignment = OPERAND_ALIGNMENT
    region_limit = MAX_REGION_BYTES

    def __init__(self, spec, session):
        from .driver import _aimx_resident_runtime_path

        self.spec = spec
        self.session = session
        self.base_fpga = spec.runtime_config.base_fpga
        self.library = ctypes.CDLL(_aimx_resident_runtime_path())
        signatures = {
            "aimx_model_open": ([], ctypes.c_int),
            "aimx_model_region_create": ([ctypes.c_int, ctypes.c_int64, ctypes.c_int64], ctypes.c_void_p),
            "aimx_model_region_destroy": ([ctypes.c_void_p], None),
            "aimx_model_push": ([ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
                                 ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64)], None),
            "aimx_model_push_ranges": ([ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)], None),
            "aimx_model_create": ([ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
                                   ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_void_p)],
                                  ctypes.c_void_p),
            "aimx_host_image_create": ([ctypes.c_int64], ctypes.c_void_p),
            "aimx_host_image_destroy": ([ctypes.c_void_p, ctypes.c_int64], None),
            "aimx_model_destroy": ([ctypes.c_void_p], None),
            "aimx_model_live_bytes": ([ctypes.c_void_p], ctypes.c_int64),
            "aimx_host_cache_clear": ([], None),
            "aimx_host_cache_clear_thread": ([], None),
        }
        for name, (arguments, returns) in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = returns
        self.visible_fpgas = 0
        self.num_units = 0
        # context를 가진 kernel과 그 phase별 목록. slot을 공유하는 다른 layer의 kernel은 없다.
        self.kernels = []
        self.phase_kernels = {}
        # (phase, slot) -> context를 만드는 slot 첫 layer
        self.owners = {}
        # region handle. free가 context 다음에 해제한다.
        self.region_handles = []
        # .so 경로 -> Lock. 같은 .so의 호출과 그 호출이 남긴 시간 읽기를 묶어, 그 사이에 background
        # pack 호출이 stub 전역을 지우거나 더하지 못하게 한다.
        self.library_locks = {}
        # session을 연 thread. 이 thread의 pack은 요청 경로, 다른 thread의 pack은 background다.
        self.owner_thread = None
        # chain_build_ms는 phase에 들어갈 때 descriptor chain을 만들어 올린 시간이다.
        # concat_ms는 요청 경로의 pack 안에서 ConcatenatedWeight(규칙 ②)를 torch.cat으로 만든 시간이다
        # (pack_wall_ms 안). background_concat_ms는 background pack의 같은 시간이다 (요청 경로 밖).
        # pack_wait_ms는 run이 같은 .so를 쓰는 background pack 호출을 기다린 시간이다 (run_wall_ms 밖).
        self.totals = {"weight_bytes": 0, "invocations": 0, "run_wall_ms": 0.0, "chain_build_ms": 0.0,
                       "kv_bytes": 0, "kv_layout_check_ms": 0.0, "concat_ms": 0.0,
                       "background_concat_ms": 0.0, "pack_wait_ms": 0.0}
        # "run:mm" 처럼 kernel 이름마다 layer를 합친 호출 수, wall time, native 칸별 시간.
        self.breakdown = {}
        # (region handle, FPGA, entry offset) -> 다음 push_kv가 보낼 region 안 byte 구간 [first, last)
        self.kv_spans = {}

    def open(self):
        if self.visible_fpgas:
            raise RuntimeError("AiMX device cannot be opened twice")
        self.visible_fpgas = self.library.aimx_model_open()
        requested = self.spec.common_profile.num_units
        if self.base_fpga + requested > self.visible_fpgas:
            raise ValueError(
                f"FPGAs {self.base_fpga}..{self.base_fpga + requested - 1} requested, "
                f"{self.visible_fpgas} visible")
        self.num_units = requested

    def close(self):
        """The FPGAs stay open until the process ends; free() has released every context and region."""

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
        slots = ctypes.c_uint32.in_dll(library, "pim_model_slot_count").value
        stub_arguments = ctypes.c_uint32.in_dll(library, "pim_model_argument_count").value
        if stub_arguments != len(arguments) + 3:
            raise RuntimeError(
                f"{kernel.name}: model stub takes {stub_arguments} arguments; the launcher "
                f"passes {len(arguments)} kernel arguments and 3 grid values")
        kernel.devices = ctypes.c_uint32.in_dll(library, "pim_model_device_count").value
        config = kernel.config
        if kernel.devices != config.p_m * config.p_n * config.p_k:
            raise RuntimeError(f"{kernel.name}: model stub devices differ from [p_m,p_n,p_k]")
        slot_bytes = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_bytes"))
        slot_input = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_input"))
        slot_output = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_output"))
        slot_kinds = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_kind"))
        # weight와 cache operand는 실행(upload 0) 호출에서 stage하지 않는다.
        resident = tuple(weight or (kernel.kv is not None and kernel.kv[0] == operand)
                         for operand, weight in enumerate(kernel.weight_mask))
        kernel.argument_weights = tuple(
            int(index in kernel.pointer_operands and kernel.pointer_operands[index] < 2
                and resident[kernel.pointer_operands[index]])
            for index in range(len(kernel.scalar_arguments)))
        slot_operands = tuple(
            kernel.pointer_operands.get(argument) if argument >= 0 else None
            for argument in slot_input)
        slot_weights = tuple(
            argument >= 0 and kernel.argument_weights[argument] == 1
            and kernel.weight_mask[kernel.pointer_operands[argument]]
            for argument in slot_input)
        # [useful_rows, useful_cols, physical_rows, physical_cols, row_groups, col_groups, transpose]
        layouts = tuple((ctypes.c_int64 * (slots * 7)).in_dll(library, "pim_model_slot_layout"))
        kernel.slot_layouts = tuple(layouts[slot * 7:slot * 7 + 7] for slot in range(slots))
        # cache operand를 담는 slot. layer의 KEY/VALUE 영역에 놓인다.
        kernel.kv_slot = None if kernel.kv is None else slot_operands.index(kernel.kv[0])
        # memory table 종류: weight, key/value cache, state(descriptor chain 1, PMM 2: 실행 사이에
        # 남아야 한다), output(unstage로 비우는 buffer), 나머지는 실행마다 다시 채우는 input
        # (activation, 상수 등)
        kinds = tuple(
            kernel.kv[1] if slot == kernel.kv_slot else WEIGHT if weight else STATE if kind in (1, 2)
            else OUTPUT if output >= 0 else INPUT
            for slot, (weight, kind, output) in enumerate(zip(slot_weights, slot_kinds, slot_output)))
        kernel.operands = tuple(zip(kinds, slot_bytes))

    def place(self, kernel):
        """AiMX binds addresses at open, when the regions exist."""

    def region(self, unit, start, bytes):
        handle = self.library.aimx_model_region_create(self.base_fpga + unit, bytes, self.alignment)
        self.region_handles.append(handle)
        region = ctypes.cast(handle, ctypes.POINTER(AiMXModelRegion)).contents
        return Region(start, bytes, region.va, region.pa, region.host, handle)

    def _address(self, entry, fpga, field):
        return self.session.address(entry, fpga - self.base_fpga, field)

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
        kernel.kv_checked = False
        if slot_kernel is kernel:
            kernel.fpgas = (ctypes.c_int * jobs)(*(self.base_fpga + job for job in range(jobs)))
            kernel.contexts = (ctypes.c_void_p * jobs)(*(
                self.library.aimx_model_create(
                    fpga, len(entries),
                    (ctypes.c_uint64 * len(entries))(*(self._address(entry, fpga, "va") for entry in entries)),
                    (ctypes.c_int64 * len(entries))(*(entry.bytes for entry in entries)),
                    (ctypes.c_void_p * len(entries))(*(self._address(entry, fpga, "host") for entry in entries)))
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

    def load_state(self, phase):
        """Build and upload the descriptor chains of the phase's contexts (no PIM operation runs)."""
        start = time.perf_counter_ns()
        for kernel in self.phase_kernels.get(phase, ()):
            with kernel.library_lock:
                self._call(kernel, None, None, upload=3)
        self.totals["chain_build_ms"] += (time.perf_counter_ns() - start) / 1e6

    def _call(self, kernel, matrices, output, upload):
        """One stub call; upload 0 runs the kernel, 2 packs its weights into kernel.pack_hosts,
        3 builds and uploads its descriptor chains. A chain call reads no tensor, so it
        passes no matrices and the kernel keeps its previous pointers."""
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

    def pack(self, key):
        """Host images of one group's weight range, one per FPGA, for push.

        Pack calls write host memory only, so this may run while other kernels compute.
        The only group of a phase is packed by push one region at a time instead, so the
        host holds one region's image, not the group's. Returns (key, [(images {FPGA: image},
        start, stop)]) or (key, None) for that case.
        """
        layout = self.session.memory.phases[key[0]]
        if layout.groups == 1:
            return key, None
        layers = self.session.plans_of_group[key]
        return key, [self._pack_range(layers, 0, sum(layout.slot_weight_bytes[:len(layers)]))]

    def _pack_range(self, layers, start, stop):
        """Images of the weight table range [start, stop) of layers, one per FPGA; start is a
        region start. A slot's weights never cross a region, so a kernel is in or out whole."""
        weight_kernels = []
        for plan in layers:
            for kernel in plan.kernels:
                if not any(kernel.weight_mask):
                    continue
                entry = next(entry for entry, (kind, _) in zip(kernel.entries, kernel.operands) if kind == WEIGHT)
                if start <= entry.offset < stop:
                    weight_kernels.append((kernel, entry))
        # kernel이 image 안 자기 buffer 자리에 바로 조립한다. 아무도 쓰지 않는 정렬 간격은 0으로 읽힌다.
        images = {fpga: self.library.aimx_host_image_create(stop - start)
                  for fpga in sorted({fpga for kernel, _ in weight_kernels for fpga in kernel.fpgas})}
        for kernel, entry in weight_kernels:
            # stub은 weight buffer(VA v)를 host + (v - pack_va)에 쓴다. pack_va를 그 FPGA에서
            # table offset start가 있을 VA로 두면 image 안의 위치가 table offset - start가 된다.
            kernel.pack_hosts = (ctypes.c_void_p * len(kernel.fpgas))(*(images[fpga] for fpga in kernel.fpgas))
            kernel.pack_vas = (ctypes.c_uint64 * len(kernel.fpgas))(
                *(self._address(entry, fpga, "va") - entry.offset + start for fpga in kernel.fpgas))
            kernel.call.pack_hosts = ctypes.cast(kernel.pack_hosts, ctypes.POINTER(ctypes.c_void_p))
            kernel.call.pack_vas = ctypes.cast(kernel.pack_vas, ctypes.POINTER(ctypes.c_uint64))
            concat_start = time.perf_counter_ns()
            matrices = kernel.preparation_matrices
            concat_ms = (time.perf_counter_ns() - concat_start) / 1e6
            if threading.get_ident() == self.owner_thread:
                self.totals["concat_ms"] += concat_ms
            else:
                self.totals["background_concat_ms"] += concat_ms
            with kernel.library_lock:
                self._call(kernel, matrices, kernel.preparation_output, upload=2)
        # 이 thread의 host 조립 buffer를 돌려준다. 다른 thread는 계속 kernel을 실행하고 있을 수 있다.
        self.library.aimx_host_cache_clear_thread()
        return images, start, stop

    def _push_range(self, images, start, stop):
        """One transfer per region the range [start, stop) covers, on every FPGA of images."""
        session = self.session
        items = [(session.regions[(index, fpga - self.base_fpga)].handle, image + chunk_start - start,
                  min(chunk_start + size, stop) - chunk_start)
                 for fpga, image in images.items()
                 for index, (chunk_start, size) in enumerate(session.chunks) if start <= chunk_start < stop]
        if not items:
            return
        regions, hosts, sizes = zip(*items)
        self.library.aimx_model_push(
            len(items), (ctypes.c_void_p * len(items))(*regions),
            (ctypes.c_void_p * len(items))(*hosts), (ctypes.c_int64 * len(items))(*sizes))
        self.totals["weight_bytes"] += sum(sizes)

    def _destroy_range(self, images, start, stop):
        for image in images.values():
            self.library.aimx_host_image_destroy(image, stop - start)

    def push(self, packed):
        key, pieces = packed
        if pieces is not None:
            for piece in pieces:
                self._push_range(*piece)
            return
        # 유일한 group: region마다 pack → push → 해제. 전송 수는 group을 한 번에 pack할 때와 같다.
        layers = self.session.plans_of_group[key]
        weight_bytes = sum(self.session.memory.phases[key[0]].slot_weight_bytes[:len(layers)])
        for chunk_start, size in self.session.chunks:
            if chunk_start >= weight_bytes:
                continue
            piece = self._pack_range(layers, chunk_start, min(chunk_start + size, weight_bytes))
            self._push_range(*piece)
            self._destroy_range(*piece)

    def drop(self, packed):
        _, pieces = packed
        for piece in pieces or ():
            self._destroy_range(*piece)

    def _kv_offsets(self, kernel, positions, features):
        """Element offsets in the cache slot, [len(positions), len(features)].

        The placement of the stub's aimx.stage: B row r and column c sit in panel
        (r // useful_rows, c // useful_cols) of the row-major panel grid, at row
        r % useful_rows and column c % useful_cols of the panel.
        """
        useful_rows, useful_cols, rows, cols, _, column_groups, _ = kernel.slot_layouts[kernel.kv_slot]
        # 전치 cache operand(Kᵀ)의 B 행은 feature, 열은 위치다.
        if kernel.kv[2]:
            row, col = features.reshape(1, -1), positions.reshape(-1, 1)
        else:
            row, col = positions.reshape(-1, 1), features.reshape(1, -1)
        return (((row // useful_rows) * column_groups + col // useful_cols) * (rows * cols)
                + (row % useful_rows) * cols + col % useful_cols)

    def _kv_values(self, kernel, cache, positions, instance):
        """BF16 bits of one instance's cache window at positions, [len(positions), width]."""
        import torch

        return token_rows(cache, positions, *kernel.kv_windows[instance]).to(torch.bfloat16).view(torch.int16)

    @staticmethod
    def _int16_view(address, bytes):
        import torch

        return torch.frombuffer((ctypes.c_int16 * (bytes // 2)).from_address(address), dtype=torch.int16)

    def _check_kv_layout(self, kernel, cache):
        """Compare the computed placement of the whole cache with the stub's own pack; a mismatch raises."""
        import torch

        start = time.perf_counter_ns()
        entry = kernel.kv_entry
        positions = torch.arange(cache.shape[1])
        offsets = self._kv_offsets(
            kernel, positions, torch.arange(kernel.kv_windows[0][1] - kernel.kv_windows[0][0])).flatten()
        images = [self.library.aimx_host_image_create(entry.bytes) for _ in kernel.fpgas]
        # pack은 VA v의 buffer를 image + (v - pack_va)에 쓴다. cache slot이 image 처음에 온다.
        kernel.pack_hosts = (ctypes.c_void_p * len(images))(*images)
        kernel.pack_vas = (ctypes.c_uint64 * len(images))(
            *(self._address(entry, fpga, "va") for fpga in kernel.fpgas))
        kernel.call.pack_hosts = ctypes.cast(kernel.pack_hosts, ctypes.POINTER(ctypes.c_void_p))
        kernel.call.pack_vas = ctypes.cast(kernel.pack_vas, ctypes.POINTER(ctypes.c_uint64))
        # pack은 cache operand만 조립한다. A 자리에는 아무 tensor나 둔다.
        placeholder = torch.empty((1, 1), dtype=cache.dtype)
        windows = [token_rows(cache, slice(None), *window) for window in kernel.kv_windows]
        # kernel은 cache operand를 연속 배치로 compile했다 (PIMKernel.prepare).
        matrices = tuple((placeholder, (window.t() if kernel.kv[2] else window).contiguous())
                         for window in windows)
        with kernel.library_lock:
            self._call(kernel, matrices, kernel.preparation_output, upload=2)
        for instance, image in enumerate(images):
            expected = torch.zeros(entry.bytes // 2, dtype=torch.int16)
            expected[offsets] = self._kv_values(kernel, cache, positions, instance).flatten()
            equal = torch.equal(self._int16_view(image, entry.bytes), expected)
            self.library.aimx_host_image_destroy(image, entry.bytes)
            if not equal:
                raise ValueError(f"{kernel.name}: the computed cache placement differs from the stub's pack")
        self.totals["kv_layout_check_ms"] += (time.perf_counter_ns() - start) / 1e6

    def write_kv(self, kernel, cache, start, stop):
        """Write positions [start, stop) into the region host shadows and note their byte spans."""
        import torch

        if kernel.kv[0] != 1 or kernel.slot_layouts[kernel.kv_slot][6]:
            raise ValueError(f"{kernel.name}: AiMX writes a cache that is the B operand of a GEMM")
        if not kernel.kv_checked:
            self._check_kv_layout(kernel, cache)
            kernel.kv_checked = True
        entry = kernel.kv_entry
        width = kernel.kv_windows[0][1] - kernel.kv_windows[0][0]
        positions = torch.arange(start, stop)
        offsets = self._kv_offsets(kernel, positions, torch.arange(width)).flatten()
        for instance, fpga in enumerate(kernel.fpgas):
            region = self.session.region(entry, fpga - self.base_fpga)
            # entry가 region 안에서 시작하는 byte
            base = entry.offset - region.start
            self._int16_view(region.host + base, entry.bytes)[offsets] = (
                self._kv_values(kernel, cache, positions, instance).flatten())
            first, last = base + 2 * offsets.min().item(), base + 2 * (offsets.max().item() + 1)
            previous = self.kv_spans.get((region.handle, fpga, entry.offset), (first, last))
            self.kv_spans[(region.handle, fpga, entry.offset)] = (min(previous[0], first), max(previous[1], last))

    def push_kv(self):
        """Send each entry's changed byte span on every FPGA."""
        spans = self.kv_spans
        regions = [handle for handle, _, _ in spans]
        self.library.aimx_model_push_ranges(
            len(regions), (ctypes.c_void_p * len(regions))(*regions),
            (ctypes.c_int64 * len(regions))(*(first for first, _ in spans.values())),
            (ctypes.c_int64 * len(regions))(*(last - first for first, last in spans.values())))
        self.totals["kv_bytes"] += sum(last - first for first, last in spans.values())
        self.kv_spans = {}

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

    def exit_layer(self, plan):
        """Slots stay allocated; the next group overwrites only the weights."""

    def free(self):
        for kernel in self.kernels:
            for context in kernel.contexts:
                self.library.aimx_model_destroy(context)
        self.kernels.clear()
        self.phase_kernels.clear()
        self.owners.clear()
        # context가 region 안의 buffer를 가리키므로 context를 먼저 해제한다.
        for handle in self.region_handles:
            self.library.aimx_model_region_destroy(handle)
        self.region_handles.clear()
        self.kv_spans = {}
        self.breakdown = {}
        # kernel 호출이 남긴 host 조립 buffer를 돌려준다. 측정 후보마다 새 DSO가 올라와도 쌓이지 않는다.
        self.library.aimx_host_cache_clear()

    def stats(self, native=True):
        totals = {"visible_fpgas": self.visible_fpgas, "units": self.num_units, **self.totals,
                  "breakdown": {key: dict(record) for key, record in self.breakdown.items()}}
        if native:
            totals["live_bytes"] = sum(self.library.aimx_model_live_bytes(context)
                                       for kernel in self.kernels for context in kernel.contexts)
        return totals
