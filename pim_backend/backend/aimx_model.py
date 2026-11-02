"""Session-owned AiMX contexts and kernel execution for compiled model layers.

Each kernel runs one model stub (--aimx-to-model-stub). Instances are batched over
FPGAs: job = batch slot * devices + device, and every job owns one context on
one FPGA. Run calls stage activations; weights are staged only by pack calls,
which write a group's weights into one host image per FPGA laid out like the
group's weight range. Entering the first layer of a group copies its images with
one transfer per (region, FPGA) and drops them (keep_packed keeps them, so the
group is not packed again); the group's layers then run without further uploads. While a group runs, a background thread packs the next
group: pack calls write host memory only, since PIM computation and DMA to the
same FPGA cannot overlap. The only group of a phase (every layer resident) is
uploaded once before anything runs, so it is packed and sent one region at a time
with the same transfers, and the host holds one region's image instead of the group's.
Kernels that open the same stub .so share its timing globals and call mutex, so a
run holds the .so's lock over its call and the read of its timing; the time it
waits there for a background pack call is counted as pack_wait_ms, not as the run.

Buffer addresses come from the memory table, laid out as the weights of every
slot, the state of every slot (descriptor chain, PMM), the state of every layer's
cache kernels, then the activation scratch. The table is cut at slot boundaries
into regions of at most one vendor allocation, one pim_malloc per region and
FPGA. Every region also has a host
shadow of the same size, and a buffer assembles its host copy at its table
offset there: the scratch copy is shared like the device scratch, and descriptor
records are returned once uploaded (unless their addresses are patched later).
Pack calls assemble weights straight into the group image, never the shadow.
Descriptor chains, one per slot since they hold physical addresses, are built
and uploaded at bind, before any request. A kernel that reads the key/value cache
has one chain per layer instead: its chain holds that layer's cache address, so
it keeps its own context and state even when its layer shares a slot.

A kernel that reads the key/value cache runs every instance in one round, instance i
alone on FPGA base + i, so its cache window stays at one address. Its cache operand
is a resident buffer at the layer's KEY/VALUE table entry, never staged by a run.
write_kv assembles the written positions straight into the region's host shadow,
in the kernel's group layout (pim_model_slot_layout), and right before the next
run of a cache kernel pushes, per entry and FPGA, the byte span they cover. The
first write of a kernel checks that layout against the stub's own pack once.
"""

import bisect
import ctypes
import threading
import time

from .compiler import _run_translate
from .residency import INPUT, OUTPUT, STATE, WEIGHT, OperandRequirement, KernelRequirement, token_rows
from .runtime import GroupLoader, current_invocation, group_order

# operand 시작 주소 정렬. data buffer는 16 KB 정렬이 필요하고(8 KB면 결과가 틀린다, batch 8 실측),
# PMM은 256 KB 정렬이 필요하다(AiMXDialect kPMMAlign). 모든 operand를 이 배수로 보고하므로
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


class AiMXResidentBuffer(ctypes.Structure):
    # aimx_runtime.h의 aimx_resident_buffer와 같은 배치
    _fields_ = [
        ("va", ctypes.c_uint64),
        ("pa", ctypes.c_uint64),
        ("next", ctypes.c_uint64),
        ("host", ctypes.c_void_p),
        ("bytes", ctypes.c_int64),
        ("alignment", ctypes.c_int64),
        ("idx", ctypes.c_uint32),
        ("kind", ctypes.c_int),
    ]


class AiMXResidentContext(ctypes.Structure):
    _fields_ = [
        ("buffers", ctypes.POINTER(AiMXResidentBuffer)),
        ("count", ctypes.c_size_t),
        ("ready", ctypes.c_bool),
        ("owner", ctypes.c_void_p),
    ]


class ModelCompileInvocation:
    def __init__(self, runtime, kernel, physical_inputs):
        self.runtime = runtime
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
        from .driver import _STAGE_NAMES, _build_aimx_model_so

        if launcher.pim_target != "aimx":
            raise ValueError("AiMX model compilation received a different target")
        kernel = self.kernel
        host_arguments = [arguments[index] for index in launcher.arg_indices]
        source = _run_translate(bundle["target_ir"], "--aimx-to-model-stub")
        path = _build_aimx_model_so(source, bundle["descriptors"])
        kernel.library = ctypes.CDLL(path)
        # 같은 .so를 연 kernel들은 stub 전역(pim_timing_ms, pim_invoke_count)과 함수 mutex를 함께 쓴다.
        kernel.library_lock = self.runtime.library_locks.setdefault(path, threading.Lock())
        kernel.function = getattr(kernel.library, entry)
        # host 함수는 kernel 인자 뒤에 grid 세 값을 받는다 (driver의 일반 launch와 같다).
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
        if stub_arguments != len(host_arguments) + 3:
            raise RuntimeError(
                f"{kernel.name}: model stub takes {stub_arguments} arguments; the launcher "
                f"passes {len(host_arguments)} kernel arguments and 3 grid values")
        kernel.devices = ctypes.c_uint32.in_dll(library, "pim_model_device_count").value
        config = kernel.config
        if kernel.devices != config.p_m * config.p_n * config.p_k:
            raise RuntimeError(f"{kernel.name}: model stub devices differ from [p_m,p_n,p_k]")
        kernel.slot_bytes = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_bytes"))
        slot_input = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_input"))
        slot_output = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_output"))
        slot_kinds = tuple((ctypes.c_int64 * slots).in_dll(library, "pim_model_slot_kind"))

        # 포인터 인자가 어느 GEMM operand인지: 0/1은 입력, 2는 출력.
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
        kernel.scalar_arguments.extend(ctypes.c_int32(size) for size in grid)
        # weight와 cache operand는 실행(upload 0) 호출에서 kernel하지 않는다.
        resident = tuple(weight or (kernel.kv is not None and kernel.kv[0] == operand)
                         for operand, weight in enumerate(kernel.weight_mask))
        kernel.argument_weights = tuple(
            int(index in kernel.pointer_operands and kernel.pointer_operands[index] < 2
                and resident[kernel.pointer_operands[index]])
            for index in range(len(kernel.scalar_arguments)))
        kernel.slot_operands = tuple(
            kernel.pointer_operands.get(argument) if argument >= 0 else None
            for argument in slot_input)
        kernel.slot_weights = tuple(
            argument >= 0 and kernel.argument_weights[argument] == 1
            and kernel.weight_mask[kernel.pointer_operands[argument]]
            for argument in slot_input)
        # [useful_rows, useful_cols, physical_rows, physical_cols, row_groups, col_groups, transpose]
        layouts = tuple((ctypes.c_int64 * (slots * 7)).in_dll(library, "pim_model_slot_layout"))
        kernel.slot_layouts = tuple(layouts[slot * 7:slot * 7 + 7] for slot in range(slots))
        # cache operand를 담는 slot. layer의 KEY/VALUE 영역에 놓인다.
        kernel.kv_slot = None if kernel.kv is None else kernel.slot_operands.index(kernel.kv[0])
        # memory table 종류: weight, key/value cache, state(descriptor chain 1, PMM 2: 실행 사이에
        # 남아야 한다), output(unstage로 비우는 buffer), 나머지는 실행마다 다시 채우는 input
        # (activation, 상수 등)
        kernel.slot_table_kinds = tuple(
            kernel.kv[1] if slot == kernel.kv_slot else WEIGHT if weight else STATE if kind in (1, 2)
            else OUTPUT if output >= 0 else INPUT
            for slot, (weight, kind, output) in enumerate(zip(kernel.slot_weights, slot_kinds, slot_output)))


class AiMXModelRuntime:
    def __init__(self, adapter):
        self.library = adapter.library
        self.base_fpga = adapter.spec.runtime_config.base_fpga
        self.units = adapter.spec.common_profile.num_units
        # context를 가진 kernel. slot을 공유하는 다른 layer의 kernel은 여기 없다 (cache를 읽는
        # kernel은 layer마다 context를 가지므로 모두 있다).
        self.kernels = []
        self.memory = None
        # table을 자른 region들의 (시작 offset, bytes). place가 만들고 bind가 FPGA마다 할당한다.
        self.chunks = []
        # (chunk index, FPGA) -> aimx_model_region. close가 context 다음에 해제한다.
        self.regions = {}
        # group index -> 그 group의 layer plan들 (실행 순서). place가 만들고 group 업로드가 쓴다.
        self.plans_of_group = {}
        # group 업로드 순서와 background pack (runtime.GroupLoader). place가 만든다.
        self.loader = None
        # .so 경로 -> Lock. 같은 .so의 호출과 그 호출이 남긴 시간 읽기를 묶어, 그 사이에 background
        # pack 호출이 stub 전역을 지우거나 더하지 못하게 한다.
        self.library_locks = {}
        # session을 연 thread. 이 thread의 pack은 요청 경로, 다른 thread의 pack은 background다.
        self.owner_thread = None
        # chain_build_ms는 bind에서 slot마다 descriptor chain을 만들어 올린 시간이다 (요청 밖).
        # concat_ms는 요청 경로의 pack 안에서 ConcatenatedWeight(규칙 ②)를 torch.cat으로 만든 시간이다
        # (pack_wall_ms 안). background_concat_ms는 background pack의 같은 시간이다 (요청 경로 밖).
        # pack_wait_ms는 run이 같은 .so를 쓰는 background pack 호출을 기다린 시간이다 (run_wall_ms 밖).
        self.totals = {"weight_bytes": 0, "invocations": 0, "run_wall_ms": 0.0, "chain_build_ms": 0.0,
                       "kv_bytes": 0, "kv_push_ms": 0.0, "kv_layout_check_ms": 0.0, "concat_ms": 0.0,
                       "background_concat_ms": 0.0, "pack_wait_ms": 0.0}
        # kernel -> [(cache, start, stop)]: 다음 cache kernel 실행 전에 보낼 위치
        self.kv_pending = {}
        # "run:mm" 처럼 kernel 이름마다 layer를 합친 호출 수, wall time, native 칸별 시간.
        self.breakdown = {}

    def compile_invocation(self, kernel, physical_inputs):
        return ModelCompileInvocation(self, kernel, physical_inputs)

    @staticmethod
    def _bytes(kernel, kind):
        return sum(size for size, table_kind in zip(kernel.slot_bytes, kernel.slot_table_kinds)
                   if table_kind == kind)

    def requirements(self, plans):
        # weight와 state(descriptor chain, PMM)는 layer의 slot에(cache를 읽는 kernel의 state는 layer
        # 전용 영역에), activation(input/output)은 모든 kernel이 처음부터 함께 쓰는 scratch에, cache
        # operand는 layer의 KEY/VALUE 영역에 놓인다.
        # bytes를 OPERAND_ALIGNMENT 배수로 올려 모든 offset을 정렬한다.
        return [
            KernelRequirement(plan.index, kernel.name, tuple(
                OperandRequirement(index, kind,
                                   (size + OPERAND_ALIGNMENT - 1) // OPERAND_ALIGNMENT * OPERAND_ALIGNMENT)
                for index, (size, kind) in enumerate(zip(kernel.slot_bytes, kernel.slot_table_kinds))))
            for plan in plans for kernel in plan.kernels
        ]

    def place(self, plans, memory, keep_packed):
        # phase overlay와 phase가 바뀔 때 descriptor chain을 다시 만드는 일은 아직 UPMEM만 한다.
        # AiMX는 phase 하나를 offset 0부터 배치하고, key/value cache는 그 위 [kv_base, capacity)에 둔다.
        if len(memory.phases) != 1:
            raise NotImplementedError(f"AiMX places one phase; got phases {list(memory.phases)}")
        self.memory = memory
        (self.phase, self.layout), = memory.phases.items()
        for plan in plans:
            self.plans_of_group.setdefault((plan.phase, self.layout.group_of_layer[plan.index]),
                                           []).append(plan)
            plan.weight_bytes_per_unit = sum(self._bytes(kernel, WEIGHT) for kernel in plan.kernels)
            plan.backend_plan = {
                "phase": plan.phase,
                "slot": self.layout.slot_of_layer[plan.index],
                "group": self.layout.group_of_layer[plan.index],
                "weight_bytes": plan.weight_bytes_per_unit,
                "state_bytes": sum(self._bytes(kernel, STATE) for kernel in plan.kernels),
                "scratch_bytes": self.layout.scratch_bytes,
                "bytes_per_unit": memory.bytes_per_unit,
            }
        # 상주가 없는 배치(shared_slot)는 layer마다 그 자리에서 pack하고 올린다.
        self.loader = GroupLoader(group_order(memory), self._pack_group, self._push_group,
                                  self._release_group, prefetch=not memory.shared_slot, keep=keep_packed)
        # slot의 weight, slot의 state, layer마다 cache kernel의 state, scratch 순서로 이어진 조각을
        # region 상한까지 묶는다. 조각 하나는 나누지 않으므로 한 slot의 weight는 언제나 한 region 안에 있다.
        start = 0
        for size in (*self.layout.slot_weight_bytes, *self.layout.slot_state_bytes,
                     *self.layout.kv_kernel_state_bytes, self.layout.scratch_bytes):
            if size > MAX_REGION_BYTES:
                raise ValueError(f"a memory-table piece of {size} bytes exceeds one AiMX region "
                                 f"({MAX_REGION_BYTES} bytes)")
            if self.chunks and self.chunks[-1][1] + size <= MAX_REGION_BYTES:
                self.chunks[-1] = (self.chunks[-1][0], self.chunks[-1][1] + size)
            elif size:
                self.chunks.append((start, size))
            start += size
        # cache 영역은 phase 영역과 떨어져 있으므로 새 region에서 시작하고, 이어진 항목끼리 묶는다.
        for entry in sorted((entry for key, entry in memory.entries.items() if key[0] == "kv"),
                            key=lambda entry: entry.offset):
            if entry.bytes > MAX_REGION_BYTES:
                raise ValueError(f"a key/value cache entry of {entry.bytes} bytes exceeds one AiMX region "
                                 f"({MAX_REGION_BYTES} bytes)")
            if (self.chunks and sum(self.chunks[-1]) == entry.offset
                    and self.chunks[-1][0] >= memory.kv_base
                    and self.chunks[-1][1] + entry.bytes <= MAX_REGION_BYTES):
                self.chunks[-1] = (self.chunks[-1][0], self.chunks[-1][1] + entry.bytes)
            else:
                self.chunks.append((entry.offset, entry.bytes))

    def _chunk(self, offset):
        """Index of the region (chunk) holding a table offset."""
        return bisect.bisect_right([chunk_start for chunk_start, _ in self.chunks], offset) - 1

    def _address(self, entry, fpga, field):
        """va, pa or host (shadow) address of a table entry on one FPGA: the region holding its offset."""
        index = self._chunk(entry.offset)
        region = ctypes.cast(self.regions[(index, fpga)], ctypes.POINTER(AiMXModelRegion)).contents
        return getattr(region, field) + entry.offset - self.chunks[index][0]

    def bind(self, plans):
        """Runtime: the regions on every FPGA, the contexts at the table addresses (the first
        layer of a slot creates them), then every slot's descriptor chains built and uploaded.
        Weights move only when a group is entered."""
        self.owner_thread = threading.get_ident()
        for fpga in range(self.base_fpga, self.base_fpga + self.units):
            for index, (_, size) in enumerate(self.chunks):
                self.regions[(index, fpga)] = self.library.aimx_model_region_create(
                    fpga, size, OPERAND_ALIGNMENT)
        first = {}
        for plan in plans:
            owner = first.setdefault(self.layout.slot_of_layer[plan.index], plan)
            for kernel, slot_kernel in zip(plan.kernels, owner.kernels):
                # cache를 읽는 kernel의 chain에는 그 layer의 cache 주소가 들어가므로 slot을 공유해도
                # layer마다 자기 context를 만든다 (state는 layer 전용 영역에 있다).
                self._create_kernel(plan, kernel, kernel if kernel.kv is not None else slot_kernel)
        # chain에는 buffer의 물리 주소가 들어가므로 slot마다(cache kernel은 layer마다) 하나다. 요청 전에 만들어 올린다
        # (아직 PIM 연산이 없으므로 업로드가 연산과 겹치지 않는다).
        start = time.perf_counter_ns()
        for kernel in self.kernels:
            self._call(kernel, None, None, upload=3)
        self.totals["chain_build_ms"] += (time.perf_counter_ns() - start) / 1e6

    def _create_kernel(self, plan, kernel, slot_kernel):
        jobs = kernel.p_b * kernel.devices
        if jobs > self.units:
            raise ValueError(f"{kernel.name}: {jobs} jobs exceed {self.units} FPGAs")
        # instance i가 FPGA 하나를 혼자 쓰고 그 cache window 전체를 가진다.
        if kernel.kv is not None and (kernel.devices != 1 or kernel.batch_rounds != 1):
            raise ValueError(f"{kernel.name}: an AiMX cache kernel runs every instance on its own FPGA in "
                             f"one round; got {kernel.devices} devices per instance and {kernel.batch_rounds} rounds")
        arguments = len(kernel.scalar_arguments)
        entries = [self.memory.entries[(plan.phase, plan.index, kernel.name, index)]
                   for index in range(len(kernel.slot_bytes))]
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
        else:
            # 같은 slot의 context(device buffer, descriptor chain)를 쓰므로 배치가 같아야 한다.
            if (kernel.slot_bytes, kernel.slot_table_kinds, kernel.offsets, jobs) != (
                    slot_kernel.slot_bytes, slot_kernel.slot_table_kinds, slot_kernel.offsets,
                    slot_kernel.p_b * slot_kernel.devices):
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

    def _pack_group(self, key):
        """Host images of one group's weight range, one per FPGA, for _push_group.

        Pack calls write host memory only, so this may run while other kernels compute.
        The only group of a phase (every layer resident) is uploaded once, before anything
        runs, so there is nothing to overlap: its packing is left to _push_group, which packs
        and sends one region at a time and so holds one region's image, not the group's.
        Returns (key, [(images {FPGA: image}, start, stop)]) or (key, None) for that case.
        """
        if self.layout.groups == 1:
            return key, None
        layers = self.plans_of_group[key]
        return key, [self._pack_range(layers, 0, sum(self.layout.slot_weight_bytes[:len(layers)]))]

    def _pack_range(self, layers, start, stop):
        """Images of the weight table range [start, stop) of layers, one per FPGA; start is a
        region start. A slot's weights never cross a region, so a kernel is in or out whole."""
        weight_kernels = []
        for plan in layers:
            for kernel in plan.kernels:
                if not any(kernel.weight_mask):
                    continue
                entry = next(self.memory.entries[(plan.phase, plan.index, kernel.name, index)]
                             for index, kind in enumerate(kernel.slot_table_kinds) if kind == WEIGHT)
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
        items = [(self.regions[(index, fpga)], image + chunk_start - start,
                  min(chunk_start + size, stop) - chunk_start)
                 for fpga, image in images.items()
                 for index, (chunk_start, size) in enumerate(self.chunks) if start <= chunk_start < stop]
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

    def _push_group(self, packed):
        key, pieces = packed
        if pieces is not None:
            for piece in pieces:
                self._push_range(*piece)
            return
        # 유일한 group: region마다 pack → push → 해제. 전송 수는 group을 한 번에 pack할 때와 같다.
        layers = self.plans_of_group[key]
        weight_bytes = sum(self.layout.slot_weight_bytes[:len(layers)])
        for chunk_start, size in self.chunks:
            if chunk_start >= weight_bytes:
                continue
            piece = self._pack_range(layers, chunk_start, min(chunk_start + size, weight_bytes))
            self._push_range(*piece)
            self._destroy_range(*piece)

    def _release_group(self, packed):
        _, pieces = packed
        for piece in pieces or ():
            self._destroy_range(*piece)

    def enter_layer(self, plan):
        # group이 바뀔 때만 그 group의 weight를 한 번 올린다 (pack은 대개 앞 group 실행 중에 끝나 있다).
        self.loader.enter((plan.phase, self.layout.group_of_layer[plan.index]))

    def exit_layer(self, plan):
        """Slots stay allocated; the next group overwrites only the weights."""

    def write_kv(self, kernel, cache, start, stop):
        """Queue positions [start, stop) of cache for the next run of any kernel reading the cache.

        cache is [kv_heads, positions, head_dim]; instance i reads the columns kernel.kv_windows[i]
        of its token-row view (residency.token_rows), transposed if kernel.kv says so. cache must
        keep those positions until they are sent.
        """
        operand, _, transposed = kernel.kv
        if operand != 1 or kernel.slot_layouts[kernel.kv_slot][6]:
            raise ValueError(f"{kernel.name}: AiMX writes a cache that is the B operand of a GEMM")
        _, n, k = kernel.shape
        # B는 [K, N]이다. 전치 cache operand(Kᵀ)는 열이 위치, 아니면 행이 위치다.
        positions, features = (n, k) if transposed else (k, n)
        if ({window_stop - window_start for window_start, window_stop in kernel.kv_windows} != {features}
                or cache.shape[1] != positions
                or max(window_stop for _, window_stop in kernel.kv_windows) > cache.shape[0] * cache.shape[2]):
            raise ValueError(f"{kernel.name}: cache {tuple(cache.shape)} with windows {kernel.kv_windows} "
                             f"does not match the B operand of (M, N, K) = {kernel.shape}")
        if not 0 <= start < stop <= positions:
            raise ValueError(f"positions [{start}, {stop}) are outside the cache of {positions}")
        self.kv_pending.setdefault(kernel, []).append((cache, start, stop))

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
        self._call(kernel, matrices, kernel.preparation_output, upload=2)
        for instance, image in enumerate(images):
            expected = torch.zeros(entry.bytes // 2, dtype=torch.int16)
            expected[offsets] = self._kv_values(kernel, cache, positions, instance).flatten()
            equal = torch.equal(self._int16_view(image, entry.bytes), expected)
            self.library.aimx_host_image_destroy(image, entry.bytes)
            if not equal:
                raise ValueError(f"{kernel.name}: the computed cache placement differs from the stub's pack")
        self.totals["kv_layout_check_ms"] += (time.perf_counter_ns() - start) / 1e6

    def _push_kv(self):
        """Write every queued position into the host shadows, then send each entry's changed byte span."""
        import torch

        # (region index, FPGA, entry offset) -> region 안 byte 구간 [first, last)
        spans = {}
        for kernel, writes in self.kv_pending.items():
            entry = kernel.kv_entry
            index = self._chunk(entry.offset)
            # entry가 region 안에서 시작하는 byte
            base = entry.offset - self.chunks[index][0]
            width = kernel.kv_windows[0][1] - kernel.kv_windows[0][0]
            for cache, start, stop in writes:
                if not kernel.kv_checked:
                    self._check_kv_layout(kernel, cache)
                    kernel.kv_checked = True
                positions = torch.arange(start, stop)
                offsets = self._kv_offsets(kernel, positions, torch.arange(width)).flatten()
                first, last = base + 2 * offsets.min().item(), base + 2 * (offsets.max().item() + 1)
                for instance, fpga in enumerate(kernel.fpgas):
                    self._int16_view(self._address(entry, fpga, "host"), entry.bytes)[offsets] = (
                        self._kv_values(kernel, cache, positions, instance).flatten())
                    previous = spans.get((index, fpga, entry.offset), (first, last))
                    spans[(index, fpga, entry.offset)] = (min(previous[0], first), max(previous[1], last))
        self.kv_pending.clear()
        regions = [self.regions[(index, fpga)] for index, fpga, _ in spans]
        self.library.aimx_model_push_ranges(
            len(regions), (ctypes.c_void_p * len(regions))(*regions),
            (ctypes.c_int64 * len(regions))(*(first for first, _ in spans.values())),
            (ctypes.c_int64 * len(regions))(*(last - first for first, last in spans.values())))
        self.totals["kv_bytes"] += sum(last - first for first, last in spans.values())

    def run(self, kernel, matrices, output):
        if kernel.kv is not None and self.kv_pending:
            # cache를 읽는 kernel이 처음 돌기 전에 모든 layer의 대기 위치를 보낸다.
            start = time.perf_counter_ns()
            self._push_kv()
            self.totals["kv_push_ms"] += (time.perf_counter_ns() - start) / 1e6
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

    def weight_table(self, plans):
        table = {}
        for plan in plans:
            for kernel in plan.kernels:
                for operand, weight in enumerate(kernel.weights):
                    if weight is None:
                        continue
                    table[(plan.phase, plan.index, kernel.name, operand)] = {
                        "tensor": weight,
                        "bytes_per_unit": sum(
                            size for size, slot_operand, slot_weight in zip(
                                kernel.slot_bytes, kernel.slot_operands, kernel.slot_weights)
                            if slot_weight and slot_operand == operand),
                        "fpgas": tuple(kernel.fpgas),
                    }
        return table

    def memory_table(self, plans):
        """One row per table entry on every FPGA of its kernel.

        pa is the planned address (region + table offset); device_pa is the address the
        stub allocated, 0 until the kernel first runs. They must be equal once allocated.
        Input/output rows of different kernels share the scratch addresses. A kernel that
        reads the key/value cache has rows for every layer (its own context); the other
        kernels have rows for the first layer of each slot.
        """
        first = {}
        layers = {}
        for plan in plans:
            slot = self.layout.slot_of_layer[plan.index]
            first.setdefault(slot, plan)
            layers.setdefault(slot, []).append(plan.index)
        rows = []
        for plan in plans:
            slot = self.layout.slot_of_layer[plan.index]
            for kernel in plan.kernels:
                if first[slot] is not plan and kernel.kv is None:
                    continue
                for fpga, context in zip(kernel.fpgas, kernel.contexts):
                    resident = ctypes.cast(context, ctypes.POINTER(AiMXResidentContext)).contents
                    for index in range(len(kernel.slot_bytes)):
                        entry = self.memory.entries[(plan.phase, plan.index, kernel.name, index)]
                        rows.append({"slot": slot,
                                     "layers": layers[slot] if kernel.kv is None else [plan.index],
                                     "kernel": kernel.name,
                                     "unit": fpga, "buffer": index, "kind": entry.kind,
                                     "offset": entry.offset, "pa": self._address(entry, fpga, "pa"),
                                     "bytes": entry.bytes, "device_pa": resident.buffers[index].pa})
        return rows

    def stats(self):
        totals = dict(self.totals)
        # place 전에 준비가 실패해도 정리 경로가 통계를 읽는다. 그때는 group 업로드가 없다.
        if self.loader is not None:
            totals.update(self.loader.totals)
        totals["breakdown"] = {key: dict(record) for key, record in self.breakdown.items()}
        totals["live_bytes"] = sum(
            self.library.aimx_model_live_bytes(context)
            for kernel in self.kernels for context in kernel.contexts)
        return totals

    def close(self):
        # background pack이 context를 읽고 있을 수 있으므로 먼저 끝낸다.
        if self.loader is not None:
            self.loader.close()
        for kernel in self.kernels:
            for context in kernel.contexts:
                self.library.aimx_model_destroy(context)
        self.kernels.clear()
        # context가 region 안의 buffer를 가리키므로 context를 먼저 해제한다.
        for region in self.regions.values():
            self.library.aimx_model_region_destroy(region)
        self.regions.clear()
        # kernel 호출이 남긴 host 조립 buffer를 돌려준다. 측정 후보마다 새 DSO가 올라와도 쌓이지 않는다.
        self.library.aimx_host_cache_clear()
