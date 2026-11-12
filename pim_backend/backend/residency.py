"""Target-neutral memory management table of a compiled model.

Adapters report only numbers: their actual units, the capacity of one unit and
the per-unit bytes of every kernel operand. The planner never sees vendor handles.

Every unit has the same layout, so one table of offsets from the unit's memory
base serves all units. Phase areas grow up from offset 0 and the key/value cache
grows down from the capacity: layer by layer, the key then the value region, each
below the previous one. A kernel operand of kind KEY or VALUE reads that region in
place; its per-unit bytes, and which token positions a unit holds there, come
from the kernel that reads it (its config and the adapter's operand layout), so
every kernel reading one region must need the same bytes. Every phase of a
request (prefill, decode) lays its own area out from offset 0, and the phases
overlay one another: only the phase that runs holds the area, so its weights
overwrite those of the previous phase. The cache is written to the device only
right before the first phase that reads it, so the phases that run before that
one may use the whole unit, the cache's range included; the later phases end
below the cache.

One slot holds the weights and state of one layer's kernels; layer i takes slot
i mod slots and belongs to group i // slots. If every layer fits there is one
group; otherwise the layers of one group fill every slot and are uploaded
together, overwriting only the weights of the previous group while buffers and
instructions stay in place. The state of a kernel that reads the key/value cache is
the exception: its instructions hold that layer's cache addresses, so every layer
keeps its own outside the slots. A phase area holds the weights of every slot, then
the state of every slot, then the cache-kernel state of every layer, then the input
and output scratch. The weights of one
group are therefore one contiguous range, so a group upload is one transfer per
unit. Every kernel uses the scratch from its start, so each scratch part is as
large as its largest kernel.

The cache is sent in rows (plan_memory kv_row_bytes): one entry per row of every cache region,
("kv_row", layer, kind, row), at the same offset on every unit, whose host column points every
unit at the bytes of that row: the host cache row on UPMEM (design/KVCache_Common.md §7), the
region host shadow on AiMX. Layers that share a memory area have rows at the same offsets.

A target that lets several layers share one memory area of the cache (plan_memory
kv_placements) gives every cache region a KVPlacement: the regions of one area take one
place, and a kernel operand reading a region starts shift_bytes after the area start.

The table also has a host column (MemoryTable.hosts): for an entry whose bytes are on the
host, the address of those bytes on every unit. Units that receive the same bytes share
one address. A transfer is a run of entries (or part of one) read with their host column
(PIMSession._push, pim_device.h).
"""

from dataclasses import dataclass, field


WEIGHT = "weight"
# weight가 아닌 장치 상주 memory (실행 사이에 남아야 하는 descriptor chain, PMM 등)
STATE = "state"
INPUT = "input"
OUTPUT = "output"
# key/value cache 항목, 그리고 그 영역을 그대로 읽는 kernel operand
KEY = "key"
VALUE = "value"
# cache 영역의 한 줄 항목 ("kv_row", layer, kind, row): 모든 unit에서 같은 offset. unit마다 어느
# 위치의 줄인지는 target이 정하고 host 열이 가리킨다.
KV_ROW = "kv_row"


def token_rows(cache, positions, start, stop):
    """Columns [start, stop) of the token-row view of a host key/value cache, at positions.

    The host cache of a layer is [kv_heads, positions, head_dim], one KV head after another.
    A cache kernel names the KV heads it reads as columns of the view [positions, kv_heads *
    head_dim] (kernel.kv_windows); start and stop fall on head boundaries. positions is an
    index tensor or a slice. Returns a copy, [len(positions), stop - start].
    """
    head_dim = cache.shape[2]
    heads = cache[start // head_dim:stop // head_dim, positions]
    return heads.permute(1, 0, 2).reshape(heads.shape[1], stop - start)


def token_columns(cache, start, stop, group_tokens):
    """The transpose of the columns [start, stop) of the token-row view, as a cache kernel's B.

    Returns [head_dim, heads * positions]. Its columns run Block Group by Block Group: one Group
    holds group_tokens consecutive tokens of every head, the heads side by side, so new tokens
    land in whole Groups. positions is a multiple of group_tokens.
    """
    head_dim = cache.shape[2]
    heads = cache[start // head_dim:stop // head_dim]
    count, positions = heads.shape[:2]
    groups = heads.reshape(count, positions // group_tokens, group_tokens, head_dim)
    return groups.permute(3, 1, 0, 2).reshape(head_dim, count * positions)


@dataclass(frozen=True)
class UnitResources:
    units: int
    capacity_bytes: int


@dataclass(frozen=True)
class KVPlacement:
    """Where one cache region (layer, KEY/VALUE) lies when layers share a memory area.

    Regions with the same area take one place. Kernel operands of the region start
    shift_bytes after the area start. tail_bytes follow the operand bytes in the area:
    kernels may read them, and buffers that start after the area start end inside them.
    """

    area: tuple
    shift_bytes: int
    tail_bytes: int = 0


@dataclass(frozen=True)
class OperandRequirement:
    """Per-unit bytes of one kernel operand; operand is the adapter's binding index."""

    operand: int
    kind: str
    bytes: int


@dataclass(frozen=True)
class KernelRequirement:
    layer: int
    kernel: str
    operands: tuple

    def _bytes(self, kind):
        return sum(operand.bytes for operand in self.operands if operand.kind == kind)

    @property
    def weight_bytes(self):
        return self._bytes(WEIGHT)

    @property
    def state_bytes(self):
        return self._bytes(STATE)

    @property
    def input_bytes(self):
        return self._bytes(INPUT)

    @property
    def output_bytes(self):
        return self._bytes(OUTPUT)

    @property
    def kv_bytes(self):
        return self._bytes(KEY) + self._bytes(VALUE)


@dataclass(frozen=True)
class MemoryEntry:
    """One region; offset is from the memory base of every unit.

    Kernel operands belong to a phase. Key/value cache entries have no phase, kernel
    or operand: they stay at the same offset through every phase. A KEY/VALUE kernel
    operand entry has the offset of the cache entry it reads.
    """

    kind: str
    phase: str | None
    layer: int
    kernel: str | None
    operand: int | None
    # weight/state는 slot과 group에 속한다. scratch(input/output), key/value cache, cache를 읽는
    # kernel의 state(layer 전용)는 None이다.
    slot: int | None
    group: int | None
    offset: int
    bytes: int


@dataclass(frozen=True)
class PhaseLayout:
    """The area of one phase, from offset 0."""

    # slot 수와 layer group 수. layer i는 slot i mod slots, group i // slots에 놓인다.
    slots: int
    groups: int
    # layer index -> slot
    slot_of_layer: dict
    # layer index -> group. 한 group의 layer들은 함께 올라간다.
    group_of_layer: dict
    # slot마다 weight + state bytes
    slot_bytes: tuple
    # slot마다 weight bytes와 state bytes. weight 영역은 phase 시작, state 영역은 그 뒤다.
    slot_weight_bytes: tuple
    slot_state_bytes: tuple
    # layer마다(layer 순서) cache를 읽는 kernel의 state bytes. 그 layer의 cache 주소를 담으므로
    # slot을 공유하지 않고 state 영역 뒤에 layer 순서로 놓인다.
    kv_kernel_state_bytes: tuple
    scratch_bytes: int
    # phase 영역 전체 bytes
    bytes: int


@dataclass(frozen=True)
class MemoryTable:
    units: int
    capacity_bytes: int
    # key/value cache bytes와 그 시작 offset. cache는 [kv_base, capacity_bytes)를 차지한다.
    kv_bytes: int
    kv_base: int
    # 한 시점에 unit이 담는 최대 bytes: cache 전 phase 영역, 또는 cache + 그 뒤 phase 영역
    bytes_per_unit: int
    # phase -> PhaseLayout (실행 순서)
    phases: dict
    # (phase, layer, kernel, operand) 또는 ("kv", layer, KEY/VALUE) -> MemoryEntry
    entries: dict
    # True면 모든 layer가 slot 하나를 나눠 쓰고 layer에 들어갈 때마다 weight를 올린다 (상주 없음).
    shared_slot: bool = False
    # host 열: MemoryEntry -> unit별 host 주소 (int64 tensor [units], 0이면 그 unit은 항목을 쓰지 않는다).
    # 위 열들은 compile 때 정해지고, 이 열만 실행 중에 채운다. weight는 pack이 채우고 전송 뒤 비우며,
    # key/value cache와 state는 host 사본이 있는 동안 남는다. 장치로 보내는 내용은 이 열이 가리킨다.
    hosts: dict = field(default_factory=dict)


def _plan_phase(phase, requirements, base, capacity_bytes, entries, shared_slot, kv_placements, max_slots,
                even_groups):
    """Slots, groups and operand offsets of one phase area that starts at base.

    shared_slot puts every layer in one slot (groups = layers) even when all would fit.
    max_slots, if given, bounds the slot count (layers per group) below what fits.
    even_groups lowers a slot count below the layer count to the largest divisor of the
    layer count, so every group holds the same number of layers.
    The state of a kernel that reads the key/value cache never shares a slot: every layer
    keeps its own (kv_kernel_state_bytes), whatever the slot count."""
    layers = sorted({requirement.layer for requirement in requirements})
    kernels = {layer: [requirement for requirement in requirements if requirement.layer == layer]
              for layer in layers}
    layer_weight = {layer: sum(requirement.weight_bytes for requirement in kernels[layer])
                    for layer in layers}
    # cache를 읽는 kernel의 state는 그 layer의 cache 주소를 담으므로 slot에 넣지 않는다.
    layer_state = {layer: sum(requirement.state_bytes for requirement in kernels[layer]
                              if not requirement.kv_bytes)
                   for layer in layers}
    kv_kernel_state_bytes = tuple(sum(requirement.state_bytes for requirement in kernels[layer]
                                     if requirement.kv_bytes)
                                 for layer in layers)
    input_bytes = max(requirement.input_bytes for requirement in requirements)
    output_bytes = max(requirement.output_bytes for requirement in requirements)
    scratch = input_bytes + output_bytes
    # slot 수와 상관없이 늘 놓이는 bytes
    fixed = sum(kv_kernel_state_bytes) + scratch
    if (not shared_slot and (max_slots is None or max_slots >= len(layers))
            and sum(layer_weight.values()) + sum(layer_state.values()) + fixed <= capacity_bytes):
        slot_weight_bytes = tuple(layer_weight[layer] for layer in layers)
        slot_state_bytes = tuple(layer_state[layer] for layer in layers)
    else:
        # 한 slot에 여러 layer가 차례로 들어가므로 operand별 크기가 모두 같아야 한다.
        layouts = {layer: [(operand.kind, operand.bytes) for requirement in kernels[layer]
                           for operand in requirement.operands]
                   for layer in layers}
        for layer in layers[1:]:
            if layouts[layer] != layouts[layers[0]]:
                raise ValueError(
                    f"{phase}: layers share a slot; layer {layer} operands need {layouts[layer]} bytes, "
                    f"layer {layers[0]} operands {layouts[layers[0]]}")
        layer_bytes = layer_weight[layers[0]] + layer_state[layers[0]]
        slots = (capacity_bytes - fixed) // layer_bytes
        if slots < 1:
            raise ValueError(
                f"{phase}: one layer does not fit one unit: it needs {layer_bytes} bytes, "
                f"scratch {scratch} and cache-kernel state {sum(kv_kernel_state_bytes)}, "
                f"the phase area has {capacity_bytes}")
        if max_slots is not None:
            slots = min(slots, max_slots)
        if even_groups:
            # 32 layer에 10 slot이 들어가면 8 slot (group 4개, group마다 8 layer)
            slots = max(count for count in range(1, min(slots, len(layers)) + 1) if len(layers) % count == 0)
        if shared_slot:
            slots = 1
        slot_weight_bytes = (layer_weight[layers[0]],) * slots
        slot_state_bytes = (layer_state[layers[0]],) * slots
    slot_bytes = tuple(weight + state for weight, state in zip(slot_weight_bytes, slot_state_bytes))
    slots = len(slot_bytes)
    slot_of_layer = {layer: position % slots for position, layer in enumerate(layers)}
    group_of_layer = {layer: position // slots for position, layer in enumerate(layers)}

    weight_end = base + sum(slot_weight_bytes)
    state_end = weight_end + sum(slot_state_bytes)
    kv_state_end = state_end + sum(kv_kernel_state_bytes)
    # cache kernel의 state는 slot state 뒤에 layer 순서로 이어진다.
    kv_state_offset = state_end
    for layer in layers:
        slot = slot_of_layer[layer]
        # 같은 slot의 layer는 같은 offset을 받는다. weight는 weight 영역, state는 state 영역의
        # 앞 slot들 바로 뒤에서 시작한다.
        offsets = {WEIGHT: base + sum(slot_weight_bytes[:slot]),
                   STATE: weight_end + sum(slot_state_bytes[:slot])}
        for requirement in kernels[layer]:
            offsets[INPUT] = kv_state_end
            offsets[OUTPUT] = kv_state_end + input_bytes
            for operand in requirement.operands:
                if operand.kind in (KEY, VALUE):
                    # phase 영역을 쓰지 않고 key/value cache 영역을 그대로 읽는다.
                    shift = 0 if kv_placements is None else kv_placements[(layer, operand.kind)].shift_bytes
                    entries[(phase, layer, requirement.kernel, operand.operand)] = MemoryEntry(
                        operand.kind, phase, layer, requirement.kernel, operand.operand, None, None,
                        entries[("kv", layer, operand.kind)].offset + shift, operand.bytes)
                    continue
                if operand.kind == STATE and requirement.kv_bytes:
                    entries[(phase, layer, requirement.kernel, operand.operand)] = MemoryEntry(
                        STATE, phase, layer, requirement.kernel, operand.operand, None, None,
                        kv_state_offset, operand.bytes)
                    kv_state_offset += operand.bytes
                    continue
                resident = operand.kind in (WEIGHT, STATE)
                entries[(phase, layer, requirement.kernel, operand.operand)] = MemoryEntry(
                    operand.kind, phase, layer, requirement.kernel, operand.operand,
                    slot if resident else None, group_of_layer[layer] if resident else None,
                    offsets[operand.kind], operand.bytes)
                offsets[operand.kind] += operand.bytes
    return PhaseLayout(slots, max(group_of_layer.values()) + 1, slot_of_layer, group_of_layer,
                       slot_bytes, slot_weight_bytes, slot_state_bytes, kv_kernel_state_bytes, scratch,
                       kv_state_end + scratch - base)


def plan_memory(resources, requirements, *, shared_slot=False, kv_row_bytes=None, kv_placements=None,
                max_slots=None, even_groups=False):
    """The memory table that fits one unit.

    requirements maps each phase, in execution order, to its kernel requirements.
    shared_slot gives every phase one slot that all its layers take in turn.
    max_slots, if given, bounds the slots of every phase (layers per group) below what fits.
    even_groups makes every group of a phase hold the same number of layers (_plan_phase).
    The key/value cache regions are those the KEY/VALUE kernel operands read; a
    model without them has no cache on the device. The phases before the first one
    that reads the cache may use the whole unit. Every kernel is assumed to occupy
    the first unit, so kernel sums bound the most loaded unit.
    kv_row_bytes maps KEY/VALUE to the bytes of one cache row and splits every cache region of
    that kind into ("kv_row", layer, kind, row) entries.
    kv_placements, from a target whose layers share cache memory areas, maps every
    (layer, KEY/VALUE) cache region to its KVPlacement.
    """
    # (layer, KEY/VALUE) -> unit당 bytes. 같은 영역을 읽는 kernel은 모두 같은 bytes여야 한다.
    regions = {}
    # cache를 처음 읽는 phase의 순서. 읽는 phase가 없으면 모든 phase가 그 앞이다.
    first_reader = len(requirements)
    for index, (phase, phase_requirements) in enumerate(requirements.items()):
        for requirement in phase_requirements:
            for operand in requirement.operands:
                if operand.kind not in (KEY, VALUE):
                    continue
                first_reader = min(first_reader, index)
                region = (requirement.layer, operand.kind)
                if regions.setdefault(region, operand.bytes) != operand.bytes:
                    raise ValueError(
                        f"{phase} layer {requirement.layer} {requirement.kernel} reads the {operand.kind} "
                        f"cache with {operand.bytes} bytes per unit; another kernel reads it with "
                        f"{regions[region]}")
    entries = {}
    kv_base = resources.capacity_bytes
    # 공유 영역 -> (offset, bytes). kv_placements가 없으면 영역마다 layer의 key 또는 value 하나다.
    areas = {}
    # capacity에서 아래로 layer마다 key, value 순서로 놓는다. 공유 영역은 처음 나올 때 한 번 놓는다.
    for layer, kind in sorted(regions, key=lambda region: (region[0], region[1] != KEY)):
        if kv_placements is None:
            area, area_bytes = (layer, kind), regions[layer, kind]
        else:
            area = kv_placements[layer, kind].area
            area_bytes = regions[layer, kind] + kv_placements[layer, kind].tail_bytes
        if area not in areas:
            kv_base -= area_bytes
            areas[area] = (kv_base, area_bytes)
        if areas[area][1] != area_bytes:
            raise ValueError(f"layer {layer} {kind} cache needs {area_bytes} bytes in area {area}; "
                             f"the area has {areas[area][1]}")
        entries[("kv", layer, kind)] = MemoryEntry(
            kind, None, layer, None, None, None, None, areas[area][0], area_bytes)
        if kv_row_bytes is None:
            continue
        row_bytes = kv_row_bytes[kind]
        if regions[layer, kind] % row_bytes:
            raise ValueError(f"layer {layer} {kind} cache of {regions[layer, kind]} bytes per unit is not "
                             f"whole rows of {row_bytes} bytes")
        for row in range(regions[layer, kind] // row_bytes):
            entries[("kv_row", layer, kind, row)] = MemoryEntry(
                KV_ROW, None, layer, None, None, None, None, areas[area][0] + row * row_bytes, row_bytes)
    kv_bytes = resources.capacity_bytes - kv_base
    if kv_base < 0:
        raise ValueError(f"the key/value cache needs {kv_bytes} bytes per unit; "
                         f"capacity is {resources.capacity_bytes}")
    # 모든 phase가 offset 0부터 같은 영역을 번갈아 쓴다. cache를 처음 읽는 phase부터는 cache 아래에서 끝난다.
    phases = {phase: _plan_phase(phase, phase_requirements, 0,
                                 kv_base if index >= first_reader else resources.capacity_bytes, entries,
                                 shared_slot, kv_placements, max_slots, even_groups)
              for index, (phase, phase_requirements) in enumerate(requirements.items())}
    # cache 전 phase는 자기 영역만, 그 뒤 phase는 cache와 함께 담긴다.
    held = [layout.bytes + (kv_bytes if index >= first_reader else 0)
            for index, layout in enumerate(phases.values())]
    return MemoryTable(resources.units, resources.capacity_bytes, kv_bytes, kv_base,
                       max(held), phases, entries, shared_slot)
