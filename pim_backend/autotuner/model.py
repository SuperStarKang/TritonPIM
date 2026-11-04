"""Numbers one PIM target supplies to the target-neutral autotuner.

Seed generation, constraints and features call only ``TargetModel``. Every
target-specific rule lives in one subclass below.
"""

from dataclasses import replace
from math import prod

from .targets import AiMXRuntimeConfig, PIMGemmProfileSpec, PIMGemvProfileSpec, UPMEMRuntimeConfig
from .types import TRITON_BLOCK, PIMConfig, ceil_div


AIMX_PMM_BYTES = 0x30000
AIMX_RUNTIME_POOL_BYTES = 2 * 1024 * 1024
AIMX_MAX_SINGLE_ALLOCATION_BYTES = 1023 * AIMX_RUNTIME_POOL_BYTES
# AiMX DRAM은 8 KiB를 256 bank에 32 B씩 interleave한다.
AIMX_INTERLEAVE_BYTES = 8192
AIMX_BANK_SLICE_BYTES = 32
# K^T의 Block Group n: batch 8의 block 폭이다. B 행 하나(4096열)를 layer 8개가 나눠 쓴다.
AIMX_KEY_GROUP_N = 512


def _round_up(value, unit):
    return ceil_div(value, unit) * unit


def group_extent(config):
    return (
        config.block_m * config.group_m,
        config.block_n * config.group_n,
        config.block_k * config.group_k,
    )


def access_footprint_bytes(problem, extents):
    """Logical bytes of all unique ``pim.place`` buffers over ``extents``."""
    return sum(
        access.elements(extents) * access.element_bytes
        for access in problem.accesses
    )


def aimx_runtime_allocations(problem, target, config):
    """Precompile lower bound for GEMM/GEMV residency and its MAC chain.

    Scratch, constants, copies and fused operations come from the compiled
    Common IR. The target's allocation report and capacity check are final.
    """
    runtime = target.runtime_config
    assert isinstance(runtime, AiMXRuntimeConfig)
    if problem.compute_kind == "matvec":
        # yᵀ = xᵀ·Wᵀ (batch 1): x는 A 한 행, Wᵀ는 B [K × M], y는 C 한 행이다.
        # 출력 lane 4096개가 M 방향이고 vecA 한 번이 K 256개다.
        useful_m, _, useful_k = group_extent(config)
        physical_m = _round_up(useful_m, 4096)
        physical_k = _round_up(useful_k, 256)
        steps = ceil_div(useful_k, 256)
        descriptor_groups = config.tile_m * (
            config.tile_k * 2 * (physical_k // 256)
            + (physical_m // 4096) * (2 * config.tile_k * steps + 1)
        )
        return {
            "PMM": AIMX_PMM_BYTES,
            # x의 K-group 행은 b=1의 A pitch 조건으로 4096 배수다.
            "A": config.tile_k * _round_up(useful_k, 4096) * 2,
            "Arel": config.tile_k * physical_k * 2 * 16,
            "B": config.tile_m * config.tile_k * physical_k * physical_m * 2,
            "C": config.tile_m * physical_m * 2,
            "descriptor chain": descriptor_groups * 512,
        }
    batch = runtime.batch
    useful_m, useful_n, useful_k = group_extent(config)
    physical_m = _round_up(useful_m, batch)
    # B/C Group panel rows are stored 4096 elements wide (aimx_matmul_row_alignment),
    # while MAC/drain covers only useful N in 4096/batch microtiles.
    physical_n = _round_up(useful_n, 4096)
    computed_n = _round_up(useful_n, 4096 // batch)
    # C는 Group이 행 폭을 나누면 Group을 한 행에 옆으로 이어 저장한다 (lowering의 panelCols).
    output_n = (_round_up(config.tile_n * useful_n, physical_n)
                if useful_n == computed_n and physical_n % useful_n == 0 else config.tile_n * physical_n)
    physical_k = _round_up(useful_k, 256)
    # B의 K는 MAC step(256/batch)까지만 올려 저장한다. 256까지 남은 MAC은 A=0이다.
    stored_k = _round_up(useful_k, 256 // batch)
    # A의 K 저장 pitch (lowering의 matmul-k-alignment, 0이면 4096/batch).
    padded_k = _round_up(useful_k, runtime.matmul_k_alignment or 4096 // batch)

    rows = physical_m // batch
    cols = computed_n * batch // 4096
    steps = ceil_div(useful_k, 256 // batch)
    tile_steps = _round_up(config.tile_k * steps, batch)
    descriptor_groups = config.tile_m * config.tile_n * (
        config.tile_k * 2 * (physical_k // 256) * rows
        + rows * cols * (2 * tile_steps + 1)
    )
    # AiMX staging converts host values to BF16; host dtype is not DRAM dtype.
    input_bytes = output_bytes = 2
    return {
        "PMM": AIMX_PMM_BYTES,
        "A": config.tile_m * config.tile_k * physical_m * padded_k * input_bytes,
        "Arel": config.tile_k * physical_m * physical_k * input_bytes * 16,
        "B": config.tile_k * config.tile_n * stored_k * physical_n * input_bytes,
        "C": config.tile_m * physical_m * output_n * output_bytes,
        "descriptor chain": descriptor_groups * 512,
    }


class TargetModel:
    """Target-neutral defaults: logical footprint, no padding, any mapping."""

    @property
    def launch_timing_name(self):
        raise NotImplementedError("target must name its synchronous device invocation timing")

    @property
    def gemm_profile_spec(self):
        raise NotImplementedError("target must provide its GEMM profiling shape and dtypes")

    @property
    def gemv_profile_spec(self):
        raise NotImplementedError("target must provide its GEMV profiling shape and dtypes")

    def __init__(self, target):
        self.target = target
        self.profile = target.common_profile

    @property
    def num_units(self):
        return self.profile.num_units

    @property
    def local_capacity(self):
        return self.profile.local_capacity_limit_bytes

    @property
    def bank_capacity(self):
        return self.profile.bank_capacity_limit_bytes

    @property
    def unit_capacity(self):
        return self.profile.banks_per_unit * self.profile.bank_capacity_limit_bytes

    def kernel_target(self, problem, kv_transposed=False):
        """Target spec one GEMM of ``problem`` is tuned and compiled with; kv_transposed if its
        operand is the transpose of key/value cache windows."""
        return self.target

    def block(self, problem):
        """Triton Block (m, n, k) of ``problem``."""
        return TRITON_BLOCK

    def problem_reason(self, problem):
        return None

    def group_reason(self, problem, extent):
        """Why one device cannot compute a Block Group of ``extent``."""
        return None

    def mapping_reason(self, problem, partitions):
        """Why ``[p_m,p_n,p_k]`` cannot be lowered."""
        return None

    def allocation_reason(self, problem, config):
        """Target allocation limits other than the unit capacity."""
        return None

    def kv_flush_positions(self, instances):
        """Cache positions sent at once, so that every transfer unit gets the same bytes
        (design/KVCache_Common.md §5); instances is the cache kernel's instance count."""
        raise NotImplementedError(f"{type(self).__name__} defines no key/value cache flush rule")

    def kv_capacity_unit(self, instances):
        """The cache capacity (positions) is a multiple of this."""
        raise NotImplementedError(f"{type(self).__name__} defines no key/value cache capacity rule")

    def kv_layers_per_area(self, problem, transposed):
        """Layers whose cache regions of this kernel share one memory area."""
        return 1

    def kv_group_tokens(self, heads, positions):
        """Tokens of each head that one Block Group of a transposed cache operand holds
        (residency.token_columns). By default the whole cache is one Group."""
        return positions

    def resident_operand_reason(self, problem, config, operand, transposed, instances):
        """Why the resident operand (the key/value cache) cannot be kept with config.

        operand is its GEMM operand index, transposed whether it is the transpose of the cache
        window, and instances the GEMMs of the kernel, which all run in one batch round."""
        return None

    def resident_operand_config(self, problem, operand, transposed, instances):
        """The config the target keeps the resident operand with; None if the target has no
        such rule."""
        return None

    def access_allocations(self, problem, config):
        """Allocated bytes of each ``problem.accesses`` in one Execution Tile."""
        return tuple(
            access.elements(config.execution_extent) * access.element_bytes
            for access in problem.accesses
        )

    def overhead_allocations(self, problem, config):
        """Resident bytes of one Execution Tile that belong to no access."""
        return {}

    def scheduled_compute(self, problem, config):
        """Compute points one Execution Tile occupies, padding included."""
        return prod(config.execution_extent)

    def minimum_compute(self, problem):
        """Compute points the whole problem occupies under any config: the padding the
        target's compute width itself adds, and no more."""
        return prod(problem.axis_extents)

    def physical_pressure(self, plans):
        """Unit memory pressure of the allocation plans reported by lowering."""
        return max(sum(plan) for plan in plans) / self.unit_capacity


class UPMEMModel(TargetModel):
    launch_timing_name = "kernel"

    def _profile_rows(self):
        runtime = self.target.runtime_config
        assert isinstance(runtime, UPMEMRuntimeConfig)
        group_rows = runtime.nr_tasklets or self.profile.lanes_per_core
        if group_rows < 1:
            raise ValueError("UPMEM profiling requires a positive active tasklet count")
        block_rows = 1
        # Triton Block은 2의 거듭제곱으로 두고 남는 tasklet 배수는 Group에 둔다.
        while group_rows % 2 == 0:
            block_rows *= 2
            group_rows //= 2
        return block_rows, group_rows

    @property
    def gemm_profile_spec(self):
        runtime = self.target.runtime_config
        assert isinstance(runtime, UPMEMRuntimeConfig)
        tasklets = runtime.nr_tasklets or self.profile.lanes_per_core
        # SingleUtil의 열·누산 크기(32, 16)를 출발점으로, 활성 tasklet마다 출력 한 행을 준다.
        return PIMGemmProfileSpec(
            TRITON_BLOCK, "int8", "int32",
            (tasklets // TRITON_BLOCK[0], 32 // TRITON_BLOCK[1], 16 // TRITON_BLOCK[2]))

    @property
    def gemv_profile_spec(self):
        block_rows, group_rows = self._profile_rows()
        # 기존 GEMV 커널의 누산 크기 64를 출발점으로 비교한다.
        return PIMGemvProfileSpec(
            (block_rows, 1, 64), "int32", "int32", (group_rows, 1, 1))

    def block(self, problem):
        # tasklet은 출력 m 행을 나누므로 n은 Block n보다 작아도 된다. n이 작은 matmul(decode에서
        # KV head 하나를 읽는 query head들을 전치해 쌓은 attention)은 Block n을 n에 맞춰 0을 계산하지 않는다.
        if problem.compute_kind == "matmul" and problem.N < TRITON_BLOCK[1]:
            return (TRITON_BLOCK[0], 1 << (problem.N - 1).bit_length(), TRITON_BLOCK[2])
        return TRITON_BLOCK

    def group_reason(self, problem, extent):
        runtime = self.target.runtime_config
        assert isinstance(runtime, UPMEMRuntimeConfig)
        lanes = runtime.nr_tasklets or self.profile.lanes_per_core
        # 모든 tasklet이 Block Group 하나의 출력 m 행을 똑같이 나눠 계산한다.
        if extent[0] % lanes:
            return (
                f"Block Group m extent({extent[0]})가 tasklet 수({lanes})로 "
                "나누어떨어지지 않는다")
        return None

    # key/value cache 배치 (design/KVCache_Common.md §7). head 하나에 DPU num_units // instances개이고,
    # 위치 p는 DPU (p mod 그 수)로 간다(폭 1). kernel이 보는 행 순서는 DPU 우선이므로 DPU 하나의 위치들이
    # Execution Tile 하나이고 round는 1이다. DPU당 위치 수는 Group KV_GROUP의 배수다 (QK는 tasklet이
    # 위치 행을, SV는 Block k가 위치를 나눈다).
    KV_GROUP = 16

    def kv_flush_positions(self, instances):
        """One position per DPU of a head group (width 1): each flush gives every DPU one row
        of every cache matrix."""
        units = self.num_units // instances
        if units < 1:
            raise ValueError(f"{instances} cache instances exceed {self.num_units} DPUs")
        return units

    def kv_capacity_unit(self, instances):
        return self.KV_GROUP * self.kv_flush_positions(instances)

    def resident_operand_config(self, problem, operand, transposed, instances):
        """Every DPU of a head group keeps its positions (p mod DPUs) as one Execution Tile of
        KV_GROUP-position Block Groups, the head dimension whole."""
        if problem.compute_kind != "matvec" or operand != 1:
            raise ValueError("UPMEM keeps the key/value cache as the B operand of a one-row GEMV")
        block_m, _, block_k = TRITON_BLOCK
        # GEMV 문제의 m은 출력, k는 축소 축이다. B가 cache window의 전치(QK)면 m이, 아니면(SV) k가 위치다.
        positions, features = (problem.M, problem.K) if transposed else (problem.K, problem.M)
        feature_block = block_k if transposed else block_m
        unit = self.kv_capacity_unit(instances)
        if positions % unit or features % feature_block:
            raise ValueError(f"cache of {positions} positions x {features} features: positions must be a "
                             f"multiple of {unit} ({self.KV_GROUP} on each of {unit // self.KV_GROUP} DPUs "
                             f"per head) and features of {feature_block}")
        devices = self.kv_flush_positions(instances)
        groups = positions // devices // self.KV_GROUP
        if transposed:
            return PIMConfig(block_m, 1, block_k, self.KV_GROUP // block_m, 1, features // block_k,
                             groups, 1, 1, devices, 1, 1)
        return PIMConfig(block_m, 1, block_k, features // block_m, 1, self.KV_GROUP // block_k,
                         1, 1, groups, 1, 1, devices)

    def resident_operand_reason(self, problem, config, operand, transposed, instances):
        expected = self.resident_operand_config(problem, operand, transposed, instances)
        if config.key() != expected.key():
            return f"UPMEM keeps the key/value cache with the placement config {expected.key()}"
        return None


class AiMXModel(TargetModel):
    launch_timing_name = "invoke"

    def _compute_unit(self, compute_kind):
        """Block Group extent one device computes without storage padding.

        GEMM: B/C panels store n 4096 wide, Arel stores k in 256, B in 256/batch and A in
        matmul_k_alignment. GEMV: Wᵀ stores m 4096 wide and k in 256 (batch 1).
        """
        runtime = self.target.runtime_config
        assert isinstance(runtime, AiMXRuntimeConfig)
        if compute_kind == "matvec":
            return (4096, 1, 256)
        if runtime.batch not in (1, 2, 4, 8):
            raise ValueError("AiMX batch must be 1, 2, 4, or 8")
        return (runtime.batch, 4096,
                max(256, runtime.matmul_k_alignment or 4096 // runtime.batch))

    def kernel_target(self, problem, kv_transposed=False):
        """GEMM batch = 행과 열이 요구하는 값 중 큰 값, spec의 batch가 상한이다.

        행: M 이상인 가장 작은 2의 거듭제곱. 한 B 행을 batch 행이 함께 읽으므로 M ≥ batch이면
        batch가 클수록 B 재읽기가 준다. 열: block 폭(4096/batch)이 N을 나누는 가장 작은 batch.
        그러면 block이 N 뒤의 0 열을 읽지 않는다. N을 나누는 block 폭이 없으면 행만 본다.
        K^T는 N이 token 수만큼 길어지므로 N 대신 Group n으로 판단한다.
        GEMV는 batch 1 고정이다.
        """
        runtime = self.target.runtime_config
        if problem.compute_kind != "matmul":
            return self.target
        rows = 1 << (problem.M - 1).bit_length()
        width = AIMX_KEY_GROUP_N if kv_transposed else problem.N
        columns = next((batch for batch in (1, 2, 4, 8) if width % (4096 // batch) == 0), 1)
        batch = min(runtime.batch, max(rows, columns))
        return replace(self.target, runtime_config=replace(runtime, batch=batch))

    def _matmul_block(self):
        # Block m이 batch보다 크면 M이 작은 GEMM도 Block m 행을 채워 output block 행이 0으로 남는다.
        return (min(TRITON_BLOCK[0], self.target.runtime_config.batch),) + TRITON_BLOCK[1:]

    def block(self, problem):
        if problem.compute_kind != "matmul":
            return TRITON_BLOCK
        return self._matmul_block()

    @property
    def gemm_profile_spec(self):
        unit = self._compute_unit("matmul")
        block = self._matmul_block()
        return PIMGemmProfileSpec(
            block, "float16", "float32",
            tuple(size // axis for size, axis in zip(unit, block)))

    @property
    def gemv_profile_spec(self):
        unit = self._compute_unit("matvec")
        block = (TRITON_BLOCK[0], 1, TRITON_BLOCK[2])
        return PIMGemvProfileSpec(
            block, "float16", "float32",
            tuple(size // axis for size, axis in zip(unit, block)))

    def group_reason(self, problem, extent):
        unit = self._compute_unit(problem.compute_kind)
        # Block Group은 연산 단위까지만 키운다. 그보다 큰 범위는 Execution Tile이 bank에 상주시킨다.
        if any(size > bound for size, bound in zip(extent, unit)):
            return (
                f"AiMX Block Group extent {extent}가 연산 단위 {unit}를 넘는다; "
                "Execution Tile을 키운다")
        return None

    def problem_reason(self, problem):
        if problem.compute_kind not in ("matmul", "matvec"):
            return "현재 AiMX lowering은 matmul과 matvec만 지원한다"
        if any(access.dtype not in ("bfloat16", "float16", "float32")
               for access in problem.accesses):
            return "AiMX host buffer는 bfloat16/float16/float32여야 한다"
        return None

    def resident_operand_reason(self, problem, config, operand, transposed, instances):
        if problem.compute_kind != "matmul":
            return None
        _, group_n, group_k = group_extent(config)
        # cache token이 B 행과 어긋나지 않도록 K는 256행 Group으로만 나눈다(K가 256 이하면 Group 하나).
        # 열은 Group n을 4096 원소로 올려 저장한다. Group 경계와 빈 Group마다 padding이 다시 생기면 상주 영역과 쓰기가 커진다.
        rows = config.tile_k * _round_up(group_k, 256)
        cols = config.tile_n * _round_up(group_n, 4096)
        resident_n = self._kv_group_n(problem, transposed)
        if group_n != resident_n:
            return f"AiMX keeps the resident B in Block Groups of {resident_n} columns; got {group_n}"
        needed_cols = ceil_div(problem.N, resident_n) * _round_up(resident_n, 4096)
        if (rows, cols) != (_round_up(problem.K, 256), needed_cols):
            return (f"AiMX rounds the resident B Groups to {rows} x {cols}; it needs "
                    f"{_round_up(problem.K, 256)} x {needed_cols}")
        return None

    def _kv_group_n(self, problem, transposed):
        """Group n of a cache operand. K^T grows with the tokens, so it is cut to one share of a B
        row. V is the whole layer width: N, 4096 at most."""
        return AIMX_KEY_GROUP_N if transposed else min(4096, _round_up(problem.N, self.block(problem)[1]))

    def kv_flush_positions(self, heads):
        """Tokens sent at once: they fill one K^T Group over heads, the KV heads of one FPGA."""
        if AIMX_KEY_GROUP_N % heads:
            raise ValueError(f"{heads} KV heads per FPGA do not split a K^T Group of {AIMX_KEY_GROUP_N} columns")
        return AIMX_KEY_GROUP_N // heads

    def kv_capacity_unit(self, heads):
        return self.kv_flush_positions(heads)

    def kv_group_tokens(self, heads, positions):
        tokens = self.kv_flush_positions(heads)
        if positions % tokens:
            raise ValueError(f"a K^T Group holds {tokens} tokens of each of {heads} KV heads; "
                             f"the cache capacity {positions} must be a multiple of it")
        return tokens

    def kv_layers_per_area(self, problem, transposed):
        # B 행 하나(4096열)를 Group n열씩 layer들이 나눠 쓴다. K와 V의 규칙이 같다.
        group_n = self._kv_group_n(problem, transposed)
        if (problem.compute_kind != "matmul" or group_n % 512
                or self.kernel_target(problem, transposed).runtime_config.batch != 8):
            return 1
        return 4096 // group_n

    def resident_operand_config(self, problem, operand, transposed, instances):
        # Group: m는 batch 행, n은 _kv_group_n, k는 K(256 이하면 전체, 넘으면 256).
        # Tile이 문제 전체를 덮는다. Group은 그 축의 Block 수를 넘을 수 없다(ConstraintEngine).
        block_m, block_n, block_k = self.block(problem)
        group_m = self.target.runtime_config.batch
        group_n = self._kv_group_n(problem, transposed)
        group_k = min(256, _round_up(problem.K, block_k))
        return PIMConfig(block_m, block_n, block_k,
                         group_m // block_m, group_n // block_n, group_k // block_k,
                         ceil_div(problem.M, group_m), ceil_div(problem.N, group_n), ceil_div(problem.K, group_k),
                         1, 1, 1)

    def allocation_reason(self, problem, config):
        allocations = aimx_runtime_allocations(problem, self.target, config)
        for name, size in allocations.items():
            if size > AIMX_MAX_SINGLE_ALLOCATION_BYTES:
                return (
                    f"AiMX {name} allocation overflow: {size} > "
                    f"{AIMX_MAX_SINGLE_ALLOCATION_BYTES}")
        per_bank = self._bank_bytes(allocations.values())
        if per_bank > self.bank_capacity:
            return (
                f"AiMX bank footprint overflow: {per_bank} > "
                f"{self.bank_capacity}")
        return None

    def access_allocations(self, problem, config):
        allocations = aimx_runtime_allocations(problem, self.target, config)
        names = {("m", "k"): "A", ("k", "n"): "B", ("m", "n"): "C"}
        if problem.compute_kind == "matvec":
            # matvec은 행렬 W(m,k)가 B, 벡터 x(k)가 A, 출력 y(m)가 C다.
            names = {("m", "k"): "B", ("k",): "A", ("m",): "C"}
        return tuple(allocations[names[access.axes]] for access in problem.accesses)

    def overhead_allocations(self, problem, config):
        allocations = aimx_runtime_allocations(problem, self.target, config)
        return {
            name: allocations[name]
            for name in ("PMM", "Arel", "descriptor chain")
        }

    def scheduled_compute(self, problem, config):
        gm, gn, gk = group_extent(config)
        if problem.compute_kind == "matvec":
            # 출력 microtile은 M 4096개, MAC step은 K 256개 단위다 (batch 1).
            return (config.tile_m * ceil_div(gm, 4096) * 4096
                    * config.tile_k * ceil_div(gk, 256) * 256)
        batch = self.target.runtime_config.batch
        mac_k = ceil_div(gk, 256 // batch) * (256 // batch)
        return config.tile_m * config.tile_n * (
            ceil_div(gm, batch) * batch
            * ceil_div(gn, 4096 // batch) * (4096 // batch)
            * ceil_div(config.tile_k * mac_k, 256) * 256
        )

    def minimum_compute(self, problem):
        # scheduled_compute와 같은 단위로 문제 전체를 올린다.
        if problem.compute_kind == "matvec":
            return _round_up(problem.M, 4096) * _round_up(problem.K, 256)
        batch = self.target.runtime_config.batch
        return (_round_up(problem.M, batch) * _round_up(problem.N, 4096 // batch)
                * _round_up(problem.K, 256))

    def physical_pressure(self, plans):
        return max(
            self._bank_bytes(plan) for plan in plans
        ) / self.bank_capacity

    @staticmethod
    def _bank_bytes(sizes):
        return sum(
            ceil_div(size, AIMX_INTERLEAVE_BYTES) * AIMX_BANK_SLICE_BYTES
            for size in sizes
        )


def target_model(target):
    models = {
        "upmem": UPMEMModel,
        "aimx": AiMXModel,
    }
    return models[target.common_profile.target](target)
