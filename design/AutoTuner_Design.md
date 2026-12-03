# PIM Common IR AutoTuner 설계

구현: [pim_backend/autotuner](../pim_backend/autotuner). AutoTuner가 고르는 값의 의미는
[PIM Common IR 설계](PIMCommonIR_Design.md) 3.1절과 7절, UPMEM에서의 쓰임은
[UPMEM Target 설계](UPMEMTarget_Implementation.md) 4절, AiMX에서의 쓰임은
[Silent-PIM 설계](Silent-PIM_Design.md) 9절을 따른다. 모델 compile이 측정 결과를 layer에 붙이는
과정은 [ModelRuntime 설계](ModelRuntime_Design.md)의 "Config 선택"과
[Torch 연동](TorchIntegration.md)의 Compile time 절이 다룬다.

## 1. 역할

**내용**

AutoTuner는 PIM 실행 의미를 새로 정의하지 않는다. 후보마다 Common IR에 기록될 4단계
값(Block, Group, Execution Tile, partition)만 고르고, 같은 lowering을 실제로 실행해
end-to-end 시간이 가장 짧은 후보를 선택한다.

**근거**

- seed 알고리즘은 하나다. target 이름으로 분기하지 않는다(`space.py`).
- target 차이는 `TargetModel`이 내는 숫자(Block, 용량, padding, 허용 mapping)로만 들어온다
  (`model.py`).
- seed는 측정 없이 계산한다. 단일 unit profiling 결과(`performance.py`)는 seed에 쓰지
  않는다. 최종 선택은 실제 실행 시간으로만 한다(`search.py`).

**예시**

```text
PIMProblem(access dependency) + PIMTargetSpec
             │
             ▼
  [Block, Group, Execution Tile, p_m/p_n/p_k]   (PIMConfig)
             │  pim_launch_options
             ▼
  Common IR lowering → target lowering → 실제 실행 → total_ms
```

## 2. 문제와 configuration 표현

**내용**

`PIMProblem`은 축 extent `[M,N,K]`, `compute_kind`, 입출력 `PIMAccess` 목록만 가진다.
access가 쓰지 않는 축이 `shared_over`이고, 입력에는 있고 출력에는 없는 축이 reduction
축이다. `PIMConfig`는 Common IR 속성과 일대일로 대응한다.

**근거**

- [types.py](../pim_backend/autotuner/types.py): `accesses`가 비어 있으면 GEMM
  `A(m,k)`, `B(k,n)`, `C(m,n)`으로 채운다. `matvec`, `elementwise`, `reduction`,
  `convolution` 생성자가 같은 표현으로 다른 연산을 만든다.
- `pim_hierarchy`는 Common IR의 `pim-map-devices`와 같은 식을 쓴다.
- torch 경로의 GEMM은 `execution.py` `gemm_problem`이 문제로 바꾼다. 출력 행이나 열이 하나인
  GEMM(`m == 1` 또는 `n == 1`)은 `PIMProblem.matvec(다른 축, K)`, 그 밖은 `PIMProblem(M, N, K)`다.

**예시**

```text
PIMConfig
  block_m, block_n, block_k   Triton Block     → #pim.block
  group_m, group_n, group_k   Block Group      → #pim.block_group
  tile_m,  tile_n,  tile_k    Execution Tile   → #pim.execution_tile
  p_m,     p_n,     p_k       Device Partition → #pim.device_mapping

block_group_extent[d] = block[d] × group[d]
total_groups[d]       = ceildiv(problem[d], block_group_extent[d])
execution_tiles[d]    = ceildiv(total_groups[d], tile[d])
rounds[d]             = ceildiv(execution_tiles[d], p[d])
```

| 생성자 | accesses | 비고 |
|---|---|---|
| `PIMProblem(M,N,K)` | A(m,k), B(k,n), C(m,n) | matmul |
| `PIMProblem.matvec(M,K)` | A(m,k), x(k), y(m) | N=1. compile된 행렬의 연속 축이 출력 축이면 `linalg.vecmat`(행렬 `[k, m]`)이 되지만 문제와 config의 의미(m = 출력, k = 축소 축)는 같다([KV cache 공통 규칙](KVCache_Common.md) §3) |
| `PIMProblem.elementwise(M,N)` | 입력들(m,n), 출력(m,n) | K=1 |
| `PIMProblem.reduction(M,K,N)` | 입력(m,n,k), 출력(m,n) | |
| `PIMProblem.convolution(S,C,R)` | GEMM과 같은 축 구조 | im2col 관점 |

## 3. 계층별 역할

**내용**

각 계층이 다루는 자원은 하나씩 정해져 있고, 앞 계층이 정한 단위를 다음 계층이 묶는다.
Block 크기는 비교하지 않는다. 같은 Block 위에서 Group이 device의 연산 폭을, Execution
Tile이 bank 상주량을 만든다.

**근거**

- Block은 `TargetModel.block(problem)` 하나다. 기본은 `TRITON_BLOCK = (8, 16, 16)`이다.
  UPMEM matmul은 N < 16이면 Block n을 N 이상인 가장 작은 2의 거듭제곱으로 둔다(예: N = 4 →
  Block (8, 4, 16)). tasklet은 출력 m 행을 나누므로 n이 Block n보다 작아도 되고, 그러면 N 뒤의
  0 열을 계산하지 않는다(`UPMEMModel.block`). AiMX matmul은 Block m을 `min(8, batch)`로 둔다
  (`AiMXModel.block`).
- `GROUP_VALUES`는 4096까지 열려 있다. AiMX의 n 4096 폭도 Block 16 × Group 256으로
  만들 수 있다(`space.py`).

**예시**

| 계층 | 다루는 자원 | 결정 방식 |
|---|---|---|
| Triton Block | 프로그램 단위 | `TargetModel.block` 고정. extent 1인 축은 1 |
| Block Group | device 1개의 연산 능력, local memory | 순위 규칙 상위 `block_group_top_k`(2)개 |
| Execution Tile | device 1개의 bank 용량 | seed: 병렬도 단계와 round 패턴에서 역산. LFBO: ladder 이웃, round 유지 재계산 |
| Device Partition | device 여러 개의 병렬성 | 병렬도 단계 seed + 측정 |

## 4. 전체 동작

**내용**

`tune` 하나가 cache 조회 → seed 계산 → structured 후보와 warm-start 후보 준비 → 초기 측정 →
LFBO 탐색 → 선택과 cache 기록을 차례로 한다. 정적 제약을 따로 거는 단계는 없다.
`ConstraintEngine` 검사는 seed 생성 안, structured 후보 생성 안, 측정 직전, LFBO 이웃 채점에서
각각 불린다(7절). cache 조회, seed, structured, warm-start 준비는 장치를 쓰지 않는다.

**근거**

- [search.py](../pim_backend/autotuner/search.py) `tune` 본문 순서.
- [space.py](../pim_backend/autotuner/space.py) `heuristic_seeds`, `rank_block_groups`,
  `structured_valid_configs`.
- [cache.py](../pim_backend/autotuner/cache.py) `lookup_result`, `measured_results`,
  `lookup_similar`, `store_partial`, `store`.

**예시**

```text
tune(problem, target, benchmark_fn, space, cache, budget, constraint, initial, secondary, retune)
 1 cache 조회     retune=False이고 complete entry가 있으면 → 그 best를 반환하고 끝 (측정 0회)
                  partial entry가 있으면 → 그 records를 measured(이미 잰 key → 결과)로 읽어 둔다 (재개)
 2 seed          rank_block_groups(호출자 제약 없음) → 상위 2개 Block Group
                  → 병렬도 단계 → round 패턴·Partition·Tile 역산
                  → engine.valid(호출자 제약 포함) + 안전 경계 → 비용 순 → 두 Block Group 번갈아 병합
                  → 앞 max(1, max_benchmarks // 2)개
 3 structured    structured_valid_configs: max(1, max_benchmarks // 4)개 (engine.valid + 안전 경계)
 4 warm          lookup_similar: 같은 context의 complete entry best 최대 3개
 5 초기 측정      initial → seed[0] → warm → seed[1:] → structured 순서
                  이미 본 key·engine.valid 실패는 건너뜀, budget은 새 측정만 셈, 새 측정마다 store_partial
 6 LFBO          generation마다: quantile label + (시간, secondary) Pareto front
                  → label이 한 종류면 중단 → forest 학습 → copies → mutation → engine.valid
                  → 다양성 순위 상위 8개 → 없으면 다음 순위 copies의 이웃 → 그래도 없으면 재지 않은
                  유효 config 무작위 8개 → 그것도 없으면 중단 → 측정 → 개선 없음이 patience번이면 중단
 7 선택·기록      ok 기록 중 total_ms 최소 → store(complete, replace=retune)
```

| 단계 | 주체 | 입력 → 출력 | 건너뛰는 조건 | 오류 조건 |
|---|---|---|---|---|
| 1 cache 조회 | `PIMConfigCache.lookup_result`, `measured_results` | (problem, target) → best 또는 key → 결과 dict | `cache=None`이거나 `retune=True`면 조회하지 않고 measured는 빈 dict | cache 파일이 JSON이 아니면 `PIMConfigCache` 생성 때 `ValueError` |
| 2 seed | `heuristic_seeds` | problem, target, space, engine → config 목록 | 유효한 후보가 없으면 빈 목록 | 없음 |
| 3 structured | `structured_valid_configs` | count, rng(`seed`로 초기화), engine → config 목록 | 시도 `count × 400`회 안에 count를 못 채우면 채운 만큼 | 없음 |
| 4 warm | `lookup_similar` | (problem, target) → config 최대 3개 | `cache=None` | 없음 |
| 5 초기 측정 | `tune` 안 `measure` | 후보 목록 → records | 본 key, `engine.valid` 실패, budget 초과(cache 기록이 없는 후보만) | `benchmark_fn`의 예외는 그대로 전파 |
| 6 LFBO | `tune` generation loop | records → 새 records | `max_generations`, budget | 없음 |
| 7 선택 | `tune` | records → `TuningResult(best, records)` | 없음 | ok 기록이 없으면 `AssertionError`("성공적으로 측정된 configuration이 없습니다") |

budget 초과(`out_of_budget`)는 새로 측정한 수가 `max_benchmarks` 이상이거나, seed 계산 직전부터
지난 시간이 `max_autotune_seconds` 이상인 것이다.

## 5. TargetModel

**내용**

seed, constraint, feature는 [model.py](../pim_backend/autotuner/model.py)의 `TargetModel`만
호출한다. target별 규칙은 subclass(`UPMEMModel`, `AiMXModel`)에만 있고 `target_model(spec)`이
`common_profile.target`으로 하나를 고른다.

**근거**

- UPMEM lane 규칙은 모든 tasklet이 Block Group 하나의 출력 m 행을 똑같이 나눠 계산하기
  때문이다. `lanes = nr_tasklets` 또는 `lanes_per_core`. Block m이 8이어도 Group m이 2
  이상이면 16 tasklet 조건을 만족한다.
- AiMX Block Group 상한(`_compute_unit`)은 저장 padding 없이 device 하나가 계산하는
  단위다. 그보다 큰 범위는 Execution Tile이 bank에 상주시킨다.
- AiMX 할당(`aimx_runtime_allocations`)은 GEMM/GEMV 상주량의 하한 추정이다. scratch,
  상수, fusion 할당은 compile된 Common IR과 lowering의 할당 보고가 최종이다.
- access 할당은 전송량 feature와 compute/byte에, overhead 할당은 용량 검사에만 쓴다.
- `kernel_target`(AiMX): 한 B 행을 batch 행이 함께 읽으므로 M ≥ batch이면 batch가 클수록 B
  재읽기가 줄고(행 요구), block 폭 `4096/batch`가 N을 나누면 block이 N 뒤의 0 열을 읽지 않는다
  (열 요구). 둘 중 큰 값을 spec batch로 자르므로 열 요구 때문에 batch가 M보다 클 수 있다(예:
  M = 2, N = 512 → 행 요구 2, 열 요구 8 → batch 8, Block m 8). K^T cache operand는 N이 token
  수만큼 길어지므로 N 대신 Group n 512(`AIMX_KEY_GROUP_N`)로 열 요구를 정한다. 이 target이 같은
  문제의 탐색, cache key, compile에 함께 쓰인다(9.2~9.4절).
- `minimum_compute`는 target 연산 폭이 문제 전체에 강제하는 padding만 포함한다. 어떤
  config로도 줄일 수 없는 padding이므로 seed 안전 경계(6.4절)에서 뺀다.

**예시**

| 질의 | 쓰는 곳 | UPMEM | AiMX |
|---|---|---|---|
| `kernel_target(problem, kv_transposed=False)` | 모델 class 탐색·기록(`tune_kernel_class`), layer compile(`select_layer_config`), torch lowering(`resolve_execution`), packing 비용(`fx_packing._cost`), member config 조회(`widened_configs`) | spec 그대로 | matmul만: `batch = min(spec batch, max(행 요구, 열 요구))`. 행 요구 = M 이상인 가장 작은 2의 거듭제곱, 열 요구 = 1, 2, 4, 8 중 폭이 `4096/batch`로 나누어떨어지는 가장 작은 batch(없으면 1), 폭은 N(`kv_transposed`면 512). 그 밖은 spec 그대로 |
| `block(problem)` | 6.1절 | matmul이고 N < 16이면 `(8, N 이상인 가장 작은 2의 거듭제곱, 16)`, 그 밖 `(8,16,16)` | matmul: `(min(8, batch),16,16)`, 그 밖: `(8,16,16)` |
| `problem_reason` | 제약 | 없음 | matmul·matvec, bf16/fp16/fp32 |
| `group_reason(extent)` | Block Group | `extent_m % lanes ≠ 0`이면 거부 | matmul: extent > `(batch, 4096, max(256, matmul_k_alignment 또는 4096/batch))`, matvec: extent > `(4096, 1, 256)`이면 거부 |
| `local_capacity` | Block Group | `local_capacity_limit_bytes`(기본 46,680 B) | 0(검사 생략) |
| `scheduled_compute` | 순위, feature, 안전 경계 | 논리 compute | matmul: m→batch, n→4096/batch, k→Group마다 256/batch로 올린 뒤 Tile 합을 256으로 올림. matvec: m→4096, k→256 올림 |
| `minimum_compute` | 안전 경계 | `Π problem` | matmul: M→batch, N→4096/batch, K→256 올림. matvec: M→4096, K→256 올림 |
| `access_allocations` | 순위, 제약, feature | 논리 footprint | A/B/C(물리 padding 포함). matvec은 W→B, x→A, y→C |
| `overhead_allocations` | 제약, feature | 없음 | PMM, Arel, descriptor chain |
| `allocation_reason` | 제약 | 없음 | 단일 할당 ≤ 1023×2 MiB, bank interleave footprint ≤ bank 용량 |
| `unit_capacity` | 제약 | `banks_per_unit × bank_capacity`(기본 60 MiB) | 같음 |
| `num_units` | Partition | profile 값(기본 2048) | profile 값(기본 `/dev/pl_dma*` 수) |
| `mapping_reason(p)` | Partition | 없음 | 없음(split-K `p_k > 1` 허용) |
| `physical_pressure(plans)` | 측정 후 feature | 할당 합 / unit 용량 | bank interleave 바이트 / bank 용량 |
| `launch_timing_name` | 단일 unit 측정 | `kernel` | `invoke` |
| `gemm_profile_spec` | 단일 unit 측정 | Block (8,16,16), int8→int32, Group (lanes/8, 2, 1) | Block `(min(8,batch),16,16)`, fp16→fp32, Group = 연산 단위 / Block |
| `gemv_profile_spec` | 단일 unit 측정 | Block (2^a,1,64), int32→int32, Group (lanes/2^a,1,1) | Block (8,1,16), fp16→fp32, Group (512,1,16) |

### 5.1 key/value cache 질의

**내용**

장치의 key/value cache를 그대로 읽는 kernel(cache class, 9.3절)은 cache operand를 target 규칙대로
놓을 수 있는 config만 쓴다. 아래 질의는 그 규칙과 cache 크기 단위를 낸다. 기본 `TargetModel`은
flush·capacity 규칙이 없어 `NotImplementedError`를 내고, `kv_layers_per_area`는 1,
`kv_group_tokens`는 cache 전체를 낸다.

**근거**

- `UPMEMModel`: `KV_GROUP = 16`, `kv_flush_positions`, `kv_capacity_unit`,
  `resident_operand_config`, `resident_operand_reason`
  ([KV cache 공통 규칙](KVCache_Common.md) §7).
- `AiMXModel`: `_kv_group_n`, `kv_flush_positions`, `kv_capacity_unit`, `kv_group_tokens`,
  `kv_layers_per_area`, `resident_operand_config`, `resident_operand_reason`
  ([KV cache 공통 규칙](KVCache_Common.md) §8).
- 호출: `model_policy.kernel_constraint`(탐색과 후보), `execution.select_layer_config`(layer
  compile), `model_compile.tune_kernel_class`(initial), `model_compile.kv_bytes_bound`,
  `model.PIMKernel.prepare`, `fx_packing`(전치 window 묶기), `llama_generation.kv_plan`,
  `aimx/llama_decode.flush_tokens`.

**예시**

| 질의 | 쓰는 곳 | UPMEM | AiMX |
|---|---|---|---|
| `resident_operand_reason(problem, config, operand, transposed, instances)` | `kernel_constraint`, `select_layer_config` | `resident_operand_config`와 `key()`가 다르면 거부 | matmul만 검사(그 밖은 통과). ① Group n이 `_kv_group_n`과 다르면 거부 ② 상주 B 저장 크기 `(tile_k × ⌈Group k⌉₂₅₆, tile_n × ⌈Group n⌉₄₀₉₆)`가 `(⌈K⌉₂₅₆, ⌈N / Group n⌉ × ⌈Group n⌉₄₀₉₆)`와 다르면 거부 |
| `_kv_group_n(problem, transposed)` | 위 두 질의 | 없음 | 전치(K^T) 512, 아니면(V) N을 Block n의 배수로 올린 값과 4096 중 작은 값 |
| `resident_operand_config(problem, operand, transposed, instances)` | `tune_kernel_class` initial | 아래 식. 조건이 맞지 않으면 `ValueError` | Block = `block(problem)`, Group = (batch, `_kv_group_n`, `min(256, K를 Block k의 배수로 올린 값)`)를 Block 수로, Tile = 문제 전체를 덮는 Group 수, P = (1,1,1) |
| `kv_flush_positions(n)` | 예제의 tail(`kv_plan`, `flush_tokens`) | n = cache kernel의 instance 수(query head 수). `num_units // n`, 1 미만이면 `ValueError` | n = FPGA 하나의 KV head 수. `512 // n`, 512가 n으로 나누어떨어지지 않으면 `ValueError` |
| `kv_capacity_unit(n)` | capacity 올림 단위(`kv_plan`) | `16 × kv_flush_positions(n)` | `kv_flush_positions(n)` |
| `kv_layers_per_area(problem, transposed)` | `kv_bytes_bound`, `PIMKernel.prepare` | 1 | matmul이고 `_kv_group_n`이 512의 배수이고 `kernel_target(problem, transposed)`의 batch가 8이면 `4096 // Group n`(K^T: 8 layer가 한 영역), 아니면 1 |
| `kv_group_tokens(heads, positions)` | 전치 cache window 묶기(`fx_packing`, `build_layer_plan` → `residency.token_columns`) | positions(cache 전체가 Group 하나) | `kv_flush_positions(heads)`. positions가 그 배수가 아니면 `ValueError` |

`⌈x⌉₂₅₆`은 x를 256의 배수로 올린 값이다(예: `⌈128⌉₂₅₆ = 256`, `⌈512⌉₄₀₉₆ = 4096`). AiMX 전치
cache operand(Group n 512)이고 K = 128, N = 2048인 matmul이면 필요한 저장 크기는
`(⌈128⌉₂₅₆, ⌈2048 / 512⌉ × ⌈512⌉₄₀₉₆) = (256, 4 × 4096) = (256, 16384)`이다.

UPMEM `resident_operand_config` (Llama 32 query head, DPU 2048, cache capacity 2048 위치 예):

```text
조건       matvec이고 operand가 1(B)이어야 한다. 아니면 ValueError
위치·feature  전치(QK, B = cache window의 전치): 위치 = M, feature = K
              비전치(SV):                       위치 = K, feature = M
head당 DPU 수 = kv_flush_positions(instances) = 2048 // 32 = 64
DPU당 위치 수 = 위치 // head당 DPU 수         = 2048 // 64 = 32  = KV_GROUP 16 × Tile 2
ValueError    위치가 16 × head당 DPU 수(1024)의 배수가 아니거나, feature가 QK면 16, SV면 8의 배수가 아님
QK  (M=2048, K=128)  PIMConfig(8,1,16,  16/8, 1, K/16,   Tile,1,1,  head당 DPU,1,1) = (8,1,16, 2,1,8, 2,1,1, 64,1,1)
SV  (M=128, K=2048)  PIMConfig(8,1,16,  M/8, 1, 16/16,   1,1,Tile,  1,1,head당 DPU) = (8,1,16, 16,1,1, 1,1,2, 1,1,64)
```

## 6. seed

구현: `space.py` `heuristic_seeds`. 측정 없이 계산만 한다. 이 절의 A1~A4는 seed 계산의 네
단계 이름이다.

### 6.1 A1 Triton Block

**내용**

`build_config_space`가 `block_values = TargetModel.block(problem)`으로 두고, extent가 1인
축은 1로 고정한다.

**근거**

- `axis_values(problem, spec, "block", axis)`.

**예시**

```text
UPMEM GEMM (1024,6144,4096)  → Block (8,16,16)
UPMEM GEMM N = 4             → Block (8,4,16)
GEMV (4096,1,4096)           → Block (8,1,16)
AiMX GEMM M=4 (batch 4)      → Block (4,16,16)
```

### 6.2 A2 Block Group — `rank_block_groups`

**내용**

Group 축마다 `GROUP_VALUES = (1, 2, 4, …, 4096)`를 조합하고 tile=(1,1,1), p=(1,1,1)로
`ConstraintEngine`(호출자 제약 없음)을 통과한 것만 남긴다. extent마다 가장 좋은 항목 하나를
남긴 뒤 아래 키의 내림차순으로 정렬하고 상위 `block_group_top_k`(기본 2)개를 쓴다.

**근거**

- key 1은 device 내부 연산 활용도다. 문제 경계 padding과 target 고유 padding을 모두 포함한다.
- key 2는 뒤 계층의 선택지를 지킨다. Block Group 하나가 문제 전체가 되면 Partition 단계에서
  비교할 대상이 사라진다. `legal_partitions`(`mapping_reason` 포함) 기준이다.
- key 3은 할당 바이트 기준이므로 저장 padding(AiMX의 n 4096 폭)을 반영한다.
- 모든 키가 같으면 정렬 전 순서(Group m → n → k 오름차순 열거)를 유지한다. Python 정렬은
  `reverse=True`에서도 같은 키의 원래 순서를 유지한다.
- 호출자 제약(모델 kernel 제약 등)은 여기서 보지 않는다. 순위가 높은 Block Group의 seed가
  호출자 제약에 모두 걸리면 그 Block Group에서는 seed가 나오지 않는다(6.4절 필터).

**예시**

```text
key 1  compute efficiency = Π problem / (Π total_groups × scheduled_compute)    ↑
key 2  reachable units    = Block Group grid가 채울 수 있는 최대 active unit     ↑
key 3  compute per byte   = Π block_group_extent / Σ access_allocations          ↑
key 4  Π block (Block이 고정이므로 실제로는 동률)
```

### 6.3 A3 병렬도 단계

**내용**

1위·2위 Block Group마다 tile=1의 grid가 채울 수 있는 최대 active unit `A_max`에서 시작해
절반씩 줄인 단계를 만든다. 모든 데이터를 소수의 device에 몰지 않도록 하한을 둔다.

**근거**

- legal partition(`legal_partitions`)은 축마다 2의 거듭제곱(`partition_values`, num_units까지)의
  조합 중 `p_m·p_n·p_k ≤ min(instance_units, num_units)`이고, `partition_axes`가 허용한 축만
  1보다 크며, `mapping_reason`이 `None`인 것이다.
- `reachable_units(grid, partitions)` = 축마다 `p[d] ≤ grid[d]`인 partition의 최대 곱.

**예시**

```text
grid   = total_groups (tile = 1)
A_max  = reachable_units(grid, legal partitions)
level  = 0 … parallel_levels−1 (기본 5)
units  = A_max >> level      (units < 1이거나, level ≥ 1에서 units < A_max / parallel_floor(16)이면 중단)
```

### 6.4 A4 round 패턴, Partition, Tile

**내용**

단계마다 round 패턴을 정하고, `p_m·p_n·p_k == units`인 partition에서 tile을 역산한다.
`engine.valid`와 안전 경계를 통과한 후보를 비용 순으로 고른다.

**근거**

- level 0만 round 곱이 2인 패턴을 허용하는 이유는 seed가 병렬도 축을 넓게 덮으면서 round 수를
  작게 유지하기 위함이다. 기본 패턴 중 round 곱이 4인 세 패턴은 어느 level에서도 쓰이지 않는다.
- Block Group 하나에서 나오는 seed는 최대 9개(level 0: (1,1,1)에서 2개 + round 2 패턴
  3개, level 1~4: 1개씩)이고 두 Block Group을 합치면 최대 18개다. 모델 경로의 weight·cache
  class는 `initial_round_patterns = ((1,1,1),)`이므로 Block Group 하나에서 최대 6개다(9.3절).
- `engine`은 `tune`이 넘긴 것이며 호출자 제약을 포함한다. `heuristic_seeds`를 engine 없이
  부르면 호출자 제약 없는 `ConstraintEngine`을 만든다.
- padding ratio의 기준은 `minimum_compute`다. AiMX처럼 연산 폭이 문제보다 큰 target에서도
  config가 더하는 padding만 잰다.

**예시**

| 단계 | 규칙 |
|---|---|
| round 패턴 | `initial_round_patterns` 중 level 0은 round 곱 ≤ 2, level ≥ 1은 1만. 기본 패턴: (1,1,1), (2,1,1), (1,2,1), (1,1,2), (4,1,1), (1,4,1), (1,1,4) |
| Partition | `p_m·p_n·p_k == units`, 축마다 `p[d] ≤ grid[d]` |
| Tile | `tile[d] = ceil(grid[d] / (p[d] · round[d]))`. `TILE_VALUES`로 제한하지 않는다 |
| 필터 | `engine.valid`(호출자 제약 포함)와 `_safe_initial_schedule` |
| 선택 | `(scheduling_rounds, reduction_bytes, stage_bytes)` 오름차순. level 0의 (1,1,1)은 2개, 그 밖의 (level, 패턴)은 1개 |
| 병합 | Block Group마다 중복을 지운 뒤, 두 Block Group의 seed를 같은 순번끼리 번갈아 놓고 다시 중복을 제거 |
| 자르기 | `tune`은 앞 `max(1, max_benchmarks // 2)`개만 쓴다 |

| 안전 경계 (`_safe_initial_schedule`) | 기본값 |
|---|---|
| schedule utilization = useful tiles / (rounds × active units) | ≥ 0.5 |
| padding ratio = (rounds × active × `scheduled_compute` − `minimum_compute`) / (rounds × active × `scheduled_compute`) | ≤ 0.5 |
| scheduling rounds | ≤ 4 |
| reduction contributions (`rounds_k · p_k`, reduction이 있을 때) | ≤ 64 |

### 6.5 계산 예시

**내용**

UPMEM, `(M,N,K) = (1024, 6144, 4096)`, int8→int32, DPU 2048개, tasklet 16,
local 용량 46,680 B로 6.2~6.4절 규칙에 대입한다.

**근거**

- UPMEM `access_allocations`는 논리 footprint이므로 Block Group local 바이트는
  `m·k + k·n + 4·m·n`이다.
- 모든 후보가 나누어떨어지므로 key 1 = 1, partition 상한 2048에 도달하므로 key 2 = 2048이다.

**예시**

A2:

| extent (m,n,k) | Group | local bytes ≤ 46,680 | compute/byte |
|---|---|---|---|
| (32,64,256) | (4,4,16) | 32,768 | 16.0 |
| (64,32,256) | (8,2,16) | 32,768 | 16.0 |
| (64,64,128) | (8,4,8) | 32,768 | 16.0 |
| (32,32,512) | (4,2,32) | 36,864 | 14.2 |
| (64,64,256) | (8,4,16) | 49,152 ✗ | — |
| (8,…) | (1,…) | lane 규칙 ✗ | — |

키 1~4가 같은 세 후보는 열거 순서를 따르므로 1위 (4,4,16), 2위 (8,2,16)이다.

A3: 1위의 grid는 `(1024/32, 6144/64, 4096/256) = (32, 96, 16)`이다. `p_m ≤ 32`,
`p_n ≤ 64`, `p_k ≤ 16`이므로 `A_max = 2048`이고 단계는 2048 → 1024 → 512 → 256 → 128이다.

A4 (level 0, round (1,1,1)): 곱이 2048인 partition 중 `p_k=1`인 것은 P=(32,64,1)뿐이지만
7절의 `partition ≤ execution tiles`에 걸린다.

```text
P=(32,64,1): tile_n = ceil(96/64) = 2 → execution tiles_n = 48 < p_n = 64  ✗
```

n grid 96에서 `p_n ≤ 32`여야 하므로 남는 후보는 `p_m ≤ 32, p_n ≤ 32, p_k ≤ 16`이다. 모두
grid를 정확히 덮어 utilization 1, padding 0이다. 비용 첫 키(round)는 같고, 둘째 키
`reduction_bytes = C 바이트 × (p_k − 1)`이 가장 작은 `p_k=2`는 P=(32,32,2) 하나다.

```text
P=(32,32,2): tile = (ceil(32/32), ceil(96/32), ceil(16/2)) = (1, 3, 8)
             execution tiles = (32, 32, 2), utilization = 2048 / 2048 = 1
             execution extent = (32, 192, 2048)
2위 (p_k=4): (16,32,4)와 (32,16,4)의 stage_bytes가 28 MiB로 같아 열거 순서상 (16,32,4)
```

tile과 P의 곱이 grid를 정확히 덮으면 utilization은 1이다. 예를 들어 Group (4,4,1)의 grid
(32,96,256)은 `T(4,3,32) × P(8,32,8)`이 `(8·4, 32·3, 8·32)`로 정확히 덮는다. Group k=1은
1위 Block Group이 아니므로 이런 후보는 seed가 아니라 structured random이나 LFBO에서 나온다.

## 7. Constraint 검사

**내용**

`ConstraintEngine.check`는 compile 전에 실행할 수 없는 후보만 거부하고 거부 사유 문자열을
돌려준다(`valid`는 사유가 없는지). 독립된 단계로 한 번 도는 것이 아니라, 후보를 만들거나
측정하거나 고르는 곳마다 불린다. Block 값이 `TargetModel.block`인지는 검사하지 않는다. 다른
Block으로 측정한 cache 기록도 유효한 후보로 남는다.

**근거**

- 각 계층은 아래 계층 단위 수를 넘지 않는다. 완전히 빈 Block, Block Group, Execution Tile을
  만들지 않는다. 문제 경계의 나머지는 lowering이 mask와 padding으로 처리하고, 그 비용은
  compute efficiency와 padding ratio에 반영된다.
- 호출자 제약 `constraint(problem, config)`는 정적 검사 1~9를 모두 통과한 config에만 부른다
  (`ConstraintEngine.check`).
- 호출 위치는 [constraints.py](../pim_backend/autotuner/constraints.py)를 import하는 모듈의
  아래 함수들이다.

**예시**

검사 순서:

| 순서 | 검사 |
|---|---|
| 1 | Block, Group, Tile, partition, axis extent가 모두 양수 |
| 2 | `TargetModel.problem_reason` |
| 3 | output access 1개 이상, direction은 in/out/inout, axis는 m/n/k |
| 4 | reduction 축은 k만, reduction이 없으면 K=1 |
| 5 | extent 1인 축은 Block/Group/Tile/partition이 모두 1 |
| 6 | group ≤ ceil(extent/block), tile ≤ total groups, partition ≤ execution tiles |
| 7 | Block Group: `group_reason`, logical footprint ≤ `local_capacity`(0이면 생략) |
| 8 | Execution Tile: `allocation_reason`, access + overhead 할당 ≤ `unit_capacity` |
| 9 | Partition: `p_m·p_n·p_k ≤ num_units`, `mapping_reason` |
| 10 | 호출자 제약 `constraint(problem, config)` |

호출 위치:

| 주체 | 시점 | 호출자 제약 | 거부되면 |
|---|---|---|---|
| `rank_block_groups` | seed 계산(A2) | 없음 | 그 (Block, Group) 제외 |
| `heuristic_seeds` | seed 계산(A4) | `tune`의 engine이면 있음 | 그 후보 제외 |
| `structured_valid_configs` | 초기 후보 준비 | 있음 | 다시 뽑음 |
| `tile_growth`, `_tile_moves` | ladder 계산(LFBO 이웃, packing 비용) | 없음 | 그 이동 제외 |
| `best_partitions(engine=...)` | `fx_packing._cost` | 없음 | 그 partition 제외 |
| `tune` 초기 측정 loop | 측정 직전 | 있음 | 건너뜀 |
| `tune` LFBO 채점 | 이웃 채점 | 있음 | 건너뜀 |
| `tune_kernel_class` | 모델 compile: fixed config 검사, 추가 측정, 후보 수집 | 있음(`kernel_constraint`) | fixed면 `ValueError`, 그 밖은 제외. 후보가 하나도 없으면 `ValueError` |
| `resolve_execution` | Inductor lowering | 없음 | `UnsupportedPIMGemm` |
| `select_layer_config` | layer compile | 없음(대신 자체 조건, 9.3.4절) | 제외. 모두 거부면 `ValueError` |
| `default_config`, `_seed_config` | decorator 탐색 꺼짐, torch seed | 없음 | 다음 seed. 없으면 `ValueError` / `UnsupportedPIMGemm` |

## 8. 측정과 탐색

구현: `search.py` `tune`.

### 8.1 초기 측정

**내용**

cache에 완료된 entry가 있으면 측정 없이 그 best를 돌려준다(`retune=False`). 없으면 아래
순서로 후보를 모아 측정한다. 이미 본 key와 `engine.valid`를 통과하지 못한 후보는 건너뛴다.
cache의 미완료 entry에 기록이 있는 후보는 다시 재지 않고 그 기록을 읽는다(budget을 쓰지 않으며
budget이 끝난 뒤에도 읽는다). 새로 잰 후보만 budget에 들어간다.

**근거**

- seed는 `heuristic_seeds(...)[:max(1, max_benchmarks // 2)]`, structured는
  `max(1, max_benchmarks // 4)`개를 만든다.
- structured random(`structured_valid_configs`)은 축마다 Group을 무작위로 고르고, Block Group
  grid의 최대 active partition(`most_active`) 중 하나와 `initial_round_patterns` 중 하나를
  고른다. tile은 seed와 같이 `ceil_div(grid, p · round)`로 역산하고, `engine.valid`와 6.4절
  안전 경계를 통과한 것만 쓴다. 시도는 `count × 400`회까지다.
- 순서 loop는 key를 `seen`에 넣은 뒤 budget을 본다. budget 때문에 건너뛴 후보도 본 것으로 남는다.
- 새로 잴 때마다 `store_partial`로 지금까지의 기록을 cache에 쓴다(8.4절).

**예시**

| 순서 | 출처(`source=`) | 개수 |
|---|---|---|
| 1 | `initial`(호출자가 준 후보) | 전부 |
| 2 | `seed` 첫 번째 | 1 |
| 3 | `warm-cache`(`lookup_similar`: 같은 context의 비슷한 shape best) | 최대 3 |
| 4 | `seed` 나머지 | `max_benchmarks // 2`까지 |
| 5 | `structured` | `max_benchmarks // 4`까지 |

### 8.2 Feature

**내용**

아래 값을 Common IR 값과 `TargetModel`에서 파생해 Random Forest 입력으로만 쓴다. compiler
option이나 IR 속성이 되지 않는다. 입력 벡터는 knob 12개(`log2` Block/Group/Tile, partition
그대로)와 아래 feature 14개다.

**근거**

- [features.py](../pim_backend/autotuner/features.py) `extract_features`.
- 측정 결과에 `physical_allocations`가 있으면 `unit_memory_pressure`를
  `physical_pressure`로 교체한다.

**예시**

| feature | 정의 |
|---|---|
| `block_group_compute_per_byte` | Π group extent / Block Group access 바이트 |
| `execution_tile_compute_per_byte` | Π execution extent / (access + overhead 바이트) |
| `active_units` | `p_m·p_n·p_k` |
| `useful/scheduled_execution_tiles`, `schedule_utilization` | Π execution tiles, rounds × active, 둘의 비 |
| `scheduling_rounds` | Π rounds |
| `stage_bytes` | Σ_입력 rounds × (access 축의 partition 곱) × tile 바이트 |
| `h2d_bytes`, `d2h_bytes` | rounds × active × 입력/출력 tile 바이트 |
| `reduction_bytes` | 최종 출력 바이트 × (`rounds_k · p_k` − 1) |
| `padding_ratio` | 1 − Π problem / scheduled compute |
| `local_memory_pressure`, `unit_memory_pressure` | Block Group 바이트 / local 용량, Execution Tile 바이트 / unit 용량 |

### 8.3 LFBO

**내용**

측정 기록에 GOOD/나머지 label을 붙여 Random Forest를 학습한다. GOOD은 성공한 기록 중 시간이
짧은 상위 quantile(기본 10%, 최소 1개)이고, 호출자가 `secondary`를 주면 (시간, secondary)
Pareto front에 있는 기록도 GOOD이다. 시간이 가장 짧은 기록 `search_copies`개(기본 5)와 Pareto
front 기록마다 무작위 tree 하나의 decision path에 쓰인 feature를 Block/Group/Tile/partition
fragment로 되돌리고, 그 fragment의 이웃을 만든다.

**근거**

- Random Forest([forest.py](../pim_backend/autotuner/forest.py)): tree 25개, 깊이 8,
  leaf 최소 2, 분할마다 √(feature 수)개 feature, Gini 기준. 학습 seed는 `tune`의 rng에서 뽑는다.
- `make_quantile_labels`, `pareto_records`: front는 성공한 기록 중 시간과 `secondary(record)`
  둘 다에서 다른 기록에 지지 않는 것이다.
- `FEATURE_INFLUENCE`가 feature → fragment 대응을 정한다(예: `reduction_bytes` →
  `block_k, group_k, tile_k, p_k`). knob feature(`log2_*`, `p_*`)는 자기 fragment 하나다.
- `tile_ladder`는 tile (1,1,1)에서 unit 용량이 허용하는 동안 compute/byte가 가장 좋은 축을
  키운 뒤(`tile_growth`), 나눌 수 있는 축 중 compute/byte 손실이 가장 작은 축을 줄여 grid가
  최대 active unit을 채울 때까지 내려가는 점의 열이다. seed가 아니라 LFBO 이웃 생성과
  packing 정적 비용(9.4절)에 쓴다.
- Block 후보는 축마다 `TargetModel.block` 하나이므로 block fragment는 config의 Block이 그 값과
  같으면 인접 값이 없어 이웃을 만들지 않는다(`_step_values`). 다른 Block으로 잰 cache 기록이
  copy가 되면 `TargetModel.block` 값이 유일한 이웃이다.
- 다양성 순위(`rank_with_diversity_penalty`): 이미 고른 후보와의 유사도는 knob 12개 중 같은 값의
  비율이다. 매번 `forest 확률 − 0.2 × 최대 유사도`가 가장 큰 후보를 하나씩 고른다.

**예시**

| 바뀐 fragment | 이웃 생성(`semantic_mutate`) |
|---|---|
| block | Block이 `TargetModel.block`과 같으면 이웃 없음. 다르면 `TargetModel.block`으로 바꿔 `regroup` |
| group | 그 축 Group을 `GROUP_VALUES`에서 한 단계 올리거나 내린 값마다 두 이웃: ① `regroup`: 새 Block Group의 `tile_ladder`에서 Execution Tile 수가 가장 가까운 점, partition은 그 grid에 들어가면 유지하고 아니면 `best_partitions` 첫 항목 ② round 유지: Tile을 `ceil(total groups / (p × 지금 round))`로 다시 정해 M/N/K round 수를 그대로 둔다 |
| tile | 그 축 Tile을 `TILE_VALUES`(지금 값 포함)에서 한 단계 이동 |
| partition | 그 축 partition을 `partition_values`에서 한 단계 이동한 값마다 ① Tile 그대로 ② round 유지 Tile. 또 다른 축의 partition이 짝수면 이 축을 2배, 그 축을 절반으로 바꾼 round 유지 이웃(활성 unit 수 유지) |
| tile 또는 partition이 하나라도 있으면 추가 | 같은 Block Group ladder에서 Execution Tile 수가 가장 가까운 점의 앞뒤 점, 점마다 `best_partitions` 최대 2개(`ladder_neighbors`) |

```text
while generation < max_generations(10) and budget 남음:
  1 label  = 시간 상위 10% GOOD ∪ (secondary가 있으면) (시간, secondary) Pareto front
  2 label이 한 종류뿐이면 중단                         (예: 성공한 기록이 하나뿐)
  3 forest.fit(모든 기록의 knob 12 + feature 14)
  4 copies = 시간 상위 search_copies(5)개 + front 기록 중 copies에 없는 것
  5 copy마다 무작위 tree의 decision path → fragment → semantic_mutate
  6 본 key·중복·engine.valid 실패를 뺀 이웃을 forest 확률로 채점
    채점한 이웃이 없으면 copies = 시간 순위 다음 search_copies개로 5~6 반복 (성공한 기록을 다 볼 때까지)
  7 다양성 순위로 select_per_generation(8)개
    하나도 없으면 scheduled_valid_configs(Block·Group·legal partition 전부 × initial_round_patterns로 정한
    Tile 중 engine.valid, 처음 한 번 만들어 rng로 섞음)에서 재지 않은 앞 8개 (source=random)
    그것도 없으면 중단 (재지 않은 유효 config 없음)
  8 고른 후보 측정 (cache 기록 없는 후보는 budget이 끝났으면 건너뜀)
  9 개선 = (이전 best − 새 best) / 이전 best
    개선 < improvement_epsilon(0.002)이면 stale + 1, 아니면 0 → stale ≥ patience(3)이면 중단
budget: max_benchmarks(기본 100, 새 측정 수) | max_autotune_seconds
```

### 8.4 Cache

**내용**

[cache.py](../pim_backend/autotuner/cache.py)의 `PIMConfigCache`가 best와 모든 측정 기록을
JSON 파일 하나에 저장한다. 기본 경로는 `workspace/Experiment/Autotuner/autotune_cache.json`
(`artifacts.py` `DEFAULT_CACHE_PATH`)이다.

**근거**

- `tune`은 새로 잴 때마다 `store_partial`로 미완료 entry를 저장하므로 탐색이 중간에 끊겨도 다음
  탐색은 같은 후보를 다시 측정하지 않는다.
- `store_partial`은 같은 key에 complete entry가 있으면 아무것도 쓰지 않는다. complete entry를
  `retune`하는 동안에는 기존 entry가 그대로 남고 마지막 `store(replace=True)`가 기록 전체를
  새 기록으로 바꾼다. `retune`이면 `measured`가 빈 dict라 미완료 기록도 다시 잰다.
- 미완료 entry는 `lookup`, `lookup_result`, `lookup_similar`에서 miss로 취급한다.
  `measured_results`는 complete와 미완료를 가리지 않고 기록을 돌려준다.
- `store`는 기존 기록과 새 기록을 config key로 합치고(같은 key는 새 기록), best를 덮는다.
  `replace=True`면 기존 기록을 버린다.
- 모델 경로(9.3절)에서 `tune` 뒤에 더 재는 initial 후보와 fixed config 측정은 `store_partial`을
  거치지 않고 마지막 `store`로만 저장된다. 그 측정 중 프로세스가 끝나면 그 기록은 남지 않는다.
- 파일은 임시 파일에 쓴 뒤 `os.replace`로 교체한다.
- key에 Block 정책이나 seed 규칙은 들어가지 않는다. 같은 key로 다른 Block을 써서 측정한
  entry가 있으면 그 entry가 hit한다.

**예시**

| 항목 | 내용 |
|---|---|
| key | `M×N×K` + context |
| context | `CACHE_SCHEMA`, input/output dtype, compute kind, access별 direction/axes/dtype/layout/irregular, common profile 값(target, num_units, banks, cores, lanes, 용량 2개), runtime config 타입과 값(AiMX batch 포함), template version, compiler version |
| entry | `problem`, `context`, `complete`, (complete면) best `config`와 `total_ms`, `records`(config마다 `total_ms`, `correctness`, `timings`, `physical_allocations`) |
| hit | `complete=True` entry가 있으면 `tune`은 탐색 없이 저장된 best를 반환 |
| 부분 기록 | `complete=False`, records만 보존. 다음 `tune`이 이 기록을 재사용 |
| warm-start | `lookup_similar`: 같은 context의 complete entry 중 `Σ |log2(shape 비)|`가 작은 best 최대 `limit`개(`tune` 3, `fitted_configs` 4) |

## 9. 호출 경로

### 9.1 Triton 커널 decorator — `pim_autotune`

**내용**

[decorator.py](../pim_backend/autotuner/decorator.py)의 `pim_autotune`은 `fn(a, b, *, config)`
형태의 GEMM 함수를 감싼다. 호출마다 아래 순서로 config를 정해 `fn`을 실행한다.

**근거**

- 환경 변수 `PIM_AUTOTUNE`, `PIM_RETUNE`이 `search`, `retune` 인자를 덮는다(`"1"`만 참).
- target은 decorator에 준 spec 그대로다. `kernel_target`을 적용하지 않으므로 AiMX GEMM은 spec의
  batch로 탐색·기록·실행된다.
- 측정은 warmup 1회 뒤 `reps`(기본 3)회의 median이다. `pim_driver.timing` 단계별 median과
  `pim_driver.aimx_allocations`(`physical_allocations`)도 함께 기록한다.
- 정확성 검사: `ref_fn`이 있으면 전체 `allclose`, 없으면 행·열을 최대 32개씩 표본 추출해
  `rtol/atol` 또는 `rel_l2`로 비교, `check_correctness=False`이면 `correctness=None`(성능
  후보로는 사용). 검사 방식과 허용 오차는 cache template version에 들어간다.
- `pim_launch_options`가 config와 target spec을 compiler 옵션으로 옮긴다.

**예시**

```text
wrapper(a, b)
 1 problem = problem_from_tensors(a, b)                   (항상 matmul PIMProblem)
 2 retune이 꺼져 있고 complete entry가 있으면 → 그 config로 fn 실행 (탐색·측정 없음)
 3 search와 retune이 모두 꺼져 있으면 → default_config(첫 유효 seed)로 fn 실행
                                         유효 seed가 없으면 ValueError
 4 그 밖(search 또는 retune 켜짐) → tune(retune=retune) → best로 fn 실행
   retune이 켜져 있으면 search가 꺼져 있어도 cache를 보지 않고 tune을 돌린다
```

```python
@pim_autotune(target="upmem", budget=SearchBudget(max_benchmarks=30))
def gemm(a, b, *, config):
    ...  # gemm_kernel[grid](..., **pim_launch_options(config, spec))
```

### 9.2 torch 단일 GEMM 경로

**내용**

`torch_backend/execution.py` `resolve_execution`은 Inductor lowering이 GEMM 하나를 PIM
template로 만들 때 불린다(`lowering.make_pim_gemm_lowering` → `validate_pim_gemm` →
`gemm_problem`). target을 `kernel_target(problem, torch_config.kv_transposed)`로 바꾼 뒤 config를
다음 우선순위로 정한다.

**근거**

- `PIMTorchConfig` 주석(`config.py`): cache miss는 seed로 대체하지 않고 오류를 낸다. 무엇으로
  실행됐는지 알 수 없게 되기 때문이다.
- `torch_config.spec`이 없으면 `target_spec("upmem")`을 쓴다.
- 선택한 config도 `ConstraintEngine(problem, target).check`(호출자 제약 없음)를 다시 통과해야
  한다. 거부되면 `UnsupportedPIMGemm`.
- 문제는 `gemm_problem`이 만든 것이다. 출력 행이나 열이 하나인 GEMM은 matvec 문제로 조회된다.

**예시**

| 순위 | 출처 | 실패 |
|---|---|---|
| 1 | `PIMTorchConfig.config` | — |
| 2 | `autotune_cache_path`의 complete entry best (template `TORCH_GEMM_TEMPLATE_VERSION`) | miss면 `UnsupportedPIMGemm` |
| 3 | `_seed_config`: `heuristic_seeds`의 첫 유효 후보 | 없으면 `UnsupportedPIMGemm` |

모델 경로의 kernel(`PIMKernel.prepare`)은 `select_layer_config`가 정한 config를 1순위로 넣고
`autotune_cache_path=None`으로 이 경로를 지난다.

### 9.3 모델 kernel 경로

**내용**

`torch_backend/model_compile.py` `compile_model`은 장치를 열기 전에 phase마다 첫 layer를 kernel
class로 나누고(`model_policy.py` `analyze_layer`), class마다 측정 후보를 모은 뒤(`tune_phase`),
cache 영역을 예약하고(`kv_bytes_bound`), packing과 class별 config를 함께 고르고(`select_phase`),
모든 layer를 그 config로 compile한다(`PIMSession.compile`). 측정은 weight 또는 key/value cache가
이미 상주한 상태의 실행 시간 E와 weight 업로드 시간 U다.

**근거**

- `compile_model`, `tune_phase`, `tune_kernel_class`, `kv_bytes_bound`, `select_phase`,
  `select_configs`, `KernelMeasurer`, `measure_kernel`
  ([model_compile.py](../pim_backend/torch_backend/model_compile.py)).
- `KernelKey`, `analyze_layer`, `kernel_constraint`, `max_kernel_rounds`
  ([model_policy.py](../pim_backend/torch_backend/model_policy.py)).
- `select_layer_config`([execution.py](../pim_backend/torch_backend/execution.py)),
  `PIMKernel.prepare`([model.py](../pim_backend/torch_backend/model.py)),
  `PIMSession.compile`([runtime.py](../pim_backend/backend/runtime.py)).

**예시**

```text
compile_model(phases, target, units, kv_inputs, repeats, configs, stationary, concat, packing,
              fastest_only, max_slots, weight_upload, cache_path, max_benchmarks(20), max_generations(10),
              warmup(1), repeat(3), seed(0), ...)
 0 stationary=False인데 kv_inputs가 있으면 ValueError
   spec = target_spec(target, num_units=units, **runtime_options)
 1 tune_phase           phase마다 첫 layer만: analyze_layer → class 목록
                        packed class는 member class를 먼저, 그다음 자기 자신을 tune_kernel_class (key마다 한 번)
 2 kv_bytes_bound       phase마다 cache class의 ⌈layers / kv_layers_per_area⌉ × count × 측정 후보 중 최대 kv bytes 합
                        kv_bytes = 모든 phase의 최대값
                        cache를 처음 읽는 phase부터 capacity = unit 용량 − kv_bytes, 그 앞 phase는 unit 용량 전부
 3 select_phase         packed class마다 pack/separate 조합 전부 → select_configs → 한 layer 시간 최소
 4 PIMSession.compile   configure_with(choice): GEMM마다 PIMTorchConfig(spec, config=고른 class의 config,
                        pack=separate가 아님) → layer마다 build_layer_plan → PIMKernel.prepare
                        → select_layer_config(compile spec) → Inductor compile → plan_memory(max_slots)
 5 검사                 layer 0 kernel의 KernelKey 개수가 고른 class와 같은지,
                        모든 layer의 (shape, instance 수, weight mask)가 layer 0과 같은지 → 다르면 ValueError
```

| 단계 | 시점 | 주체 | 입력 → 출력 | 건너뛰는 조건 | 오류 조건 |
|---|---|---|---|---|---|
| 1 class 분석 | compile, 장치 열기 전 | `analyze_layer` | 첫 layer, 예제 입력, cache 입력 → class 목록, 원래 GEMM 이름 → class | 없음 | export·packing 오류 그대로 |
| 1 측정 | compile, class마다 측정 프로세스 | `tune_kernel_class` | class → `Candidate` 목록 | cache에 기록이 있으면 측정하지 않음 | 9.3.2절 |
| 2 cache 예약 | compile | `kv_bytes_bound` | 후보의 `Footprint.kv` → bytes | cache class가 없으면 0 | 없음 |
| 3 선택 | compile | `select_phase`, `select_configs` | 후보, capacity, layers, repeats → class별 후보, plan, packing | 없음 | 어느 조합도 capacity에 안 맞으면 `ValueError` |
| 4 layer compile | compile, 장치 열기 전 | `PIMSession.compile` → `PIMKernel.prepare` → `select_layer_config` | 고른 config → kernel마다 config, 함께 도는 instance 수, batch round | 없음 | 9.3.4절 조건 위반 `ValueError`, Inductor 오류 |
| 5 검사 | compile | `compile_model` | session.plans → 없음 | 없음 | class·shape 불일치 `ValueError` |

`configs`(label → config)를 주면 1단계가 weight·activation class를 탐색하지 않고 그 config를 쓴다.
label이 없으면 `KeyError`다. cache class에는 `configs`를 쓰지 않고 항상 탐색한다(`tune_phase`의
`fixed=None if ... has_kv`). 결과 `report`에는 `fixed_configs`, `fastest_only`, `max_slots`,
`weight_upload`, class마다 `selected`와 `fastest` 후보가 기록된다.

`fastest_only`(9.3.3절), `max_slots`(phase마다 slot 수 상한, `plan_memory`), `weight_upload`
(`"group"`: layer group에 들어갈 때 올림, `"kernel"`: kernel 실행 직전에 그 kernel의 weight만 올림,
`stationary=False`에서만 허용되고 아니면 `PIMSession.compile`이 `ValueError`) 인자는 작업 트리의
커밋되지 않은 변경에만 있다(HEAD 15b1bad의 `compile_model`에는 없다).

#### 9.3.1 kernel class, 탐색 공간, 제약

**내용**

같은 `KernelKey`의 kernel은 측정 하나와 config 하나를 함께 쓴다. class마다 탐색 공간과 호출자
제약(`kernel_constraint`)을 따로 만든다.

**근거**

- `KernelKey`: (m, n, k), input/output dtype, op, operand별 weight mask, instance 수, operand별
  cache mask, 전치 여부. `label()` = `"{종류} {op} {mnk} x{instances} {input dtype}"`, 종류는
  weight operand가 있으면 `weight`, 장치 cache를 그대로 읽으면 `kv`, 둘 다 아니면 `activation`.
- `cache_version`: `TORCH_GEMM_TEMPLATE_VERSION|model|op|w<weight mask>|x<instances>`에 cache
  class는 `|kv<cache mask>`(전치면 `t`)를 붙인다. 이 문자열이 cache template version이므로 모델
  class 기록은 단일 GEMM 경로(9.2절)의 기록과 context가 다르다.

**예시**

| 항목 | 값 |
|---|---|
| 탐색 target | `kernel_target(problem, key.kv_transposed)` |
| `kernel_config_space` | `partition_axes = (True, True, mapping_reason(p=(1,1,2)) is None)`, `instance_units = max(1, num_units // instances)`, weight·cache class는 `initial_round_patterns = ((1,1,1),)` |
| `kernel_constraint` | weight·cache kernel은 M/N/K round 1개. cache kernel은 `instances × p_m·p_n·p_k ≤ num_units`(모든 instance가 한 batch round)와 `resident_operand_reason` 통과. 모든 kernel은 round ≤ `max_kernel_rounds`(= `max_initial_scheduling_rounds`, 4). `p_k`는 target의 `mapping_reason`에 맡긴다 |
| `secondary` | weight class만: 기록의 `physical_allocations[0]` 앞 두 값(weight + state) = slot bytes |
| UPMEM cache class | `resident_operand_reason`이 `resident_operand_config` 외의 config를 모두 거부하므로 측정 후보는 그 config 하나다. 기록이 하나라 LFBO는 첫 generation에서 label 한 종류로 중단한다 |

#### 9.3.2 `tune_kernel_class`

**내용**

class 하나의 측정 후보를 모은다. fixed config가 있으면 그것 하나를, 없으면 `tune`과 추가
측정으로 모은 cache 기록 전부를 후보로 돌려준다.

**근거**

- `widened_configs`: packed class가 이어 붙인 member class의 complete entry best에서 packed 축
  tile만 늘린 후보. member마다 `kernel_target(member.problem)`과 member의 `cache_version`으로
  조회한다. Block m이 packed class와 다른 member(M이 작아 AiMX batch가 다른 경우)는 쓰지 않는다.
- `fitted_configs`: 같은 class context의 비슷한 shape best 최대 4개(`lookup_similar(limit=4)`)의
  tile을 `ceil(total groups / partition)`으로 바꿔 축마다 round 1개가 되도록 맞춘 후보. 유효성은
  `tune`이 측정 직전에 검사한다.
- `KernelMeasurer`: class마다 spawn 프로세스 하나에서 `PIMSession(spec)`을 한 번 열고 후보를
  차례로 잰다. 프로세스는 첫 `measure` 때 띄운다. 프로세스가 끝나면 그 후보는 `total_ms=inf`,
  `correctness=False`, `timings=(("exit_code", 코드),)`로 기록하고 다음 후보는 새 프로세스에서 잰다.
- `measure_kernel`: dynamo reset → `session.prepare`로 그 config 하나를 compile → kernel의
  (shape, instance 수)가 key와 다르면 `ValueError` → `enter_layer` 시간이 U → warmup회 실행 →
  repeat회 wall time, 그 중앙값이 E. cache는 쓰지 않는다(E가 값에 의존하지 않음). warm-up과 측정은 각각
  warmup(기본 1)·repeat(기본 3)회 이상, 그리고 `MIN_WARMUP_MS`·`MIN_MEASURE_MS`(20 ms) 이상 돈다: kernel의 처음
  몇 호출은 전송이 느려서(2026-12-03 AiMX f2 decode cache kernel, warm-up 1회·반복 3회의 E가 모델 안 호출의
  1.6~1.9배) 1 ms 안팎의 kernel은 수십 번 돌고, 수십 ms인 kernel은 횟수만 돈다
  (`scripts/experiments/diagnose_silent_isolation.py`).

**예시**

```text
tune_kernel_class(kernel_class, spec, fixed=None)
 1 spec   ← kernel_target(problem, key.kv_transposed)
   engine ← ConstraintEngine(problem, spec, kernel_constraint(key, 4, spec))
   cache  ← PIMConfigCache(cache_path, template_version=cache_version(key))
 2a fixed가 있으면:  engine.check(fixed) → 거부면 ValueError
                     cache에 그 config 기록이 없으면 한 번 재고 store(best=그 기록) → complete entry
 2b fixed가 없으면:  initial = widened + fitted + (cache class면) resident_operand_config, key 중복 제거
                     tune(space=kernel_config_space, constraint, initial, secondary)
                     tune 뒤(hit이어도) cache에 없는 initial 중 engine.valid인 것을 잼
                     잰 것이 있으면 best = min(저장된 best, 새 성공 기록) → store
 3 후보   = cache entry의 모든 기록 중 correctness가 False가 아니고 지금 engine을 통과하는 것
            (fixed면 그 config만) → Candidate(config, E, U, Footprint)
            하나도 없으면 ValueError
```

| 기록 field | 값 |
|---|---|
| `total_ms` | E: 중앙값 반복의 wall time |
| `correctness` | `None`(검사하지 않음). 프로세스 실패면 `False` |
| `timings` | `("weight_upload", U)`, target native 단계 시간(`pim_driver._STAGE_NAMES[target]`, 중앙값 반복의 값), `("invoke", 그 반복의 kernel 호출 시간)` |
| `physical_allocations` | `((weight, state, input, output[, kv]),)` unit당 바이트(`session.requirements`). cache class만 다섯째 값이 있다 |
| `Candidate.footprint` | `Footprint(weight, state, input, output, kv)`, cache class가 아니면 `kv=0` |

#### 9.3.3 `select_configs`와 `select_phase`

**내용**

`select_configs(classes, candidates, capacity, layers, repeats, stationary)`는 class마다 측정 후보
하나를 고르는 multiple-choice knapsack이다. `repeats`는 한 request에서 phase를 실행하는 횟수다
(prefill 1, decode는 생성 token 수 − 1). `select_phase`는 packed class의 pack/separate 조합마다
이것을 부르고 한 layer 시간이 가장 짧은 조합을 고른다.

**근거**

- `stationary=False`면 reloaded plan만 본다(모든 layer가 slot 하나를 번갈아 씀).
- `select_phase`: separate로 둔 packed class는 member class로 바꾸고, member key가 다른 class와
  같으면(q/k/v member와 o) 한 class로 합친다. `concat=False`면 축 n으로 이어 붙인 class(규칙 ②)는
  separate만 본다. `fastest_only=True`면 class마다 E가 가장 짧은 후보 하나만 넘겨 packing과
  memory plan만 고른다(작업 트리에 있고 커밋되지 않은 기능). 조합 사이 비교는 엄격히 짧은(<)
  쪽이므로 같으면 앞 조합(모두 pack)이 남는다.
- 선택이 끝나면 `print_selection`이 class마다 가장 빠른 후보와 고른 후보, 바꿨을 때의 bytes와
  시간 차이를 출력한다.

**예시**

| plan | 한 layer 시간 | 용량 조건 |
|---|---|---|
| reloaded | `Σ count × repeats × (E + U)` | `slot + max input + max output ≤ capacity` |
| resident (`stationary=True`일 때만) | `Σ count × (repeats × E + U)` | `layers × slot + max input + max output ≤ capacity` |

```text
slot   = Σ count × (weight + state)          scratch = max input + max output
frontier: class를 하나씩 더하며 (시간, slot) 순으로 정렬하고,
          앞선(같거나 더 빠른) 선택이 slot·input·output 모두 같거나 작으면 버린다 (Pareto)
plan마다 용량을 만족하는 가장 빠른 선택 → 두 plan 중 엄격히 더 짧은(<) 쪽
repeats = 1이면 두 시간이 같아 reloaded가 남는다
맞는 선택이 없으면 None → 모든 조합이 None이면 select_phase가 ValueError
```

#### 9.3.4 layer compile 때의 `select_layer_config`

**내용**

`select_layer_config`는 장치를 열 때가 아니라 layer를 compile할 때 불린다.
`PIMSession.compile` → `_build` → `LayerPlan.plan_model` → `PIMKernel.prepare`가 compile spec(그
`num_units`는 `compile_model`의 `units`)으로 부른다. 측정 프로세스의 `session.prepare`처럼 열린
session 안에서 부르면 session spec의 `num_units`는 실제로 할당된 unit 수다.

**근거**

- `select_layer_config` docstring은 "after the session has acquired its units"라고 하지만 모델
  compile 경로에서는 장치를 열기 전에 실행된다. 장치를 열 때(`PIMSession.__enter__`) 할당된 unit
  수가 compile spec과 다르면 `ValueError`다.
- `compile_model`은 모든 GEMM에 config를 명시하므로(`configure_with`) 후보는 그 config 하나다.
- `autotune_cache_path` 경로는 `TORCH_GEMM_TEMPLATE_VERSION` context(단일 GEMM 경로)의 기록만
  읽는다. `tune_kernel_class`가 `cache_version(key)` context로 쓴 기록은 읽지 않는다.

**예시**

```text
select_layer_config(problem, spec, torch_config, instance_count, has_weights, kv)
 1 target = kernel_target(problem, kv가 있고 전치면 True)
 2 후보   = torch_config.config가 있으면 ((config, 0),)
            아니면 autotune_cache_path의 단일 GEMM context 기록 중 correctness가 False가 아닌 것 (비용 total_ms)
            둘 다 없으면 ValueError
 3 후보마다  ConstraintEngine(problem, target).check (호출자 제약 없음)
            weight kernel: instance 1개, M/N/K round 1개
            함께 도는 instance 수(p_b) = min(instances, num_units // (p_m·p_n·p_k))
            batch rounds = ceil(instances / p_b)
            cache kernel: M/N/K round 1개, batch round 1개, resident_operand_reason 통과
 4 batch rounds × 비용이 최소인 후보 → (config, p_b, batch rounds, M/N/K rounds)
   모두 거부되면 거부 사유를 모두 담아 ValueError
```

### 9.4 GEMM packing 비용 — `fx_packing._cost`

**내용**

`torch_backend/fx_packing.py`의 block-diagonal packing(`_block_diagonal`)은 member p개를
`[A1 | … | Ap] @ blockdiag(B1 … Bp)`로 묶을지 AutoTuner의 정적 모델로 정한다. 실행하지 않는다.
m 쌓기(규칙 ①)도 `_cost`가 `None`이면(그 target이 쌓은 GEMM을 실행할 수 없으면) 쌓지 않는다.

**근거**

- `_cost(spec, problem)`: `kernel_target(problem)`에서 `rank_block_groups` 상위 Block Group을
  차례로 보며, 그 `tile_ladder` 마지막 점(가장 병렬인 점)에 유효한 `best_partitions`가 있으면 첫
  partition으로 `(tiles × scheduled_compute, tiles × Σ access_allocations)`를 낸다. 없으면 `None`.
  `(spec, problem)`마다 한 번만 계산한다(`functools.cache`).
- 묶음 수 count마다 비용 × (member 수 / count)를 비교한다. compute가 묶지 않을 때 이하인
  count 중 access 바이트가 가장 작은(같으면 큰) count를 고르고, 1이면 묶지 않는다.

**예시**

```text
count ∈ {member 수의 약수}:  problem = (m, count·n, count·k)
free  = {count | compute(count) ≤ compute(1)}
count = argmin over free of (bytes(count), −count)
```

## 10. 단일 unit 측정 도구

**내용**

`autotuner/gemm.py`(`profile_gemm`), `autotuner/gemv.py`(`profile_gemv`, UPMEM·AiMX),
`performance.py`(`calibrate_performance`, `profile_single_unit`)는 device 1개에서 Group과
Tile을 키우며 throughput 포화점을 측정하는 독립 도구다. seed 생성과 `tune`에는 쓰지 않는다.

**근거**

- `num_units=1`로 바꾼 target에서 실제 커널을 실행하고 `launch_timing_name` 시간만 쓴다.
- matmul/matvec: profile spec의 Block 후보마다 `group_k`를 2배씩 키워 throughput이 안정되면
  멈추고, 가장 빠른 Group에서 `tile_k`를 2배씩 키운다. 안정 판정은 마지막 4점이 직전 plateau의
  ±5%, 마지막 3점이 plateau의 ±5% 안에 있고 어떤 점도 plateau/0.95를 넘지 않는 것이다. Tile이
  안정되지 않으면 오류를 낸다.
- 그 밖의 연산은 `sweep_extents`가 필요하며 `rank_block_groups` 상위 Block Group마다
  `tile_growth`를 따라 측정한다.
- 결과는 `single_unit.csv`(측정마다 즉시 기록)와 `performance.json`(schema
  `pim-single-unit-saturation-v2`)이다. 저장 경로는 프로젝트 안이어야 한다(`project_path`).
- GEMV profiling의 dtype은 target의 `gemv_profile_spec`을 따른다(UPMEM int32→int32, AiMX
  fp16→fp32). AiMX의 정확도 검사는 vACC 수치 특성 때문에 `x[::256] = 1`, 기대값
  `ceil(K/256)`이다([Silent-PIM 설계](Silent-PIM_Design.md) 11.3절).

**예시**

```text
Block 후보 b:
  group_k = 1, 2, 4, …   (제약 또는 측정 상한까지, 안정되면 중단) → 가장 빠른 Group g
  tile_k  = 2, 4, 8, …   (g 고정, 안정될 때까지)                  → saturation work
```

## 11. Target lowering과의 경계

**내용**

AutoTuner는 Common IR 값만 정한다. reduction 위치, descriptor 재사용, physical buffer 재사용,
물리 DPU 배정 묶음(`device_mapping`)은 target lowering의 고정 의미이며 AutoTuner knob가
아니다.

**근거**

- UPMEM 물리 배정 묶음 G는 `convert-pim-to-upmem`이 shared_over와 고정 slot 바이트로 정한다
  (UPMEM 설계 6.1절).
- 새 target은 `TargetModel` subclass 하나를 추가하고 `target_model`에 등록한다. seed, constraint,
  feature 코드는 바꾸지 않는다.

**예시**

| 결정 | 주체 |
|---|---|
| Block/Group/Tile/partition | AutoTuner |
| MRAM slot 배치, tasklet 분할, DMA chunk | UPMEM lowering |
| 물리 DPU 묶음 G, assignment | UPMEM lowering + runtime |
| descriptor chain, physical group | AiMX lowering |

## 12. 확인 방법

**내용**

seed 계산은 장치 없이 확인할 수 있다. 모델 경로의 측정과 선택은 예제 스크립트로 확인한다.

**근거**

- `heuristic_seeds`, `rank_block_groups`는 측정 함수를 호출하지 않는다.

**예시**

```sh
# triton_shared/pim_backend 에서
python -c "
from autotuner import PIMProblem, build_config_space, heuristic_seeds, target_spec
from autotuner.space import rank_block_groups
problem = PIMProblem(1024, 6144, 4096, input_dtype='int8', output_dtype='int32')
target = target_spec('upmem', num_units=2048, nr_tasklets=16)
space = build_config_space(problem, target)
print(rank_block_groups(problem, target, space)[:2])
for config in heuristic_seeds(problem, target, space):
    print(config.key())
"
```

기대 출력: 첫 줄은 `[((8, 16, 16), (4, 4, 16)), ((8, 16, 16), (8, 2, 16))]`, 첫 seed는
`(8, 16, 16, 4, 4, 16, 1, 3, 8, 32, 32, 2)`이다(6.5절).

모델 경로: `torch_backend/examples/upmem/e2e/verify_llama_layer.py`(정확도),
`benchmark_model_llama_ttft.py`(TTFT), `benchmark_model_llama_generate.py`(generation).
compile 결과는 `report.json`의 `compile.phases.<phase>.kernel_classes`(class마다 `measured`,
`selected`, `fastest`)에서 본다. 예: `TritonPIM/results/upmem/token_sweep/llama3/d2048/s128_n1024/report.json`
(2026-11-07, Llama-3, 입력 128 + 생성 1024 → capacity 2048)의 decode cache class 두 개는 `measured`가
1이고 `selected.config`가 5.1절의 QK·SV config다.

## 13. 미구현과 알려진 결함

**내용**

코드를 읽어 확인한 동작 중 경로 사이의 key가 어긋나거나 문서·docstring과 다른 것이다. 아래 항목은
실행해 확인하지 않았다.

**근거**

- `examples/autotune_torch.py` `main`, `execution.py` `resolve_execution`, `gemm_problem`.
- `model_compile.py` `tune_kernel_class`(fixed 경로), `cache.py` `store`.
- `execution.py` `select_layer_config` docstring과 호출 위치(`PIMKernel.prepare`).

**예시**

| 항목 | 동작 | 영향 |
|---|---|---|
| offline torch 측정과 lowering 조회의 key 불일치 | `autotune_torch.py`는 `target_spec(...)` 그대로의 target과 `PIMProblem(M, N, K)`(항상 matmul)로 `tune`·기록한다. lowering의 `resolve_execution`은 `kernel_target(problem)`과 `gemm_problem`(출력 행이나 열이 하나면 matvec)으로 조회한다 | M = 1 또는 N = 1인 GEMM, AiMX에서 `kernel_target`이 batch를 바꾸는 matmul은 기록이 있어도 `autotune_cache_path` 조회가 miss(`UnsupportedPIMGemm`)다 |
| fixed config 측정이 entry를 complete로 만든다 | `tune_kernel_class`의 fixed 경로는 `store(best=fixed 기록)`로 그 class entry를 complete로 만들고 best를 fixed config로 덮는다 | 같은 cache 파일로 나중에 autotune을 돌리면 그 class는 `tune`이 hit으로 끝나 탐색하지 않는다. 기존 entry의 best가 바뀌므로 `widened_configs`, `fitted_configs`, `lookup_similar`가 보는 best도 바뀐다 |
| `select_layer_config` docstring | "after the session has acquired its units"라고 쓰여 있으나 모델 compile 경로에서는 장치를 열기 전에 compile spec으로 실행된다(9.3.4절) | 동작은 9.3.4절대로다. 할당된 unit 수 검사는 `PIMSession.__enter__`가 한다 |
| 모델 경로의 `autotune_cache_path` | `select_layer_config`는 단일 GEMM context만 읽으므로 `compile_model`이 쓴 class 기록으로는 후보를 찾지 못한다 | `compile_model`은 config를 명시하므로 이 경로를 쓰지 않는다. `PIMTorchConfig(autotune_cache_path=...)`만 주는 모델 실행은 단일 GEMM 경로로 잰 기록이 필요하다 |
