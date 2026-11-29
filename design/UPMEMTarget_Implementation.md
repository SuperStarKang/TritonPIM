# PIM Common에서 UPMEM으로의 Lowering 설계

범위는 [PIM Common IR](PIMCommonIR_Design.md)의 `pim.partition`을 UPMEM IR로 바꾸는
`convert-pim-to-upmem`, UPMEM IR을 Host C++/DPU C로 바꾸는 번역기, 그리고 생성 코드가
호출하는 [upmem_runtime.c](../pim_backend/backend/upmem_runtime.c)다. 모델 단위 상주
실행은 [ModelRuntime 설계](ModelRuntime_Design.md)가 다룬다. 아래 의사 코드는 SSA 상수·
타입·심볼 선언을 일부 생략한다.

## 1. Target lowering의 역할

**내용**

Common이 정한 논리 분할, Group/Execution Tile 경계, K partial 의미를 UPMEM의 MRAM/WRAM,
tasklet, 물리 DPU 위치, SDK 전송 단위로 구체화한다. Target은 partition 수와 K 범위를
바꾸지 않는다.

**근거**

- Host 원본은 strided layout이지만 DPU DMA는 연속 MRAM 구간만 읽는다.
- 논리 공유 관계만으로는 실제 rank/member/CI 위치를 알 수 없다.
- Host가 쓰는 metadata와 DPU가 읽는 metadata는 같은 ABI여야 한다.
- WRAM 공유, tasklet 출력 축 분할(8.3절), DMA 완료 동기화는 Target의 책임이다.
- [compiler.py](../pim_backend/backend/compiler.py) `_pim_common_to_upmem`이
  `--convert-pim-to-upmem=host-threads=<host_threads> nr-tasklets=<nr_tasklets>`(기본 8, 0)를
  실행하고, `_upmem_to_artifact`가 `--upmem-to-host`/`--upmem-to-device` 결과와 device 소스의
  `// pim.lanes = N`에서 읽은 tasklet 수를 `{host, device, target_ir, nr_tasklets}` 번들로 묶는다.

**예시**

```text
Common 최종 IR: partition { place, broadcast/scatter, launch, gather }
    │ convert-pim-to-upmem (host-threads, nr-tasklets)
    ▼
UPMEM IR: upmem.* + memref/scf/linalg/arith
    ├─ upmem-to-host        → Host C++: pool, 패킹, 전송, launch, 회수/합산
    ├─ upmem-to-model-host  → 모델 세션용 Host C++ (7.4절)
    ├─ upmem-to-device      → DPU C: MRAM/metadata 선언, WRAM, DMA, 계산, barrier
    └─ upmem-to-model-device → 모델 세션 phase program의 body 하나 (7.5절)
```

## 2. UPMEM Op

정의: [UPMEMDialect.td](../include/triton-shared/Dialect/PIMTarget/UPMEM/IR/UPMEMDialect.td).

**내용**

UPMEM dialect는 DPU 집합, Host 준비·전송, Device 메모리·동기화만 표현한다. 반복은
`scf.for`, Host pool 수명은 `memref.alloc/dealloc`, 계산은 Linalg를 그대로 쓴다.

**근거**

- 같은 의미의 PIM 전용 allocation/loop/compute Op를 두지 않는다.
- Device 메모리는 `#upmem<space mram>`, `#upmem<space wram>`으로 구별한다.

**예시**

| Op | 역할 | 번역 결과 |
|---|---|---|
| `upmem.mram` | DPU 고정 MRAM slot 심볼 | `__mram_noinit T name[n]`, Host 전송 대상 이름 |
| `upmem.host_var` | Host가 쓰는 DPU scalar | 공통 metadata 구조체 필드 |
| `upmem.acquire` | 프로그램이 적재된 DPU 집합 | `upmem_acquire(n, DPU_BINARY)` |
| `upmem.bind_devices` | 물리 순번 → 논리 번호 표 | `upmem_bind_devices(...)` |
| `upmem.foreach_unit` | 논리 DPU별 Host 준비 | 좌표 loop + 포인터·metadata 배열 |
| `upmem.stage` | 원본 영역을 tile-major slot에 패킹 | `memset` + tile loop 복사 |
| `upmem.to_mram` | 입력 slot을 DPU MRAM에 전송 | 입력별 `prepare` + `push` |
| `upmem.to_host_var` | DPU별 scalar 기록 | metadata 필드 대입 |
| `upmem.launch` | 동기 실행 | `dpu_launch(_set, DPU_SYNCHRONOUS)` |
| `upmem.gather` | MRAM 출력 회수 | assignment 순서의 `prepare` + `push FROM_DPU` |
| `upmem.foreach_group` | 회수된 slot을 논리 순서로 순회 | 좌표 loop |
| `upmem.unstage` | 원본 layout 복원, 필요 시 누산 | `=` 또는 `+=` tile loop |
| `upmem.device_func` | DPU 본문 | `main()` |
| `upmem.tasklet_id` | 현재 tasklet 번호 | `me()` |
| `upmem.get_host_var` | metadata 필드 읽기 | 구조체 필드 참조 |
| `upmem.barrier` | tasklet 동기화 | `barrier_wait(&pim_barrier)` |
| `upmem.mram_read/write` | MRAM↔WRAM 연속 DMA | `mram_read`/`mram_write` |

`!upmem.set`은 확보한 집합, `!upmem.unit`은 foreach 본문의 DPU 손잡이,
`!upmem.assignment`는 물리 SDK 순번 → canonical 논리 번호 표다. 위 번역 결과는
`upmem-to-host`/`upmem-to-device` 기준이고, 모델 번역에서 달라지는 것(`_model->…` 호출, `pim_mram_<b>`,
`PIM_BODY(…)` 이름)은 7.4–7.5절 표에 있다.

## 3. Lowering 진입 조건과 읽는 정보

구현: [PIMToUPMEMPass.cpp](../lib/Conversion/PIMToUPMEM/PIMToUPMEMPass.cpp).

**내용**

진입 시 profile의 합법성을 확인한 뒤, `pim.partition` 본문의 place/전송/launch/gather와
loop 표식을 읽는다. Common 실행 계획을 Target에서 다시 만드는 경로는 없다.

**근거**

- `checkLegality`: `target="upmem"`, `banks_per_unit=1`, `cores_per_bank=1`,
  `bank_capacity_limit_bytes > 0`, `1 ≤ lanes ≤ lanes_per_core`를 요구한다. `lanes`는
  `nr-tasklets` 옵션이고 0이면 `lanes_per_core`다.
- 미변환 `pim.device`, source `pim.axis="k"`, temporal K loop와 `reduction_k` round 중
  하나만 있는 경우, `add` 외 combiner는 진단한다.
- M축이 없는 K-only `linalg.reduce`는 tasklet-local partial 결합이 IR에 없으므로
  `lanes=1`을 요구한다.

**예시**

| Common 입력 | 찾는 방법 | 생성 결과 |
|---|---|---|
| 입력 placement | broadcast/scatter의 access id | `upmem.stage` + `upmem.to_mram` |
| 출력 placement | gather의 access id | `upmem.gather` + `foreach_group` + `unstage` |
| Group tile 크기 | launch 안 `pim.access.sizes` | WRAM buffer shape, MRAM tile 눈금 |
| local M/N loop | `pim.axis` + `pim.device_origin` | 상한은 metadata, origin은 0 기준 |
| local K loop | `pim.temporal_reduction` + `reduction_k` round | origin 0 기준, 상한은 Host 값 전달 |
| partial 결과 | `pim.combine` destination/kind | 출력별 Host add 결합 |
| 계측 역할 | `linalg.matmul` 입력 0/1의 access | `operand_role` = `lhs`/`rhs` |

## 4. Tiling 계층과 UPMEM 자원의 대응

**내용**

Common의 4단계 계층은 UPMEM에서 다음 자원에 대응한다. 한 DPU는 한 round에 Execution
Tile 하나를 MRAM에 받고, 그 안의 Group을 하나씩 WRAM에 올려 모든 tasklet이 함께
계산한다.

**근거**

- Execution Tile은 `pim.place.allocation_shape`로 MRAM slot 크기가 된다(5절).
- Group은 `pim.access.sizes`로 WRAM buffer와 DMA 단위가 된다(8절).
- partition은 `upmem.acquire`의 DPU 수가 된다. `numUnits = Pm×Pn×Pk`.

**예시**

```text
Block  [Bm,Bn,Bk]            Triton BLOCK_*        (Device 코드에는 별도 단위 없음)
Group  Block×[Gm,Gn,Gk]       WRAM tile 1벌         tasklet들이 출력 축으로 나눠 계산
ExecTile Group×[Tm,Tn,Tk]     MRAM 고정 slot        DPU local loop m/n/k
Partition [Pm,Pn,Pk]          DPU Pm·Pn·Pk개        Host round마다 전체 launch 1회

Host:  for n_round { for m_round { for k_round {
         stage+push(입력) → launch → gather → unstage(=, +=) } } }
DPU :  for m_local < tiles_m { for n_local < tiles_n {
         fill C_wram; for k_local < trips_k { DMA A,B → matmul } ; DMA C } }
```

## 5. MRAM 고정 slot과 Host pool

### 5.1 MRAM 크기

**내용**

place마다 `product(allocation_shape) × elem_bytes` 크기의 `upmem.mram`을 만든다. 모든
place의 합이 `bank_capacity_limit_bytes`를 넘으면 진단한다.

**근거**

- Execution Tile slot은 모든 round에서 같은 크기로 쓴다. 원본 행렬 크기나 마지막 tail의
  `size`를 할당 크기로 쓰지 않는다.
- 진단 문구: `the execution tile needs N byte of MRAM but the budget is B byte — lower
  tile_m, tile_n, or tile_k`.

**예시**

```text
allocation_shape=[256,1792], i8 → MRAM slot 448 KiB
마지막 round size=[100,300]이어도 slot은 448 KiB
```

### 5.2 Host pool slot

**내용**

입출력마다 Host pool을 하나 할당한다. 입력 pool은 `shared_over` 축을 뺀 좌표 조합마다
slot 하나, 출력 pool은 논리 DPU마다 slot 하나다. acquire·bind·pool alloc은 scheduling
loop 밖에, dealloc은 그 뒤에 둔다.

**근거**

- 같은 입력의 DPU별 복사본을 Host에 만들지 않는다. 공유 DPU들은 같은 Host 주소를
  전송한다.
- pool 공간은 round 사이에 재사용하지만 내용은 round마다 다시 채운다.

**예시**

| 버퍼 | shared_over | slot 수 |
|---|---|---|
| GEMM A | n | Pm × Pk |
| GEMM B | m | Pn × Pk |
| GEMV x | m | Pk |
| GEMV 행렬 (matvec A, vecmat W) | 없음 | Pm × Pk |
| 출력 partial | 출력은 공유 없음 | Pm × Pn × Pk |

11-10 dump(7.1절, P = (32,16,4))는 A 32 × 4 = 128 slot, B 16 × 4 = 64 slot, C 2048 slot이다.

### 5.3 stage: tile-major 패킹

**내용**

`upmem.stage`는 원본 strided 영역을 Group tile 단위로 연속된 slot에 복사한다. 공유 축
좌표가 모두 0인 대표 DPU에서만 slot을 채우고, 매 round 채우기 전에 slot 전체를 0으로
초기화한다.

**근거**

- [UPMEMToHost.cpp](../lib/Target/UPMEM/UPMEMToHost.cpp) `emitStage`, `tileIndex`,
  `emitTileLoops`.
- 0 초기화로 tail round의 padding에 이전 round 값이 남지 않는다.
- 마지막 tile이 부분 tile이면 tile loop를 올림으로 돌고 tile 안에서 `size` 밖을
  건너뛴다.
- `host_threads > 1`이면 바깥 tile loop에 `#pragma omp parallel for collapse(rank)`를 붙이고,
  (올림 tile 수의 곱 × tile 원소 수) > `host_threads × 512`일 때만 병렬로 돈다.
  `host_threads`는 이 복사 loop의 병렬도이며 SDK 전송 worker 수가 아니다.

**예시**

```text
pool_key = shared_over를 뺀 축 좌표를 [m,n,k] 순서로 평탄화
slot     = pool + pool_key × slot_elements

tile_count[d] = allocation_shape[d] / tile[d]
MRAM 위치     = flatten(tile_number, tile_count) × product(tile) + tile 내부 row-major

A slot [256,1792] i8, Group tile [64,128] → tile_count [4,14], tile 8192 B
 ┌────────┬────────┬─────┬─────────┬────────┬─────┐
 │ t(0,0) │ t(0,1) │ ... │ t(0,13) │ t(1,0) │ ... │   t(i,j) 시작 = (i*14+j)*8192 B
 └────────┴────────┴─────┴─────────┴────────┴─────┘
```

GEMM B의 tile 내부 순서는 `[Ktile, Ntile]`이며 계산은 `A[m,k]*B[k,n]`이다. Host stage는
SDK의 byte interleaving을 미리 수행하지 않는다.

## 6. 논리 DPU와 물리 DPU 배정

### 6.1 컴파일 시 묶음 선택

**내용**

같은 rank·같은 member의 CI 8개가 한 SDK 전송 묶음이다. 이 8개 DPU가 같은 Host 입력
주소를 최대한 공유하도록 묶음 모양 `G=[gm,gn,gk]`를 고른다.

**근거**

- `PIMToUPMEMPass.cpp`: 각 원소는 1/2/4/8이고 해당 partition의 약수, `gm·gn·gk ≤ 8`.
- 비용이 최소인 G를 고른다. 같으면 곱이 큰 G, 그것도 같으면 열거 순서(gm, gn, gk
  오름차순)에서 먼저 나온 G다.
- `BindDevicesOp::verify`: G의 곱이 8의 약수이고 partition 곱이 acquire 수와 같아야 한다.
- 비용은 묶음 안에서 반복 참조되는 Host 주소를 늘리기 위한 모델이다. H2D payload 바이트는
  G와 무관하게 같다. cache miss나 전송 시간을 예측하는 식이 아니다.

**예시**

```text
N            = Pm × Pn × Pk
공유배수_i(G) = product(g_axis for axis in shared_over_i)
비용(G)       = Σ_i bytes_i × N / 공유배수_i(G)
```

`P=[4,32,16]`, A/DPU = B/DPU = 448 KiB (A는 n 공유, B는 m 공유). `Pm=4`라 `gm ≤ 4`다.

| G | 비용 ∝ 1/gn + 1/gm | 결과 |
|---|---|---|
| [1,8,1] | 1.125 | |
| [2,2,2] | 1.0 | |
| [2,4,1] | 0.75 | 선택 (곱 8로 동률, 먼저 열거됨) |
| [4,2,1] | 0.75 | |

11-10 dump(7.1절)는 `P=[32,16,4]`, A/DPU 114688 B(n 공유), B/DPU 917504 B(m 공유)라 비용 ∝ 1/gn + 8/gm이다.
`[8,1,1]`이 2로 가장 작고(`[4,2,1]` 2.5, `[4,1,2]` 3, `[2,4,1]` 4.25), 생성 코드의 mapping도 `{8, 1, 1}`이다.

### 6.2 실행 시 topology 연결

**내용**

`upmem_bind_devices`는 SDK의 `dpu_get_member_id`, `dpu_get_slice_id`로 각 DPU의
`(member, CI)`를 읽고, 물리 순번(ordinal)을 논리 번호로 바꾼 표를 만든다. CI 8개가 모두
활성인 member를 먼저 배정하고 불완전한 member를 나중에 배정한다.

**근거**

- [upmem_runtime.c](../pim_backend/backend/upmem_runtime.c) `upmem_bind_instances`.
- 불완전한 member를 먼저 배정하면 뒤의 완전한 묶음 정렬이 밀린다. 불완전한 member에서도
  각 논리 DPU는 한 번씩 배정되지만 기대 공유도를 모두 달성하지 못할 수 있다.
- 할당 수가 partition 곱과 다르거나(`upmem_bind_devices`) member/CI id가 범위를 벗어나거나 중복되거나,
  열거한 DPU 수가 할당 수와 다르면 abort한다.
- `upmem_bind_devices`는 `instances = 1`로 부른다. 모델 경로의 `upmem_model_create`는 `instances = p_b`로 불러
  `ordinal / 논리 DPU 수`번째 batch slot을 앞에 붙인 번호(`batch slot × 논리 DPU 수 + 논리 번호`)를 쓰고,
  `p_b × 논리 DPU 수`를 넘는 DPU에는 `UINT32_MAX`(비활성)를 쓴다.

**예시**

```text
물리 순회: rank 순서 → member 0..7 → CI 0..7 (pass 0: 완전 member, pass 1: 나머지)

outer = ordinal / |G|      (몇 번째 묶음)
inner = ordinal % |G|      (묶음 안 위치)
for d in k, n, m:          (마지막 축부터)
    coord[d] = (outer % (P[d]/G[d])) * G[d] + inner % G[d]
    outer   /= P[d]/G[d];   inner /= G[d]
logical = ((coord_m*Pn)+coord_n)*Pk+coord_k
assignment[물리 SDK 순번] = logical
```

`P=[4,32,16]`, `G=[2,4,1]`:

```text
member0 (outer=0): CI0..3=(m0, n0..3, k0)  CI4..7=(m1, n0..3, k0)  → A 2 slot, B 4 slot
member1 (outer=1): 같은 m/n, k1
...
member7          : k7          → rank 0 = (m0..1, n0..3, k0..7)
다음 rank        : k8..15, 이어서 n4..7, ... , m2..3
```

### 6.3 같은 표를 전송·metadata·회수에 사용

**내용**

Host는 논리 순서로 포인터와 metadata를 준비하고, SDK 물리 순서로 전송·회수할 때
assignment로 논리 위치를 찾는다.

**근거**

- 입력만 순서를 바꾸면 다른 DPU의 metadata를 쓰거나 출력이 잘못 합쳐진다. 그래서
  `foreach_unit`과 `gather`가 같은 `bind_devices` 결과를 참조한다.
- 순열 자체는 추가 push를 만들지 않는다.

**예시**

```c
DPU_FOREACH(_set, _dpu, _idx) dpu_prepare_xfer(_dpu, _pA[assign[_idx]]);
dpu_push_xfer(_set, DPU_XFER_TO_DPU, "k_mram_0", 0, bytesA, DPU_XFER_DEFAULT);
DPU_FOREACH(_set, _dpu, _idx) dpu_prepare_xfer(_dpu, C_pool + assign[_idx] * elemsC);
dpu_push_xfer(_set, DPU_XFER_FROM_DPU, "k_mram_2", 0, bytesC, DPU_XFER_DEFAULT);
```

## 7. Host 전송과 metadata

### 7.1 단일 kernel 실행 순서

**내용**

모델 세션 밖에서 Triton launcher가 kernel 하나를 실행하는 경로다. launcher가 번들을 `device.elf`와
`pim_host.so`로 build해 생성 host 함수를 부르고, 생성 host 코드가 [upmem_runtime.c](../pim_backend/backend/upmem_runtime.c)로
DPU 집합을 잡은 뒤 scheduling round마다 패킹 → 전송 → 실행 → 회수 → 복원을 한다. round 안에서는 논리 DPU마다의
준비(좌표, stage, 포인터, metadata)를 한 loop에서 모두 끝내고, 그 뒤에 입력 slot마다 집합 단위 전송을 한 번씩 한다.

**근거**

- build: [driver.py](../pim_backend/backend/driver.py) `PIMLauncher._launch` → `_build_upmem_so(host, device, nr_tasklets)`.
  device.c는 `dpu-upmem-dpurte-clang -O2 -DNR_TASKLETS=<n>`로 `device.elf`가 되고, host.cpp는
  `g++ -O2 -std=c++17 -fPIC -shared -fopenmp -DDPU_BINARY="<device.elf 절대 경로>"`와 `libupmem_runtime.so`로
  `pim_host.so`가 된다. cache key는 두 source, tasklet 수, `-O2`, runtime 경로다. 환경 변수 `UPMEM_PROFILE`이 없으면
  `chipId=0x42`로 둔다(첫 `dpu_alloc`보다 먼저). 호출 전에 `pim_timing_version`이
  3인지 확인하고(아니면 `RuntimeError`), kernel 인자 뒤에 grid 크기 셋(int32)을 붙여 부른다. `current_invocation`이
  있으면(모델 capture) 이 경로 대신 `invocation.launch`로 간다.
- 생성 host 함수의 순서: `UPMEMToHost.cpp` `HostEmitter::run`, `emitOp`(acquire, bind_devices, `memref.alloc/dealloc`,
  `scf.for`, launch), `emitForeachUnit`, `emitStage`, `emitGather`, `emitForeachGroup`, `emitUnstage`.
- loop 배치: `PIMToUPMEMPass.cpp` `convert`가 acquire·bind·pool alloc을 가장 바깥 scheduling round 앞에,
  dealloc을 그 뒤에 둔다. round loop 순서는 Common `PIMMapDevicesPass.cpp`가 만든 n → m → reduction_k이며,
  partition에 없는 축의 loop는 없다.
- 준비와 전송을 나누는 이유: `dpu_prepare_xfer`는 DPU 하나, `dpu_push_xfer`는 집합 전체를 대상으로 하므로 버퍼마다
  두 자리가 필요하다(`UPMEMToHost.cpp` 상단 주석). 준비 loop는 논리 번호 `_u` 순서, 전송은 SDK 물리 순서이며
  `assignment[_idx]`로 둘을 잇는다(6.3절).
- 전송 bytes가 대상 MRAM 심볼보다 크면 번역 때 진단한다(`staged fixed slot exceeds the destination MRAM buffer`,
  `gather fixed slot exceeds the source MRAM buffer`).
- DPU 집합은 함수 끝에서 놓지 않는다. 다음 launch가 재사용하고, process 종료(`atexit`) 또는 다른 DPU 수의
  요청 때 `upmem_free_set`이 놓는다(7.3절).

**예시**

11-10 dump `triton_tem_fused__int_mm_0`(Config group (4,4,4), tile (1,4,56), P = (32,16,4), lanes 16)의 생성 host 코드다.
Execution Tile은 [32, 256, 3584]이고 slot은 A `[32,3584]` i8 114688 B, B `[3584,256]` i8 917504 B, C `[32,256]` i32
32768 B다. `[...]`는 계측 slot(7.3절)이다.

```text
시점: 첫 launch (cache miss)                주체: PIMLauncher._launch → _build_upmem_so
 0. device.c → device.elf,  host.cpp → pim_host.so          실패: CalledProcessError

시점: launch마다                             주체: 생성 host 함수 triton_tem_fused__int_mm_0(a0 … a8)
 1. _pim_on = 1, pim_timing_ms[13] = 0
 2. _set = upmem_acquire(2048, DPU_BINARY)                                         [acquire]
      session이 열려 있음                → abort
      upmem_runtime_reserve(2048): 같은 DPU 수로 확보됨 → 재사용
                                   아니면 dpu_free(이전) → dpu_alloc(2048, sg 옵션) → dpu_get_nr_dpus
      upmem_runtime_load(path):    g_loaded와 같은 경로 → 적재 생략, 다르면 dpu_load
 3. upmem_bind_devices(_set, 3, {32,16,4}, {8,1,1}, v27[2048])                    [prepare]
      dpu_get_nr_dpus ≠ 2048            → abort ("expected 2048 DPUs, got …")
      upmem_bind_instances(instances = 1) → v27[물리 순번] = 논리 번호 (6.2절)
 4. pool malloc                                                                    [buffer_alloc]
      A 128 slot × 114688 B = 14 MiB,  B 64 × 917504 B = 56 MiB,  C 2048 × 32768 B = 64 MiB
      NULL                              → "UPMEM host pool allocation failed" abort
 5. for n round { for m round { for reduction_k round {
 6.   struct _pim_metadata_t _args0[2048] = {}   (24 B × 2048)                    [buffer_init]
 7.   준비 loop  for _u = 0 … 2047  (논리 번호, k 좌표가 가장 빠름)                [prepare]
        pm = (_u/64)%32, pn = (_u/4)%16, pk = _u%4;  round 번호와 좌표로 영역 start/size 계산
        A: key = pm×4 + pk, slot = A_pool + key × 114688
           pn == 0 일 때만: memset(slot, 0, 114688) [buffer_init] → tile 복사 [layout_a]
           _p0[_u] = slot
        B: key = pn×4 + pk, slot = B_pool + key × 917504
           pm == 0 일 때만: memset → tile 복사 [layout_b];  _p1[_u] = slot
        _args0[_u].f0 … f5 = local K Group 수, pitch 3584/256/256, tiles_m, tiles_n
 8.   H2D (입력 slot마다 prepare 2048회 + push 1회)                                [h2d]
        A: DPU_FOREACH prepare(_p0[v27[_idx]])  → push TO_DPU "…_mram_0", 0, 114688 B
        B: DPU_FOREACH prepare(_p1[v27[_idx]])  → push TO_DPU "…_mram_1", 0, 917504 B
        metadata: prepare(&_args0[v27[_idx]] + 0) → push TO_DPU "_pim_metadata", 0, 24 B
        DPU당 1032216 B, 집합 합 2113978368 B (약 1.97 GiB). 같은 slot을 받는 DPU도 각자 받는다.
 9.   dpu_launch(_set, DPU_SYNCHRONOUS)   MRAM ↔ WRAM DMA와 계산은 8절             [kernel]
10.   gather: prepare(C_pool + v27[_idx] × 8192 원소) → push FROM_DPU "…_mram_2", 0, 32768 B  [d2h]
        2048 × 32768 B = 64 MiB
11.   foreach_group  for _g = 0 … 2047 (논리 순서): part = C_pool + _g × 8192 원소
        k round 번호 + pk == 0 → 원본 C 영역에 '='  [layout_c]
        아니면                  → '+='              [reduction]
    }}}
12. free(A_pool), free(B_pool), free(C_pool)                                       [buffer_free]
    DPU 집합은 유지 (다음 launch가 재사용)
```

| 단계 | 시점 | 주체 | 데이터 이동 | 오류 조건 |
|---|---|---|---|---|
| build | launch마다 (compile은 cache miss 때만) | `_build_upmem_so`, `PIMLauncher._launch` | 없음 | 컴파일 실패 `CalledProcessError`, timing version 불일치 `RuntimeError` |
| 확보 | launch마다 | `upmem_acquire` → `upmem_runtime_reserve`, `upmem_runtime_load` | ELF → IRAM (경로가 바뀐 경우만) | session 열림 abort, `DPU_ASSERT` 실패 → `exit(EXIT_FAILURE)` |
| 배정 | launch마다 | `upmem_bind_devices` → `upmem_bind_instances` | 없음 | DPU 수 불일치, member/CI 범위·중복, 열거 수 불일치 → abort |
| pool | launch마다 | 생성 host `malloc` | host 134 MiB 확보 | NULL → abort |
| 준비 | round마다 | 생성 host 준비 loop | 원본 → host pool (대표 DPU만, 5.3절) | 없음 (번역 때 진단) |
| H2D | round마다 | `dpu_prepare_xfer` + `dpu_push_xfer` | host pool → MRAM, metadata → `_pim_metadata` | `DPU_ASSERT` |
| 실행 | round마다 | `dpu_launch` | MRAM ↔ WRAM (8절) | DPU fault → `DPU_ASSERT` |
| D2H | round마다 | prepare + push `FROM_DPU` | MRAM → C pool | `DPU_ASSERT` |
| 복원 | round마다 | `foreach_group` + `unstage` | C pool → 원본 C (`=` 또는 `+=`) | 없음 |
| 해제 | launch 끝 | `free` | pool 반환 | 없음 |

### 7.2 metadata ABI

**내용**

[MetadataLayout.h](../lib/Target/UPMEM/MetadataLayout.h)가 `upmem.host_var` 선언 순서로
구조체 필드 배치와 padding을 정하고, Host와 DPU가 같은 정의를 쓴다. `index`는 int32로
전송하고 구조체 크기는 8바이트 배수다.

**근거**

- 생성 코드에 구조체 크기와 필드 offset의 컴파일 시점 검사(`typedef char …_check[조건 ? 1 : -1]`)가 있다.
- 필드 세 종류와 만드는 곳(`PIMToUPMEMPass.cpp`). 이름은 host 함수 이름(`base`)에 문자열을 이어 붙여 만든다.

  | 심볼 | 만드는 곳 | 값 | 전송 type |
  |---|---|---|---|
  | `<base>_host_<i>` | `materializeExternals` | device가 다시 만들 수 없는 host 정수(예: local K Group 수) | 원래 type (i32 또는 index) |
  | `<base>_pitch_<id>_<d>` | `convert`, place마다 d = 1 … rank−1 | `allocation_shape[d]` | index → int32 |
  | `<base>_tiles_<m 또는 n>` | `convert`, 존재하는 m/n 축마다 | 그 DPU의 local loop 상한 | index → int32 |

- 선언 순서: `convert`는 module 첫머리에서 place 순서(입력은 broadcast/scatter 순서, 그 뒤 출력)로
  `upmem.mram @<base>_mram_<id>`와 그 place의 pitch를 번갈아 선언하고, 이어서 tiles를 선언한다. 그 뒤
  `materializeExternals`가 module 첫머리에 builder를 새로 놓고 `_host_<i>`를 선언하므로 `_host_<i>`가 맨 앞에 온다.
  `MetadataLayout::init`은 `upmem.host_var`만 module 순서로 읽어 `f0`부터 번호를 붙인다. 결과 순서는
  `_host_<i>` → place별 `_pitch_<id>_<d>` → `_tiles_m`, `_tiles_n`이다.
- 준비 loop가 필드를 쓰는 순서는 IR 순서(tiles → pitch → host)이고 구조체 자리와 무관하다.
- 모든 필드를 쓰면 push 1회(offset 0, 구조체 전체 bytes)다. 일부 필드만 쓰는 IR이면 연속으로 쓴 필드 구간마다
  push하고(`emitForeachUnit`), 마지막 구간은 구조체 끝 padding까지 보낸다. 쓰지 않은 필드는 DPU의 이전 값을 유지한다.
- metadata 심볼 이름은 `_pim_metadata`이고 module에 같은 이름이 있으면 `_pim_metadata_<n>`이 된다.

**예시**

11-10 dump(7.1절과 같은 kernel)의 target IR 선언 순서와 생성 구조체다.

```text
upmem.host_var @triton_tem_fused__int_mm_0_host_0    : i32     ← materializeExternals (맨 앞)
upmem.mram     @triton_tem_fused__int_mm_0_mram_0    : 114688 x i8
upmem.host_var @triton_tem_fused__int_mm_0_pitch_0_1 : index
upmem.mram     @triton_tem_fused__int_mm_0_mram_1    : 917504 x i8
upmem.host_var @triton_tem_fused__int_mm_0_pitch_1_1 : index
upmem.mram     @triton_tem_fused__int_mm_0_mram_2    : 8192 x i32
upmem.host_var @triton_tem_fused__int_mm_0_pitch_2_1 : index
upmem.host_var @triton_tem_fused__int_mm_0_tiles_m   : index
upmem.host_var @triton_tem_fused__int_mm_0_tiles_n   : index
```

```c
struct __attribute__((packed, aligned(8))) _pim_metadata_t {
  int32_t f0; // triton_tem_fused__int_mm_0_host_0     local K Group 수 (≤ tile_k 56)
  int32_t f1; // triton_tem_fused__int_mm_0_pitch_0_1  A slot 축 1 길이 = 3584
  int32_t f2; // triton_tem_fused__int_mm_0_pitch_1_1  B slot 축 1 길이 = 256
  int32_t f3; // triton_tem_fused__int_mm_0_pitch_2_1  C slot 축 1 길이 = 256
  int32_t f4; // triton_tem_fused__int_mm_0_tiles_m    local m Group 수 (≤ 1)
  int32_t f5; // triton_tem_fused__int_mm_0_tiles_n    local n Group 수 (≤ 4)
};                                                     // 24 B
__host struct _pim_metadata_t _pim_metadata;           // DPU 쪽 선언
// 준비 loop: _args0[_u].f4 = …; .f5 = …; .f1 = 3584; .f2 = 256; .f3 = 256; .f0 = …;
```

필드는 `f<순번>`이고 주석에 `upmem.host_var` 심볼 이름이 붙는다. 정렬은 각 필드의 자연
정렬이며 부족한 자리는 `_pad<i>` 배열로 채운다. 예: 11-03 dump의 vecmat kernel(10.3절)은 필드 3개
(`_host_0`, `_pitch_0_1`, `_tiles_m`) 12 B 뒤에 `uint8_t _pad0[4]`를 두어 16 B다.

모델 번역(`upmem-to-model-host`, `upmem-to-model-device`)은 필드 앞에 16 B 머리를 둔다
(`MetadataLayout::init(module, /*withHeader=*/true)`). `pim_kind`는 phase program에서 body 번호,
`pim_address[b]`는 binding b의 MRAM offset이다(7.5절).

```c
// model host는 struct _pim_metadata_t, model device body는 struct PIM_BODY(metadata)로 같은 배치를 낸다.
// 11-10 diagnose resident_O body (필드는 위 dump와 같은 6개)
struct __attribute__((packed, aligned(8))) PIM_BODY(metadata) {
  uint32_t pim_kind;
  uint32_t pim_address[3];
  int32_t f0; // triton_tem_fused__int_mm_0_host_0   offset 16
  ...
  int32_t f5; // triton_tem_fused__int_mm_0_tiles_n  offset 36
};            // 40 B
```

### 7.3 DPU 집합 확보와 계측

**내용**

`upmem_acquire`는 같은 DPU 수로 이미 확보한 집합을 재사용하고, binary 경로가 바뀐 경우에만
다시 적재한다. 집합은 process 전역 하나이고, 모델 session(`pim_device_open`)과 단일 kernel 실행이 함께 쓰지
못한다. Host 코드는 `PIM_TIMING` 구간을 단계별로 잰다.

**근거**

- `upmem_runtime.c`의 전역 상태: `g_have`(집합 보유), `g_num_units`, `g_set`, `g_loaded`(적재한 ELF 경로),
  `g_session_open`. `libupmem_runtime.so`는 모든 `pim_host.so`가 같은 경로로 link하므로 process에 하나만
  적재되고 이 전역을 공유한다(`driver.py` `_build_upmem_runtime`).
- `upmem_runtime_reserve(n)`: session이 열려 있는데 다른 수를 요청하면 abort. 처음 호출이면 `atexit(upmem_free_set)`.
  같은 수로 보유 중이면 그대로 돌려준다. 아니면 `upmem_free_set`(`dpu_free`, 적재 경로 비움) 뒤
  `dpu_alloc(n, "sgXferEnable=true,sgXferMaxBlocksPerDpu=1024")`와 `dpu_get_nr_dpus`.
- `upmem_runtime_load(path)`: 경로가 1023자를 넘으면 abort. `g_loaded`와 같으면 0을 돌려주고 적재하지 않는다.
  다르면 `dpu_load` 뒤 1을 돌려준다(모델 경로의 `program_loads`가 이 값을 센다).
- `upmem_acquire`는 session이 열린 상태에서 호출하면 abort한다(`UPMEM session execution requires a bound resident layer`).
  반대로 `pim_device_open`은 `g_have`가 참이면 abort하므로, 단일 kernel을 한 번 실행한 process에서는 session을 열 수 없다.
- 계측 슬롯: prepare, h2d, kernel, d2h, reduction, buffer_alloc, buffer_free, acquire,
  buffer_init, layout_a, layout_b, layout_other, layout_c. h2d는 prepare+push를 포함한다.
- `operand_role`이 `lhs`/`rhs`인 stage는 layout_a/layout_b, 그 밖의 입력(matvec, vecmat 포함)은
  layout_other로 집계한다. 첫 partial 대입은 layout_c, 이후 누산은 reduction이다.
- 구간은 겹치지 않는다. 준비 loop 안에서 memset·tile 복사를 잴 때는 prepare를 멈췄다가 다시 시작한다.
  모델 host는 `_pim_on = !_model->upload_weights`라 PACK 호출을 재지 않는다(같은 `.so` 전역을 background
  pack이 덮지 않게).

**예시**

| slot | 번호 | 7.1절 단계 |
|---|---|---|
| acquire | 7 | `upmem_acquire` |
| prepare | 0 | `upmem_bind_devices`, 준비 loop의 좌표·포인터·metadata 대입, `foreach_group` 좌표 |
| buffer_alloc / buffer_free | 5 / 6 | pool `malloc` / `free` |
| buffer_init | 8 | `_args<N>[…] = {}`, stage 앞 `memset` |
| layout_a / layout_b / layout_other | 9 / 10 / 11 | stage tile 복사 (`lhs` / `rhs` / 그 밖) |
| h2d | 1 | 입력 slot과 metadata의 prepare + push |
| kernel | 2 | `dpu_launch` |
| d2h | 3 | gather prepare + push |
| layout_c / reduction | 12 / 4 | unstage `=` / `+=` |

```text
_pim_start(H2D); push A; push B; push metadata; _pim_stop(H2D);
_pim_start(KERNEL); dpu_launch(...); _pim_stop(KERNEL);
```

같은 이름 순서가 [driver.py](../pim_backend/backend/driver.py) `_STAGE_NAMES["upmem"]`이고,
launcher는 `pim_timing_ms`를 그 순서로 읽는다(`pim_timing_version = 3`).

### 7.4 모델 세션용 Host 번역

**내용**

`upmem-to-model-host`는 같은 UPMEM IR을 `struct upmem_model_kernel *_model`을 첫 인자로 받는
진입 함수로 낸다. DPU 집합·배정·pool·전송·launch는 세션의 kernel 객체([upmem_model.c](../pim_backend/backend/upmem_model.c))가
맡고, 생성 코드는 batch 안의 job마다 stage와 metadata를 채운 뒤 `upmem_model_*` 함수를 부른다. 같은 번역이 module
수준의 표 두 묶음(pool·배정 표, Kernel ABI operand 표)을 내고, `UPMEMDevice`가 link·bind 때 이 표를 읽는다.
link·place·bind·pack·run이 불리는 시점과 weight·cache 전송은 [ModelRuntime 설계](ModelRuntime_Design.md)의
"준비 과정", "모델 실행", "UPMEM phase program", "전송: memory table의 host 열과 Device ABI"가 다룬다.

여기서 job은 batch slot 하나와 논리 DPU 하나의 쌍이다. 예: batch 크기 4, 논리 DPU 512개면 job은
`_job = _batch_slot × 512 + _u`로 0 … 2047이다.

**근거**

- `UPMEMToHost.cpp` `HostEmitter(model = true)`: `run`의 model 분기, `emitOperandTable`, `emitModelForeachUnit`,
  `emitStage`, `emitGather`, `emitForeachGroup`, `modelPointer`.
- Kernel ABI operand 표(`emitOperandTable`, 535f399): binding 번호는 `upmem.mram` 선언 순서이고 metadata 머리의
  `pim_address` 순서와 같다. binding마다 unit당 bytes(MRAM 선언 크기), 값을 stage하는 host 인자 번호(없으면 -1),
  gather로 되돌리는 출력인지, kernel이 실행 사이에 두는 state인지(UPMEM은 모두 0)를 낸다.
- 번역 진단(model 번역만):

  | 조건 | 진단 문구 |
  |---|---|
  | metadata 심볼이 `_pim_metadata`가 아님 | `model host requires the metadata symbol _pim_metadata` |
  | host 함수 첫 block에 `upmem.bind_devices` 없음 | `model host requires an explicit device binding` |
  | MRAM binding 수 ≠ 3 | `model host requires three MRAM bindings: two staged inputs and one gathered output` |
  | binding bytes가 8의 배수가 아님 | `model MRAM binding bytes must be a multiple of 8` |
  | `to_mram`이 host 인자에서 stage한 값이 아님 | `model MRAM input must be a declared binding staged from a host argument` |
  | gather가 선언된 binding을 읽지 않음 | `model gather must read a declared MRAM binding` |
  | acquire 수 ≠ partition 곱 | `model host must acquire exactly the units of its device binding` |
  | binding 하나를 채우는 전송·읽는 gather가 1개가 아님 | `model MRAM binding @<sym> must be filled by one staged transfer or read by one gather` |
  | gather 출력 binding이 1개가 아님 | `model host requires exactly one gathered output binding` |
  | device가 출력 아닌 binding에 `mram_write` | `model device code may write only its output MRAM binding` |
  | stage 원본·unstage 대상이 host 인자가 아님 | `model GEMM staging requires a host argument source`, `model GEMM output requires a host argument destination` |
  | stage 결과가 `to_mram`으로 가지 않음 | `model stage must feed an MRAM transfer` |

- `upmem_model_wants(binding)`는 `roles[binding] == (upload_weights ? WEIGHT : INPUT)`다. 실행(0)이면 INPUT, PACK(2)이면
  WEIGHT binding만 패킹한다. key/value cache binding(역할 KV)은 어느 쪽에서도 패킹·전송하지 않는다. cache는 Session이
  host cache 줄에서 직접 보낸다([KV cache 공통 규칙](KVCache_Common.md) §7).
- `upmem_model_transfer`, `upmem_model_metadata`, `upmem_model_launch`는 job이 없는 DPU(`model_active`가 거짓)에 0으로
  시작한 `spare` 버퍼를 주어 집합 전체를 한 번에 민다. 전송 대상은 symbol 이름이 아니라
  `{addresses[binding], sizes[binding]}`(MRAM_BASE 기준 주소)이고 `dpu_push_xfer_symbol`로 보낸다.
- job마다 metadata 머리에 `pim_kind = _model->kind`, `pim_address[b] = _model->addresses[b] − UPMEM_MODEL_MRAM_BASE`를 쓴다.
  모든 DPU가 같은 주소를 쓴다(모든 DPU의 MRAM 배치가 같다).
- link 때 읽는 쪽: `upmem_device.py` `_build_model_host`, `UPMEMDevice.link`, `runtime.kernel_operands`, `UPMEMDevice.bind`.

**예시**

(1) 생성 module 표. 7.1절 kernel의 target IR에 위 규칙을 대입한 값이다(model 번역 출력은 저장된 것이 없어 대입값이다).

```c
extern "C" {
uint32_t pim_model_pool_count = 3;
uint64_t pim_model_pool_bytes[] = {14680064, 58720256, 67108864};   // batch slot 하나 분량 (A, B, C pool)
uint32_t pim_model_metadata_bytes = 40;                             // 머리 16 B + 필드 24 B
uint32_t pim_model_device_mapping[] = {8, 1, 1};                    // bind_devices의 G
}
extern "C" {
uint32_t pim_kernel_operand_count = 3;
int64_t pim_kernel_operand_bytes[] = {114688, 917504, 32768};       // mram_0, mram_1, mram_2
int64_t pim_kernel_operand_argument[] = {0, 1, -1};                 // A ← a0, B ← a1, C는 stage 없음
int64_t pim_kernel_operand_output[] = {0, 0, 1};
int64_t pim_kernel_operand_state[] = {0, 0, 0};
}
```

(2) 표를 읽는 시점. Session 쪽 순서는 ModelRuntime 설계 "준비 과정"이다.

| 시점 | 주체 | 하는 일 | 오류 |
|---|---|---|---|
| link | `_build_model_host` | `--upmem-to-model-host` → `g++ -O2 -std=c++17 -fPIC -shared -fopenmp` + `libupmem_runtime.so` → `model_host.so`. cache key는 source, runtime 경로, `upmem_model.h` | 번역 진단, `CalledProcessError` |
| link | `runtime.kernel_operands` | operand 표 → (종류, bytes). cache를 읽는 operand → KEY/VALUE, `weight_mask`가 참인 GEMM operand 0/1 → WEIGHT, 출력 → OUTPUT, 나머지 → INPUT | cache operand가 1개가 아니면 `ValueError` |
| link | `UPMEMDevice.link` | `kernel.bindings = Binding(bytes, KIND_ROLES[종류])` (WEIGHT 1, INPUT 2, OUTPUT 3, KEY·VALUE → KV 4), `kernel.device_source = --upmem-to-model-device`(7.5절) | |
| place | `UPMEMDevice.place` | `kind` = phase body 목록의 번호, `addresses = MRAM_BASE + entry.offset`(binding 순서) | phase 안 tasklet 수 불일치 `ValueError` |
| bind | `UPMEMDevice.bind` | `pim_model_*` 표를 읽어 `upmem_model_create(kind, instance 수, p_b, (p_m, p_n, p_k), mapping, roles, addresses, sizes, pool_bytes, pool_count, metadata_bytes, 인자 수)` | |
| bind | `upmem_model_create` | `upmem_bind_instances(instances = p_b)`: 물리 DPU → `batch slot × 논리 DPU 수 + 논리 번호`, 남는 DPU는 `UINT32_MAX`. metadata `p_b × 논리 DPU 수 × metadata bytes`, `pointers[3][p_b × 논리 DPU 수]`, `spare` = max(metadata bytes, binding bytes). pool은 `p_b × pool_bytes`로 크기만 기록 | 할당 실패·배정(6.2절) abort |
| pack, run | `UPMEMDevice.pack`, `run` | `upmem_model_pools_acquire`(익명 `mmap`, 0 page) → `upmem_model_arguments(handle, arguments, upload_weights)` → 생성 진입 함수. `run`은 끝에 `upmem_model_pools_release` | |

(3) 생성 진입 함수 한 번의 순서.

```text
주체: 생성 model host <name>(_model, a0, …)      시점: UPMEMDevice._invoke (pack은 PACK, run은 0)
 1. _pim_on = !upload_weights
 2. for (batch_base = 0; batch_base < instances; batch_base += batch_size) {
 3.   _set = _model->set;  assignment = _model->mapping;  pool i = _model->pools[i]   (할당·해제 코드 없음)
 4.   round loop (7.1절과 같은 n → m → reduction_k)
 5.   준비: _args = _model->metadata
        for _batch_slot < batch_size:  _instance = batch_base + _batch_slot, instances 이상이면 중단
          for _u < 논리 DPU 수:  좌표 풀기, _job = _batch_slot × 논리 DPU 수 + _u
            _args[_job].pim_kind = kind;  pim_address[0..2] = addresses[b] − 0x08000000
            stage: upmem_model_wants(binding) && 대표 DPU 이면 memset + tile 복사
                   원본 = _model->arguments[_instance × argument_count + i]
                   slot = pool + _batch_slot × (pool 원소 수) + key × (slot 원소 수)
            _model->pointers[binding][_job] = slot
            _args[_job].f<i> = …
 6.   to_mram마다 upmem_model_transfer(binding, 0)  (역할이 맞는 binding만 실제로 push, 아래 (4))
      upmem_model_metadata("_pim_metadata")
 7.   upmem_model_launch: DPU마다 _pim_model_active(0/1) push → dpu_launch(SYNCHRONOUS)
 8.   gather: for _job < batch_size × 논리 DPU 수: pointers[출력][_job] = 출력 pool + _job × slot 원소 수
              upmem_model_transfer(출력, 1)
 9.   upload_weights == 0 이면 foreach_group: batch slot마다 unstage → arguments의 출력 tensor
    }
```

(4) `upload_weights` 값에 따른 동작. Python `UPMEMDevice`는 0과 PACK만 쓴다.

| 동작 | 실행 (0) | PACK (2) |
|---|---|---|
| 생성 stage | INPUT binding만 패킹 | WEIGHT binding만 패킹 |
| `upmem_model_transfer(입력)` | INPUT binding만 push (WEIGHT·KV는 Session이 memory table로 보냄) | 바로 반환 |
| `upmem_model_metadata` | push (`metadata_bytes` 전체) | 바로 반환 |
| `upmem_model_launch` | `_pim_model_active` push + `dpu_launch` | 바로 반환 |
| `upmem_model_transfer(출력)` | push `FROM_DPU` | 바로 반환 |
| `foreach_group` + `unstage` | 실행 | 건너뜀 |
| PIM_TIMING | 잼 | 재지 않음 |

PACK 뒤 `upmem_model_unit_hosts(binding)`가 물리 DPU마다 그 binding의 pool 주소(job이 없으면 NULL)를 memory table host 열로
돌려준다. instance 수가 batch 크기보다 크면 abort한다(weight kernel은 batch 하나).

(5) UPMEM IR별 번역 결과.

| UPMEM IR | `upmem-to-host` | `upmem-to-model-host` |
|---|---|---|
| 모듈 선언 | 없음 | `pim_model_pool_count`, `pim_model_pool_bytes[]`, `pim_model_metadata_bytes`, `pim_model_device_mapping[]`, `pim_kernel_operand_count/bytes/argument/output/state` |
| 함수 본문 | 1회 실행 | `for (batch_base = 0; batch_base < instances; batch_base += batch_size)` |
| `memref.alloc/dealloc` | `malloc`/`free` | `_model->pools[i]`, 해제 없음 |
| `upmem.acquire` / `bind_devices` | `upmem_acquire` / `upmem_bind_devices` | `_model->set` / `_model->mapping` |
| `upmem.stage` | 대표 DPU에서 패킹 | `upmem_model_wants(_model, binding)`이 참인 binding만 패킹 |
| `upmem.to_mram` | prepare + push | `_model->pointers[binding][_job]` 기록 후 `upmem_model_transfer(_model, binding, 0)` |
| metadata | 연속 구간별 push | `_model->metadata`에 기록 후 `upmem_model_metadata` (전체 bytes) |
| `upmem.launch` | `dpu_launch` | `upmem_model_launch(_model)` |
| `upmem.gather` | prepare + push FROM_DPU | `upmem_model_transfer(_model, binding, 1)` |
| `foreach_group` + `unstage` | 항상 | `_model->upload_weights == 0`일 때만 |

stage·unstage의 host 원본은 `a<i>`가 아니라 `_model->arguments[_instance × argument_count + i]`다(`modelPointer`).

### 7.5 모델 세션용 Device 번역과 phase program

**내용**

`upmem-to-model-device`는 `main` 대신 phase program에 들어갈 body 하나를 낸다. 모든 이름은 program이
정하는 `PIM_BODY(name)` 매크로를 거치고, MRAM binding은 `__mram_noinit` symbol이 아니라 metadata 머리의
주소로 읽는다. program은 주소 없이 link되므로 phase 하나에 program 하나면 되고, config가 같은 kernel은
layer가 달라도 같은 body다.

**근거**

- `UPMEMToDevice.cpp` `DeviceEmitter(model = true)`: WRAM 버퍼를 `struct PIM_BODY(wram)`의 field로 적고(크기와 자리)
  계산은 버퍼마다의 전역 이름 `extern __dma_aligned T PIM_BODY(w<i>)[n]`으로 한다. metadata를 `struct PIM_BODY(metadata)`로,
  barrier를 `BARRIER_INIT(PIM_BODY(barrier), NR_TASKLETS)`로, 본문을 `static int PIM_BODY(run)(const metadata*)`로 낸다.
  MRAM binding은 3개여야 한다.
- 버퍼를 struct 포인터(`pim_wram->w<i>`)로 읽고 쓰면 compiler가 버퍼끼리 겹칠 수 있다고 보고, MAC loop에서 열마다
  A를 WRAM에서 다시 읽는다. 11-10 비교(`scripts/experiments/diagnose_upmem_phase_body.sh`)에서 곱셈당 명령이
  단독 program(`upmem-to-device`, autotuner가 재는 program)의 1.06~1.71배였고 실측 kernel 시간은 1.11~1.88배였다.
  `restrict` 매개변수는 DPU clang 12에서 assembly를 바꾸지 못했고, 버퍼마다 전역 이름을 두면 단독 program과 같아진다.
- 주소는 `__mram_ptr T *pim_mram_<b> = (__mram_ptr T *)(uintptr_t)pim_metadata->pim_address[b]`이다. 값은 MRAM 안
  offset이다. ELF의 MRAM symbol은 `0x08000000`부터 놓이지만(UPMEM `dpu.lds`), linker가 DPU 코드의 참조를 이 기준을
  뺀 값으로 고치므로 DPU의 MRAM 포인터는 offset이다. 기준을 더한 값을 쓰면 DMA가 MRAM 밖을 가리켜 DPU fault가 난다.
- [upmem_artifact.py](../pim_backend/backend/upmem_artifact.py) `_build_phase_program(bodies, nr_tasklets, *, stats)`이
  body k를 `#define PIM_BODY(name) pim_body<k>_##name`로 감싸 잇고, WRAM과 metadata를 union으로 겹친다.
  버퍼 이름은 link 때 `-Wl,--defsym=pim_body<k>_w<i>=pim_wram_arena+<offset>`으로 union 안 자기 field 자리에 놓는다.
  offset은 body의 extern 선언(원소 bytes × 개수, 8 B 정렬)에서 구하고(`_wram_offsets`, 원소 bytes는 `C_TYPE_BYTES`)
  `_Static_assert(__builtin_offsetof(...))`로 C의 struct 배치와 같은지 compile 때 확인한다.
  program에 없는 kind는 `halt()`(DPU fault)다. `_check_device_elf`가 MRAM에 놓이는 segment·section이 없는지 본다.
  `stats`는 `UPMEMDevice.totals`이고, cache에 없어 실제로 compile한 경우에만 `stats["device_compiles"]`를 1 늘린다.
- body 목록은 `UPMEMDevice.place`가 phase마다 만든다. body source 문자열이 같으면 같은 kind다. program은 처음
  `UPMEMDevice.enter_phase`가 모든 phase 것을 한꺼번에 build하고, 이후 `enter_phase`는 `upmem_runtime_load`로 그 phase의
  program을 적재만 한다(ModelRuntime 설계 "UPMEM phase program").
- 한 program은 `-DNR_TASKLETS` 하나로 build하므로 phase 안 kernel의 tasklet 수가 같아야 한다(`UPMEMDevice.place`).

**예시**

body 하나의 모양이다. `DeviceEmitter(model = true)`의 출력 순서에 11-10 diagnose resident_O body의 버퍼·필드를 넣었다.

```c
// generated by triton-shared-translate (upmem-to-model-device)
// pim.lanes = 16
#include <stdint.h> <mram.h> <defs.h> <barrier.h>
BARRIER_INIT(PIM_BODY(barrier), NR_TASKLETS);                // barrier가 있을 때만
struct … PIM_BODY(metadata) { uint32_t pim_kind; uint32_t pim_address[3]; int32_t f0; … int32_t f5; };  // 40 B
struct PIM_BODY(wram) {                                       // 크기와 자리만 적는다
  __dma_aligned int32_t w0[2048];
  __dma_aligned int8_t w1[512];
  __dma_aligned int8_t w2[1024];
};
extern __dma_aligned int32_t PIM_BODY(w0)[2048];             // 계산은 이 이름으로 한다
extern __dma_aligned int8_t PIM_BODY(w1)[512];
extern __dma_aligned int8_t PIM_BODY(w2)[1024];
static int PIM_BODY(run)(const struct PIM_BODY(metadata) *pim_metadata) {
  __mram_ptr int8_t  *pim_mram_0 = (__mram_ptr int8_t  *)(uintptr_t)pim_metadata->pim_address[0];
  __mram_ptr int8_t  *pim_mram_1 = (__mram_ptr int8_t  *)(uintptr_t)pim_metadata->pim_address[1];
  __mram_ptr int32_t *pim_mram_2 = (__mram_ptr int32_t *)(uintptr_t)pim_metadata->pim_address[2];
  /* 단독 program main 본문과 같다. 차이: _pim_metadata.f<i> → pim_metadata->f<i>,
     w<i> → PIM_BODY(w<i>), MRAM 심볼 → pim_mram_<b>, pim_barrier → PIM_BODY(barrier) */
  return 0;
}
```

program 조립 순서(`_build_phase_program`)다.

```text
시점: 처음 enter_phase (모든 phase)        주체: upmem_artifact._build_phase_program
 1. body마다 _wram_offsets(body)
      정규식 ^extern __dma_aligned <type> PIM_BODY(w<i>)[<n>];$ 를 선언 순서로 읽고
      offset[i] = 앞 offset + 앞 버퍼 bytes, 8 B 올림
      예: 11-10 diagnose resident_O body  w0 int32[2048] → 0,  w1 int8[512] → 8192,  w2 int8[1024] → 8704
 2. source 조립
      header include → body마다 #define PIM_BODY … / body / #undef
      → union pim_wram { b0 … }; __dma_aligned union pim_wram pim_wram_arena;
      → 버퍼마다 _Static_assert(offsetof == offset)
      → union pim_metadata { b0 … }; __host union pim_metadata _pim_metadata; __host uint32_t _pim_model_active = 1;
      → main: _pim_model_active가 0이면 반환, switch (b0.pim_kind) → pim_body<k>_run, 그 밖은 halt()
 3. cache 조회: key = sha256(source | nr_tasklets)
      있음 → _check_device_elf 후 경로 반환 (compile 수 그대로)
 4. 없음 → dpu-upmem-dpurte-clang -O2 -DNR_TASKLETS=<n> -Wl,--defsym=pim_body<k>_w<i>=pim_wram_arena+<offset> … phase.c
      → _check_device_elf → stats["device_compiles"] += 1 → cache에 phase.elf 저장
오류: compile 실패(_Static_assert 불일치 포함) CalledProcessError,
      little-endian ELF32가 아니거나 MRAM 범위에 적재 segment·할당 section이 있으면 ValueError,
      C_TYPE_BYTES에 없는 원소 type이면 KeyError
```

```c
#define PIM_BODY(name) pim_body0_##name
/* body 0: struct pim_body0_metadata, struct pim_body0_wram,
           extern pim_body0_w0[], pim_body0_w1[], …, pim_body0_run(const metadata*) */
#undef PIM_BODY
#define PIM_BODY(name) pim_body1_##name
/* body 1 */
#undef PIM_BODY

union pim_wram { struct pim_body0_wram b0; struct pim_body1_wram b1; };
__dma_aligned union pim_wram pim_wram_arena;
_Static_assert(__builtin_offsetof(struct pim_body0_wram, w1) == 8192, "pim_body0_w1");   /* 버퍼마다 */
union pim_metadata { struct pim_body0_metadata b0; struct pim_body1_metadata b1; };
__host union pim_metadata _pim_metadata;
__host uint32_t _pim_model_active = 1;

int main() {
  if (!_pim_model_active) return 0;
  switch (_pim_metadata.b0.pim_kind) {
  case 0: return pim_body0_run(&_pim_metadata.b0);
  case 1: return pim_body1_run(&_pim_metadata.b1);
  }
  halt();
}
// link: -Wl,--defsym=pim_body0_w1=pim_wram_arena+8192 … (버퍼마다)
```

| | `upmem-to-device` | `upmem-to-model-device` |
|---|---|---|
| MRAM binding | `__mram_noinit T sym[n]` (주소는 link 때) | `pim_mram_<b>` = metadata 머리 offset (launch 때) |
| WRAM | 전역 배열 | 전역 이름 `PIM_BODY(w<i>)`, 자리는 `struct PIM_BODY(wram)` field (program이 union과 `--defsym`) |
| metadata | `__host struct _pim_metadata_t _pim_metadata` | `struct PIM_BODY(metadata)`, program이 union |
| 진입 | `main` | `PIM_BODY(run)`, program의 `main`이 kind로 고름 |

## 8. Device 계산과 DMA

구현: `PIMToUPMEMPass.cpp` `convertDevice`, `buildDMA`,
[UPMEMToDevice.cpp](../lib/Target/UPMEM/UPMEMToDevice.cpp).

### 8.1 tensor를 WRAM buffer로

**내용**

`pim::collectLocalTiles`로 load 결과와 Linalg outs의 buffer 소유 관계를 구하고, 소유자마다
WRAM buffer 한 벌을 전역 `__dma_aligned` 배열로 만든다. Linalg를 memref 형태로 다시 만들고
값 전달용 tensor iter_arg를 없앤다.

**근거**

- K 반복마다 새 accumulator를 할당하지 않고 같은 WRAM을 갱신한다.
- WRAM은 작아서 스택에 둘 수 없다(`UPMEMToDevice.cpp` 주석).
- 버퍼 순서: `pim::collectLocalTiles`([PIMUtils.cpp](../lib/Dialect/PIM/IR/PIMUtils.cpp))가 device 본문을 pre-order로
  돌며 `pim.load` 결과와 "누산기에 이어 쓰지 않는" Linalg의 outs를 root로 모은다. `convertDevice`가 root 순서로
  `memref.alloc`(WRAM)을 만들고, `DeviceEmitter`가 alloc을 만나는 순서로 `w0, w1, …`를 붙인다. GEMM은 K loop 밖의
  `linalg.fill` outs(C)가 먼저 나오므로 `w0`이 C다.
- 원소 type은 `CEmitter::scalarType`이 아는 i1·i8·i16·i32·i64·index·f32·f64뿐이다. 다른 type이나 동적 shape는
  `WRAM buffer must be static with a scalar element type`으로 진단한다.
- Device 밖의 정수는 `materializeExternals`가 metadata 통로로 넘긴다. int/index가 아닌
  Host 값은 진단한다(`device body uses a host value it cannot rebuild`).

**예시**

11-10 dump(7.1절 kernel, Group tile [32, 64, 64])의 device 코드다.

```c
__dma_aligned int32_t w0[2048];   // C Group tile 32x64 (fill의 outs, K loop 밖이라 먼저)
__dma_aligned int8_t  w1[2048];   // A Group tile 32x64 (K loop 안 첫 pim.load)
__dma_aligned int8_t  w2[4096];   // B Group tile 64x64
                                  // 합 14336 B
```

### 8.2 전역 좌표를 로컬 MRAM 좌표로

**내용**

`pim.device_origin`의 전역 시작값을 0으로 바꾸면 local IV가 DPU 안의 Group 번호가 된다.
`pim.reused_input` access는 `origin - place.start`로 명시적으로 로컬화한다.

**근거**

- singleton IV가 상수로 확정되면 `pim.device_origin` 산술이 사라질 수 있다. 로컬화하지
  않으면 다음 round의 전역 시작이 작은 MRAM slot 안의 offset으로 쓰인다.
- K-dependent access가 남아 있는데 temporal K origin이 없으면 진단한다.

**예시**

```text
Common:  k = k_round_start + k_local      → 전역 K Group 좌표
UPMEM :  k = 0 + k_local                  → slot 안의 K Group 번호
```

### 8.3 tasklet 분할

**내용**

`lanes > 1`(협력 모드)이면 Group 하나를 모든 tasklet이 함께 계산한다. 연산 이름이 아니라 Linalg indexing map으로
operand마다 출력 축 `d0`(Linalg 반복 공간의 첫 차원)이 놓인 buffer 축을 찾고, 그 축을 `길이 / lanes`씩 잘라
tasklet `t`에게 `[t × 길이/lanes, (t+1) × 길이/lanes)`를 준다. `d0`를 쓰지 않는 operand는 WRAM tile 전체를 공유한다.
`lanes = 1`이면 자르지 않고 barrier도 만들지 않는다.

**근거**

- `PIMToUPMEMPass.cpp` `convertDevice`: `cooperative = lanes > 1`이면 device 첫머리에 `upmem.tasklet_id`를 만든다.
  계산 op을 memref 형태로 다시 만들 때 operand마다 indexing map의 결과 중 `d0`인 자리를 찾아
  `outputSliceOf(bufv, dim, at)`로 바꾼다.
- `outputSliceOf`: (buffer, 축)마다 `memref.subview` 하나를 device 첫머리에 만들어 재사용한다. offset은 그 축만
  `tasklet_id × (길이/lanes)`이고 나머지 축은 전체다. 결과 type은 원래 stride를 유지한다(예: 열 slice는 행 stride가
  원래 열 수).
- 받는 계산: `linalg.fill`, `matmul`, `matvec`, `vecmat`, `reduce`, 출력 1개·identity map·all-parallel `generic`.
- 진단:

  | 조건 | 진단 문구 |
  |---|---|
  | 위 목록 밖의 계산 | `UPMEM compute lowering currently supports fill, matmul, matvec, vecmat, reduce, and identity pointwise generic` |
  | generic이 identity map·all-parallel이 아님 | `UPMEM supports only identity-map, all-parallel linalg.generic compute` |
  | indexing map 수 ≠ operand 수 | `linalg indexing map count does not match the operand count` |
  | indexing map이 projected permutation이 아님 | `output-row tasklet partition requires projected-permutation linalg indexing maps` |
  | `d0`가 놓인 operand가 WRAM buffer가 아님 | `expected a WRAM tile buffer operand when splitting by output rows` |
  | 그 축 길이가 lanes로 나누어떨어지지 않음 | `the tile has <축 길이> output rows, which <lanes> cooperating tasklets cannot split evenly; …` (vecmat의 열 축도 같은 문구) |

- `d0`가 몇 번째 축에 있는지는 제한하지 않는다. vecmat 행렬처럼 `d0`가 축 1에 있으면 열 구간으로 자른다.
- barrier: 입력에 WRAM buffer가 있는 계산 앞에 하나, 그 계산이 반복 인자(iter_arg)를 가진 loop 안에 있으면 뒤에 하나
  더 둔다(8.4절).

**예시**

| 계산 | indexing map (`d0` = 출력 축) | 자르는 operand와 축 | 공유 operand |
|---|---|---|---|
| matmul `C[m,n] += A[m,k]·B[k,n]` | A `(d0,d2)`, B `(d2,d1)`, C `(d0,d1)` | A 축 0, C 축 0 (행) | B |
| matvec `y[m] += A[m,k]·x[k]` | A `(d0,d1)`, x `(d1)`, y `(d0)` | A 축 0 (행), y 축 0 | x |
| vecmat `y[n] += x[k]·W[k,n]` | x `(d1)`, W `(d1,d0)`, y `(d0)` | W 축 1 (열 구간), y 축 0 | x |
| fill | 값 `()`, 출력 identity | 출력 축 0 | 값 |
| identity pointwise generic | 모두 identity | 모든 operand 축 0 | 없음 |
| reduce (입력 `[m,k]`, 출력 `[m]`) | 입력 `(d0,d1)`, 출력 `(d0)` | 입력 축 0, 출력 축 0 | 없음 |

```text
matmul (11-10 dump): C [32,64] i32, A [32,64] i8, B [64,64] i8, lanes 16 → 32/16 = 2행
  tasklet t: C[2t : 2t+2, :], A[2t : 2t+2, :], B 전체.  fill도 C slice 128 원소만 0으로 채운다
  C:  int32_t *v13 = w0 + (me()*2 * 64 + 0 * 1);   int8_t *v16 = w1 + (me()*2 * 64 + 0 * 1);

vecmat (11-03 dump, 10.3절): W [256,16] i8, x [256] i8, y [16] i32, lanes 16 → 16/16 = 1열
  tasklet t: W[:, t : t+1] (subview stride [16, 1]), y[t : t+1], x 전체
  C:  _s += (int32_t)W_t[_k * 16 + _n] * (int32_t)x[_k];   (_n < 1, _k < 256)
```

### 8.4 DMA chunk와 barrier

**내용**

`buildDMA`는 Group tile 하나를 연속 MRAM 구간으로 읽고 쓴다. 2048바이트 이하이면서 행 수를
나누어떨어지게 하는 가장 큰 행 묶음을 chunk로 하고, tasklet t가 chunk `t, t+lanes, …`를
옮긴다.

**근거**

- `UPMEMDialect.cpp` `verifyDMASize`: 한 DMA는 8바이트 배수, 2048바이트 이하여야 한다.
  한 행이 이를 어기는 shape를 다른 layout으로 바꾸지 않는다.
- chunk는 WRAM buffer의 축 0(행)으로만 나눈다. vecmat처럼 계산이 열로 나뉘어도 DMA는 행 묶음이다.
- chunk loop는 `for (c = tasklet_id; c < chunk 수; c += lanes)`다. chunk가 하나이면 tasklet 0만 DMA를 수행한다.
  `lanes = 1`이면 `for (c = 0; c < chunk 수; ++c)`다.
- barrier 위치(`convertDevice`, 협력 모드만): 입력이 있는 계산 앞(모든 chunk 도착), 반복 인자를 가진 loop(K loop)
  안 계산 뒤(다음 DMA가 공유 WRAM을 덮기 전 소비 완료), 출력 DMA(`pim.store`/`pim.combine`) 앞(모든 행 계산 완료)과
  뒤(다음 fill이 누산기를 덮기 전 저장 완료).

**예시**

```text
MRAM offset = flatten(origin[d] / tile[d], pitch[d] / tile[d]) × tile_elems
            + chunk × rows_per_chunk × row_elems

for chunk = tid; chunk < nchunks; chunk += lanes:  mram_read(A + off, w1 + chunk*..., bytes)
barrier
matmul(tasklet 행 slice)
barrier                                   // K 반복 안일 때
```

11-10 dump(lanes 16)의 DMA와 barrier 순서다.

| buffer | 한 행 | chunk 행 수 × bytes | chunk 수 | 맡는 tasklet |
|---|---|---|---|---|
| A `[32,64]` i8 | 64 B | 32 × 64 = 2048 B | 1 | 0 |
| B `[64,64]` i8 | 64 B | 32 × 64 = 2048 B | 2 | 0, 1 |
| C `[32,64]` i32 | 256 B | 8 × 256 = 2048 B | 4 | 0 … 3 (`mram_write`) |

```text
for m_local < f4 { for n_local < f5 {
  fill(C slice)
  for k_local < f0 { A DMA; B DMA; barrier; matmul(slice); barrier }
  barrier; C DMA; barrier
}}
```

### 8.5 계산 leaf의 C 코드

**내용**

`upmem-to-device`는 fill, matmul, matvec, vecmat, reduce, identity/all-parallel generic을 C loop로
낸다. 반복 범위는 WRAM buffer의 정적 shape다. 협력 모드의 tasklet은 출력 축 slice를 맡는다.
출력 축이 놓인 buffer 축으로 자르므로 matvec 행렬은 행, vecmat 행렬 `[K, M]`은 열 구간이다.

**근거**

- matmul/matvec의 곱셈은 C `*`를 그대로 쓴다. `__builtin_mul_sl_sl_rrr`로 바꾸면 inline
  assembly 때문에 loop 펼치기와 register 재사용이 막혀 느려진다(`emitMatmul` 주석).
- K가 64 이하이면 `#pragma unroll`을 붙인다. clang은 16을 넘는 K loop를 스스로 펼치지
  않는다.
- 피연산자는 누산기 타입으로 cast해 곱하므로 i8 입력·i32 누산이 그대로 표현된다.
- vecmat 행렬의 행 간격은 subview stride(원래 tile의 열 수)다(`emitVecmat`). tasklet 분할은
  `PIMToUPMEMPass.cpp`의 `outputSliceOf`가 indexing map에서 출력 축(d0)이 놓인 축을 찾아 정한다.
- generic은 [CEmitter.h](../lib/Target/UPMEM/CEmitter.h)가 지원하는 scalar arith만 받는다.
- `main()`은 Host 변수 `_pim_model_active`가 0이면 바로 끝난다. 단일 kernel host는 이 변수를 쓰지 않아
  늘 초기값 1이다. 모델 세션은 phase program의 `main`(7.5절)에서 같은 검사를 쓰고, `upmem_model_launch`가
  launch 전에 job이 없는 DPU에 0을 보낸다.

**예시**

```c
// matmul: tasklet 행 slice 위에서
for (int32_t _m = 0; _m < M; ++_m)
  for (int32_t _n = 0; _n < N; ++_n) {
    int32_t _s = C[_m * N + _n];
#pragma unroll
    for (int32_t _k = 0; _k < K; ++_k)
      _s += (int32_t)A[_m * K + _k] * (int32_t)B[_k * N + _n];
    C[_m * N + _n] = _s;
  }

// matvec
for (int32_t _m = 0; _m < M; ++_m) {
  int32_t _s = y[_m];
  for (int32_t _k = 0; _k < K; ++_k) _s += (int32_t)A[_m * K + _k] * (int32_t)x[_k];
  y[_m] = _s;
}

// vecmat: W [K, N]의 tasklet 열 slice, 행 간격 = 원래 tile 열 수
for (int32_t _n = 0; _n < N; ++_n) {
  int32_t _s = y[_n];
  for (int32_t _k = 0; _k < K; ++_k) _s += (int32_t)W[_k * stride + _n] * (int32_t)x[_k];
  y[_n] = _s;
}
```

## 9. Gather와 partial 결합

**내용**

출력 `allocation_shape`만큼 DPU마다 회수하되 assignment로 pool 위치를 정한다.
`foreach_group`은 pool을 canonical 논리 순서로 돌고 `unstage`가 원본 strided 영역에
복원한다. `pim.combine` 출력은 첫 contribution만 대입하고 나머지는 더한다.

**근거**

- `buildOutput`: 판정값 = `reduction_k round IV + pk`. 0일 때만 대입이다.
- 출력 capacity가 DPU 좌표에 의존하면 진단한다. 모든 DPU가 같은 크기를 돌려줘야 한다.
- 물리 배정이 바뀌어도 논리 결합 순서는 유지된다.

**예시**

```text
pim.store 출력:        C[region(pm,pn)]  = slot(pm,pn,0)
pim.combine(add) 출력: if (k_round + pk == 0) C[region] = slot
                       else                   C[region] += slot
```

## 10. 전체 예시

### 10.1 GEMM

**내용**

INT8 `A[1024,28672] × B[28672,8192] → C` INT32, Block=[64,64,128], Group=[1,1,1],
Tile=[4,4,14], P=[4,32,16](DPU 2048개)을 가정한다. 축별 Execution Tile 수가 P와 같아 round는
1회이고 DPU 하나가 Tile 하나를 맡는다.

**근거**

- 7.3절(Common) round 식, 5절 MRAM 식, 6절 배정 식, 8절 DMA 규칙에 대입한 값이다.

**예시**

```text
              m              n              k
Group 수      1024/64 = 16   8192/64 = 128  28672/128 = 224
Exec Tile 수  16/4 = 4       128/4 = 32     224/14 = 16
round 수      1              1              1
Tile 원소     256            256            1792

DPU(pm,pn,pk): A[256pm:+256, 1792pk:+1792]   448 KiB  shared_over=[n]
               B[1792pk:+1792, 256pn:+256]   448 KiB  shared_over=[m]
               C_partial[256,256] i32        256 KiB  (MRAM 합 1152 KiB)
Host pool: A 4×16=64 slot, B 32×16=512 slot, C 2048 slot
G = [2,4,1] (6.1절 표)
DPU local loop: m 4 × n 4 × k 14 Group
WRAM: A 8 KiB + B 8 KiB + C 16 KiB = 32 KiB  (≤ local_capacity_limit_bytes 기본 46680, pim-verify 검사)
tasklet 16: C·A 4행씩, B 공유
DMA chunk: A 16행×4, B 32행×4, C 8행×8 (각 2048 B)
Host: 같은 (pm,pn)의 pk=0..15 partial 합산
```

### 10.2 GEMV

**내용**

INT8 `A[4096,4096] · x[4096] → y` INT32, Block=[32,1,64], Group=[1,1,1], Tile=[8,1,8],
P=[16,1,8](DPU 128개)을 가정한다.

**근거**

- 커널이 A와 x를 INT32로 넓힌 뒤 곱해도 `PIMFormComputePass.cpp` `formMatvec`가 sign
  extension 앞의 INT8 값으로 `linalg.matvec`를 만든다. 그래서 WRAM의 A·x는 i8이고 누산만 i32다.
- 행렬이 host에 `[M, K]`(축소 축이 연속)로 저장되어 있으므로 matvec다. `[K, M]`(출력 축이 연속)으로 저장된 행렬이면
  같은 함수가 행렬을 host 순서 그대로 두고 `linalg.vecmat`를 만든다(10.3절).
- x만 m을 공유하므로 `gm`이 클수록 비용이 줄고, `gm·gn·gk ≤ 8`에서 `G=[8,1,1]`이다.
- 6.2절 식에 `G=[8,1,1]`, `P=[16,1,8]`을 대입하면 묶음 `j`는 `k = j % 8`,
  `m = (j / 8) × 8 + CI`다.

**예시**

```text
              m              k
Group 수      4096/32 = 128  4096/64 = 64
Exec Tile 수  128/8 = 16     64/8 = 8
round 수      1              1
Tile 원소     256            512

DPU(pm,pk): A[256pm:+256, 512pk:+512]  128 KiB
            x[512pk:+512]              512 B   shared_over=[m]
            y_partial[256] i32         1 KiB
Host pool: A 128 slot, x 8 slot, y 128 slot

member j (rank 0): (m0..7,  k j)   → 8 DPU가 x_pool[j] 공유
member j (rank 1): (m8..15, k j)

DPU local loop: m 8 × k 8 Group
WRAM: A 32×64 = 2 KiB, x 64 B, y 128 B
tasklet 16: A·y 2행씩, x 공유
DMA: A 2048 B chunk 1개(tasklet 0), x 64 B, y 128 B
Host: 같은 pm의 pk=0..7 partial 합산
```

A payload가 x보다 훨씬 크므로 x 공유는 H2D 시간에 미치는 영향이 GEMM의 A/B 공유보다 작다.

### 10.3 GEMV vecmat (11-03 dump)

**내용**

11-03 dump `J46S6DYB…/triton_tem_fused__int_mm_0`(50aae02 뒤)의 실제 값이다. INT8 `x[K] · W[K, M] → y[M]` INT32이고
행렬은 host 순서 `[K, M]`(출력 축이 연속)이라 `linalg.vecmat`다. Config group (2,1,16), tile (1,1,6),
P = (256,1,8)(DPU 2048개), lanes 16이다.

**근거**

- `formMatvec`: 곱 `W[K,M] * broadcast(x[K])`의 `reduce(dim = 0)` 앞에 transpose가 없으면 vecmat다.
- tasklet 분할은 8.3절, C loop는 8.5절 `emitVecmat`이다.
- 6.1절 비용식: x만 m을 공유하므로 `G = [8,1,1]`이다.

**예시**

```text
Group tile        W [256,16] i8 (K 256, 출력 16),  x [256] i8,  y [16] i32
Execution Tile    W slot [1536,16] i8 = 24576 B (K Group 6개),  x slot 1536 B,  y slot 16 × 4 = 64 B
Host pool         W 2048 slot (shared_over 없음) = 48 MiB,  x 8 slot (m 공유) = 12288 B,  y 2048 slot = 128 KiB
metadata          f0 _host_0 (local K Group 수 ≤ 6), f1 _pitch_0_1 = 16, f2 _tiles_m, _pad0[4] → 16 B
round loop        m round → reduction_k round (n 축 없음)
round당 H2D       DPU당 24576 + 1536 + 16 = 26128 B, 합 53510144 B (약 51 MiB)
round당 D2H       2048 × 64 B = 131072 B

WRAM              w0 y int32[16],  w1 W int8[4096],  w2 x int8[256]
tasklet t         W[:, t : t+1] (행 stride 16),  y[t],  x 전체
DMA               W 128행 × 16 B = 2048 B chunk 2개 (tasklet 0, 1),  x 256 B 1개,  y 64 B 1개
C (tasklet 하나)  for (_n = 0; _n < 1; ++_n) { _s = y_t[_n];
                    for (_k = 0; _k < 256; ++_k) _s += (int32_t)W_t[_k * 16 + _n] * (int32_t)x[_k];
                    y_t[_n] = _s; }
```

## 11. 지원 범위와 제약

**내용**

아래 조건을 만족하지 않으면 lowering 또는 번역 단계에서 진단하고, 실행 조건을 어기면 runtime이
abort하거나 Python 예외를 낸다.

**근거**

- `PIMToUPMEMPass.cpp`, `UPMEMDialect.cpp`, `UPMEMToHost.cpp`, `UPMEMToDevice.cpp`의
  진단 문구.
- 실행 조건: `upmem_runtime.c`(`upmem_acquire`, `upmem_runtime_reserve`, `pim_device_open`, `upmem_bind_instances`),
  `upmem_model.c`(`upmem_model_unit_hosts`), `upmem_device.py`(`UPMEMDevice.place`, `kv_rows`), `upmem_artifact.py`.

**예시**

lowering·번역:

| 조건 | 위반 시 |
|---|---|
| `banks_per_unit = cores_per_bank = 1` | 진입 진단 |
| `1 ≤ nr-tasklets ≤ lanes_per_core` | 진입 진단 |
| `allocation_shape` 정적, MRAM 합 ≤ bank 예산 | lowering 진단 |
| 협력 모드: operand마다 출력 축 `d0`가 놓인 WRAM buffer 축 길이 % lanes = 0 (matmul·matvec는 행, vecmat 행렬은 열) | lowering 진단 |
| 협력 모드: indexing map은 projected permutation | lowering 진단 |
| DMA 한 번: 8 B 배수, ≤ 2048 B | UPMEM verifier 진단 |
| 계산: fill/matmul/matvec/vecmat/reduce/identity generic(출력 1개, all-parallel) | lowering·번역 진단 |
| K-only reduce는 lanes = 1 | lowering 진단 |
| combiner는 `add`, `pim.combine`이 있으면 reduction_k round 필요 | lowering 진단 |
| 출력 capacity가 DPU 좌표와 무관 | lowering 진단 |
| WRAM buffer는 정적 shape, 원소는 i1·i8·i16·i32·i64·index·f32·f64 (f16·bf16 없음) | 번역 진단 |
| Host round loop는 값을 나르지 않음 | 번역 진단 |
| 전송 bytes ≤ 대상 MRAM 심볼 bytes | 번역 진단 |
| model 번역: MRAM binding 3개(host 인자에서 stage한 입력 2, gather 출력 1), binding bytes 8 B 배수, device는 출력 binding에만 씀, acquire 수 = partition 곱, metadata 심볼 `_pim_metadata` | 번역 진단 (7.4절 표) |

실행:

| 조건 | 위반 시 |
|---|---|
| 확보한 DPU 수 = partition 곱 (단일 kernel) | `upmem_bind_devices` abort |
| member id < 8, CI id < 8, 중복 없음, 열거 수 = 확보 수 | `upmem_bind_instances` abort |
| session이 열린 동안 단일 kernel 실행(`upmem_acquire`) 안 함 | abort |
| 단일 kernel을 실행해 DPU 집합을 가진 process에서 session을 열지 않음(`pim_device_open`은 `g_have`면 abort) | abort |
| ELF 경로 1023자 이하 | `upmem_runtime_load` abort |
| phase 안 kernel의 tasklet 수가 같음 | `UPMEMDevice.place` `ValueError` |
| weight kernel은 batch 하나(instance 수 ≤ p_b) | `upmem_model_unit_hosts` abort |
| cache kernel들의 (위치 수, DPU 수, unit당 bytes)가 같고 위치 수가 DPU 수로, bytes가 줄 수로 나누어떨어짐 | `UPMEMDevice.kv_rows` `ValueError` |
| phase program ELF에 MRAM 적재 segment·할당 section 없음 | `_check_device_elf` `ValueError` |
