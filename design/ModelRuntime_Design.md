# 모델 단위 PIMSession과 LayerPlan 실행 설계

## 역할과 수명

**내용**
PIMSession은 모델 하나를 소유한다: 장치(Device), phase별 LayerPlan, 메모리 table과 그 region,
layer group 업로드(GroupLoader), key/value cache 대기열, phase state. LayerPlan은 Torch block 하나를
CPU partition과 PIM kernel로 나눈 실행 계획이다. 장치 확보, region, 전송은 모든 target의 native runtime이
같은 이름으로 구현하는 Device ABI([pim_device.h](../pim_backend/backend/pim_device.h))를 Session이 직접 부른다.
Device는 target마다 다른 일(생성 코드 연결·호출, host 배치)만 한다. 장치는 Session 진입(`__enter__`)에서 한 번
확보하고 `close()`에서 한 번 해제한다.

**근거**
- [runtime.py](../pim_backend/backend/runtime.py) `PIMSession`: `device`, `plans`(phase → LayerPlan tuple),
  `memory`(MemoryTable), `chunks`·`regions`, `plans_of_group`, `loader`, `loaded_phase`, `kv_pending`,
  `kernel_times`, `totals`, `kv_table`, 생명주기 `state`(new → compiled → idle → closed).
- [model.py](../pim_backend/torch_backend/model.py) `LayerPlan`: `index`, `phase`, `graph`(분할된 FX),
  `kernels`(`PIMKernel`), `exported_graph`. `PIMKernel`은 compile과 실행에서 session을 부른다
  (`session.compile_invocation`, `session.run_kernel`).
- Device: [upmem_device.py](../pim_backend/backend/upmem_device.py) `UPMEMDevice`,
  [aimx_device.py](../pim_backend/backend/aimx_device.py) `AiMXDevice`. 계약은 `runtime.Device`이고
  `create_device`가 `DEVICES` 표로 고른 뒤 `device.library`에 Device ABI를 선언한다(`device_functions`).
- Session은 중첩할 수 없고 연 thread와 context에서만 쓸 수 있다(`_check_owner`).

**예시**

```text
PIMSession (모델 전체)
   ├ device: Device                 target: 생성 코드 연결·호출, host 배치 (pack, prepare_kv)
   │    └ library                   Device ABI: pim_device_open/close/region/image/push
   ├ memory: MemoryTable            offset 배치 (phase·slot·group·scratch·KV) + host 열
   ├ chunks, regions                table을 자른 region과 unit별 장치 주소 기준
   ├ plans{phase: LayerPlan[...]}
   │    └ PIMKernel                 GEMM 하나 × instance, config, 생성 코드
   ├ loader: GroupLoader            group 진입 → pack → push (background pack)
   ├ loaded_phase                   state가 올라간 phase
   └ kv_pending                     write_kv 대기열 → 실행 전 device.prepare_kv → _push
```

## 준비 과정

**내용**
`compile(phases, kv_inputs=)`는 장치를 확보하기 전에 모든 phase를 준비하고, Session 진입이 장치 확보와
bind를 한다. `prepare(phases, kv_inputs=)`는 이미 열린 Session 안에서 준비와 bind를 함께 한다.
두 경로 모두 `_build`에서 export, config, native 컴파일, 메모리 배치, region 분할을 하며 장치에 접근하지 않는다.

**근거**
- `phases`는 실행 순서의 `{phase: (layers, example_inputs, configure)}`이다. `configure(gemms, spec)`는
  원래 FX GEMM 이름 → `PIMTorchConfig`를 돌려준다.
- `kv_inputs[phase](index, inputs)`는 그 layer 입력 중 host key/value cache를 `{KEY/VALUE: tensor}`로 알려준다.
- `__enter__`는 compile된 Session이면 실제 unit 수가 spec과 다를 때 `ValueError`를 낸다.

**예시**

```text
PIMSession.compile(phases)                       (장치 없음)
  _build
    phase마다, layer마다
      torch.export → analyze_fx_gemms → configure
      build_layer_plan(kv=...)                   freeze, packing, kernel 묶음, split_module
      plan.plan_model                            kernel마다 select_layer_config + Triton compile
        session.compile_invocation               launch를 가로채 device.link → kernel.operands
      plan.compile_cpu                           CPU partition Inductor 컴파일, 출력 → 다음 layer 예제 입력
    plan_memory(resources, requirements)         메모리 table (bytes는 device.alignment로 올림)
    _place                                       kernel.entries, device.place (UPMEM: phase program의 body 번호 kind와
                                                 binding 주소), group 순서 → GroupLoader, _chunks → region 분할
    │
with session:                                    pim_device_open → unit 수 확인 → _bind
    _bind                                        unit·region마다 pim_device_region_create
                                                 → kernel마다 device.bind → 첫 phase 진입 (_load_phase)
    session.write_kv(...)                        대기열
    session.run_model(phase, *inputs)
    │
close                                            loader 정리 → device.free → pim_device_region_destroy
                                                 → pim_device_close
```

`prepare()` 경로는 `release()`로 모델만 해제하고 장치를 유지한 채 다시 `prepare()`할 수 있다
(kernel 측정이 이 경로를 쓴다, [model_compile.py](../pim_backend/torch_backend/model_compile.py) `measure_kernel`).

## LayerPlan: CPU partition과 PIM kernel

**내용**
`build_layer_plan`은 export graph를 정규화하고 weight를 상수로 freeze한 뒤 GEMM packing을 적용한다.
weight GEMM과 `bmm`은 각자 kernel 하나이고, 같은 depth·op·shape·dtype·config·cache 읽기 방식의 독립
activation GEMM은 instance로 묶어 kernel 하나가 된다.
kernel 앞뒤에서 graph를 잘라(`split_module`) CPU partition과 PIM kernel을 번갈아 둔다.

**근거**
- `_freeze_graph`: parameter, buffer와 weight만 읽는 view/copy(`t`, `transpose`, `permute`, `view`,
  `reshape`, `contiguous`, `clone`, `detach`, `_to_copy`)를 graph 상수로 바꾼다.
- `CompileModelCPU`: PIM kernel이 없는 partition은 Inductor(`backend="inductor"`)로 컴파일하고, kernel은
  CPU reference로 계산해 다음 layer의 예제 입력을 만든다.
- weight를 가진 `bmm`은 `PIMKernel.prepare`가 거부한다("resident batched weights require expert placement support").

**예시**

| kernel 종류 | 묶음 | operand 전달 |
|---|---|---|
| weight GEMM | 단독, instance 1 | weight는 kernel이 가짐, 실행 인자는 placeholder |
| activation GEMM | 같은 key의 독립 GEMM → instance | 매 실행 연속 사본 전달 |
| cache GEMM | 같은 cache 종류·operand·전치 여부끼리만 | host cache 자체 전달 (pointer만 쓰임, 장치 영역을 읽음) |
| `bmm` | batch 차원이 instance | instance별 연속 사본 |

## Execution Tile과 batch round

**내용**
같은 프로그램이 Execution Tile을 처리하고, instance(독립 GEMM)는 unit 집합을 나눠 동시에 실행한다.
`p_b`는 instance 병렬성이며 Common IR 축이 아니다.

**근거**
- [execution.py](../pim_backend/torch_backend/execution.py) `select_layer_config`: `P = p_m·p_n·p_k`,
  `p_b = min(instances, ⌊units / P⌋)`, batch round = `⌈instances / p_b⌉`.
- weight kernel은 instance 1개와 M/N/K round 1이어야 한다. cache kernel은 M/N/K round 1과 batch round 1이어야 한다.
- UPMEM은 마지막 batch에서 배정이 없는 DPU를 비활성으로 표시하고, 전송에는 0 buffer를 주어 집합 전체를
  한 번에 보낸다([upmem_model.c](../pim_backend/backend/upmem_model.c) `model_active`, `_pim_model_active`).

**예시**

32개 instance, Execution Tile 하나에 partition `(8,8,1)`(P = 64):

| units | p_b | batch round |
|---:|---:|---:|
| 2048 | 32 | 1 |
| 512 | 8 | 4 |

## 모델 실행

**내용**
`run_model(phase, *inputs, after_layer=None)`은 그 phase의 layer를 순서대로 실행하고 tuple 출력을 다음
layer의 positional 입력으로 넘긴다. phase가 바뀌면 먼저 `_load_phase`가 `device.enter_phase(phase, send)`를 부르고,
target이 host 열을 채운 state 항목을 `send`로 넘기면 Session이 `_push`로 보낸다. layer마다 `enter_layer` → `plan.run_model` 순서이며,
`enter_layer`는 `(phase, group)`이 바뀔 때만 그 group의 weight를 올린다. group 업로드 순서와 background pack은
`GroupLoader`가 맡는다.

**근거**
- phase 영역은 offset 0부터 서로 덮어쓴다. weight는 다음 phase의 첫 group이 덮어쓰고, state(AiMX descriptor
  chain)는 phase 진입 때 다시 만들어 올린다.
  - AiMX `enter_phase`: kernel마다 chain을 region host shadow에 만들고(stub `upload=3`, 장치 접근 없음) 그 state 항목의
    host 열을 채운다. 전송은 Session이 다른 항목과 같은 `_push`로 한다(`send`, `state_bytes`). 전송 뒤 `Unchanged` chain의
    host page를 돌려주므로(stub `upload=4`) host에는 kernel 하나의 chain만 남는다. phase에 다시 들어오면 `upload=3`이 다시 만든다.
  - UPMEM `enter_phase`: MRAM에 state가 없다. 그 phase의 DPU program 하나를 IRAM에 적재한다. phase 안의 kernel은
    모두 이 program의 body이므로 kernel 실행은 program을 적재하지 않는다(아래 "UPMEM phase program").
- `group_order(memory)`: 한 요청이 들어가는 `(phase, group)` 순서.
- `GroupLoader.enter`: 이미 올라간 key면 아무것도 하지 않는다. 아니면 pack 결과(background 결과 또는 즉시
  pack) → push → host 사본 해제 → 다음 key의 pack을 thread로 시작한다. callback은 Session의
  `_pack_group/_push_group/_drop_group`이고, 각각 `device.pack`, `_push`(Device ABI), `device.drop`을 부른다.
- phase의 유일한 group이 region 여러 개에 걸치면(AiMX 큰 모델) `_pack_group`이 pack을 push로 미루고,
  `_push_group`이 region마다 pack → push → 해제한다. host는 그 phase 전체가 아니라 region 하나의 배치만 갖는다.
  region 하나에 들어가는 group(UPMEM은 region이 MRAM 전체라 늘 그렇다)은 전체를 pack하므로, 다음 phase의
  group도 앞 phase가 실행되는 동안 background에서 pack된다.
- `compile(..., prefetch=False)`(`compile_model(prefetch=False)`, 실험 스크립트 `--no-prefetch`)는 background
  pack을 끈다. 모든 group을 들어갈 때 pack하므로 pack 시간이 요청 경로에 더해진다(`pack_wall_ms`). 켜면
  host가 group 두 개(실행 중인 group과 다음 group)의 배치를 함께 가질 수 있다.
- pack은 host 메모리만 쓰므로 앞 group 실행과 겹친다. push(장치 전송)는 같은 장치의 PIM 연산과 겹칠 수 없다.

**예시**

```text
order = [(prefill, 0), (prefill, 1), ..., (decode, 0), ...]

run_model(phase)
  phase != loaded_phase    → _load_phase: device.enter_phase(phase, send) (kernel마다 state 생성 → _push → host 해제)
  layer마다 enter(key)
    key == loaded          → 업로드 없음
    else                   → pack(대개 background에서 끝남) → push → release
                             다음 key pack 시작 (thread "pim-pack-<phase>-group<g>")
마지막 phase의 마지막 group 다음 → 그 phase의 첫 group (decode step 반복)
```

| 경우 | 업로드 |
|---|---|
| phase 하나, groups = 1 | 첫 요청에서 한 번, 이후 없음 |
| groups > 1 | phase를 실행할 때마다 모든 group 재업로드 |
| 여러 phase | phase가 바뀔 때 그 phase의 state, 다음 phase의 첫 group이 앞 phase 영역을 덮어씀 |

UPMEM kernel의 host pool(입력 배치, 출력 회수)은 `run`이 잡고 실행 직후 놓는다.
`weight_pushes`는 weight 항목이 있는 group 업로드 수다.

## UPMEM phase program

**내용**
UPMEM은 phase마다 DPU program 하나를 둔다. kernel의 DPU 코드(`--upmem-to-model-device`)는 `main`이 아니라
body 하나이고, MRAM binding을 symbol이 아니라 metadata 머리의 주소로 읽는다. 그래서 program은 주소 없이
link되고, config가 같은 kernel은 layer가 달라도 body 하나를 함께 쓴다. 생성 host는 launch마다 metadata 머리에
kernel의 body 번호(`kind`)와 binding 주소를 쓴다.

**근거**
- `UPMEMDevice.link`: `kernel.device_source` = body 원본. `place`: phase의 body 목록에서 같은 원본을 찾아 `kernel.kind`를
  정하고(없으면 추가), `kernel.addresses = MRAM_BASE + entry.offset`(binding 순서). phase 안의 tasklet 수가 다르면 `ValueError`.
- 처음 `enter_phase`가 모든 phase의 program을 build한다(`upmem_artifact._build_phase_program`). body의 WRAM 버퍼와
  metadata는 각각 union 하나로 겹치므로 program의 WRAM은 body들의 합이 아니라 가장 큰 body의 크기다.
- metadata 머리 16 B: `uint32_t pim_kind; uint32_t pim_address[3];`(`MetadataLayout`, header). `pim_address`는 MRAM 안
  offset(`entry.offset` = 주소 − `0x08000000`)이다. ELF의 MRAM symbol은 `0x08000000`부터 놓이지만(UPMEM `dpu.lds`),
  linker는 DPU 코드의 MRAM 참조를 이 기준을 뺀 값으로 고친다(예: symbol `0x08006000` → 코드의 `move r0, 24576`).
- program에 없는 kind면 `halt()`로 DPU fault가 나고 launch가 실패한다.
- `program_loads`, `program_load_ms`는 phase 진입 때만 는다.

**예시**

```text
phase "decode" program (phase.elf)
  pim_body0_*  QKV   (layer 0..31이 같은 body, kind 0)
  pim_body1_*  O     (kind 1)
  pim_body2_*  QK^T  (kind 2) …
  union pim_wram      { b0; b1; b2; … }   ← WRAM = max(body)
  __host union pim_metadata _pim_metadata { b0; b1; … }
  main: switch (_pim_metadata.b0.pim_kind) → pim_body<k>_run(&arena.b<k>, &_pim_metadata.b<k>)

launch (생성 host)
  _args[job] = { pim_kind = kind, pim_address = entry.offset ×3, f0, f1, … }
  → upmem_model_metadata(_pim_metadata) → _pim_model_active → dpu_launch
```

## 메모리 table과 region

**내용**
무엇을 어디에 둘지는 target 중립인 `plan_memory`([residency.py](../pim_backend/backend/residency.py))가 정한다.
Session은 kernel operand별 종류(weight, state, input, output, key, value)와 bytes를 device의
`alignment`로 올려 넘긴다. table은 `_chunks`가 `region_limit` 이하의 region으로 자르고, open 때 unit마다
`pim_device_region_create`가 그 장치 주소 기준을 정한다. 상세 배치 규칙은 [TorchIntegration.md](TorchIntegration.md) §3이다.

**근거**
- `PIMSession.requirements(plans)`: `KernelRequirement(layer, kernel, operands)`. kernel.operands는 `device.link`가
  생성 코드의 operand 표에서 채운다(`runtime.kernel_operands`, AddingTarget.md §7 Kernel ABI).
- 모든 unit이 같은 배치이므로 offset table 하나가 모든 unit에 쓰인다. 장치 주소 = region 기준 + (offset − region 시작).
- region은 어느 phase의 buffer나 cache 항목도 가르지 않는 경계에서만 끝난다. phase 영역과 cache는 따로
  자르며, cache를 쓰기 전 phase가 cache 범위까지 쓰면 하나로 이어 자른다.

**예시**

```text
offset 0                                              kv_base                capacity
│ phase 영역 (phase마다 offset 0부터, 서로 덮어씀)     │ key/value cache 영역        │
│ slot weight들 │ slot state들 │ cache kernel state │ input │ output │ … │ L1 V │ L1 K │ L0 V │ L0 K │
```

| target | alignment | region_limit | state | region |
|---|---|---|---|---|
| UPMEM | 8 B | MRAM 용량 | 0 (program은 IRAM) | `MRAM_BASE + start`, 할당 없음. kernel은 binding 주소를 metadata 머리로 받는다 |
| AiMX | 256 KiB | 1023 × 2 MiB | descriptor chain(state 1), PMM(state 2) | FPGA마다 `pim_malloc`, host shadow 포함 |

## 전송: memory table의 host 열과 Device ABI

**내용**
장치로 가는 전송은 모두 memory table 항목을 단위로 한다. memory table에는 compile 때 정한 열(종류, phase,
slot, group, offset, bytes) 외에 host 열(`MemoryTable.hosts`)이 있다. 항목마다 unit별 host 주소(int64 tensor
`[units]`, 0이면 그 unit은 항목을 쓰지 않음)를 담는다. 같은 bytes를 받는 unit들은 같은 주소를 가리키므로
host에는 한 벌만 있다. Session은 항목(또는 그 일부)의 목록을 `_push`로 보내고, native `pim_device_push`가
unit마다 `hosts[unit] + start`에서 읽어 보낸다.

**근거**
- host 열을 채우는 곳:
  - weight: `device.pack`이 채우고, 전송 뒤 `_drop_piece`가 지운다(`keep_packed`면 group을 놓을 때까지 유지).
    AiMX의 `shared_over` 입력(여러 FPGA가 같은 bytes를 받는 operand)은 stub이 공유 pool에 한 벌만 두고, 그 FPGA들의
    host 열이 같은 pool block을 가리킨다. 나머지는 FPGA별 image다.
  - weight 행의 bytes는 table 항목(alignment로 올린 값)이 아니라 operand의 실제 bytes다(`operand_bytes`). 공유 pool
    block은 operand bytes만큼만 있기 때문이다.
  - state: AiMX `enter_phase`가 chain을 region host shadow에 만든 뒤 채운다(state 1인 operand만). 전송 뒤에는
    다음 `enter_phase`가 다시 만들기 전까지 이 열로 보내지 않는다.
  - key/value cache: AiMX는 bind 때 region host shadow로, UPMEM은 첫 쓰기 때 cache 줄마다 host cache 주소로
    채우고(아래 "Key/value cache") host cache가 바뀔 때까지 유지한다.
- KV 항목: 두 target 모두 layer마다 cache 영역 `("kv", layer, KEY/VALUE)`이 있고, kernel의 KEY/VALUE operand
  항목은 그 offset을 가리킨다. AiMX는 영역 항목이, UPMEM은 영역을 위치 줄로 나눈 `("kv_row", layer,
  KEY/VALUE, 줄)` 항목이 host 열을 갖는다.
- `pim_device_push`:
  - UPMEM: MRAM에서 이어지는 행을 SG 전송 하나(`dpu_push_sg_xfer_symbol`, DPU당 block 1024개까지)로 보낸다.
    host 주소가 0인 DPU에는 0 block을 보낸다(집합 전체를 한 번에 보내기 위해).
  - AiMX: FPGA마다 thread 하나가 그 unit의 행을 region별로 보내고, 장치와 host에서 모두 이어지는 행은 copy 하나로 묶는다.
    host 주소가 0인 FPGA에는 보내지 않는다.
- 보낸 bytes는 Session 통계 `weight_bytes`, `kv_bytes`에 더한다. UPMEM은 DPU 수 × 구간, AiMX는 실제 copy bytes다.

**예시**

```text
memory table                                                    host 열 (unit별 주소)
offset     bytes    kind    phase    layer  kernel              unit 0        unit 1    …   unit 2047
0          393216   WEIGHT  prefill  0      QKV                 qkv_pool+t0   +t1           +t127    (16 unit씩 공유)
393216     65536    WEIGHT  prefill  0      O                   o_pool+t0     +t1           +t255
…
61997056   14336    KEY     -        0      -                   kv+0·917504   kv+1·917504   …

_push([(항목, start, bytes), …]) → pim_device_push(rows) → unit u: hosts[u] + start → 장치 offset + start
```

| Device ABI 함수 | UPMEM | AiMX |
|---|---|---|
| `pim_device_open(first, units)` | `dpu_alloc` (first = 0) | FPGA first .. first + units − 1 |
| `pim_device_close` | `dpu_free` | 범위만 놓음 (FPGA는 프로세스 끝까지 열림) |
| `pim_device_region_create/destroy` | `MRAM_BASE + start`, 할당 없음 | `pim_malloc` + host shadow |
| `pim_device_image_create/destroy` | 익명 mmap | 익명 mmap + huge page |
| `pim_device_push(rows)` | SG 전송 | FPGA별 thread DMA |

## Key/value cache

**내용**
cache를 읽는 kernel operand는 장치 cache 영역을 그대로 읽는다. 배치 규칙은 [KV cache 공통 규칙](KVCache_Common.md)이고,
target이 정하는 값은 `device.kv_rows(plans)`(K, V별 줄 bytes), `device.kv_placements(plans)`(layer가 메모리 영역을 공유할 때
layer별 영역과 시작 byte, 아니면 None), `device.kv_flush_positions`(flush 위치 수의 배수만 받을 때 그 값, 아니면 None)다.
`write_kv(layer, kind, cache, start, stop)`는 host cache `[kv_heads, positions, head_dim]`의 위치 범위를 검사해 대기열에
넣는다. cache를 읽는 kernel이 다음에 실행되기 직전에 Session이 대기 범위를 `device.prepare_kv`로 넘긴다. target은 host 열을
준비하고 줄 번호를 돌려주며, Session이 `("kv_row", layer, kind, 줄)` 항목을 offset으로 중복 없이 골라 `_push`로 보낸다.

**근거**
- `PIMSession.write_kv`: `kernel.kv[1] == kind`인 kernel이 없으면 `ValueError`. window와 cache 모양이 B와 맞는지,
  위치 범위를 검사한다. `device.kv_flush_positions`가 있으면 `start`, `stop`이 그 배수가 아닐 때 `ValueError`다.
  나머지 위치는 host에 남고 호출자가 계산한다(tail).
- UPMEM (`plan_memory(kv_row_bytes=…)`, `UPMEMDevice.kv_rows`):
  - head 하나에 DPU `num_units // instances`개(= flush 위치 수)이고, 위치 p는 DPU `p mod 그 수`의 줄 `p ÷ 그 수`다
    (폭 1). QK(matvec over K)와 SV(vecmat over V) 모두 tile이 `[위치, head_dim]` host 순서다.
  - kernel이 보는 행 순서는 DPU 우선이라 DPU 하나의 위치가 Execution Tile 하나, round 1이다.
    `kernel.kv_row_positions`/`kv_position_rows`로 `PIMKernel.forward`가 SV 입력 `p`를 kernel 순서로 놓고 QK 출력을
    위치 순서로 되돌린다.
  - memory table은 layer마다 cache 영역, 그 안을 줄로 나눈 `("kv_row", layer, kind, 줄)` 항목(모든 DPU에서 같은 offset)이다.
    host 열은 DPU마다 그 줄에 놓이는 host cache 줄을 가리킨다(`_kv_hosts`). 복사본이 없다.
  - host cache 주소가 바뀌면(요청마다 새 cache) host 열을 다시 채운다.
- AiMX (`AiMXDevice.prepare_kv`, 줄 = B 행 8 KB): stub pack 모드(`upload=2`)에 `pack_hosts`=FPGA별 region host shadow,
  `kv_lo/kv_hi`=원본 행, `kv_col_lo/kv_col_hi`=원본 열 Group 범위를 준다. stub은 범위 밖을 건너뛴다. 범위로 자를 수 없는
  stage(공유, group layout 없음, 전치)는 `aimx_require`로 거부한다. layer들이 영역을 공유하면 줄의 offset이 같아 한 번만
  보낸다([Silent-PIM 설계](Silent-PIM_Design.md) §8.4).
- Session은 고른 항목을 offset 순서로 보낸다. 맞닿은 항목은 `pim_device_push`가 한 전송으로 묶는다
  (UPMEM prefill: 행렬 하나의 줄 0 ~ 15가 SG 1회).

**예시**

```text
UPMEM (llama2, 2048 DPU, instances 32 → head 하나에 DPU 64개, capacity 2048 → DPU당 줄 32개)
memory table                                   host 열 (DPU별 주소)
("kv_row", l, KEY, j)  K 영역 + j·128 B         DPU d (head h, 장치 p): &K_l[h, j·64 + p, 0]
("kv_row", l, VALUE, j) V 영역 + j·128 B        DPU d (head h, 장치 p): &V_l[h, j·64 + p, 0]

위치 1024 ~ 1087이 모임 (64 step) → 줄 j = 16, 행렬 64개 → 행 64개 → SG 64회
  DPU마다 64 × 128 B = 8 KB, 2048 DPU 합 16 MiB, 0 없음, host 복사 없음
```

| API | 저장소 | 그래프 연결 |
|---|---|---|
| `write_kv` | 장치 cache 영역 (layer마다 KEY, VALUE) | cache operand가 장치 영역을 읽음 (`kv_inputs`) |
| `reserve_kv` / `append_kv` / `kv_view` | Session의 CPU `kv_table` (sequence 축은 끝에서 두 번째) | 없음, 호출자가 직접 사용 |

## Config 선택

**내용**
kernel config는 `select_layer_config`가 실제 unit 수로 고른다.
명시 config가 있으면 그것을, 없으면 autotune cache의 측정 기록 중 제약을 만족하는 것에서
`batch round × total_ms`가 최소인 것을 쓴다. `compile_model`은 phase별로 고른 config를 명시 config로 넘긴다.

**근거**
- 명시 config도 cache 경로도 없으면 `ValueError("model layers require an explicit config or measured autotune records")`.
- 측정 기록은 `target_model(spec).kernel_target(problem)`(AiMX GEMM batch)으로 조회한다.
- 모든 후보가 거부되면 후보별 거부 이유를 모아 `ValueError`를 낸다.

**예시**

```python
def configure(gemms, spec):
    return {gemm.node: PIMTorchConfig(spec=spec, config=configs[gemm.node]) for gemm in gemms}

session = PIMSession(target_spec("upmem", num_units=2048, nr_tasklets=16))
session.compile({"prefill": (layers, example_inputs, configure)})
with session:
    output = session.run_model("prefill", *inputs)
```

## 통계

**내용**
`session.stats()`는 Session 통계(`kv_push_ms`, 전송 bytes, group 업로드, 장치 열고 닫은 수)와 device 통계를 합쳐
돌려준다. `release()`한 모델의
값도 누적된다. `stats(native=False)`는 native 호출 없이 Python 계수만 읽으므로 실행 구간 안에서 써도 시간을
더하지 않는다. `kernel_times[(kernel 이름, (M, N, K))]`는 호출 수, `invoke_ms`, `kv_push_ms`를 같은 이름·shape의
layer끼리 합친다.

**근거**
- `GROUP_LOAD_STATS`: `weight_uploads`, `pack_wall_ms`, `background_pack_ms`, `upload_wall_ms`, `group0_pack_ms`,
  `group0_upload_ms`. `group0_*`는 첫 key의 pack과 push로, 가릴 앞 실행이 없으므로 따로 누적한다.
- device 통계: `UPMEMDevice.stats`, `AiMXDevice.stats`.

**예시**

| 출처 | 통계 |
|---|---|
| Session | `kv_push_ms`, `weight_bytes`, `kv_bytes`, `state_bytes`, `weight_pushes`, `resource_opens`, `resource_closes`, `GROUP_LOAD_STATS` |
| UPMEM | `TransferStats`(`activation_bytes`, `output_bytes`, `metadata_bytes`, `launches`, `activation_hits`; native), `program_loads`·`program_load_ms`(phase 진입), `device_compiles`(phase program build), `invoke_ms` |
| AiMX | `invocations`, `run_wall_ms`, `chain_build_ms`, `concat_ms`, `background_concat_ms`, `pack_wait_ms`, `breakdown`(kernel 이름별 호출 수·wall·native 시간), `live_bytes`(native), `units` |
