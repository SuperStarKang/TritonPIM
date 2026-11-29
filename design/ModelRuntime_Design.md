# 모델 단위 PIMSession과 LayerPlan 실행 설계

## 역할과 수명

**내용**
PIMSession은 모델 하나를 소유한다: 장치(Device), phase별 LayerPlan, 메모리 table과 그 region,
layer group 업로드(GroupLoader), key/value cache 전송 대기열(`kv_pending`), state가 올라간 phase(`loaded_phase`),
pack·업로드 타임라인(`timeline`). LayerPlan은 Torch block 하나를 CPU partition과 PIM kernel로 나눈 실행 계획이다.
장치 확보, region, 전송은 모든 target의 native runtime이 같은 이름으로 구현하는 Device ABI
([pim_device.h](../pim_backend/backend/pim_device.h))를 Session이 직접 부른다. Device는 target마다 다른 일
(생성 코드 연결·호출, host 배치)만 한다. 장치는 Session 진입(`__enter__`)에서 한 번 확보하고 `close()`에서 한 번
해제하며, 그 사이 Session을 연 thread가 프로세스 전역 lock `resident_lock`을 계속 잡고 있다.

**근거**
- [runtime.py](../pim_backend/backend/runtime.py) `PIMSession.__init__`: `device`, `plans`(phase → LayerPlan tuple),
  `memory`(MemoryTable), `chunks`·`regions`, `plans_of_group`, `loader`, `operand_bytes`, `loaded_phase`, `kv_pending`,
  `kernel_times`, `weight_upload`, `timeline`, `totals`, `kv_table`, 생명주기 `state`.
- 생명주기 `state`: `compile` 경로는 new → compiled(`compile`) → idle(`__enter__`) → closed(`close`)다. `prepare` 경로는
  compile 없이 new에서 Session을 열어 idle이 되고, 열린 Session 안에서 `prepare`가 준비와 bind를 함께 한다.
- `__enter__`가 `resident_lock`(`threading.RLock`)을 ExitStack에 넣고 `close`의 정리까지 놓지 않는다. 직접 launch
  (`driver.PIMLauncher.__call__`)도 같은 lock을 잡으므로, Session이 열린 동안 다른 thread의 직접 launch는 기다린다.
- `_check_owner`: context 변수 `current_session`이 이 Session이고 호출 thread가 연 thread일 때만 `run_model`, `write_kv`,
  `prepare`, `release`, `close`, `stats`(닫힌 뒤 제외), `memory_table`을 받는다. 아니면 `RuntimeError`다.
  `compile`은 Session을 열기 전이라 이 검사를 하지 않는다.
- [model.py](../pim_backend/torch_backend/model.py) `LayerPlan`: `index`, `phase`, `graph`(분할된 FX),
  `kernels`(`PIMKernel`), `exported_graph`. `PIMKernel`은 compile과 실행에서 session을 부른다
  (`session.compile_invocation`, `session.run_kernel`).
- Device: [upmem_device.py](../pim_backend/backend/upmem_device.py) `UPMEMDevice`,
  [aimx_device.py](../pim_backend/backend/aimx_device.py) `AiMXDevice`. 계약은 `runtime.Device`이고
  `create_device`가 `DEVICES` 표로 고른 뒤 `device.library`에 Device ABI를 선언한다(`device_functions`).

**예시**

```text
PIMSession (모델 전체)
   ├ device: Device                 target: 생성 코드 연결·호출, host 배치 (pack, prepare_kv)
   │    └ library                   Device ABI: pim_device_open/close/region/image/push
   ├ memory: MemoryTable            offset 배치 (phase·slot·group·scratch·KV) + host 열
   ├ chunks, regions                table을 자른 region과 unit별 장치 주소 기준
   ├ plans{phase: LayerPlan[...]}
   │    └ PIMKernel                 GEMM 하나 × instance, config, 생성 코드
   ├ loader: GroupLoader            group 진입 → pack → push, 다음 group의 background pack
   ├ loaded_phase                   state가 올라간 phase
   ├ kv_pending                     write_kv 대기열 → cache kernel 직전 device.prepare_kv → _push
   └ timeline                       pack·업로드·phase 진입 시각 (record)
```

| thread | 이름 | 하는 일 | 시작과 끝 |
|---|---|---|---|
| 요청 thread | Session을 연 thread | compile 뒤의 모든 공개 호출, 모든 장치 전송(`_push`), kernel 실행 | `__enter__` ~ `close` |
| background pack thread | `pim-pack-<phase>-group<g>` | 실행 순서의 다음 layer group weight를 host에 배치(pack). 장치에 접근하지 않는다 | `GroupLoader.enter` 끝에서 시작, 다음 `enter` 또는 `GroupLoader.close`에서 join. 한 번에 하나 |
| AiMX 전송 thread | 이름 없는 `std::thread` | FPGA 하나의 행 전송 | `pim_device_push` 호출 안에서 FPGA마다 시작하고 join |
| AiMX stub OpenMP thread | 없음 | job(batch slot × device)마다 stage, `pim_exec`, unstage | stub 호출 안 |

## 준비 과정

**내용**
`compile(phases, ...)`는 장치를 확보하기 전에 모든 phase를 준비하고, Session 진입(`__enter__`)이 장치 확보와
bind를 한다. `prepare(phases, kv_inputs=)`는 이미 열린 Session 안에서 준비와 bind를 함께 한다.
두 경로 모두 `_build`에서 export, config 선택, native 컴파일, 메모리 배치, region 분할을 하며 장치에 접근하지 않는다.
kernel config는 장치를 열기 전, compile spec의 unit 수로 고른다(아래 "Config 선택").

**근거**
- `phases`는 실행 순서의 `{phase: (layers, example_inputs, configure)}`이다. `configure(gemms, spec)`는
  원래 FX GEMM 이름 → `PIMTorchConfig`를 돌려준다.
- `kv_inputs[phase](index, inputs)`는 그 layer 입력 중 host key/value cache를 `{KEY/VALUE: tensor}`로 알려준다.
- `compile_model`([model_compile.py](../pim_backend/torch_backend/model_compile.py))이 이 `compile`을 부르는
  보통의 진입점이다. phase별로 고른 config를 명시 config로 넘긴다.

**예시**

```text
PIMSession.compile(phases)                       (장치 없음, 호출 thread)
  _build
    phase마다, layer마다
      torch.export → analyze_fx_gemms → configure
      build_layer_plan(kv=...)                   freeze, packing, kernel 묶음, split_module
      plan.plan_model → PIMKernel.prepare        select_layer_config(compile spec unit 수) + Triton compile
        session.compile_invocation               launch를 가로채 device.link → kernel.operands
      plan.compile_cpu                           CPU partition Inductor 컴파일, 출력 → 다음 layer 예제 입력
    device.kv_rows, device.kv_placements          cache 줄 bytes, layer 공유 영역 (UPMEM: flush 위치 수)
    plan_memory(..., max_slots)                  메모리 table (bytes는 device.alignment로 올림)
    _place                                       kernel.entries, device.place, GroupLoader, _chunks
    │
with session:                                    resident_lock → pim_device_open → unit 수 확인 → _bind
    _bind                                        unit·region마다 pim_device_region_create
                                                 → kernel마다 device.bind → 첫 phase 진입 (_load_phase)
    session.write_kv(...)                        대기열에만 넣음
    session.run_model(phase, *inputs)            phase 진입, group 업로드, 대기열 전송, kernel 실행
    │
close                                            current_session 복원 → loader.close → device.free
                                                 → pim_device_region_destroy → pim_device_close → lock 해제
```

### compile: 장치 없이 준비

**내용**
`compile`은 Device 객체를 만들고(native runtime library 적재만, 장치 확보 없음) `_build`로 모든 phase의 layer를
준비한 뒤 `state`를 compiled로 둔다. 모든 단계는 호출 thread에서 순서대로 실행된다.

**근거**
- `runtime.py` `PIMSession.compile`, `_build`, `requirements`, `_place`, `_chunks`; `create_device`.
- `model.py` `build_layer_plan`, `LayerPlan.plan_model`, `PIMKernel.prepare`, `LayerPlan.compile_cpu`.
- `runtime.py` `CompileInvocation.launch`; [driver.py](../pim_backend/backend/driver.py) `PIMLauncher.__call__`(
  `current_invocation`이 있으면 실행하지 않고 그 invocation에 bundle을 넘긴다).

**예시**

```text
1. 인자 검사                    compile
2. create_device               Device 생성, library 적재, device_functions
3. _build 검사                  stationary False + kv_inputs, 이미 준비된 모델
4. phase p, layer i마다
   4a. torch.export(layer, example_inputs)
   4b. build_layer_plan        freeze → fx_packing → kernel 묶음 → split_module
   4c. plan.plan_model         kernel마다 PIMKernel.prepare
        select_layer_config → torch.compile(PIMInductorBackend) → launch 가로챔
        → CompileInvocation.launch → device.link
   4d. plan.compile_cpu        CPU partition Inductor 컴파일, kernel은 CPU reference
                               → 출력이 layer i+1의 example_inputs
5. device.kv_rows(모든 plan)    cache 줄 bytes (UPMEM: kv_flush_positions, kv_row_positions도 정함)
6. device.kv_placements         layer가 공유하는 cache 영역 (AiMX), UPMEM은 None
7. plan_memory                  MemoryTable
8. _place                       kernel.entries, operand_bytes, device.place, GroupLoader, _chunks
9. state = "compiled"
```

| 단계 | 주체 | 데이터 이동 | 오류 조건 |
|---|---|---|---|
| 1 | `PIMSession.compile` | 없음 | `RuntimeError`: `state`가 new가 아니거나 device가 이미 있음. `ValueError`: `weight_upload`가 "group", "kernel"이 아님, "kernel"인데 `stationary=True` |
| 2 | `create_device` | native runtime .so 적재 (UPMEM `libupmem_runtime.so`, AiMX resident runtime) | `NotImplementedError`: `DEVICES`에 없는 target |
| 3 | `PIMSession._build` | 없음 | `ValueError`: `stationary=False`인데 `kv_inputs`가 있음. `RuntimeError`: `memory`가 이미 있음(`release` 전 두 번째 준비). `ValueError`: layer가 없는 phase |
| 4b | `build_layer_plan` | weight·buffer를 graph 상수로 둠 (`_freeze_graph`) | `ValueError`: example 입력 구조 불일치, configs가 GEMM 이름과 다름, cache 입력이 example leaf 하나가 아님, 묶인 GEMM의 config 불일치, packing된 GEMM이 cache를 읽음 |
| 4c | `PIMKernel.prepare`, `UPMEMDevice.link` / `AiMXDevice.link` | 생성 코드 빌드: UPMEM은 model host `.so`(`--upmem-to-model-host`, g++, source hash로 cache)와 DPU body 원본(`--upmem-to-model-device`, 아직 build 안 함). AiMX는 model stub `.so`(`--aimx-to-model-stub`) | `ValueError`: weight를 가진 `bmm`, config 후보 없음(아래 "Config 선택"), cache operand가 operand 표에 하나가 아님(`kernel_operands`). AiMX `RuntimeError`: stub 인자 수·device 수 불일치 |
| 4d | `LayerPlan.compile_cpu` | CPU에서 example 입력으로 layer 하나 계산 | Inductor 컴파일 오류 |
| 5 | `UPMEMDevice.kv_rows` / `AiMXDevice.kv_rows` | 없음 | `ValueError`: cache kernel들의 (위치 수, 위치 축 unit 수, bytes)가 다름, 줄로 나누어지지 않음(UPMEM). 줄 bytes 불일치(AiMX) |
| 7 | `residency.plan_memory` | 없음 | `ValueError`: 같은 cache 영역을 다른 bytes로 읽음, cache가 unit 용량을 넘음, slot을 공유하는 layer의 operand 배치가 다름, layer 하나가 phase 영역에 안 들어감 |
| 8 | `PIMSession._place`, `UPMEMDevice.place`, `_chunks` | 없음 | `ValueError`: 한 phase 안의 tasklet 수가 다름(UPMEM), region 하나보다 큰 buffer |

device.link가 kernel에 남기는 것:

| target | `link`가 정하는 것 | `place`가 정하는 것 |
|---|---|---|
| UPMEM | `kernel.library`(model host .so), `kernel.function`, `kernel.operands`(Kernel ABI operand 표), `kernel.bindings`(binding 순서의 bytes와 역할), `kernel.device_source`(phase program에 들어갈 body 원본) | `kernel.kind`(phase의 body 목록 번호, 같은 원본이면 같은 번호), `kernel.addresses = MRAM_BASE + entry.offset` |
| AiMX | `kernel.library`(model stub .so), `kernel.library_lock`(.so 경로마다 하나), `kernel.devices`, `kernel.argument_weights`, `kernel.operands`, `kernel.slot_layouts`(operand마다 group layout 7칸), `kernel.kv_slot`, `kernel.state_kinds`(1 host에 만드는 descriptor chain, 2 장치에만 있는 PMM) | 없음 (주소는 region이 생기는 open 때 `bind`가 정한다) |

### compile 선택지

**내용**
`compile(phases, *, kv_inputs, packing, stationary, keep_packed, prefetch, max_slots, even_groups, weight_upload)`의 선택지는
메모리 배치와 weight 업로드 방식을 정한다. `compile_model`이 같은 이름으로 그대로 넘긴다.

**근거**
- `runtime.py` `PIMSession.compile`, `_build`, `_place`, `enter_layer`, `run_kernel`;
  `residency.py` `plan_memory`, `_plan_phase`.

**예시**

| 선택지 | 기본값 | 동작 | 제약 |
|---|---|---|---|
| `kv_inputs` | None | cache window를 읽는 GEMM operand가 장치 cache 영역을 그대로 읽는다 | `stationary=False`와 함께 쓰면 `ValueError` |
| `packing` | True | False면 FX packing 규칙과 instance 묶음을 끈다(cache를 읽는 GEMM의 묶음은 유지) | |
| `stationary` | True | False면 `plan_memory(shared_slot=True)`: phase마다 slot 1개, group 수 = layer 수, layer마다 weight를 다시 올린다. background pack도 꺼진다(`prefetch and not memory.shared_slot`) | `kv_inputs` 금지 |
| `keep_packed` | False | pack한 group의 host 사본을 `close`까지 유지한다. 다시 들어간 group은 push만 한다 | |
| `prefetch` | True | False면 background pack 없이 group에 들어갈 때 요청 thread가 pack한다 | |
| `max_slots` | None | phase마다 slot 수 상한. 값이 layer 수보다 작으면 모든 layer가 들어가도 slot 공유 경로를 타고 slot 수 = min(들어가는 수, `max_slots`) | slot 공유 경로이므로 layer들의 operand 배치가 같아야 한다(`ValueError`) |
| `even_groups` | False | slot 공유 경로에서 slot 수를 그 이하인 layer 수의 약수 중 가장 큰 값으로 낮춘다. group마다 layer 수가 같다. 예: 32 layer에 10개가 들어가면 slot 8, group 4 | 모든 layer가 들어가는 경우(slot = layer 수)는 바꾸지 않는다 |
| `weight_upload` | "group" | "kernel"이면 layer 진입 때 아무것도 올리지 않고, kernel 실행 직전에 그 kernel의 weight만 pack → push → 해제한다 | "kernel"은 `stationary=False`에서만 (아니면 `ValueError`) |

`max_slots` 예: Llama-2 decode layer 32개가 모두 한 unit에 들어가도 `max_slots=8`이면 slot 8개, group 4개
(layer i → slot i mod 8, group i ÷ 8)다. 요청마다 group 4개를 차례로 올린다.

### 열기: `__enter__`

**내용**
`with session:`이 장치를 확보하고 compile한 모델을 그 장치에 bind한다. compile된 Session이면 실제 unit 수가 compile
spec의 unit 수와 같아야 한다. 첫 phase의 진입(`_load_phase`)까지 `__enter__` 안에서 끝난다.

**근거**
- `runtime.py` `PIMSession.__enter__`, `_bind`, `_load_phase`.
- UPMEM: [upmem_runtime.c](../pim_backend/backend/upmem_runtime.c) `pim_device_open`, `upmem_runtime_reserve`,
  `pim_device_region_create`, `upmem_runtime_load`; [upmem_model.c](../pim_backend/backend/upmem_model.c)
  `upmem_model_create`; `upmem_device.py` `UPMEMDevice.bind`, `enter_phase`.
- AiMX: [aimx_resident_runtime.cpp](../pim_backend/backend/aimx_resident_runtime.cpp) `pim_device_open`,
  `pim_device_region_create`, `aimx_model_create`; `aimx_device.py` `AiMXDevice.bind`, `enter_phase`.
- native 쪽 실패는 Python 예외가 아니라 프로세스 종료다: UPMEM `abort()`, `DPU_ASSERT`(`exit(EXIT_FAILURE)`),
  AiMX `aimx_require`(`exit(1)`).

**예시**

```text
시점: session 열기   thread: 요청 thread (이후 owner)
1. state·중첩 검사
2. device가 없으면 create_device              (prepare 경로)
3. resident_lock 획득                          close까지 유지
4. pim_device_open(first_unit, spec unit 수)   resource_opens += 1
5. 정리 callback 등록                          (실패하면 아래 역순으로 되돌림)
6. compiled면 unit 수 비교
7. _bind
   7a. unit u, region r마다 pim_device_region_create → Region(start, bytes, va, pa, host, handle)
   7b. 모든 phase의 kernel마다 device.bind
   7c. _load_phase(첫 phase): device.enter_phase(phase, send) → (AiMX) kernel마다 STATE 항목 send → _push
8. current_session = self
9. thread = 연 thread, spec.num_units = 실제 unit 수, state = "idle"
```

| 단계 | 주체 | 데이터 이동 | 오류 조건 |
|---|---|---|---|
| 1 | `PIMSession.__enter__` | 없음 | `RuntimeError`: `state`가 new·compiled가 아님(다시 열기), 같은 context에 열린 Session이 있음 |
| 4 | C runtime `pim_device_open` | UPMEM: `dpu_alloc(units, "sgXferEnable=true,sgXferMaxBlocksPerDpu=1024")`. AiMX: 처음 한 번 `init_mpim_drv`, FPGA `first` ~ `first + units − 1` 범위만 기록 | UPMEM `abort`: first ≠ 0, units 0, 이미 열림, 직접 launch가 집합을 잡고 있음. AiMX `exit(1)`: 보이는 FPGA 수 부족 |
| 6 | `PIMSession.__enter__` | 없음 | `ValueError`: 확보한 unit 수 ≠ compile spec unit 수 |
| 7a | C runtime `pim_device_region_create` (Session이 unit·region마다 호출) | UPMEM: 할당 없음, `va = pa = MRAM_BASE + start`, host shadow 없음. AiMX: FPGA마다 `pim_malloc(bytes)`, `VA2PA`, 같은 크기의 host shadow `mmap`(쓰지 않은 page는 host memory를 쓰지 않음) | UPMEM `abort`: MRAM 64 MiB 밖. AiMX `exit(1)`: 1023 × 2 MiB 초과, 정렬, 겹침, 할당 실패 |
| 7b | `UPMEMDevice.bind` | `upmem_model_create`: kernel의 body 번호, instance 수, `p_b`, partition, binding 역할·주소·bytes로 native handle을 만들고 `upmem_bind_instances`가 물리 DPU → 논리 DPU 번호를 정한다. `kernel.physical_mapping`에 그 표를 읽어 둔다 | 없음 (native 실패는 `abort`) |
| 7b | `AiMXDevice.bind` | cache kernel이면 `("kv_row", layer, kind, 줄)` 항목의 host 열 = 그 kernel의 FPGA마다 region host shadow 안 그 줄 자리. slot의 첫 layer kernel과 모든 cache kernel이 FPGA(job)마다 `aimx_model_create`(table 주소, bytes, shadow 주소, cache shift). 같은 slot의 다른 layer kernel은 첫 layer의 context를 같이 쓴다 | `ValueError`: job 수 > FPGA 수, cache kernel의 device 수 ≠ 1 또는 batch round ≠ 1, slot을 공유하는 kernel의 (operands, offsets, job 수)가 첫 layer와 다름 |
| 7c | `UPMEMDevice.enter_phase` | 처음 호출이 모든 phase의 DPU program을 build(`_build_phase_program`)하고 첫 phase program을 `dpu_load` | `CalledProcessError`: DPU 컴파일 실패. `ValueError`: program ELF에 MRAM segment가 있음(`_check_device_elf`) |
| 7c | `AiMXDevice.enter_phase` + `PIMSession._push_state` | context를 가진 kernel마다: stub `upload=3`이 descriptor chain을 region host shadow에 만든다(장치 접근 없음). state 1 항목의 host 열을 채우고 `send`로 넘기면 Session이 그 항목 전체 bytes를 FPGA마다 보낸다(`state_bytes`). 이어 stub `upload=4`가 `Unchanged` chain의 host page를 돌려준다. host에는 kernel 하나의 chain만 남는다 | `exit(1)`: stub `aimx_require` |

6, 7 단계에서 예외가 나면 ExitStack이 등록 역순으로 `_free_model` → `pim_device_close` → `resident_lock` 해제를 실행하고
예외를 그대로 낸다. `state`는 바뀌지 않는다.

### prepare와 release

**내용**
`prepare()`는 열린 Session(state idle) 안에서 `_build`와 `_bind`를 차례로 한다. `release()`는 모델만 해제하고 장치를
유지하므로, 다시 `prepare()`할 수 있다. kernel 측정(`model_compile.measure_kernel`)이 이 경로를 쓴다.

**근거**
- `PIMSession.prepare`: `_check_owner` → `_build(phases, kv_inputs, packing=True, stationary=True, keep_packed=False,
  prefetch=True, max_slots=None)` → `_bind`. 이 경로의 `PIMKernel.prepare`는 열린 뒤의 spec, 즉 실제 unit 수로
  config를 고른다.
- `model_compile.py` `_measure_worker`: 측정 프로세스 하나가 `with PIMSession(spec)`으로 장치를 한 번 열고,
  후보마다 `measure_kernel`이 `prepare` → `enter_layer`(업로드 시간) → `run_model` 반복 → `release`한다.

**예시**

```text
with PIMSession(spec) as session:        state new → idle, bind 없음
    session.prepare({"kernel": ...})     _build + _bind (첫 phase 진입 포함)
    session.enter_layer(plan)            weight 업로드
    session.run_model("kernel", ...)
    session.release()                    _free_model, 장치 유지
    session.prepare(...)                 다음 후보
```

### 닫기: release와 close

**내용**
`release()`와 `close()`가 공통으로 `_free_model`을 실행한다. `close()`는 그 앞뒤로 Session의 context 변수를 되돌리고,
장치를 닫고, lock을 놓는다.

**근거**
- `runtime.py` `PIMSession._free_model`, `close`, `_close_device`; `GroupLoader.close`;
  `UPMEMDevice.free`, `AiMXDevice.free`.

**예시**

```text
close() (요청 thread)              ExitStack 역순
1. current_session.reset           context 변수 복원
2. _free_model
   2a. loader.close                background pack이 돌고 있으면 join 후 그 결과를 drop, keep_packed 사본 drop
                                   loader 통계를 Session totals에 더함
   2b. device.free                 UPMEM: native 통계 보관 → upmem_model_close(kernel마다), phase body·program·kv_hosts 비움
                                   AiMX: aimx_model_destroy(context마다), aimx_host_cache_clear
   2c. pim_device_region_destroy   UPMEM: 기록 struct 해제. AiMX: shadow munmap, pim_free
   2d. plans, memory, loader, kv_pending, kernel_times 등 비움 (timeline과 totals는 남음)
3. pim_device_close                UPMEM: dpu_free. AiMX: FPGA 범위 기록만 지움 (FPGA는 프로세스 끝까지 열림, region이 남아 있으면 exit(1))
                                   resource_closes += 1
4. resident_lock 해제
5. state = "closed", kv_table 비움
```

## LayerPlan: CPU partition과 PIM kernel

**내용**
`build_layer_plan`은 export graph를 정규화하고 weight를 상수로 freeze한 뒤 GEMM packing을 적용한다.
weight GEMM과 `bmm`은 각자 kernel 하나이고, 같은 depth·op·shape·dtype·config·cache 읽기 방식의 독립
activation GEMM은 instance로 묶어 kernel 하나가 된다.
kernel 앞뒤에서 graph를 잘라(`split_module`) CPU partition과 PIM kernel을 번갈아 둔다.

**근거**
- `_freeze_graph`: parameter, buffer와 weight만 읽는 view/copy(`t`, `transpose`, `permute`, `view`,
  `reshape`, `contiguous`, `clone`, `detach`, `_to_copy`)를 graph 상수로 바꾼다.
- `CompileModelCPU`: PIM kernel이 없는 partition은 Inductor(`backend="inductor"`)로 컴파일하고, kernel이 있는
  partition은 CPU reference(`_ReferenceLayer`)로 계산해 다음 layer의 예제 입력을 만든다.
- weight를 가진 `bmm`은 `PIMKernel.prepare`가 거부한다("resident batched weights require expert placement support").
- `PIMKernel.forward`: weight operand 자리에는 `(1, 1)` placeholder를, cache operand 자리에는 host cache 자체를
  (pointer만 쓰인다), 나머지는 연속 사본을 넘긴다. UPMEM cache kernel은 SV 입력 `p`를 kernel 행 순서로
  다시 놓고(`kv_row_positions`), QK 출력을 위치 순서로 되돌린다(`kv_position_rows`).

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
`p_b`는 instance 병렬성이며 Common IR 축이 아니다. compile 경로에서 `p_b`와 batch round는 compile spec의 unit 수로
정해지고, open 때 실제 unit 수가 같은지 확인한다(`__enter__`). `prepare` 경로는 열린 뒤의 실제 unit 수를 쓴다.

**근거**
- [execution.py](../pim_backend/torch_backend/execution.py) `select_layer_config`: `P = p_m·p_n·p_k`,
  `p_b = min(instances, ⌊units / P⌋)`, batch round = `⌈instances / p_b⌉`.
- weight kernel은 instance 1개와 M/N/K round 1이어야 한다. cache kernel은 M/N/K round 1과 batch round 1이어야 한다.
- UPMEM은 마지막 batch에서 배정이 없는 DPU를 비활성으로 표시하고, 전송에는 0 buffer(`spare`)를 주어 집합 전체를
  한 번에 보낸다([upmem_model.c](../pim_backend/backend/upmem_model.c) `model_active`, `upmem_model_launch`의
  `_pim_model_active`).
- 생성 host 코드의 batch round loop: UPMEM `for (_model->batch_base = 0; ...; += batch_size)`
  (`lib/Target/UPMEM/UPMEMToHost.cpp`), AiMX stub도 같은 loop다(`lib/Target/AiMX/AiMXToRuntimeStub.cpp`).

**예시**

32개 instance, Execution Tile 하나에 partition `(8,8,1)`(P = 64):

| units | p_b | batch round |
|---:|---:|---:|
| 2048 | 32 | 1 |
| 512 | 8 | 4 |

## 모델 실행

**내용**
`run_model(phase, *inputs, after_layer=None)`은 그 phase의 layer를 순서대로 실행하고 tuple 출력을 다음
layer의 positional 입력으로 넘긴다. 모든 단계는 요청 thread에서 실행되고, 다음 group의 pack만 background pack
thread에서 실행된다. phase가 바뀌면 먼저 `_load_phase`가 그 phase를 준비한다. layer마다 `enter_layer` →
`plan.run_model` 순서이며, `enter_layer`는 `(phase, group)`이 바뀔 때만 그 group의 weight를 올린다.
cache를 읽는 kernel은 실행 직전에 대기열의 cache 위치를 먼저 보낸다.

**근거**
- `runtime.py` `PIMSession.run_model`, `_load_phase`, `enter_layer`, `run_kernel`, `_upload_kernel`;
  `GroupLoader.enter`; `model.py` `LayerPlan.run_model`, `PIMKernel.forward`.
- phase 영역은 offset 0부터 서로 덮어쓴다. weight는 다음 phase의 첫 group이 덮어쓰고, state(AiMX descriptor
  chain)는 phase 진입 때 다시 만들어 보낸다.
- `group_order(memory)`: 한 요청이 들어가는 `(phase, group)` 순서. 마지막 phase의 마지막 group 다음은 그 phase의
  첫 group이다(`GroupLoader.repeat_from`, decode step 반복).

**예시**

```text
시점: 요청   thread: 요청 thread   주체: PIMSession
run_model(phase, *inputs)
 1. _check_owner, phase 준비 확인
 2. phase != loaded_phase → _load_phase(phase)
      device.enter_phase(phase, send)                 UPMEM: program 적재
                                                      AiMX: kernel마다 chain을 shadow에 → send → _push → host page 반환
 3. layer마다
    3a. enter_layer(plan)
          weight_upload "group": GroupLoader.enter((phase, group))
          weight_upload "kernel": 없음
    3b. plan.run_model(*inputs)                       split graph를 순서대로
          CPU partition                               Inductor 컴파일 결과 실행
          PIMKernel.forward → session.run_kernel
            ① kernel이 cache를 읽고 kv_pending이 있으면: 모든 layer의 대기 위치 → prepare_kv → kv_row 항목 _push
            ② weight_upload "kernel"이면 _upload_kernel(kernel)
            ③ device.run(kernel, matrices, output)
    3c. after_layer(index, outputs)                   호출자 callback (예: prefill cache를 write_kv)
 4. 마지막 layer의 출력 반환
```

| 단계 | 주체 | 데이터 이동 | 오류 조건 |
|---|---|---|---|
| 1 | `PIMSession.run_model` | 없음 | `RuntimeError`: owner가 아님, 준비되지 않은 phase |
| 2 | `_load_phase` | UPMEM: phase program을 IRAM에 적재(`dpu_load`, 같은 경로면 생략). AiMX: kernel마다 chain 항목을 shadow에서 FPGA로 보낸 뒤 host page 반환 | native 실패는 프로세스 종료 |
| 3a | `GroupLoader.enter` | 아래 "layer group 진입" | |
| 3b ① | `PIMSession.run_kernel`, `device.prepare_kv` | 아래 "Key/value cache" | `ValueError`(UPMEM `_kv_hosts`, AiMX `prepare_kv`) |
| 3b ② | `PIMSession._upload_kernel` | 아래 "kernel 단위 업로드" | |
| 3b ③ | `device.run` | 아래 "kernel 실행" | native 실패는 프로세스 종료 |

### phase 진입

**내용**
phase 영역이 겹치므로 phase가 바뀔 때마다 target이 그 phase를 준비한다. state 항목이 있는 target(AiMX)은
kernel마다 host 열을 채운 STATE 항목을 `send`로 넘기고, Session이 그 항목을 보낸다. 첫 phase는 open 때 `_bind`가 들어간다.

**근거**
- `PIMSession._load_phase`: `device.enter_phase(phase, self._push_state)`를 부르고 `record("program_load", ...)`로
  그 구간을 타임라인에 남긴다. AiMX에서는 이 구간에 chain 생성, 전송, host page 반환이 모두 들어간다.
- `PIMSession._push_state(entries)`: 받은 항목을 받은 순서대로 `(entry, 0, entry.bytes)`로 `_push`한다(`state_bytes`).
- UPMEM `enter_phase`: MRAM에 state가 없다(operand 표의 state 열이 모두 0). 그 phase의 DPU program 하나를 IRAM에
  적재한다. phase 안의 kernel은 모두 이 program의 body이므로 kernel 실행은 program을 적재하지 않는다(아래
  "UPMEM phase program"). program ELF에는 MRAM segment가 없으므로(`_check_device_elf`) 적재가 MRAM의 weight와
  cache를 덮어쓰지 않는다.
- AiMX `enter_phase`: `phase_kernels[phase]`(context를 가진 kernel: slot의 첫 layer kernel과 모든 cache kernel)마다
  `library_lock` 안에서 stub `upload=3`을 부른다. stub은 chain을 region host shadow에 만들기만 하고 올리지 않는다.
  chain 재사용 분류가 Unchanged인 construction도 `ready`와 관계없이 다시 만든다(앞선 `upload=4`가 page를 돌려주었기
  때문). Addresses는 `ready`이면 남아 있는 record의 주소만 고친다. 이어 state 1(chain) 항목의 host 열을 그 kernel의
  FPGA마다 shadow 주소로 채우고(`chain_build_ms`), `send(chains)`로 Session이 보내게 한 뒤, stub `upload=4`가
  Unchanged chain의 host page를 `madvise(MADV_DONTNEED)`로 돌려준다. kernel마다 이 순서이므로 host에는 kernel 하나의
  chain만 남는다(2 FPGA prefill에서 chain만 약 12 GB라 host 30 GB를 넘던 문제, 52e5802).

**예시**

| target | `enter_phase`가 하는 일 | Session `_push_state` |
|---|---|---|
| UPMEM | 첫 호출: 모든 phase program build. 매번: `upmem_runtime_load(program)` (같은 경로면 0 반환, `program_loads`는 실제 적재 수). `send`는 부르지 않음 | 없음 |
| AiMX | owner kernel마다 stub `upload=3` (chain → shadow), state 1 항목 host 열, `send`, stub `upload=4` (host page 반환) | kernel마다 chain 항목 전체 bytes, FPGA마다 `aimx_copy_to_pim` |

### layer group 진입 (`GroupLoader.enter`)

**내용**
layer group은 한 번에 함께 올라가는 layer들이다. 예: decode layer 32개에 slot 8개면 group 4개이고 group g는
layer 8g ~ 8g+7이다. `enter(key)`는 그 group의 weight를 host에 배치(pack)하고 장치로 보낸(push) 뒤 host 사본을
해제하고, 실행 순서의 다음 group을 background thread에서 pack하기 시작한다. 그래서 group 하나의 layer들이
실행되는 동안 host는 다음 group 하나의 배치만 갖는다(`keep_packed`가 보관한 group 제외).

**근거**
- `GroupLoader.enter`: callback은 Session의 `_pack_group`, `_push_group`, `_drop_group`, `record`이다.
- `_pack_group`: group의 WEIGHT 항목 범위 `[첫 offset, 마지막 끝)`를 `device.pack(key, start, stop)`으로 배치한다.
  phase의 group이 하나뿐이고(`groups == 1`) 그 범위가 region 하나에 들어가지 않으면 `(key, None)`을 돌려주고
  pack을 push로 미룬다. weight 항목이 없으면 `(key, [])`.
- `_push_group`: `(key, None)`이면 region마다 `device.pack` → `_push_piece` → `_drop_piece`(region 하나 분량만 host에
  있음). 아니면 조각마다 `_push_piece`. weight를 보냈으면 `weight_pushes += 1`.
- `_push_piece`: 범위 안 WEIGHT 항목을 `(entry, 0, operand_bytes[entry])`로 `_push`한다(항목 bytes가 아니라 operand의
  실제 bytes, `weight_bytes`).
- `_drop_piece`: `device.drop` 후 그 항목들의 host 열을 지운다.
- UPMEM `pack`: group의 kernel마다 `upmem_model_pools_acquire` → `upmem_model_arguments(..., PACK)` + 생성 host 호출
  (weight를 host pool에 tile 배치만, DPU 접근 없음) → `upmem_model_unit_hosts`로 DPU별 pool block 주소를 host 열에 둔다.
  같은 tile을 받는 DPU들은 같은 block을 가리킨다. `drop`: `upmem_model_pools_release`.
- AiMX `pack`: weight를 가진 FPGA마다 `pim_device_image_create(stop − start)`(익명 mmap + huge page) → kernel마다
  `library_lock` 안에서 stub `upload=2`(image 안 table offset − start 자리에 조립, `shared_over` 입력은 공유 pool 한 벌)
  → host 열 = 공유 pool block 또는 `image + offset − start` → `aimx_host_cache_clear_thread`. `drop`: image munmap,
  공유 pool `aimx_host_free`.

**예시**

```text
시점: layer group 진입   주체: GroupLoader (요청 thread) + background pack thread
enter(key)
 1. key == loaded                       → 반환 (업로드 없음)
 2. packed = kept.get(key)              keep_packed가 보관한 group이면 pack 생략
 3. prefetch가 진행 중이면 join          요청 thread가 background pack 끝을 기다림 (waited_background)
      prefetch한 key ≠ key              → 그 결과 release, packed 없음
 4. packed 없음                         → pack(key) 요청 thread에서 즉시
 5. push(packed)                        _push_group → _push → pim_device_push
 6. record pack_main [시작, pack 끝], upload [pack 끝, push 끝]
 7. keep_packed → kept[key] = packed / 아니면 release(packed): host 사본 해제
 8. loaded = key, 통계 (첫 key면 group0_*도)
 9. prefetch 켜짐: following = order의 다음 key, 끝이면 repeat_from (key가 repeat_from이면 없음)
      following이 kept에 없으면 thread "pim-pack-<phase>-group<g>" 시작: pack(following), record pack_background
```

```text
decode group 4개 (layer 8개씩), prefetch 켜짐, keep_packed 꺼짐
요청 thread    │enter g0: join → push g0 → release g0│ layer 0~7 실행 ............│enter g1: join → push g1 → release│ layer 8~15 …
background     │                                    │ pack g1 ──────┤           │                                  │ pack g2 ──┤
host 배치       │ g0                                 │ g1 (pack 중)               │ g1                               │ g2 (pack 중)
```

| 경우 | 업로드 |
|---|---|
| phase 하나, groups = 1 | 첫 요청의 첫 layer에서 한 번, 이후 `enter`는 `loaded`라 없음 |
| groups > 1 | phase를 실행할 때마다 모든 group 재업로드 (pack은 background, push는 요청 thread) |
| 여러 phase | phase가 바뀔 때 그 phase의 state, 다음 phase의 첫 group이 앞 phase 영역을 덮어씀. 앞 phase의 마지막 group이 실행되는 동안 다음 phase의 첫 group이 background에서 pack된다 |
| phase의 유일한 group이 region 여러 개에 걸침 (AiMX 큰 모델) | background pack 없음. push 안에서 region마다 pack → push → 해제 |
| `stationary=False` | slot 1개, layer마다 group 하나. layer마다 요청 thread가 pack → push → 해제 (prefetch 꺼짐) |
| `weight_upload="kernel"` | layer 진입 때 없음. kernel마다 실행 직전 업로드 |

### background pack과 실행의 겹침

**내용**
pack은 장치에 접근하지 않으므로 background pack thread가 요청 thread의 kernel 실행과 동시에 돈다. push(장치 전송)는
요청 thread에서만 하므로 PIM 연산과 겹치지 않는다. 다만 AiMX에서는 같은 stub `.so`를 쓰는 kernel의 pack 호출과
실행 호출이 lock으로 직렬화되어, 그 경우 pack이 실행과 겹치지 않는다.

**근거**
- AiMX: `AiMXDevice.link`가 `.so` 경로마다 `threading.Lock` 하나(`library_locks`)를 kernel에 준다. `pack`(`upload=2`),
  `enter_phase`(`upload=3`, `upload=4`), `prepare_kv`(`upload=2`), `run`(`upload=0`)이 모두 그 lock 안에서 stub을 부른다. stub
  함수 자신도 static `std::mutex`로 호출을 직렬화한다(`AiMXToRuntimeStub.cpp`). `run`이 lock을 기다린 시간은
  `pack_wait_ms`로 세고 `run_wall_ms`에 넣지 않는다. lock은 stub 전역(`pim_timing_ms`, `pim_invoke_count`)을 다음
  호출이 지우기 전에 읽기 위한 것이다.
- UPMEM: Python lock이 없다. background PACK 호출과 실행 호출은 서로 다른 kernel handle과 host pool을 쓴다.
  같은 model host `.so`를 여는 kernel들은 시간 전역을 함께 쓰지만, 생성 host가 PACK 호출에서는 시간을 재지
  않는다(`const int _pim_on = !_model->upload_weights`, `UPMEMToHost.cpp`).

**예시**

| target | pack과 실행 | 기다린 시간 |
|---|---|---|
| UPMEM | 항상 동시에 돈다 | 없음 |
| AiMX, 다른 `.so` | 동시에 돈다 | 없음 |
| AiMX, 같은 `.so` | 한쪽이 끝날 때까지 다른 쪽이 기다린다 | `pack_wait_ms` (run이 기다린 시간) |

### kernel 실행 (`device.run`)

**내용**
`run_kernel`이 cache 전송과 kernel 단위 업로드를 마친 뒤 `device.run`을 부른다. target마다 생성 코드 하나를
호출하고 그 안에서 batch round마다 입력 전송, 실행, 출력 회수를 한다.

**근거**
- UPMEM `UPMEMDevice.run`, `_invoke`; `upmem_model.c` `upmem_model_pools_acquire/release`, `upmem_model_transfer`,
  `upmem_model_metadata`, `upmem_model_launch`; `UPMEMToHost.cpp` `emitModelForeachUnit`.
- AiMX `AiMXDevice.run`, `_call`; `AiMXToRuntimeStub.cpp`의 model stub(`upload` 분기, `#pragma omp parallel for`).

**예시**

```text
UPMEM device.run (요청 thread)
 1. upmem_model_pools_acquire           host pool mmap (건드린 page만 memory 사용)
 2. _invoke: instance마다 pointer 인자 → upmem_model_arguments(upload 0) → 생성 host 함수
    batch round마다 (batch_base += p_b)
      job마다: metadata 머리 {pim_kind = kind, pim_address[3] = 주소 − MRAM_BASE}, INPUT binding stage
      upmem_model_transfer(INPUT binding)   DPU 집합 전체에 한 번 (비활성 DPU는 spare buffer)
      upmem_model_metadata                  metadata 머리
      upmem_model_launch                    _pim_model_active 전송 → dpu_launch(동기)
      gather → unstage                      출력 binding을 host pool로, 출력 tensor에 배치 (K 축 분할이면 부분합을 더함)
    (WEIGHT·KV 역할 binding은 실행에서 보내지 않는다)
 3. upmem_model_pools_release           invoke_ms = 1 ~ 2 구간

AiMX device.run (요청 thread)
 1. library_lock 획득 (기다린 시간 → pack_wait_ms)
 2. _call(upload 0) → stub (static mutex)
    batch round마다: OpenMP job(batch slot × device)마다
      construction (chain이 ready면 건너뜀) → activation stage(aimx_copy_to_pim)
      → pim_exec → unstage(장치 → host, 출력 배치)
 3. stub 시간 전역 읽기 → lock 해제     invoke_ms = run_wall_ms
```

### kernel 단위 업로드 (`weight_upload="kernel"`)

**내용**
`weight_upload="kernel"`이면 layer 진입은 아무것도 올리지 않고, `run_kernel`이 kernel마다 실행 직전에
`_upload_kernel`로 그 kernel의 weight만 올린다. weight가 없는 kernel은 건너뛴다.

**근거**
- `PIMSession._upload_kernel`: kernel의 WEIGHT 항목 offset 범위 `[min offset, max(offset + bytes))`만
  `device.pack(key, start, stop)` → `_push_piece` → `_drop_piece`. 같은 layer의 다른 kernel 항목은 그 범위 밖에 있다.
- 통계: Session `totals`의 `pack_wall_ms`, `upload_wall_ms`, `weight_uploads`, `weight_pushes`에 kernel마다 더한다.
  GroupLoader는 쓰이지 않으므로 `group0_*`, `background_pack_ms`는 0이다. 타임라인 `pack_main`(`waited_background=False`),
  `upload`에 `layer`, `kernel` 필드가 붙는다.

**예시**

```text
run_kernel(kernel)   (stationary False이므로 cache 전송은 없다)
  _upload_kernel: pack [min offset, max end) → push → drop     요청 thread, background 없음
  device.run
```

## UPMEM phase program

**내용**
UPMEM은 phase마다 DPU program 하나를 둔다. kernel의 DPU 코드(`--upmem-to-model-device`)는 `main`이 아니라
body 하나이고, MRAM binding을 symbol이 아니라 metadata 머리의 주소로 읽는다. 그래서 program은 주소 없이
link되고, config가 같은 kernel은 layer가 달라도 body 하나를 함께 쓴다. 생성 host는 launch마다 metadata 머리에
kernel의 body 번호(`kind`)와 binding 주소를 쓴다. program은 open 때 첫 `enter_phase`가 모든 phase를 build한다.

**근거**
- `UPMEMDevice.link`: `kernel.device_source` = body 원본. `place`: phase의 body 목록에서 같은 원본을 찾아 `kernel.kind`를
  정하고(없으면 추가), `kernel.addresses = MRAM_BASE + entry.offset`(binding 순서). phase 안의 tasklet 수가 다르면 `ValueError`.
- 처음 `enter_phase`가 모든 phase의 program을 build한다(`upmem_artifact._build_phase_program`). body의 WRAM 버퍼와
  metadata는 각각 union 하나로 겹치므로 program의 WRAM은 body들의 합이 아니라 가장 큰 body의 크기다. body는 버퍼를
  자기 전역 이름(`pim_body<k>_w<i>`)으로 읽고 쓰며, link가 그 이름을 union 안 field 자리에 놓는다(`--defsym`).
  struct 포인터로 읽고 쓰면 compiler가 버퍼끼리 겹칠 수 있다고 보고 MAC loop마다 A를 다시 읽기 때문이다
  (`UPMEMToDevice.cpp` `DeviceEmitter` 주석).
- `upmem_artifact._wram_offsets`: body 원본의 `extern __dma_aligned <type> PIM_BODY(w<i>)[<count>];` 선언을 순서대로
  읽어, field마다 offset을 앞 field 끝(원소 bytes × 개수)을 8 B로 올린 값으로 정한다(`C_TYPE_BYTES`). program 원본은
  field마다 `_Static_assert(__builtin_offsetof(struct pim_body<k>_wram, w<i>) == offset)`을 넣어, `--defsym`이 놓는 자리가
  C struct 배치와 다르면 DPU 컴파일이 실패한다. build cache key는 원본과 tasklet 수의 hash다.
- metadata 머리 16 B: `uint32_t pim_kind; uint32_t pim_address[3];`(`MetadataLayout`, header). `pim_address`는 MRAM 안
  offset(`entry.offset` = 주소 − `0x08000000`)이다. ELF의 MRAM symbol은 `0x08000000`부터 놓이지만(UPMEM `dpu.lds`),
  linker는 DPU 코드의 MRAM 참조를 이 기준을 뺀 값으로 고친다(예: symbol `0x08006000` → 코드의 `move r0, 24576`).
- program에 없는 kind면 `halt()`로 DPU fault가 나고 launch가 실패한다(`DPU_ASSERT`, 프로세스 종료).
- program ELF에 MRAM segment나 MRAM 할당 section이 있으면 `_check_device_elf`가 `ValueError`를 낸다(적재가 MRAM의
  weight·cache를 덮어쓰지 않게).
- `program_loads`는 실제로 `dpu_load`한 수, `program_load_ms`는 `upmem_runtime_load` 호출 시간(같은 경로라 생략한
  호출 포함), `device_compiles`는 cache에 없어 DPU 컴파일한 program 수다.

**예시**

```text
phase "decode" program (phase.elf)
  pim_body0_*  QKV   (layer 0..31이 같은 body, kind 0)
  pim_body1_*  O     (kind 1)
  pim_body2_*  QK^T  (kind 2) …
  union pim_wram      { b0; b1; b2; … }   ← WRAM = max(body)
  _Static_assert(offsetof(struct pim_body<k>_wram, w<i>) == offset)
  __host union pim_metadata _pim_metadata { b0; b1; … }
  pim_body<k>_w<i> = pim_wram_arena + offset   ← link (--defsym)
  main: _pim_model_active가 0이면 반환
        switch (_pim_metadata.b0.pim_kind) → pim_body<k>_run(&_pim_metadata.b<k>)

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
- slot은 layer 하나의 weight와 state를 담는 자리다. 모든 layer가 들어가고 `max_slots`가 layer 수 이상이면 slot 수 =
  layer 수(group 1개)다. 아니면 layer들의 operand 배치가 같아야 하고 slot 수 = ⌊(phase 영역 − 고정 bytes) ÷ layer bytes⌋,
  `max_slots`가 있으면 그 이하, `even_groups`면 그 이하인 layer 수의 약수 중 가장 큰 값, `shared_slot`이면 1이다.
  layer i는 slot i mod slot 수, group i ÷ slot 수에 놓인다
  (`_plan_phase`). cache를 읽는 kernel의 state는 slot에 넣지 않고 layer마다 따로 둔다.
- cache 영역은 capacity에서 아래로 layer 0 K, layer 0 V, layer 1 K … 순서로 놓인다(`plan_memory`). 그래서 주소가
  커지는 순서로는 [layer 31 V][layer 31 K] … [layer 0 V][layer 0 K]다. cache를 처음 읽는 phase보다 앞 phase는
  cache 범위까지 쓸 수 있다.
- region은 어느 phase의 buffer나 cache 항목도 가르지 않는 경계에서만 끝난다. phase 영역과 cache는 따로
  자르며, cache를 쓰기 전 phase가 cache 범위까지 쓰면 하나로 이어 자른다(`_chunks`).

**예시**

```text
offset 0                                              kv_base                          capacity
│ phase 영역 (phase마다 offset 0부터, 서로 덮어씀)     │ key/value cache 영역                     │
│ slot weight들 │ slot state들 │ cache kernel state │ input │ output │ … │ layer 1 V │ layer 1 K │ layer 0 V │ layer 0 K │
```

| target | alignment | region_limit | state | region |
|---|---|---|---|---|
| UPMEM | 8 B | unit 용량 = MRAM 60 MiB (`upmem_target_spec` 기본 `bank_capacity_limit_bytes`) | 0 (program은 IRAM) | `MRAM_BASE + start`, 할당 없음. kernel은 binding 주소를 metadata 머리로 받는다 |
| AiMX | 256 KiB | 1023 × 2 MiB (vendor 할당 하나의 상한, `MAX_REGION_BYTES`) | descriptor chain(state 1), PMM(state 2) | FPGA마다 `pim_malloc`, host shadow 포함 |

## 전송: memory table의 host 열과 Device ABI

**내용**
장치로 가는 전송은 모두 memory table 항목을 단위로 하고, 요청 thread만 보낸다. memory table에는 compile 때 정한
열(종류, phase, slot, group, offset, bytes) 외에 host 열(`MemoryTable.hosts`)이 있다. 항목마다 unit별 host 주소
(int64 tensor `[units]`, 0이면 그 unit은 항목을 쓰지 않음)를 담는다. 같은 bytes를 받는 unit들은 같은 주소를
가리키므로 host에는 한 벌만 있다. Session은 항목(또는 그 일부)의 목록을 `_push`로 보내고, native
`pim_device_push`가 unit마다 `hosts[unit] + start`에서 읽어 보낸다.

**근거**
- host 열을 채우는 곳:
  - weight: `device.pack`이 채우고, 전송 뒤 `_drop_piece`가 지운다(`keep_packed`면 group을 놓을 때까지 유지).
    AiMX의 `shared_over` 입력(여러 FPGA가 같은 bytes를 받는 operand)은 stub이 공유 pool에 한 벌만 두고, 그 FPGA들의
    host 열이 같은 pool block을 가리킨다. 나머지는 FPGA별 image다.
  - weight 행의 bytes는 table 항목(alignment로 올린 값)이 아니라 operand의 실제 bytes다(`operand_bytes`). 공유 pool
    block은 operand bytes만큼만 있기 때문이다.
  - state: AiMX `enter_phase`가 chain을 region host shadow에 만든 뒤 채운다(state 1인 operand만). 전송 뒤에는
    다음 `enter_phase`가 다시 만들기 전까지 이 열로 보내지 않는다(Unchanged chain의 host page는 `upload=4`가 돌려준다).
  - key/value cache: 두 target 모두 `("kv_row", layer, KEY/VALUE, 줄)` 항목이 host 열을 갖는다. AiMX는 open 때
    `bind`가 region host shadow 안 그 줄 자리로, UPMEM은 그 kernel의 첫 `prepare_kv` 때 `_kv_hosts`가 host cache 줄로
    채우고 host cache 주소가 바뀔 때 다시 채운다(아래 "Key/value cache").
- KV 항목: layer마다 cache 영역 `("kv", layer, KEY/VALUE)`이 있고, kernel의 KEY/VALUE operand 항목은 그 offset(+ 공유
  영역 안 shift)을 가리킨다. 영역을 줄로 나눈 `("kv_row", layer, kind, 줄)` 항목이 전송 단위다. Session은 cache
  전송에 `kv_row` 항목만 보낸다.
- `_push`: host 열의 unit 수가 Session unit 수와 다르면 `ValueError`. host 열이 없는 항목이면 `KeyError`.
- `pim_device_push`:
  - UPMEM: MRAM에서 이어지는 행을 SG 전송 하나(`dpu_push_sg_xfer_symbol`, DPU당 block 1024개까지)로 보낸다.
    host 주소가 0인 DPU에는 0 block을 보낸다(집합 전체를 한 번에 보내기 위해).
  - AiMX: 그 unit의 행이 하나라도 있는 FPGA마다 `std::thread` 하나가 행을 차례로 보내고, 장치와 host에서 모두
    이어지는 같은 region 안 행은 `aimx_copy_to_pim` 하나로 묶는다. host 주소가 0인 FPGA에는 보내지 않는다.
- 보낸 bytes는 Session 통계 `weight_bytes`, `kv_bytes`, `state_bytes`에 더한다. UPMEM은 DPU 수 × 이어진 구간(0 block 포함),
  AiMX는 실제 copy bytes다.

**예시** — 형태 예시(weight 행의 offset·bytes는 설명용 값). KV 행은 UPMEM Llama-2, 2048 DPU, capacity 2048:
head당 DPU 2048 ÷ 32 = 64개, DPU당 줄 2048 ÷ 64 = 32개, 줄 128 B, 영역 하나 4096 B, unit 용량 62,914,560 B.

```text
memory table                                                    host 열 (unit별 주소)
offset     bytes    kind    phase    layer  kernel / 줄          unit 0         unit 1    …   unit 2047
0          393216   WEIGHT  prefill  0      QKV                 qkv_pool+t0    +t1           +t127    (16 unit씩 공유)
393216     65536    WEIGHT  prefill  0      O                   o_pool+t0      +t1           +t255
…
62652416   4096     VALUE   -        31     -                   ("kv", 31, VALUE) 영역, kv_base = 62,914,560 − 64 × 4096
…
62906368   4096     VALUE   -        0      -                   ("kv", 0, VALUE) 영역
62910464   4096     KEY     -        0      -                   ("kv", 0, KEY) 영역 (영역 항목은 host 열 없음)
62910464   128      KV_ROW  -        0      KEY 줄 0            unit u: &K_0[head(d), 0 × 64 + d mod 64, 0]
62910592   128      KV_ROW  -        0      KEY 줄 1            unit u: &K_0[head(d), 1 × 64 + d mod 64, 0]
…          (줄 31까지)

d = unit u(물리 DPU)의 논리 DPU 번호 = instance × 64 + head 안 번호 (upmem_bind_instances)
head(d) = (d ÷ 64)번 instance가 읽는 KV head. 쓰지 않는 unit은 0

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
cache를 읽는 kernel operand는 장치 cache 영역을 그대로 읽는다. 배치 규칙은 [KV cache 공통 규칙](KVCache_Common.md)이다.
`write_kv(layer, kind, cache, start, stop)`는 검사 후 위치 범위를 대기열(`kv_pending`)에 넣기만 하고 아무것도
보내지 않는다. 다음에 cache를 읽는 kernel이 실행되기 직전에 Session이 모든 layer의 대기 범위를 `device.prepare_kv`로
넘기고, target이 돌려준 줄 번호의 `("kv_row", layer, kind, 줄)` 항목을 offset으로 중복 없이 골라 `_push`로 보낸다.

**근거**
- target이 compile 때 정하는 값: `device.kv_rows(plans)`(K, V별 줄 bytes), `device.kv_placements(plans)`(layer가 메모리
  영역을 공유할 때 layer별 영역과 시작 byte, 아니면 None), `device.kv_flush_positions`(flush 위치 수의 배수만 받을 때
  그 값, 아니면 None). flush 위치 수는 한 번에 보내는 위치 수다. 예: UPMEM Llama-2, 2048 DPU에서 QK kernel의
  instance 32개(query head 수)가 head마다 DPU 2048 ÷ 32 = 64개를 쓰므로 64다. AiMX는 None이다.
- `PIMSession.write_kv` (시점: 요청, 요청 thread): 모든 phase의 plan 중 `plan.index == layer`이고 `kernel.kv[1] == kind`인
  kernel을 찾는다. 없으면 `ValueError`. kernel마다 window와 cache 모양이 operand `(M, N, K)`와 맞는지, window가 cache
  head 범위 안인지(`ValueError`), `0 ≤ start < stop ≤ 위치 수`인지(`ValueError`), `kv_flush_positions`가 있으면 `start`,
  `stop`이 그 배수인지(`ValueError`) 검사하고 `kv_pending[kernel]`에 `(cache, start, stop)`을 더한다. 호출자는 전송 때까지
  그 위치를 바꾸지 않아야 한다(UPMEM은 전송 순간 host cache에서 직접 읽는다).
- `PIMSession.run_kernel` (시점: kernel 실행, 요청 thread): `kernel.kv`가 있고 `kv_pending`이 비어 있지 않으면, 대기열의
  모든 kernel(다른 layer 포함)과 범위마다 `device.prepare_kv(대기 kernel, cache, start, stop)` → 줄 번호마다 그 layer의
  `kv_row` 항목 → offset을 key로 모음(같은 offset은 한 번) → 대기열 비움 → offset 순서로 `_push`. 걸린 시간은
  `kv_push_ms`(Session 합과 그 kernel 이름·shape의 `kernel_times`)에, bytes는 `kv_bytes`에 더한다.
- UPMEM (`plan_memory(kv_row_bytes=…)`, `UPMEMDevice.kv_rows`, `_kv_hosts`, `prepare_kv`):
  - head 하나에 DPU `p_m`(QK) 또는 `p_k`(SV)개(= flush 위치 수)이고, 위치 p는 head 안 DPU `p mod 그 수`의 줄
    `p ÷ 그 수`다(폭 1). QK(matvec over K)와 SV(vecmat over V) 모두 tile이 `[위치, head_dim]` host 순서다.
  - kernel이 보는 행 순서는 DPU 우선이라 DPU 하나의 위치가 Execution Tile 하나, round 1이다.
    `kernel.kv_row_positions`/`kv_position_rows`로 `PIMKernel.forward`가 SV 입력 `p`를 kernel 순서로 놓고 QK 출력을
    위치 순서로 되돌린다.
  - `prepare_kv`: 그 kernel의 host 열이 없거나 host cache 주소가 바뀌었으면 `_kv_hosts`가 모든 줄 항목의 host 열을 다시
    채운다. 논리 DPU d(= instance × flush 위치 수 + head 안 번호)의 줄 j = host cache `[KV head(instance), j × flush 위치 수
    + d mod flush 위치 수, :]`. 쓰지 않는 DPU는 0. 복사본이 없다. 돌려주는 줄 번호는 `range(start ÷ flush 위치 수,
    stop ÷ flush 위치 수)`다.
  - `_kv_hosts` 오류: host cache가 연속이 아님, instance의 window가 head 하나가 아님, 장치 줄 bytes ≠ head_dim × 원소
    bytes(모두 `ValueError`).
- AiMX (`AiMXDevice.prepare_kv`, 줄 = B 행 8 KB): `library_lock` 안에서 stub pack 모드(`upload=2`)에 `pack_hosts`=FPGA별
  region host shadow, `kv_lo/kv_hi`=원본 행, `kv_col_lo/kv_col_hi`=원본 열 Group 범위를 준다. stub은 범위 밖을 건너뛴다.
  K^T는 위치가 든 Group을 통째로 쓴다. cache operand가 B가 아니거나 전치 stage면 `ValueError`다. 돌려주는 줄 번호는
  stub의 panel 순서(행 Group, 열 Group마다 Group 행 수)의 B 행 번호다. layer들이 영역을 공유하면 줄의 offset이 같아
  한 번만 보낸다([Silent-PIM 설계](Silent-PIM_Design.md) §8.4).
- Session은 고른 항목을 offset 순서로 보낸다. 맞닿은 항목은 `pim_device_push`가 한 전송으로 묶는다.

**예시**

```text
UPMEM Llama-2, 2048 DPU, prompt 1024, capacity 2048, flush 위치 수 64 (예제 llama_generation.py)

prefill layer l 끝 (after_layer)        write_kv(l, KEY, [0, 1024)), write_kv(l, VALUE, [0, 1024))  → 대기열만
… layer 0 ~ 31
run_model("decode") 첫 step
  _load_phase(decode) → layer 0 group 업로드 → layer 0의 첫 cache kernel(QK) 직전
  대기열 64개 (32 layer × K, V) → 영역마다 줄 0 ~ 15 = 항목 1024개, 영역마다 16줄이 이어짐 → SG 64회
  DPU마다 64 × 16 × 128 B = 128 KiB, 2048 DPU 합 256 MiB (kv_bytes)
위치 1087의 decode step이 끝난 뒤 1087 + 1 − 1024 = 64 → 모든 layer write_kv([1024, 1088))  → 대기열만
다음 step layer 0 QK 직전
  영역마다 줄 16 하나 = 항목 64개, 서로 떨어져 있음 → SG 64회
  DPU마다 64 × 128 B = 8 KB, 2048 DPU 합 16 MiB, 0 없음, host 복사 없음
```

| API | 저장소 | 그래프 연결 |
|---|---|---|
| `write_kv` | 장치 cache 영역 (layer마다 KEY, VALUE), 다음 cache kernel 직전에 전송 | cache operand가 장치 영역을 읽음 (`kv_inputs`) |
| `reserve_kv` / `append_kv` / `kv_view` | Session의 CPU `kv_table` (sequence 축은 끝에서 두 번째) | 없음, 호출자가 직접 사용 |

## Config 선택

**내용**
kernel config는 compile 때 `PIMKernel.prepare`가 `select_layer_config`로 고른다. 이 시점에는 장치가 열려 있지 않으므로
compile spec의 unit 수(`compile_model(units=)`)를 쓰고, open 때 실제 unit 수가 같은지 확인한다. 열린 Session 안의
`prepare()` 경로(kernel 측정)만 실제로 확보한 unit 수로 고른다. 명시 config가 있으면 그 하나를 검사하고, 없으면
autotune cache의 측정 기록 중 제약을 만족하는 것에서 `batch round × total_ms`가 최소인 것을 쓴다.
`compile_model`은 항상 phase별로 고른 config를 명시 config로 넘긴다.

**근거**
- `PIMKernel.prepare`: `select_layer_config(problem, spec, torch_config, instance_count, has_weights=..., kv=self.kv)`.
  `spec`은 `_build`에 넘어온 `self.spec`이다(compile 경로: 열기 전, prepare 경로: `__enter__`가 실제 unit 수로 바꾼 뒤).
- 측정 기록과 제약은 `target_model(spec).kernel_target(problem, kv_transposed)`로 조회한다. UPMEM은 spec 그대로,
  AiMX GEMM은 batch를 정한 spec이다(K^T cache operand면 N 대신 Group n으로 정한다).
- 명시 config도 cache 경로도 없으면 `ValueError("model layers require an explicit config or measured autotune records")`.
- cache 경로는 `PIMConfigCache(path, template_version=TORCH_GEMM_TEMPLATE_VERSION).measured_results`로 GEMM 하나의
  template context 기록만 읽는다. `compile_model`이 kernel class마다 저장한 기록(`cache_version(key)` =
  `"<template>|model|<op>|w<mask>|x<instances>[|kv…]"`)은 이 조회에 걸리지 않는다.
- 후보 거부: `ConstraintEngine.check`, weight kernel은 instance 1·M/N/K round 1, cache kernel은 M/N/K round 1·batch round 1과
  `resident_operand_reason`(UPMEM: config가 `resident_operand_config`와 같아야 함). 모두 거부되면 후보별 이유를 모아 `ValueError`.
- `compile_model`: `tune_phase`(class마다 측정) → `select_phase`(class마다 후보 하나, `fastest_only`면 class마다 실행
  시간이 가장 짧은 측정 후보 하나만, `smallest_only`면 weight·state bytes가 가장 작은 후보(같으면 입력·출력 bytes,
  그다음 실행 시간) 하나만 남김. `rule_phases`를 주면 그 phase에만 적용하고 나머지 phase는 모든 후보에서 고른다) → `configure_with`가 `PIMTorchConfig(config=선택, pack=...)`를 돌려준다.
  그래서 `select_layer_config`의 후보는 그 config 하나다.

**예시**

```python
def configure(gemms, spec):
    return {gemm.node: PIMTorchConfig(spec=spec, config=configs[gemm.node]) for gemm in gemms}

session = PIMSession(target_spec("upmem", num_units=2048, nr_tasklets=16))
session.compile({"prefill": (layers, example_inputs, configure)})   # 2048 unit 기준으로 config 확인
with session:                                                        # 실제 unit 수 ≠ 2048이면 ValueError
    output = session.run_model("prefill", *inputs)
```

## 통계

**내용**
`session.stats()`는 device 통계, Session 통계(`totals`), 현재 GroupLoader 통계를 합쳐 돌려준다. `release()`한 모델의
값도 누적된다. `stats(native=False)`는 native 호출 없이 Python 계수만 읽으므로 실행 구간 안에서 써도 시간을
더하지 않는다. `kernel_times[(kernel 이름, (M, N, K))]`는 호출 수, `invoke_ms`, `kv_push_ms`를 같은 이름·shape의
layer끼리 합친다. `session.timeline`은 pack, 업로드, phase 진입 구간을 시각과 함께 남긴다.

**근거**
- `GROUP_LOAD_STATS`: `weight_uploads`, `pack_wall_ms`, `background_pack_ms`, `upload_wall_ms`, `group0_pack_ms`,
  `group0_upload_ms`. GroupLoader가 누적하고 `_free_model`이 Session `totals`로 옮긴다.
  - "group" 업로드: `weight_uploads`는 `enter`가 업로드한 수(weight 항목이 없는 group 포함), `weight_pushes`는 그중 weight를
    실제로 보낸 수다. `pack_wall_ms`는 요청 thread가 pack에 쓴 시간(직접 pack 또는 background pack을 기다린 시간),
    `background_pack_ms`는 background thread의 pack 시간, `upload_wall_ms`는 push 시간이다. `group0_*`는 실행 순서 첫 key의
    pack과 push로, 겹칠 앞 실행이 없으므로 따로 누적한다.
  - "kernel" 업로드: `_upload_kernel`이 kernel마다 `weight_uploads`, `weight_pushes`를 1씩, `pack_wall_ms`, `upload_wall_ms`를
    Session `totals`에 직접 더한다. `background_pack_ms`, `group0_*`는 0이다.
- `PIMSession.record(lane, start_ns, end_ns, **fields)`: `time.perf_counter_ns` 시각으로 `timeline`에 사건 하나를 더한다.
  background thread도 부른다. `_free_model`은 `timeline`을 비우지 않는다. cache 전송과 kernel 실행은 기록하지 않는다.
- device 통계: `UPMEMDevice.stats`, `AiMXDevice.stats`.
- `timeline` 사용처: `examples/upmem/upmem_workloads.py`가 요청 구간과 겹치는 사건을 `timeline.json`에 쓴다.

**예시**

| 출처 | 통계 |
|---|---|
| Session | `kv_push_ms`, `weight_bytes`, `kv_bytes`, `state_bytes`, `weight_pushes`, `resource_opens`, `resource_closes`, `GROUP_LOAD_STATS` |
| UPMEM | `TransferStats`(`activation_bytes`, `output_bytes`, `metadata_bytes`, `launches`, `activation_hits`; native), `program_loads`·`program_load_ms`(phase 진입), `device_compiles`(phase program build), `invoke_ms` |
| AiMX | `invocations`, `run_wall_ms`, `chain_build_ms`, `concat_ms`, `background_concat_ms`, `pack_wait_ms`, `breakdown`(kernel 이름별 호출 수·wall·native 시간), `live_bytes`(native), `units` |

| timeline lane | 기록하는 곳 | 구간 | 필드 |
|---|---|---|---|
| `pack_background` | `GroupLoader._start_prefetch` (background thread) | background pack | `phase`, `group` |
| `pack_main` | `GroupLoader.enter`, `_upload_kernel` | 요청 thread의 pack 또는 background pack 대기 | `phase`, `group`, `waited_background` (kernel 업로드: + `layer`, `kernel`) |
| `upload` | `GroupLoader.enter`, `_upload_kernel` | push | `phase`, `group` (kernel 업로드: + `layer`, `kernel`) |
| `program_load` | `PIMSession._load_phase` | `device.enter_phase` (UPMEM: 첫 호출은 program build 포함, AiMX: kernel마다 chain 생성, 전송, host page 반환) | `phase` |

## 미구현과 알려진 결함

**내용**
코드가 설계 의도와 다르거나 실행으로 확인하지 않은 부분이다. 본문은 코드의 실제 동작을 적었다.

**근거**
- 각 항목의 근거는 표에 적었다.

**예시**

| 항목 | 실제 동작 | 상태 |
|---|---|---|
| AiMX phase 재진입 | `enter_phase`는 매번 stub `upload=3`을 부른다. Unchanged chain은 `ready`와 관계없이 다시 만들어 보낸다. Addresses chain은 `ready`이면 shadow에 남은 record의 주소만 고쳐 보내므로, 다른 phase가 같은 offset의 shadow를 덮어썼다면 덮어쓴 내용이 간다 (`AiMXDevice.enter_phase`, `AiMXToRuntimeStub.cpp` `emitConstruction`) | 미확인: phase 두 개를 쓰는 AiMX 예제가 없다 |
| pack과 실행의 겹침 (AiMX) | `GroupLoader` 설계는 다음 group pack이 앞 group 실행과 겹치는 것이지만, AiMX에서 같은 `.so`를 쓰는 kernel의 pack과 실행은 `library_lock`과 stub mutex로 직렬화된다 (`pack_wait_ms`) | 코드 동작 |
| `select_layer_config`의 cache 경로 | GEMM 하나의 template context 기록만 읽고 `compile_model`의 class 기록은 읽지 않는다. `compile_model`은 늘 명시 config를 넘기므로 그 경로에서는 영향이 없다 | 코드 동작 |
| UPMEM `prepare_kv` 경로 | Session 대기열 → `prepare_kv` → `kv_row` 항목 전송으로 decode를 실행해 token 일치를 확인한 기록이 없다 ([KV cache 공통 규칙](KVCache_Common.md) §10) | 구현됨, 실행 미확인 |
| native 오류 | Device ABI와 생성 코드의 실패는 Python 예외가 아니라 프로세스 종료(`abort`, `exit`)다. Session의 ExitStack 정리는 실행되지 않는다 | 코드 동작 |
