# Silent-PIM (AiMX) Target 설계

Placed PIM Common IR을 Silent-PIM(AiMX) FPGA의 CDMA descriptor chain으로 내리는 계층의
현재 구현과 실행 조건을 정리한다. Common IR의 계약은
[PIM Common IR 설계](PIMCommonIR_Design.md), 모델 session의 상주 정책은
[Model Runtime 설계](ModelRuntime_Design.md)가 다룬다.

| 근거 | 경로 |
| --- | --- |
| 기계 상수·opcode | `~/pim_aimx_sw/pim_sw/src/pim_math_src/pim_math.h` |
| 참조 matmul | `~/pim_aimx_sw/pim_sw/src/pim_math_src/matmul.c` |
| AiMX dialect | `include/triton-shared/Dialect/PIMTarget/AiMX/IR/AiMXDialect.{h,td}`, `AiMXFootprint.h`, `lib/Dialect/PIMTarget/AiMX/IR/AiMXDialect.cpp` |
| lowering | `lib/Conversion/PIMToAiMX/PIMToAiMXPass.cpp`, `DescriptorBuilder.cpp`, `include/triton-shared/Conversion/PIMToAiMX/Passes.td` |
| codegen | `lib/Target/AiMX/AiMXToDescriptors.cpp`, `AiMXToRuntimeStub.cpp`, `DescriptorReuse.h` |
| runtime | `pim_backend/backend/aimx_runtime.h`, `aimx_resident_runtime.cpp`, `pim_device.h` (Device ABI) |
| Python | `pim_backend/backend/{compiler,driver,target}.py`, `aimx_device.py`, 모델 session 공통 `runtime.py`, `residency.py` |
| autotuner | `pim_backend/autotuner/model.py` (`AiMXModel`, `aimx_runtime_allocations`) |
| 예제 | `pim_backend/examples/silent_pim/`, `pim_backend/torch_backend/examples/aimx/` |

PIM Common IR은 이 target을 위해 고치지 않는다. AiMX는 Common이 정한 Block, Block Group,
Execution Tile, device mapping, K 누산 순서, host 전송 순서를 그대로 받고 **물리 저장
형태와 descriptor 열만** 정한다.

---

## 1. 하드웨어

### 1.1 구성 (`backend/target.py`)

| 항목 | 값 |
| --- | --- |
| unit | FPGA 1장 = GDDR6 칩 8개 (칩당 4 GB, 2 channel) |
| channel / bank | 16 channel × 16 bank = 256 bank (`banks_per_unit`) |
| ALU (lane) | bank당 16 → **4096 lane** |
| 물리 용량 | 32 GB (bank 128 MB) |
| 할당 가능 용량 | FPGA당 runtime heap `0x1FEE00000` (8 GB − 18 MB). 넘으면 vendor runtime이 `PIM] OOM`으로 종료 |
| column 접근 | 256 bit = bf16 16개 |
| 데이터 형식 | PIM DRAM 안은 언제나 bfloat16 |

Common profile의 `bank_capacity_limit_bytes`는 `0x1FEE00000 / 256 = 33,480,704`다
(`AIMX_BANK_CAPACITY_BYTES`). 물리 bank 용량(128 MB)은 상수로만 둔다.

### 1.2 기계 상수 (`AiMXDialect.h`)

| 상수 | 값 | 뜻 |
| --- | --- | --- |
| `kNumChannels` / `kNumBanks` / `kALUSize` | 16 / 16 / 16 | channel, channel당 bank, bank당 lane |
| `kTypeSize` | 2 | bf16 |
| `kBurstSize` | 32 B | DRAM burst = bank 하나의 lane 16개 |
| `kRegSize` | 256 원소 | vecA 한 번 적재가 담는 K |
| `kPIMWidth` | 512 B | channel 하나의 operand 폭 |
| `kDeviceWidth` / `kLanes` | 8192 B / 4096 | lane 4096개 × 2 B |
| `kStrideShift` | 33 | pitch를 주소에 `addr \| (pitch << 33)`로 싣는다 |
| `kRecordBytes` / `kGroupBytes` | 32 B / 512 B | descriptor group = record 32 B × 16 |
| `kPMMSize` / `kVACCOffset` / `kPMMAlign` | `0x30000` / `0x10000` / 256 KiB | vACC = PMM + `0x10000` |
| `kMaxRuntimeAllocationBytes` | 1023 × 2 MiB | vendor allocator가 크기를 `int`로 받아 2 GiB에서 overflow |

### 1.3 descriptor

`pim_isa_32_t`는 Xilinx CDMA scatter-gather descriptor다(next, src, dst, len, status).
PIM 동작은 `status`의 flag로 지정하고, memory controller에는 평범한 DMA로 보인다
(**silent**). descriptor 안의 src/dst는 **절대 물리 주소**(`addr | pitch << 33`)이고 device가
주소를 계산하지 않는다. 그래서 chain은 buffer 물리 주소에 묶인다(§7.3, §8).

```text
(src, src_pitch) ──[opcode, batch]──► (dst, dst_pitch),  len byte
```

| bit | flag | 쓰는 곳 |
| --- | --- | --- |
| 1 / 2 / 3 | `a_mask` / `b_mask` / `c_mask` | operand A, B, C (vACC → memory) |
| 4 | `matmul` | MAC |
| 5 / 6 / 7 | `add` / `sub` / `mul` | elementwise |
| 0 | `descr_dst_mask` | elementwise A를 vACC로 |
| 10 / 13 | `bc` / `tp` | A 재배치 (Arel 쓰기) |
| 12 | `pim_mode` | PIM logic 내부 처리 |
| 15–17 | batch 코드 | 1 → 0, 2 → bit15, 4 → bit16, 8 → bit15\|16 |
| 18 | `stride` | src/dst 상위 비트의 pitch 사용 |

- `aimx.desc` 하나 = descriptor group 하나 = 같은 내용의 record 16개(`PIM_RD_INSTR_MC`).
- `len`은 **출력** byte 수다.
- batch 비트는 flag enum에 없다. `aimx.descriptor_program`의 `batch`에서 codegen이
  유도한다(`batchBits`).

### 1.4 output block, batch, vecA

```text
batch b : lane 4096개를 b행 × (4096/b)열로 자른다     b ∈ {1, 2, 4, 8}
           K 한 step = 256/b 원소 (vecA 한 번이 b행 × 256/b)

b = 1     b = 8
1 × 4096  8 × 512
```

- A는 vecA에 그대로 들어가지 않는다. `bc|tp` descriptor가 A를 **Arel**(A의 16배 크기,
  `× kNumChannels`)로 재배치한다. 이 재배치는 vecA를 채널 16개 모두에 같은 값으로 복제한다
  (`~/TritonPIM/silent_pim.md` §3.4, §6.3). Arel 안의 순열은 FPGA 실측으로 확인했다(§11.4).
- 한 FPGA의 lane 4096개(채널 16 × bank 16 × lane 16)는 descriptor 하나를 함께 실행한다. 그래서 계산 unit과
  전송 단위는 FPGA이고, 서로 다른 입력은 batch 행으로만 준다(채널 unit 폐기, §12).
- vACC는 output block 하나 깊이다. block 하나를 다 누산하고 drain해야 다음 block으로
  갈 수 있고 `pim_exec`을 건너 살아남지 못한다.

---

## 2. 전체 pipeline

```text
Triton kernel
  │ make_ttir → _ttir_to_ttsharedir                (CPU와 공용)
  ▼ TTSharedIR
  │ PIM_COMMON_PASSES (compiler.py)                (target 무관, profile만 다름)
  │   ... --pim-form-block-groups --pim-form-execution-tiles --pim-map-devices
  │   --pim-place-data --pim-verify --pim-form-host-plan
  │   AiMX는 --pim-reuse-execution-tile-inputs와 마지막 -canonicalize를 뺀다
  ▼ Planned PIM Common IR
  │ --convert-pim-to-aimx=batch=… persistent=… matmul-row-alignment=…
  │                       matmul-useful-n-only=… matmul-k-alignment=…
  │ -cse -canonicalize --mlir-print-op-generic
  ▼ AiMX target IR (host op + descriptor program)
  │ triton-shared-translate --aimx-to-runtime-stub  → stub.cpp
  │ triton-shared-translate --aimx-to-descriptors   → aimx_descriptors.h
  │ (모델 session은 같은 target IR을 --aimx-to-model-stub으로 → model_host.so, §8.1)
  ▼ driver.py: g++ -O3 -fopenmp → pim_host.so  (+ libaimx_resident_<hash>.so, libpim.so)
```

- `--pim-reuse-execution-tile-inputs`를 빼는 이유: AiMX의 `pim.load`는 상주 panel의 view라
  hoist 이득이 없고, vACC 누산은 K Group 안에 A/B load가 직접 있어야 한다.
- 마지막 `-canonicalize`를 빼는 이유: 일반 SCF canonicalization이 1회 loop과 그 축 속성을
  지울 수 있다. AiMX는 그 loop/combine 구조를 그대로 읽는다.
- bundle(JSON, `compiler._aimx_to_artifact`)의 key는 다섯 개다.

  | key | 내용 |
  | --- | --- |
  | `stub` | `--aimx-to-runtime-stub` 결과 C++ (진입 함수 이름은 `metadata["name"]`에도 넣는다) |
  | `descriptors` | `--aimx-to-descriptors` 결과 C 헤더 |
  | `base_fpga` | `PIMOptions.base_fpga`. compile이 아니라 빌드 때 쓰인다 |
  | `allocations` | target IR의 `aimx.allocations` 속성마다 할당 bytes 목록. 없으면 `RuntimeError` |
  | `target_ir` | AiMX target IR(generic form). 모델 session이 `--aimx-to-model-stub`으로 다시 번역한다(§8) |

- launch(`driver.PIMLauncher`)는 `__call__`에서 `runtime.resident_lock`을 쥐고 `_launch`를 부른다. `_launch`는
  bundle을 읽어 `allocations`를 모듈 전역 `aimx_allocations`에 둔 뒤, target 분기 **전에** `current_invocation`을
  본다. 모델 compile 중(`CompileInvocation`이 설정됨)이면 실행하지 않고 bundle을 `invocation.launch`로 넘긴다
  (그 뒤는 `AiMXDevice.link`, §8.1). 아니면 `_build_aimx_so`가 stub을 빌드한다. `base_fpga`는
  `-DAIMX_BASE_FPGA=<base_fpga>`로, 빌드 key(stub·descriptor·include 경로·`aimx_runtime.h`·base_fpga·resident runtime
  경로의 SHA-256)는 `-DAIMX_KERNEL_KEY`로 들어간다. 그 다음 진입 함수를 부르고 `pim_timing_ms`, `pim_invoke_count`를
  읽는다(§7).

---

## 3. Common IR에서 받는 것

| 받는 것 | 어디서 | AiMX에서의 용도 |
| --- | --- | --- |
| Block / Block Group / Execution Tile | `#pim.block`, `#pim.block_group`, `#pim.execution_tile` | Group = tensor SSA 값 하나의 크기. Tile = `pim_exec` 한 번이 상주시키는 Group 묶음 |
| device 분할 | `pim.partition`의 `#pim.device_mapping` | `aimx.foreach_device` counts. `p_k > 1`은 FPGA별 partial을 host에서 k 순서로 더한다(§5.8) |
| placement | `pim.place` (`start`, `size`, `allocation_shape`, `strides`, `direction`, `shared_over`) | PIM DRAM 할당, stage/unstage |
| access | `pim.access` (`origin`, `sizes`, `valid`, `pad`) | Group panel 위치, mask |
| 계산 | `linalg.matmul`, `linalg.matvec`, identity-map `linalg.generic`, `linalg.fill`, `arith.add/sub/mulf` | descriptor program |
| K 누산 | `scf.for {pim.temporal_reduction, pim.reduction = "add"}` | vACC에서 K Group을 누산 |
| host 순서 | `pim.broadcast` / `pim.scatter` → `pim.launch` → `pim.gather`, `pim.scheduling_axis` loop | stage → invoke → unstage |

AiMX target이 하지 않는 것: Block/Group/Tile 크기 재선택, K 재분할, 계산 순서 변경,
Common loop 제거.

---

## 4. AiMX target IR

### 4.1 type

| type | 뜻 |
| --- | --- |
| `!aimx.device_set` | 확보한 FPGA 집합 |
| `!aimx.device` | `aimx.foreach_device` 몸체의 FPGA 하나 |
| `!aimx.buffer` | PIM DRAM 할당 하나. byte 단위라 원소 타입이 없다 |

### 4.2 host op

| op | 하는 일 |
| --- | --- |
| `aimx.acquire n` | FPGA n개 확보 |
| `aimx.foreach_device %set axes [m,n,k] counts [...]` | device 좌표 loop. counts의 곱 = acquire 수. `aimx.persistent`이면 할당·chain을 FPGA별로 상주 |
| `aimx.alloc %dev bytes B align A kind <data\|descriptor\|pmm>` | PIM DRAM 할당. 크기는 compile time 상수. pmm은 `0x30000` B·256 KiB 정렬, descriptor는 512 B 배수 |
| `aimx.stage %src origin sizes strides pad_to pitch [transpose] into %buf {group_layout, shared_over}` | host gather + bf16 변환 + 0 padding + 업로드 |
| `aimx.build_descriptors @prog(args) into %chain` | descriptor program을 chain에 펼친다. `scf.execute_region {no_inline}` 안에서만 |
| `aimx.invoke %dev, %chain` | `pim_exec`. 끝날 때까지 기다린다 |
| `aimx.unstage %buf into %dst origin sizes strides pitch accumulate [transpose] {group_layout}` | download + bf16 → host 타입 + 대입 또는 누산 |
| `aimx.require %cond, "msg"` | 실행 시점 layout 검사 |

`group_layout = [useful_rows, useful_cols, physical_rows, physical_cols, row_groups,
col_groups]`은 **물리 순서**다. Group panel은 group grid에서 row-major로 이어진다.
`transpose`가 붙으면 host 행이 물리 열, host 열이 물리 행이다. `aimx.unstage`에는 언제나
`group_layout`이 있고, `aimx.stage`는 scalar 상수를 채울 때만 `group_layout` 없이 쓴다.

### 4.3 descriptor program

```mlir
aimx.descriptor_program @name batch B {
^bb0(%buf0, %off0, %pitch0, ..., %extra_buf...):   // view = (buffer, byte offset, byte pitch)
  scf.for ... { aimx.desc src(%b, %o) pitch %p dst(...) len L opcode <...> }
}
```

`aimx.desc` verifier: `len`은 32의 배수, `stride` flag와 pitch는 함께 있거나 함께
없고, src·dst 중 하나 이상이 있어야 하며, `copy`(flag 없음)는 src와 dst가 모두 필요하다.
program의 `batch`는 {1, 2, 4, 8}만 허용한다.

---

## 5. `--convert-pim-to-aimx`

pass 진입 조건: target profile이 `aimx`이고 `banks_per_unit == kNumBanks × kNumChannels`(256),
`bank_capacity_limit_bytes > 0`, `pim-form-host-plan`이 끝난 IR.

### 5.1 device 하나의 구조

`DeviceLowering::run()`이 `pim.partition` 하나를 다음으로 바꾼다. `aimx.foreach_device` 몸체의 op는 세
builder가 만든다. `setup` builder는 chain 구성 경계(`scf.execute_region`) **앞**에 할당과 상수 stage를, `code`
builder는 경계 **안**에 Common loop nest와 `aimx.build_descriptors`를, `host` builder는 경계 **뒤**에 전송 계획
순서대로 stage, invoke, unstage를 넣는다.

```text
aimx.acquire (Π partitions)                       ← 가장 바깥 pim.scheduling_axis loop 바로 앞
scf.for (Common scheduling rounds)                ← 그대로 유지
  aimx.foreach_device counts [p_m, p_n, p_k] {aimx.persistent}
    ── setup builder: 경계 앞 ─────────────────────────────────────────────
    ① aimx.alloc PMM                       가장 먼저
    ② aimx.alloc descriptor chain          bytes는 lowering이 끝난 뒤 group 수 × 512 B로 고친다
    ③ index 계산                           device 좌표와 몸체 밖 값에만 의존하는 index 식(placement 좌표)
    ④ aimx.alloc placement                 createPlacements, 그리고 mask 범위 계산(prepareMasks)
    ⑤ 상수 buffer = aimx.alloc + aimx.stage(scalar global, group_layout 없음)
         - combine 출력의 0 초기화용 0 buffer       initializeCombines
         - linalg.fill 결과                         lowerBlock
         - K Group 누산이 아닌 MAC의 partial 0 buffer lowerMAC
       scratch와 Arel 할당도 lowering이 만나는 순서대로 이 사이에 섞인다
    ── code builder: 경계 안 ─────────────────────────────────────────────
    ⑥ scf.execute_region no_inline {
         combine 출력 0 초기화 copy (0 buffer → 출력 placement)    ← chain의 맨 앞
         Common loop nest 그대로 + aimx.build_descriptors + aimx.require(layout 검사)
       }
    ── host builder: 경계 뒤 ─────────────────────────────────────────────
    ⑦ aimx.stage   pim.broadcast / pim.scatter 순서. broadcast는 shared_over를 단다
    ⑧ aimx.invoke  chain 하나, foreach_device 몸체 한 번에 한 번
    ⑨ aimx.unstage pim.gather 순서. combine 출력이고 p_k > 1이면 aimx.device_reduction
```

- 상수 stage(⑤)는 경계 앞에 있으므로 stub에서도 chain 구성보다 먼저 실행된다(§7.1). 모델 stub에서는 실행 호출
  (`upload` 0)에서만 실행된다(§8.1).
- 0 초기화는 두 단계다. 0 buffer는 상수 stage가 채우고, 출력 placement를 0으로 만드는 copy descriptor는 chain에
  들어간다. 그래서 출력은 `pim_exec`마다 0에서 시작한다.
- `aimx.require`는 경계 안에 있으므로 chain을 만들거나 고칠 때만 실행된다. chain을 그대로 쓰는 호출은 검사하지 않는다(§7.3).

- PMM을 가장 먼저 잡는 이유: `pim_private_malloc`이 `pim_malloc`이 이미 내준 주소를
  돌려줄 수 있다. 비상주 stub은 모든 data buffer가 `[PMM, PMM+0x30000)`과 겹치지 않는지
  실행 시점에 검사하고, 상주 runtime은 모든 buffer 쌍이 겹치지 않는지 검사한다.
- 용량: 할당마다 `ceil(bytes/8192) × 32`를 bank 사용량으로 더해 `bank_capacity_limit_bytes`를
  넘으면 오류다. 할당 하나가 `kMaxRuntimeAllocationBytes`를 넘어도 오류다. 결과는
  `aimx.allocations`, `aimx.descriptor_bytes` 속성에 남는다.
- chain 크기 = descriptor group 수 × 512 B. group 수는 program이 desc를 내는 자리에서 loop
  반복 수를 곱해 센다(`ProgramBuilder::desc`, `DeviceLowering::append`).

### 5.2 물리 layout 규칙

tensor SSA 값마다 `Layout {usefulRows, usefulCols, rows, cols, transposed, panelCols}`를 둔다.
useful은 Common Group의 논리 크기, rows/cols는 물리 크기다. `panelCols`는 Group을 한 행에 옆으로 이어
저장하는 C에서 panel 하나가 담는 논리 열 수이고(§5.3), 그 밖에는 0이다. SSA로 연결된 값(loop carry,
같은 access, elementwise 피연산자, MAC accumulator와 결과)은 한 layout을 공유한다.

| 연산 | operand | 물리 rows | 물리 cols | 비고 |
| --- | --- | --- | --- | --- |
| GEMM | A `[m,k]` | `roundup(Gm, b)` | `roundup(Gk, kAlign)` | `kAlign` 기본 `4096/b` |
| GEMM | B `[k,n]` | `roundup(Gk, 256/b)` | `roundup(Gn, rowAlign)` | MAC step까지만 올린다. `rowAlign`: compiler 기본 4096 |
| GEMM | C `[m,n]` | `roundup(Gm, b)` | `roundup(Gn, rowAlign)` | B와 같은 stride. Group은 한 행에 옆으로 이어 저장한다 (§5.3) |
| GEMV | W `[m,k]` → B (전치) | `roundup(Gk, 256)` | `roundup(Gm, 4096)` | Wᵀ로 저장 |
| GEMV | x `[k]` → A (전치) | 1 | `roundup(Gk, 4096)` | b=1의 A pitch 조건 |
| GEMV | y `[m]` → C (전치) | 1 | `roundup(Gm, 4096)` | |
| elementwise·copy | 그 밖의 값 | Group 행 | `roundup(cols, 4096)` | |

모든 값은 `rows × cols`가 4096의 배수여야 한다. copy/elementwise descriptor가 4096
원소씩 선형으로 순회하기 때문이다. 같은 tensor를 matmul과 matvec이 함께 쓰면 오류다.

A pitch 조건 `kAlign`: gather가 256 원소씩 읽으므로 256의 배수이고, batch 행 묶음이
8 KiB 단위로 떨어지도록 `b × kAlign ≡ 0 (mod 4096)`이어야 한다.

### 5.3 placement와 Group panel

`pim.place` 하나가 PIM DRAM 할당 하나다. 같은 memref의 동일한 입력/출력 placement는
저장소를 공유한다(나중의 `pim.load`가 앞의 store를 봐야 한다).

```text
row_groups = allocation_rows / usefulRows,  col_groups = allocation_cols / usefulCols
(transposed이면 두 값을 바꾼다)
physical = (row_groups × rows) × (col_groups × cols)

A: [A(m0,k0)][A(m0,k1)] ... [A(m1,k0)] ...   ← panel마다 rows × cols, 행 pitch = cols × 2
panel byte offset = (row_group × col_groups + col_group) × rows × cols × 2
```

MAC 결과가 곧 최종 출력인 C(`canAssignMACCombine`)는 Gn이 `4096/b`의 배수이고 `rowAlign`을 나누면 Group을 한 행에
옆으로 이어 저장한다(`matmul-useful-n-only`일 때). 행 stride는 그대로이고, panel 하나가 논리 열 `rowAlign`개를 담는다.
그래서 `unstage`는 `useful_cols = rowAlign`인 group layout으로 그대로 읽는다.

```text
C (b = 8, Gn = 512, stride 8 KB, Tile n = 9)
행 0~7  │ G0 │ G1 │ G2 │ G3 │ G4 │ G5 │ G6 │ G7 │
행 8~15 │ G8 │ 쓰지 않음                        │

panel_cols = rowAlign,  col_groups = ceil(allocation_cols / panel_cols)
Group 시작 = (row_group × col_groups + n ÷ panel_cols) × rows × cols × 2 + (n mod panel_cols) × 2
```

`accessView`는 access origin에서 placement start를 뺀 Group 좌표로 panel을 고른다.
두 식을 `상수 + Σ계수·leaf` 선형식으로 펼쳐 빼므로(`localOffset`), round 좌표와
device 좌표가 지워진다. 그래서 descriptor 주소가 round마다 같고 chain을 다시 만들지
않는다(§7.3). access 시작이 panel 경계가 아니거나 placement 밖이면 `aimx.require`가
실행 전에 멈춘다.

### 5.4 GEMM: vACC K-Group 누산

`pim.temporal_reduction` loop이 다음 조건을 모두 만족하면 `lowerMACReduction`이 처리한다.

- accumulator가 positive-zero `linalg.fill` 하나
- loop 몸체 = A load, B load, `linalg.matmul`/`linalg.matvec`, yield (`pim.access`, index
  연산, float 상수만 추가 허용)
- MAC 피연산자가 같은 loop 몸체의 `pim.load` 결과다. MAC 몸체 안의 `arith.extf`(bf16 입력을
  넓힌 것)는 `validateMAC`이 허용한다
- MAC 결과가 다음 K Group으로만 전달됨

```text
각 M/N Group:
  [relayout] 모든 K-Group의 A → Arel (Group별 슬롯)
  for row in 0..rows step b:                       ← output block 행
    for col in 0..columns step 4096/b:             ← output block 열
      for K-Group:                                 ← vACC에 누산, 중간 drain 없음
        accumulate: (A Arel 8192B, B 8192/b B) × ceil(Gk/(256/b))
      [padding]  마지막 K-Group 뒤 A = 0 MAC (MAC 길이가 256 배수가 아닐 때만)
      drain: vACC → C (Group panel) 1회
```

- padding MAC은 Arel의 0 행과 마지막 K-Group의 앞 행을 읽는다. B는 Group 뒤에 빈 행이 없어도 되고, A = 0이면 B 값은
  출력을 바꾸지 않는다(§11.2).
- Group을 옆으로 이어 저장하는 C(§5.3)는 drain이 C의 자기 열에 바로 쓴다. `copy`는 8 KiB 단위라 옆 Group을 덮어쓰기
  때문이다. 그 밖에는 scratch에 drain한 뒤 `pim.combine`이 C로 복사한다. C는 어느 쪽이든 호출마다 0으로 시작한다.
- `columns`: `matmul-useful-n-only`이면 `roundup(Gn, 4096/b)`, 아니면 물리 cols 전체.
- Arel 크기: `K-Group 수 × rows × roundup(Gk,256) × 2 × 16`. 같은 lowering 위치의 모든
  M/N Group이 재사용한다. K-Group 수가 이 용량을 넘으면 `aimx.require`가 멈춘다.
- 조건을 만족하지 않는 MAC(`lowerMAC`)은 partial을 따로 계산해(`buildMatmul`) accumulator에 ADD한다.

### 5.5 GEMV: `yᵀ = xᵀ · Wᵀ`

`linalg.matvec` (`y[m] = Σ W[m,k]·x[k]`)은 lane이 M 방향으로 가도록 operand 역할을 바꾼다.

| 역할 | GEMM | GEMV |
| --- | --- | --- |
| vecA (relayout) | A | x (행 1개) |
| B (MAC 스트림) | B | W (전치 저장 `[K × M]`) |
| C | C | y (행 1개) |
| batch | `batch` 옵션 | **1 고정** |
| output block | `b × 4096/b` | `1 × 4096` (M 방향) |
| 계산 열 | `roundup(Gn, 4096/b)` | `roundup(Gm, 4096)` |
| K step | `256/b` | 256 |

- W와 x, y의 stage/unstage에 `transpose`가 붙는다. stub이 host `(m, k)`를 panel
  `[k × pc + m]`에 쓴다(§7.4).
- `linalg.vecmat` (`y[m] = Σ x[k]·W[k,m]`)도 같은 실행이다. W `[K, M]`이 이미 B 배치이므로 W에는
  `transpose`가 붙지 않고, x와 y에만 붙는다. operand 순서 (x, W)는 matmul의 (A, B)와 같다
  (`lowerMAC`, `lowerMACReduction`, MAC layout 결정).
- K step이 256이므로 MAC 길이가 언제나 256의 배수다. 끝의 padding MAC은 생기지 않고,
  Gk가 256의 배수가 아니면 panel 안의 0 행을 읽는다.
- Arel은 `K-Group 수 × roundup(Gk,256) × 2 × 16`이다. weight는 재배치되지 않는다.

### 5.6 그 밖의 연산

| Common 연산 | lowering |
| --- | --- |
| `pim.load` | placement panel을 scratch로 copy (snapshot) |
| `pim.store` | scratch → placement panel copy |
| `pim.combine kind="add"` | 서로 다른 M/N 출력에 단독 기여함이 증명되면 copy, 아니면 ADD. 대상 placement는 0으로 초기화. 다른 kind는 오류 |
| `linalg.fill` (상수) | scalar global을 stage로 채운 상수 buffer |
| identity-map `linalg.generic`, `arith.add/sub/mulf` | elementwise descriptor |
| `arith.extf` (elementwise generic 안) | 입력 view를 그대로 쓴다. 저장 형식이 bf16이라 값이 같다 |
| 일반 `scf.for` (tensor carry) | carry buffer + copy. index carry는 그대로 |

copy = 8192 B씩 `opcode copy`. add/sub: A → vACC(`a_mask|op|descr_dst_mask`),
B(`b_mask|pim_mode|op`), C ← vACC(`c_mask|op`). mul: A(`a_mask|mul|pim_mode`), B, C.

### 5.7 mask

- 정적으로 full이거나, Group 하나에만 걸린 rectangular `valid`는 stage/unstage 범위로
  내린다. 입력 padding은 positive-zero 또는 미지정만 허용한다.
- 여러 Group에 걸친 mask는 `min(max(end - origin, 0), size)` 꼴의 공통 상한이 있을 때만
  placement 전체 범위로 옮긴다.
- Group마다 다른 mask, mask가 걸린 read/write alias는 오류다.

### 5.8 Execution Tile·FPGA 사이의 K

K가 여러 Execution Tile로 나뉘면(`pim.scheduling_axis = "reduction_k"`) 각 Tile의 bf16
결과를 `aimx.unstage accumulate`가 host에서 더한다(첫 Tile은 대입). host 타입이 f32면
FP32 누산이고, f16/bf16이면 Tile마다 그 타입으로 반올림된다(`addBF16`).

`p_k > 1`(FPGA 사이 K 분할)도 같은 경로다. FPGA마다 자기 K 구간의 partial을 vACC에서
끝내고, combine 출력의 unstage가 `accumulate = (K round > 0) || (k 좌표 ≠ 0)`이 된다.
lowering이 그 unstage에 `aimx.device_reduction`을 붙이고, stub이 device loop에
`omp ... ordered`를, unstage에 `#pragma omp ordered`를 낸다. stage·invoke는 FPGA마다
병렬이고 unstage만 device 순서(k = 0이 대입, 이후 누산)로 실행되므로 결과는 실행마다 같다.
model stub도 job loop에 같은 절을 낸다.

### 5.9 pass 옵션

| 옵션 | pass 기본 | compiler 기본 (`PIMOptions`) | 뜻 |
| --- | --- | --- | --- |
| `batch` | 8 | `batch = 8` | GEMM output block 행 수. torch 경로는 GEMM마다 낮춘다(§9). GEMV는 쓰지 않는다 |
| `persistent` | true | `aimx_persistent = True` | 할당·chain을 FPGA별로 상주 |
| `matmul-row-alignment` | 0 (= `4096/b`) | `aimx_matmul_row_alignment = 4096` | GEMM B/C Group panel 행 pitch. `4096/b`의 배수 |
| `matmul-useful-n-only` | false | `aimx_matmul_useful_n_only = True` | 유효 N microtile만 계산 |
| `matmul-k-alignment` | 0 (= `4096/b`) | `aimx_matmul_k_alignment = 0` | GEMM A 행(K) pitch |

---

## 6. descriptor program (`DescriptorBuilder.cpp`)

view 인자는 `(buffer, byte offset, byte pitch)`다.

| program | 반복 | descriptor | len | opcode |
| --- | --- | --- | --- | --- |
| `copy` | rows·cols / 4096 | src → dst | 8192 | `copy` |
| `elementwise` | rows·cols / 4096 | A, B, C 3개 | 8192 | §5.6 |
| `matmul_relayout` | `m/b` × `k/256` | ① A gather (A view, pitch) | 512 | `pim_mode\|stride` |
| | | ② Arel 쓰기 (`slot + row·k·32 + (col/256)·8192·b`) | `8192·b` | `bc\|tp` |
| `matmul_accumulate` | `K / (256/b)` | ① Arel | 8192 | `a_mask\|matmul\|pim_mode` |
| | | ② B (`k·pitch`) | `8192/b` | `b_mask\|matmul\|pim_mode\|stride` |
| `matmul_padding` | 0 MAC 수 | accumulate와 같음 (Arel의 0 행, 마지막 K-Group의 앞 행) | | |
| `matmul_drain` | 1 | vACC (pitch `8192/b`) → C (pitch) | `8192/b` | `c_mask\|matmul\|stride` |
| `matmul`/`matvec` | relayout + output block × K + drain | K Group 누산이 아닌 MAC (`buildMatmul`) | | |

### 6.1 `--aimx-to-descriptors`

program마다 `static uint32_t aimx_prog_<name>(pim_isa_32_t *code, uint32_t cap,
uint32_t idx, uint64_t *next, int fpga_id, ...)`를 낸다. buffer 인자는 물리 주소다.
record 수가 `cap`을 넘으면 쓰기 전에 멈춘다. status word = opcode | batch 비트.
주소 재사용 분류가 `Addresses`인 program은 주소만 고치는 `aimx_patch_<name>`도 낸다
(`aimx_patch_descriptor_addresses`가 record 16개의 src/dst만 바꾼다).

### 6.2 chain 규약

- chain의 `next`는 `pa + 512`에서 시작한다.
- `pim_args.desc_idx = idx - 1`, `desc_last = next - 1024` (마지막 group 시작).
- chain은 buffer 물리 주소를 담으므로 `pim_exec`가 끝나기 전에는 어떤 buffer도 놓지 않는다.

---

## 7. runtime stub (`--aimx-to-runtime-stub`)

### 7.1 진입점과 실행 순서

단일 kernel launch(`PIMLauncher._launch`, §2)가 부르는 stub 진입 함수의 실행 순서다. 모델 session의 stub은 §8.1, §8.5다.

```text
Python thread (resident_lock 보유)
└ <kernel>(a0, a1, …, gridX, gridY, gridZ)                     생성 stub 진입 함수
  1. static std::mutex _host_mutex 잠금                         같은 .so의 호출을 하나씩
  2. pim_timing_ms[8] = 0, pim_invoke_count = 0
  3. aimx_runtime_init(AIMX_BASE_FPGA, acquire 수)
  4. host 몸체: index 계산 → Common scheduling round loop
     round마다
     4.1 shared_over stage마다 host pool = aimx_host_buffer(공유 좌표 조합 수 × buffer bytes),
         std::once_flag[조합 수]                               (공유 FPGA가 하나뿐인 stage는 pool 없음)
     4.2 #pragma omp parallel for [ordered] collapse(3) num_threads(Π counts) schedule(static)
         device 좌표 (m, n, k)마다 host thread 하나
         a. _fpga = AIMX_BASE_FPGA + 좌표의 선형 번호
         b. _resident = aimx_resident_acquire(AIMX_KERNEL_KEY ":site<i>", _fpga, 할당 수)
         c. aimx_resident_alloc × 할당 수, 상수 stage                  §5.1 ①~⑤ 순서
         d. construction: chain build 또는 patch 또는 건너뜀              §7.3
         e. chain 업로드 → (Unchanged면) madvise → _resident->ready 설정
         f. stage                                                      §5.1 ⑦
         g. invoke: pim_exec (끝날 때까지 기다림)
         h. unstage                (aimx.device_reduction이면 #pragma omp ordered)
         i. aimx_resident_release(_resident)
     4.3 aimx_host_free(pool)
```

| 단계 | 주체 | 데이터 이동 | 오류 조건 |
| --- | --- | --- | --- |
| 1~2 | stub | 없음 | |
| 3 `aimx_runtime_init` | resident runtime | 처음 한 번만 `init_mpim_drv()`(모든 FPGA의 DMA 초기화). 요청 범위 FPGA마다 `DeviceState` 등록 | `base_fpga < 0`, 범위가 보이는 FPGA 수를 넘음 → `aimx_require`(exit) |
| 4.1 pool | stub | host 메모리만 (thread별 host buffer cache, 8칸) | mmap 실패 |
| b `aimx_resident_acquire` | resident runtime | 없음. FPGA의 `DeviceState.mutex`를 잡는다(lease). plan key나 buffer 수가 바뀌면 이전 buffer를 모두 놓고(`pim_free`, host `munmap`) `ready = false` | 초기화되지 않은 FPGA |
| c `aimx_resident_alloc` | resident runtime | 처음 호출만 `pim_malloc`(PMM은 page_align_idx 7) + host `mmap`. 이후 같은 주소 | bytes·정렬·kind가 처음과 다름, `ready` 뒤 새 buffer, PA 정렬, PA ≥ 2³³, 물리 비선형, 다른 buffer와 겹침 |
| c 상수 stage | stub | scalar 하나로 유효 행·열을, 0으로 나머지 padding을 채운 bf16 buffer 전체를 host buffer → PIM DRAM | |
| d~e | stub + `aimx_descriptors.h` | chain record를 host buffer에 만들고 `32 B × record 수`를 올린다 | record 수가 chain 용량을 넘음, layout `aimx_require` |
| f stage | stub | host tensor → bf16 변환 → host buffer → PIM DRAM. 공유 stage는 처음 도착한 thread만 변환(`std::call_once`)하고 전송은 FPGA마다 | extent·layout 검사 `aimx_require` |
| g invoke | vendor `pim_exec` | 없음 | `pim_exec < 0` |
| h unstage | stub | PIM DRAM 전체 panel → host buffer → host 타입으로 대입 또는 누산 | layout 검사, download 실패 |
| i | resident runtime | 없음. lease를 놓는다 | |

계산 예 (GEMM `(M, N, K) = (8, 4096, 4096)`, host f32, batch 8, Group `(8, 4096, 512)`, Tile `(1, 1, 8)`, FPGA 1장,
round 1회, §5.2·§5.4 식):

| buffer | 식 | bytes | 호출마다 전송 |
| --- | --- | --- | --- |
| PMM | `0x30000` | 196,608 | 없음 |
| A | 8행 × (K Group 8 × 512) × 2 | 65,536 | stage 1회 (f32 131,072 B를 읽어 bf16 65,536 B) |
| B | (K Group 8 × 512행) × 4096 × 2 | 33,554,432 | stage, 2 MiB copy 16회 |
| C | 8 × 4096 × 2 | 65,536 | unstage 1회 |
| Arel | K Group 8 × 8 × 512 × 2 × 16 | 1,048,576 | 없음 (`bc\|tp` descriptor가 채움) |
| chain | descriptor group 수 × 512 | | 첫 호출만 (Unchanged) |

- `aimx_require`는 `exit()`로 끝낸다. vendor가 hugepage를 돌려주는 경로가 `atexit`뿐이라
  `abort()`하면 hugepage가 샌다.
- host ↔ PIM 전송은 2 MiB씩 나눠 `datacopy_*`를 부른다(`AIMX_DMA_CHUNK_BYTES`; 큰 요청에서
  커널 `kmalloc` ENOMEM 실측).
- 비상주(`persistent=false`) 경로는 b와 i가 없고, c에서 매 호출 `pim_private_malloc`(PMM)과 `pim_malloc`을 하며,
  모든 data buffer가 PMM 범위와 겹치지 않는지 검사한다. 몸체 끝에서 잡은 역순으로 `pim_private_free`/`pim_free`하고
  host buffer는 thread별 cache로 돌려준다.

### 7.2 상주 (`aimx.persistent`)

`aimx_resident_acquire(plan, fpga, buffers)`는 FPGA마다 plan 하나를 캐시하고 lease(FPGA의 `DeviceState.mutex`)를
잡는다. plan key는 `AIMX_KERNEL_KEY`(stub·descriptor·include·`aimx_runtime.h`·base_fpga·resident
runtime 해시) + site다. key나 buffer 수가 바뀌면 buffer와 chain을 함께 버리고 다시 잡는다.
같은 kernel의 다음 호출은 할당 없이 같은 주소를 쓴다. `aimx_resident_alloc`은 물리 주소가
33 bit 안이고 할당이 물리적으로 선형인지 검사한다.

- lease는 몸체 끝의 `aimx_resident_release`까지 유지된다. 그래서 같은 FPGA를 쓰는 다른 kernel .so의 호출은 앞 호출의
  stage·invoke·unstage가 끝날 때까지 기다린다. 다른 kernel이 그 FPGA를 쓰면 plan key가 바뀌므로 앞 kernel의 buffer는
  버려진다(FPGA마다 plan 하나).
- resident runtime(`libaimx_resident_<hash>.so`)은 모든 kernel .so가 link하는 하나다. registry, lease, host buffer
  cache가 kernel .so마다 따로 생기지 않는다(`driver._build_aimx_resident_runtime`).
- 모델 session은 이 lease를 쓰지 않는다. `aimx_model_create`가 만든 context를 session이 넘긴다(§8.2).

### 7.3 chain 재사용 (`DescriptorReuse.h`)

construction 경계마다 descriptor 인자의 불변성을 분류한다.

| 분류 | 조건 | 동작 |
| --- | --- | --- |
| `Unchanged` | 모든 주소·loop 범위가 상주 buffer·device 좌표·상수에만 의존 | `_resident->ready`이면 build·업로드 생략. 업로드 뒤 host record 페이지 반납(`MADV_DONTNEED`). 모델 경로는 Session이 보낸 뒤 `upload=4` 호출이 반납하고, `upload=3` 호출은 `ready`여도 다시 만든다 |
| `Addresses` | loop 구조는 같고 주소만 바뀜 | `ready`이면 `aimx_patch_*`로 src/dst만 고쳐 다시 업로드 |
| `Rebuild` | 그 밖 | 매번 build·업로드 |

동적 상한 `min(tileGroups, remaining)`은 full tile일 때만 `ready`를 세우고, tail은
같은 저장소를 덮어쓰므로 `ready`를 내린다.

- `ready`는 context(`aimx_resident_context`)의 값이다. 단일 kernel 경로에서는 plan이 바뀔 때(`aimx_resident_acquire`)만,
  모델 경로에서는 context를 만들 때만 false로 시작한다.
- chain 업로드는 `aimx_copy_to_pim(chain VA, chain host, 32 B × record 수)` 한 번이다. record가 0개면 올리지 않고 invoke도 하지 않는다.
- 모델 stub의 chain 호출(`upload` 3)은 업로드와 `madvise`를 하지 않고, Unchanged chain은 `ready`여도 다시 만든다
  (Addresses는 `ready`이면 patch). Session이 보낸 뒤 release 호출(`upload` 4)이 Unchanged chain의 host page를
  `madvise`로 돌려준다(§8.2).
  실행 호출(`upload` 0)에서 Unchanged chain을 다시 만들면(full tile이 아니었던 뒤) 업로드 후 `madvise`로 shadow의 chain page를 비운다.

### 7.4 stage / unstage

| 경로 | 조건 | 동작 |
| --- | --- | --- |
| `group_layout` | 모든 placement (현재 lowering) | panel마다 유효 행·열 복사, 행 끝과 panel 끝만 memset |
| `group_layout` + `transpose` | GEMV의 W, x, y | panel `(k, m)` ← host `(m, k)`. host 행 stride가 1이면(host가 이미 물리 순서) 물리 행마다 연속 복사, 아니면 32×32 block으로 전치한다. host 32행을 바깥에 두고 K-Group·K를 안쪽에서 끝까지 돌며, panel에는 64 B씩 쓴다 |
| `shared_over` | broadcast 입력 | 공유 좌표 조합마다 host pool 한 칸. 처음 온 thread만 변환(`std::call_once`), 전송은 FPGA마다 |
| unstage `accumulate` | K Tile 2번째부터, `p_k`의 k ≠ 0 | bf16 → host 타입 덧셈 |

host 변환: f32 → bf16은 round-to-nearest-even, f16 → bf16은 65,536칸 표, bf16은 그대로
복사. 비상주 경로의 조립 buffer는 thread별 cache(`aimx_host_buffer`, 8칸)로 재사용한다.
stub은 `-O3`로 빌드한다.

### 7.5 timing

`pim_timing_ms[9]`을 누적한다(여러 FPGA면 thread 합계). 순서는
`driver._STAGE_NAMES["aimx"]`와 같다.

| 칸 | 뜻 |
| --- | --- |
| `alloc` | 할당·해제 |
| `build` / `desc_h2d` | descriptor 생성(patch 포함) / chain 업로드 |
| `layout_in` / `h2d` | stage의 host 조립 / host tensor 업로드 |
| `h2d_const` | 상수(0 초기화) stage의 업로드. 인자가 아닌 stage다 |
| `invoke` | `pim_exec` (동기) |
| `d2h` / `layout_out` | unstage의 다운로드 / host scatter |

`pim_invoke_count`가 실제 `pim_exec` 횟수다.

---

## 8. 모델 session (`--aimx-to-model-stub`, `aimx_device.py`)

`PIMSession` 경로는 같은 target IR을 model stub으로 다시 번역한다. 모델 소유와 target 공통 흐름은
[Model Runtime 설계](ModelRuntime_Design.md)의 "준비 과정", "모델 실행", "메모리 table과 region",
"전송: memory table의 host 열과 Device ABI", "Key/value cache", "통계" 절이 기준이다. 이 절은 그 흐름 안에서
AiMX 쪽 주체가 하는 일을 적는다.

| 주체 | 위치 | thread |
| --- | --- | --- |
| `PIMSession`, `GroupLoader` | `backend/runtime.py` | session을 연 thread. `GroupLoader`의 background pack thread가 하나 더 돌 수 있다 |
| `AiMXDevice` | `backend/aimx_device.py` | 부른 thread |
| model stub | `--aimx-to-model-stub` 결과 + `aimx_descriptors.h` → `model_host.so` | 부른 thread가 OpenMP job thread `batch_size × devices`개를 연다 |
| resident runtime | `backend/aimx_resident_runtime.cpp` → `libaimx_resident_<hash>.so` | Device ABI(`pim_device.h`)와 context. `pim_device_push`는 FPGA마다 thread 하나 |
| vendor | `libpim.so`: `init_mpim_drv`, `pim_malloc`, `VA2PA`, `datacopy_*`, `pim_exec` | |

| 시점 | Session이 부르는 것 | AiMX 쪽 동작 | 절 |
| --- | --- | --- | --- |
| compile, kernel마다 | `compile_invocation` → `device.link` | model stub 번역·빌드, operand 표 읽기 | 8.1 |
| compile, `_build` | `device.kv_rows`, `device.kv_placements`, `device.place` | cache B 행 bytes, layer 공유 영역. `place`는 아무것도 하지 않는다 | 8.4 |
| open (`__enter__`) | `pim_device_open`, `pim_device_region_create`, `device.bind` | FPGA 범위, region = `pim_malloc` + host shadow, context | 8.2 |
| phase 진입 (`_load_phase`) | `device.enter_phase` → kernel마다 `send` → `_push`(state) | chain을 shadow에 만들고 (`upload` 3), 보낸 뒤 host page를 돌려준다 (`upload` 4) | 8.2 |
| group 진입 (`GroupLoader.enter`) | `device.pack` → `_push`(weight) → `device.drop` | weight를 host image에 조립 (`upload` 2) | 8.3 |
| cache kernel 실행 직전 | `device.prepare_kv` → `_push`(kv_row) | cache 위치를 shadow에 조립 (`upload` 2 + 범위) | 8.4 |
| kernel 실행 | `device.run` | `upload` 0 | 8.5 |
| close | `device.free`, `pim_device_region_destroy`, `pim_device_close` | context 해제, host buffer cache 비움, FPGA 범위만 놓음 | 8.2 |

### 8.1 stub

`AiMXDevice.link`(compile 중 `CompileInvocation.launch`가 부름)가 bundle의 `target_ir`을 `--aimx-to-model-stub`으로
번역하고 `driver._build_aimx_model_so`로 `model_host.so`를 빌드한다. `AIMX_BASE_FPGA`, `AIMX_KERNEL_KEY`는 정의하지
않고, .so는 소스 해시로 cache된다. 그래서 stub 소스가 같은 kernel들은 같은 .so를 열고 stub 전역(`pim_timing_ms`,
`pim_invoke_count`)과 진입 함수의 `_host_mutex`를 함께 쓴다. `AiMXDevice`는 .so 경로마다 `threading.Lock` 하나
(`kernel.library_lock`)를 두고 stub 호출을 모두 그 안에서 한다.

| link가 읽고 확인하는 것 | 내용 | 어기면 |
| --- | --- | --- |
| `pim_model_argument_count` | kernel 인자 수 + grid 3 | `RuntimeError` |
| `pim_model_device_count` | `p_m × p_n × p_k` | `RuntimeError` |
| `kernel.operands` | `runtime.kernel_operands`가 operand 표로 정한 (종류, unit당 bytes): cache operand는 KEY/VALUE, weight는 WEIGHT, state 1(chain)·2(PMM)는 STATE, unstage 대상은 OUTPUT, 나머지(activation, 상수, scratch, Arel)는 INPUT | cache operand가 정확히 하나가 아니면 `ValueError` |
| `kernel.argument_weights` | 인자마다 1이면 장치 상주 operand(weight 또는 cache operand). stub은 그 인자를 실행 호출에서 stage하지 않는다 | |
| `kernel.slot_layouts` | `pim_kernel_operand_layout`의 slot마다 7칸(`group_layout` 6칸 + transpose) | |
| `kernel.kv_slot`, `kernel.state_kinds` | cache operand의 slot, slot마다 state 종류(`pim_kernel_operand_state`) | |

| 항목 | 내용 |
| --- | --- |
| 인자 | `aimx_model_call *` + kernel 인자 + grid 3개. context와 FPGA 번호는 session이 넘긴다 |
| 실행 단위 | job = batch slot × devices + device 좌표. job마다 FPGA 하나, context 하나. instance를 `batch_size`(= `kernel.p_b`)개씩 돈다(`_model->batch_base` loop가 batch round) |
| lease | 없다. `aimx_resident_acquire`/`release`를 부르지 않고 `_model->contexts[job]`을 쓴다. 장치에 접근하는 일(실행 호출, `pim_device_push`)은 모두 session thread가 하고 background thread의 pack 호출은 장치에 접근하지 않으므로, 두 호출이 한 FPGA를 함께 쓰지 않는다 |
| 표 | Kernel ABI operand 표 `pim_kernel_operand_count`와 slot마다 `pim_kernel_operand_bytes/argument/output/state`, AiMX만의 `pim_kernel_operand_layout`, stub 호출 인자 `pim_model_argument_count/device_count` |

호출 종류(`_model->upload`)마다 실행되는 op다(`AiMXToRuntimeStub.cpp`의 `emitOp`, `emitConstruction`, `emitStage`).

| op | 0 실행 | 1 weight stage | 2 pack | 3 chain |
| --- | --- | --- | --- | --- |
| `aimx_resident_alloc` | 첫 호출이 table 자리로 정하고, 이후 검사만 | 같음 | 같음 | 같음 |
| 상수 stage (host 인자 없음) | 실행 | 안 함 | 안 함 | 안 함 |
| construction | §7.3 규칙(`ready`면 건너뜀)대로 build·업로드 | build·업로드 | 안 함 | build만. 업로드와 `madvise`를 하지 않아 record가 shadow에 남는다 |
| weight·cache 인자 stage | 안 함 | 장치로 | job의 pack image(공유 stage는 pool)에 조립, 장치 접근 없음. `kv_lo < kv_hi`면 범위만(§8.4) | 안 함 |
| activation 인자 stage | 실행 | 안 함 | 안 함 | 안 함 |
| invoke, unstage | 실행 | 안 함 | 안 함 | 안 함 |

Python은 0, 2, 3만 쓴다. `aimx_runtime.h`의 `aimx_model_call.upload` 주석은 3을 "build and upload"라고 적지만 stub은
3에서 올리지 않는다.

### 8.2 open, 주소와 context, phase 진입 (`PIMSession._bind`, `AiMXDevice.bind`, `enter_phase`)

```text
with session:                                         session thread, resident_lock 보유
1. pim_device_open(base_fpga, num_units)
2. 열린 unit 수 ≠ compile 때 unit 수 → ValueError
3. _bind
   3.1 unit u마다, table 조각(chunk) i마다 pim_device_region_create(u, start, bytes, 256 KiB) → Region
   3.2 plan마다(phase 순서, layer 순서) kernel마다 AiMXDevice.bind(plan, kernel)
   3.3 _load_phase(첫 phase)                          아래 "phase 진입"
...
close: loader.close → AiMXDevice.free → region마다 pim_device_region_destroy → pim_device_close
```

| 단계 | 주체 | 하는 일 | 오류 조건 |
| --- | --- | --- | --- |
| 1 `pim_device_open` | resident runtime | registry가 비었으면 `init_mpim_drv()`. FPGA 0 ~ 보이는 수 − 1에 `DeviceState` 등록. 범위 `[base_fpga, base_fpga + units)`를 기억한다. unit u = FPGA `base_fpga + u` | 이미 열림 또는 units 0 → `aimx_require`. 범위가 보이는 FPGA 수를 넘음 → 메시지 후 `exit(1)` |
| 3.1 `pim_device_region_create` | `_bind`가 Device ABI를 직접 부름 → resident runtime | `pim_malloc(bytes, fpga, log₂(256 KiB) − 12 = 6)`, `VA2PA`. host shadow = 같은 크기 익명 `mmap`(`MAP_NORESERVE`, 쓴 page만 host 메모리를 쓴다) | bytes > 1023 × 2 MiB, 정렬이 4 KB ~ 2 MB의 2의 거듭제곱이 아니거나 start를 나누지 않음, 같은 unit의 region 겹침, 할당 실패, PA 비정렬 |
| 3.2 `AiMXDevice.bind` | Python | 아래 목록 | 아래 목록 |
| close | `AiMXDevice.free` → Session | context마다 `aimx_model_destroy`(region 안 buffer는 따로 놓지 않음), `aimx_host_cache_clear`. 그 뒤 region의 shadow `munmap`, `pim_free`. `pim_device_close`는 범위만 놓고 FPGA는 프로세스 끝까지 열어 둔다 | region이 남아 있으면 `pim_device_close`가 `aimx_require` |

`AiMXDevice.bind(plan, kernel)`:

1. owner = `(phase, slot)`의 첫 plan(`owners.setdefault`). slot kernel = cache kernel이면 자기 자신, 아니면 owner plan의
   같은 위치 kernel이다.
2. jobs = `p_b × devices`. jobs가 FPGA 수를 넘으면 `ValueError`. cache kernel이 devices ≠ 1이거나 batch round ≠ 1이면
   `ValueError`(§8.4).
3. cache kernel이면 그 kernel의 `kv_row` 항목 host 열을 region shadow의 줄로 채운다(§8.4).
4. slot kernel이 자기 자신이면 FPGA `base_fpga + job`마다 `aimx_model_create(fpga, slot 수, va[], bytes[], host[], shift[])`로
   context를 만든다. va는 그 FPGA region 안 table 주소, bytes는 table 항목 bytes(256 KiB 배수), host는 shadow의 같은
   offset, shift는 cache operand가 공유 영역 시작에서 떨어진 bytes(그 밖 0)다. kernel을 `kernels`와
   `phase_kernels[phase]`에 넣는다(phase 진입과 free의 대상).
   아니면 (operand 종류·bytes, offset, jobs)가 slot kernel과 같은지 검사하고(다르면 `ValueError`) slot kernel의
   FPGA 목록과 context를 함께 쓴다.
5. 인자 pointer 표(`instance 수 × 인자 수`), weight flag, `AiMXModelCall`을 만든다.

예: phase 하나에 layer 32개, slot 8개(group 4개)이면 cache를 읽지 않는 kernel은 layer 0 ~ 7이 context를 만들고
layer 8 ~ 31은 slot이 같은 layer(0 ~ 7)의 context를 쓴다. cache kernel(QK, SV)은 layer마다 2개씩 64개가 각자 만든다.

| 항목 | 내용 |
| --- | --- |
| memory table | slot들의 weight → slot들의 state(chain, PMM) → layer별 cache kernel state → activation scratch(input, output). key/value cache는 그 위 `[kv_base, capacity)` |
| region | `PIMSession._chunks`가 table을 조각 경계에서 잘라 region 하나 ≤ 1023 × 2 MiB(`region_limit` = `MAX_REGION_BYTES`). phase 영역과 cache 영역은 따로 자른다(cache를 쓰기 전 phase가 cache 범위까지 쓰면 이어 자른다). 모든 FPGA가 같은 조각마다 region을 하나씩 갖는다 |
| 정렬 | `alignment` = 256 KiB(`OPERAND_ALIGNMENT`). Session이 operand 크기를 이 배수로 올려 모든 offset을 정렬한다 |
| context | context의 buffer는 stub의 첫 호출에서 `aimx_resident_alloc`이 정한다. 주소는 table 자리이고, bytes ≤ 항목 bytes, `(PA − shift)`가 alloc 정렬(data 8 KiB, chain 512 B, PMM 256 KiB)의 배수, PA < 2³³, 물리 선형, 같은 context의 다른 buffer와 겹치지 않음을 검사한다. host 조립본은 PMM을 뺀 모든 buffer가 shadow의 자기 offset이다. 그래서 activation stage, unstage download, chain build가 모두 shadow에 쓴다 |
| slot 공유 | 한 phase에서 slot을 공유하는 layer들은 그 slot 첫 layer의 context·descriptor chain을 함께 쓴다. cache kernel은 layer마다 자기 context를 만들고 이 비교에서 빠진다 |

**phase 진입** (`PIMSession._load_phase`: open 때 첫 phase, 이후 `run_model`이 phase가 바뀔 때마다):

```text
1. AiMXDevice.enter_phase(phase, send)
   phase_kernels[phase]의 kernel마다 (context 주인 kernel과 모든 layer의 cache kernel)
     a. library_lock 안에서 stub upload 3. job thread마다 construction:
          Unchanged : build (ready여도. 앞선 upload 4가 host page를 돌려주었기 때문)
          Addresses : ready이면 shadow의 record 주소만 patch, 아니면 build
          Rebuild   : build
          record는 chain buffer의 host, 곧 region shadow의 state 항목 자리에 쓴다. ready를 설정한다
     b. state 1(chain) 항목의 host 열 = kernel의 FPGA마다 그 shadow 주소, 다른 FPGA는 0
        chain_build_ms += a~b에 걸린 시간
     c. send(chain 항목) → Session._push_state → _push(항목 bytes 전체) → state_bytes
        pim_device_push: FPGA마다 thread 하나, 장치와 host에서 이어지는 항목은 copy 하나, 2 MiB씩
     d. library_lock 안에서 stub upload 4: Unchanged chain의 host page를 madvise(MADV_DONTNEED)로 반환
        (Addresses·Rebuild chain은 record를 남긴다)
2. Session: timeline에 "program_load" (1 전체: chain 생성, 전송, host page 반환)
```

- PMM(state 2)은 host 열이 없어 보내지 않는다.
- 예: descriptor group 300개인 chain은 buffer 153,600 B, table 항목 262,144 B(256 KiB 배수)이고, c에서 FPGA마다
  262,144 B를 보낸다.
- kernel마다 a~d를 하므로 host에는 kernel 하나의 Unchanged chain만 남는다. 2 FPGA prefill에서 chain만 약 12 GB라
  host 30 GB를 넘던 문제를 이렇게 피한다(52e5802).
- 같은 phase에 다시 들어가도 1을 그대로 한다. Unchanged chain은 다시 만들어 보낸다. Addresses chain은 `ready`이면
  shadow에 남은 record의 주소만 고쳐 보내므로, 그 사이 다른 phase가 그 shadow 자리를 덮어썼는지는 §12에 있다.

resident weight GEMM은 instance 1개, scheduling round 1회로 제한한다(`select_layer_config`).
여러 round가 같은 buffer에 다른 weight tile을 올리면 상주가 성립하지 않기 때문이다.

### 8.3 weight 업로드 (`GroupLoader`)

기본(`weight_upload="group"`)은 layer group에 들어갈 때 그 group의 weight를 올린다. 공통 순서는
[Model Runtime 설계](ModelRuntime_Design.md) "모델 실행"이고, AiMX에서는 다음과 같이 실행된다.

```text
run_model → enter_layer(plan) → GroupLoader.enter((phase, group))      session thread
  (key가 이미 올라가 있으면 아무것도 하지 않는다)
  1. 보관한 pack(keep)이 있으면 그것. background pack이 있으면 join(기다린 시간도 pack_wall_ms)하고,
     그 key가 다르면 release. 둘 다 없으면 지금 pack
  2. pack = Session._pack_group(key)
       group의 weight 항목 범위 [start, stop)
       phase의 group이 1개이고 범위가 region 하나에 들지 않음 → (key, None): pack을 3으로 미룬다
       그 밖                                                → AiMXDevice.pack(key, start, stop) 한 번
  3. push = Session._push_group → _push((항목, 0, operand bytes) …) → pim_device_push
       (key, None)이면 region마다 AiMXDevice.pack → push → drop을 차례로
  4. release = Session._drop_group → AiMXDevice.drop, 항목의 host 열 삭제        (keep이면 보관)
  5. prefetch가 켜져 있으면 실행 순서의 다음 key를 background thread("pim-pack-<phase>-group<g>")에서 2로 pack
```

`AiMXDevice.pack(key, start, stop)` (session thread 또는 background thread):

| 단계 | 하는 일 | 데이터 이동 |
| --- | --- | --- |
| 1 | `plans_of_group[key]`의 kernel마다 범위 안 weight 항목(slot)을 모은다 | |
| 2 | 그 kernel들이 쓰는 FPGA마다 `pim_device_image_create(stop − start)` | 익명 `mmap`(`MAP_NORESERVE`) + `MADV_HUGEPAGE`. 쓴 page만 host 메모리를 쓴다 |
| 3 | kernel마다 `pack_hosts` = FPGA별 image, `pack_vas` = 그 FPGA에서 table offset `start`가 놓일 VA | stub은 VA v의 buffer를 image + (v − pack_va) = image + (항목 offset − start)에 쓴다 |
| 4 | `kernel.preparation_matrices` | `ConcatenatedWeight`(규칙 ②)면 `torch.cat`. 시간은 session thread면 `concat_ms`, 아니면 `background_concat_ms` |
| 5 | `library_lock` 안에서 stub `upload` 2 | host weight → bf16 → image. `shared_over` stage는 공유 pool |
| 6 | weight 항목의 host 열 = `pack_shared[job × slot 수 + slot]`(공유 pool) 또는 image + offset − start | |
| 7 | `aimx_host_cache_clear_thread()` | 이 thread의 host buffer cache 반납 |
| 반환 | (FPGA별 image, image bytes, [(pool, bytes)]) | `drop`이 image를 `pim_device_image_destroy`, pool을 `aimx_host_free` |

- push는 FPGA마다 thread 하나가 장치와 host에서 이어지는 항목을 copy 하나로 묶는다. weight 행은 table 항목 bytes
  (256 KiB 배수)가 아니라 operand의 실제 bytes만 보내므로(Session `operand_bytes`) 항목 사이 정렬 간격은 보내지 않는다.
  예: B operand 하나가 4096행 × 8 KB = 33,554,432 B이면 FPGA마다 2 MiB copy 16번이다.
- `shared_over` 입력(여러 FPGA가 같은 bytes를 받는 weight operand)은 stub이 공유 pool에 한 번만 조립하고, pack 모드에서는
  장치로 보내지 않고 그 위치를 `pack_shared[job × slot 수 + slot]`에 돌려준다. pool은 `pack_pools`로 넘겨받아 group을
  놓을 때(`drop`) 해제한다. 그 항목의 host 열은 FPGA마다 같은 pool block을 가리키므로 host에는 한 벌만 있다.
- region마다 pack → push → 해제(2의 `(key, None)`)는 **phase의 group이 1개이고 그 weight 범위가 region 하나에 들지
  않을 때만** 한다. 이때 background thread는 pack할 것이 없고, pack은 모두 session thread의 push 안에서 돈다. host는
  region 하나의 image만 쥔다. 그 밖에는 group 전체를 한 번에 pack하고, 다음 group(다음 phase의 첫 group 포함)은 앞
  group이 실행되는 동안 background에서 pack된다.
- phase 하나, group 하나이면 첫 진입에서 한 번 올리고 그 뒤에는 올리지 않는다(`GroupLoader`는 마지막 phase의 group이
  하나뿐이면 다음 pack을 시작하지 않는다).

**pack과 실행의 겹침.** background pack은 장치에 접근하지 않지만 실행과 늘 겹치지는 않는다.

| 자원 | 범위 | 결과 |
| --- | --- | --- |
| `kernel.library_lock` | .so 경로마다 `threading.Lock` 하나 | `run`, `pack`, `prepare_kv`, `enter_phase`의 stub 호출과 timing 읽기를 묶는다 |
| stub `_host_mutex` | .so마다(진입 함수의 static) | 같은 .so의 호출을 하나씩 실행한다 |
| GIL | ctypes 호출 동안 놓인다 | .so가 다른 호출끼리는 동시에 돈다 |

그래서 다음 group의 pack 호출은 지금 실행 중인 kernel과 .so가 다를 때만 실행과 겹친다. .so가 같으면(stub 소스가
같은 kernel) pack 호출과 run 호출이 번갈아 돌고, run이 lock을 기다린 시간은 `pack_wait_ms`로 센다(`run_wall_ms` 밖).

**kernel 단위 업로드** (`compile(weight_upload="kernel")`, `compile_model(weight_upload=)`, 미커밋):

```text
run_kernel(kernel)                                            session thread
  1. _upload_kernel: kernel의 weight 항목 범위 [가장 작은 offset, 가장 큰 끝)
       → AiMXDevice.pack((phase, group), 범위) → _push_piece → _drop_piece
  2. AiMXDevice.run                                           §8.5
```

- `stationary=False`에서만 받는다(아니면 `ValueError`). 그러면 모든 layer가 slot 하나를 쓰고(group = layer),
  `enter_layer`는 아무것도 올리지 않으며 background pack도 없다.
- 통계: `pack_wall_ms`, `upload_wall_ms`, `weight_uploads`, `weight_pushes`가 kernel마다 는다. timeline에 kernel 이름이 붙는다.

**group 크기 상한** (`compile(max_slots=)`, `compile_model(max_slots=)`, 미커밋): `plan_memory`가 phase마다 slot 수를
`min(들어가는 수, max_slots)`로 둔다. 모든 layer가 들어가도 `max_slots` < layer 수이면 group이 `⌈layer 수 ÷ slot 수⌉`개가 되고,
phase를 실행할 때마다 group을 모두 다시 올린다. slot을 나눠 쓰는 경로이므로 모든 layer의 operand 종류·bytes가 같아야 한다
(다르면 `ValueError`).

### 8.4 key/value cache 상주

host cache는 layer마다 `[kv_heads, positions, head_dim]`이다. cache kernel의 B는 token-row view
`[positions, kv_heads × head_dim]`의 열 window(연속된 KV head를 열로 이어 붙인 것, `kernel.kv_windows`,
`residency.token_rows`)이거나 그 전치(QK의 B = Kᵀ, `residency.token_columns`)다. target 공통 규칙과 그림은
[KV cache 공통 규칙](KVCache_Common.md) §8이다.

| 항목 | 내용 |
| --- | --- |
| 실행 | cache kernel은 `devices = 1`, batch round 1회여야 한다(`bind`). instance i가 FPGA `base + i`를 혼자 쓰므로 window 주소가 하나로 고정되고 chain도 바뀌지 않는다. head 하나의 위치는 모두 FPGA 한 장에 있다 |
| V kernel | `(M, h × head_dim, C)`. B 행 = token, 열 = head × 원소 |
| Kᵀ kernel | `(M, h × C, head_dim)`. B 행 = 원소. 열은 Group마다 head `h`개가 token `512 ÷ h`개씩 나란하다. capacity는 `512 ÷ h`의 배수여야 한다(`kv_group_tokens`) |
| A와 출력 | FPGA에 KV head가 여러 개면 query 행을 A의 행으로 쌓고 출력 행마다 자기 head의 열만 남긴다. 0 padding은 없고 다른 head의 열은 버리는 교차 항이다(`fx_packing._pack_cache_windows`, 규칙 (4) Kᵀ, (5) V) |
| 주소 | layer 여러 개가 메모리 영역 하나를 나눠 쓴다(`kv_layers_per_area` = `4096 ÷ Group n`, batch 8이고 Group n이 512의 배수일 때, 아니면 1). `device.kv_placements`가 layer마다 영역과 시작 byte를 정하고(`KVPlacement`), cache operand slot은 그 시작을 가리킨다. 실행(upload 0) 호출에서 stage하지 않는다 |
| 배치 | B 행 r, 열 c는 panel `(r // ur, c // uc)`(row-major), panel 안 `(r % ur, c % uc)`. 이 배치는 stub의 group layout stage만 계산한다 |
| 비용 | V는 새 token의 행만 보낸다. Kᵀ는 새 token이 든 Group을 통째로 다시 쓴다(head_dim행 × 8 KB). 같은 영역의 layer들은 행 offset이 같아 한 번만 보낸다. `prepare_kv`는 호출마다 window 전체를 host에서 조립한다 |

cache 항목의 offset은 layer마다 다르므로 cache kernel의 chain도 layer마다 다르다. 그래서 cache kernel은
slot을 공유하지 않고 layer마다 context를 만들며, 그 state는 slot 밖의 layer 전용 영역(`residency._plan_phase`의
`kv_kernel_state_bytes`)에 둔다. layer 전용은 state뿐이고 weight는 slot을 쓰므로, cache를 읽는 phase도 weight를
group 여러 개로 나눌 수 있다.

**준비부터 전송까지** (공통 흐름은 [Model Runtime 설계](ModelRuntime_Design.md) "Key/value cache"):

```text
compile (장치 없음)
 1. build_layer_plan(kv=…): cache를 읽는 GEMM → kernel.kv = (operand, KEY/VALUE, transposed), kv_windows,
    kv_group_tokens. GEMM 수가 FPGA 수보다 많으면 이어진 window를 묶는다(규칙 (4)/(5))
 2. PIMKernel.prepare: select_layer_config(round 1, batch round 1, AiMXModel.resident_operand_reason),
    kv_layers_per_area
 3. AiMXDevice.link: cache operand slot은 KEY/VALUE, argument_weights 1 → 실행 호출에서 stage하지 않음
 4. _build: AiMXDevice.kv_rows → {KEY/VALUE: B 행 bytes = 물리 열 × 2}
            AiMXDevice.kv_placements → layer마다 KVPlacement(영역 (kind, layer ÷ 공유 수), shift = (layer mod 공유 수) × Group n × 2)
            plan_memory → ("kv", layer, kind) 영역(capacity에서 아래로), 줄마다 ("kv_row", layer, kind, 행),
                          cache operand 항목 offset = 영역 + shift
 5. _chunks: cache 영역은 phase 영역과 다른 region
open
 6. AiMXDevice.bind(cache kernel): kv_row 항목 host 열 = FPGA base ~ base + jobs − 1의 region shadow 줄 주소, 다른 FPGA는 0.
    layer마다 context(shift 포함)
실행 (session thread)
 7. write_kv(layer, kind, cache, start, stop): 모양·범위 검사 → kv_pending[kernel]에 (cache, start, stop)
 8. run_kernel(cache를 읽는 kernel)이고 대기가 있으면, 대기한 모든 (kernel, 범위)마다
      AiMXDevice.prepare_kv → B 행 번호 → ("kv_row", layer, kind, 행) 항목, offset으로 중복 제거
    → _push(offset 순서, 항목 bytes) → pim_device_push → kv_bytes, kv_push_ms
 9. AiMXDevice.run(upload 0): cache operand는 stage하지 않고 chain이 장치 영역을 읽는다
```

- 8은 cache를 읽는 kernel이면 어느 것이든 처음 실행되기 직전에 모든 layer의 대기분을 한 번에 보낸다. `write_kv`의
  `cache`는 그때까지 그 위치를 갖고 있어야 한다.
- `AiMXDevice.kv_flush_positions`는 None이다. Session은 위치 범위가 flush 단위의 배수인지 검사하지 않는다. 예제는
  flush 위치 수를 `llama_decode.flush_tokens` = `AiMXModel.kv_flush_positions(FPGA당 KV head 수)` = `512 ÷ FPGA당 KV head 수`로
  정하고 capacity를 그 배수로 올린다(`e2e/benchmark_decode.py`).

`AiMXDevice.prepare_kv(kernel, cache, start, stop)`:

| 단계 | V (B 행 = token) | Kᵀ (B 행 = head 원소) |
| --- | --- | --- |
| 검사 | cache가 B operand(`kv[0] == 1`)이고 operand layout이 비전치여야 한다. 아니면 `ValueError` | 같음 |
| 원본 행 범위 `kv_lo/kv_hi` | `[start, stop)` | `[0, head_dim)` |
| 원본 열 Group 범위 `kv_col_lo/kv_col_hi` | `[0, n)` 전체 | token start ~ stop−1이 든 Group의 시작 열: `[start ÷ Group당 token 수 × Group n, ((stop − 1) ÷ Group당 token 수 + 1) × Group n)`. Group당 token 수 = `kv_group_tokens` = `512 ÷ h` |
| host 원본 | instance마다 `kernel.kv_operand` = `token_rows` 연속 사본 `[capacity, h × head_dim]` | `token_columns` 연속 사본 `[head_dim, h × capacity]` |
| stub `upload` 2 | `pack_hosts` = FPGA별 region shadow, `pack_vas` = region VA → shadow 안 cache operand 자리. 범위 안 행과 열 Group만 bf16으로 쓰고 padding을 지우지 않는다. 범위로 자를 수 없는 stage(공유, group layout 없음, 전치)는 `aimx_require` | 같음 |
| 반환 | B 행 번호 = (행 ÷ useful_rows × col_groups + 열 Group 시작 ÷ useful_cols) × physical_rows + 행 mod useful_rows | 같음 |

계산 예 (Llama-2, FPGA 8장, FPGA당 KV head 4개, capacity 1152, 위치 `[1024, 1152)`를 보냄. FPGA 8장은 측정하지 않았다):

| | Kᵀ kernel `(M, 4 × 1152, 128)` | V kernel `(M, 512, 1152)` |
| --- | --- | --- |
| B 배치 | Group k 128, panel 128행 × 8 KB, 열 Group 9개 → 1152행 | Group k 256, panel 256행 × 8 KB, 행 Group 5개 → 1280행 |
| 범위 | 행 `[0, 128)`, 열 Group 시작 `[4096, 4608)` = Group 8 하나 | 행 `[1024, 1152)`, 열 Group 1개 |
| 돌려주는 B 행 | 1024 ~ 1151 | 1024 ~ 1151 |
| 영역 | layer 8개가 한 영역 → 영역 4개 | layer 8개가 한 영역 → 영역 4개 |

layer 32개 × (K, V)의 `prepare_kv`가 같은 영역의 같은 행을 돌려주므로 Session은 영역 8개 × 128행 = 1024행(8 MiB)만
고른다. 영역마다 행 128개가 shadow와 장치에서 이어지므로 `pim_device_push`는 FPGA마다 1 MiB copy 8번을 하고, FPGA 8장의
thread가 동시에 보낸다.

### 8.5 kernel 실행 (`AiMXDevice.run`, `upload` 0)

```text
PIMKernel.forward → PIMSession.run_kernel(kernel, matrices, output)        session thread
 1. cache를 읽는 kernel이고 대기가 있으면 flush                               §8.4
 2. weight_upload == "kernel"이면 _upload_kernel                              §8.3
 3. AiMXDevice.run
    a. kernel.library_lock 획득 (background pack을 기다린 시간 → pack_wait_ms)
    b. _call: instance마다 인자 pointer 표를 채운다(weight 자리는 placeholder, cache 자리는 host cache 그대로). upload = 0
    c. stub: _host_mutex, timing 0
       batch_base = 0, p_b, 2·p_b, … (batch round)
         Common round loop (resident weight·cache kernel은 1회)
           shared_over stage마다 pool (공유 좌표 조합 수 × p_b × buffer bytes)
           #pragma omp parallel for [ordered] num_threads(p_b × devices)
             job → batch slot, device 좌표, instance (instance 수를 넘으면 건너뜀)
             _fpga = fpgas[job], _resident = contexts[job]
             aimx_resident_alloc        첫 호출만 자리를 정하고 이후 검사만
             상수 stage                 shadow의 상수 buffer 자리에 조립 → 장치
             construction               Unchanged이고 ready이면 건너뜀
             activation stage           shadow의 scratch 자리에 bf16 조립 → 장치 (weight·cache 인자는 건너뜀)
             invoke                     pim_exec
             unstage                    장치 → shadow의 출력 자리 → host 출력 tensor (device_reduction이면 ordered)
           pool은 aimx_host_free
    d. lock 안에서 pim_timing_ms, pim_invoke_count를 읽는다 (다음 호출이 0으로 지우기 때문)
    e. breakdown["run:<kernel>"]: 호출 수, wall, native 칸(job 수로 나눈 thread 평균), run_wall_ms
```

- activation의 host 조립본은 region shadow의 scratch 자리다. scratch는 phase 안 모든 kernel이 처음부터 함께 쓰므로
  shadow의 같은 자리를 kernel들이 번갈아 쓴다.
- stage는 placement 할당 전체(`padding 행 × pitch × 2` B)를, unstage는 panel 전체(`panel 원소 × 행 Group × 열 Group × 2` B)를
  옮긴다(§5.2, §5.3의 물리 크기). 계산 예: GEMV `(M, K) = (4096, 4096)`, Group `(4096, 1, 256)`, FPGA 1장이면 x는 K Group 16개가
  각자 4096열로 올라가 16 × 4096 × 2 = 131,072 B를 stage하고, y는 1 × 4096 × 2 = 8,192 B를 내려받는다.
- 오류: stage·unstage의 extent와 layout 검사, 전송 실패, `pim_exec` 실패는 모두 `aimx_require`(exit)다.

---

## 9. autotuner 연동 (`autotuner/model.py`의 `AiMXModel`)

| 항목 | GEMM (`matmul`) | GEMV (`matvec`) |
| --- | --- | --- |
| Block | `(min(8, b), 16, 16)` | `(8, 1, 16)` (`TRITON_BLOCK`) |
| Group 상한 (`_compute_unit`) | `(b, 4096, max(256, kAlign))` | `(4096, 1, 256)` |
| profile spec | Group `unit / Block`, f16 → f32 | Group `(512, 1, 16)`, f16 → f32 |
| `scheduled_compute` | `tile_m·tile_n · roundup(Gm,b) · roundup(Gn,4096/b) · roundup(tile_k·macK, 256)` | `tile_m · roundup(Gm,4096) · tile_k · roundup(Gk,256)` |
| operand 대응 | A(m,k), B(k,n), C(m,n) | W(m,k) → B, x(k) → A, y(m) → C |

- `aimx_runtime_allocations`는 lowering과 같은 식으로 PMM, A, Arel, B, C, descriptor chain
  하한을 계산한다(GEMV는 §5.2의 전치 크기). `allocation_reason`은 단일 할당 ≤ 1023 × 2 MiB,
  bank 사용량 ≤ `bank_capacity_limit_bytes`를 검사한다. 최종 판정은 lowering의 용량 검사다.
- `mapping_reason`을 두지 않으므로 `p_k > 1`도 후보다(§5.8).
- cache kernel: `resident_operand_reason`은 Group n이 target 규칙(`_kv_group_n`: Kᵀ 512, V는 N과 4096 중 작은 값)과
  다르거나, K를 256행 Group으로 나누지 않거나, 열이 그 규칙보다 크게 저장되는 config를 거부한다.
  `resident_operand_config`는 그 조건을 만족하는 config 하나(Group m = batch, n = `_kv_group_n`, k = min(256, K),
  Tile이 문제 전체)를 탐색 초기값으로 낸다. `kv_flush_positions`, `kv_capacity_unit`, `kv_group_tokens`는
  `512 ÷ FPGA당 KV head 수`다.

**GEMM batch는 GEMM마다 정한다.** `AiMXModel.kernel_target(problem, kv_transposed)`이 GEMM의 batch를
`min(spec batch, max(행 요구, 열 요구))`로 바꾼 spec을 돌려주고, `block(problem)`이 Block m을 `min(8, batch)`로 둔다.

- 행 요구: M 이상인 가장 작은 2의 거듭제곱. 한 B 행을 batch 행이 함께 읽으므로 M ≥ batch이면 batch가 클수록 B 재읽기가 준다.
- 열 요구: block 폭(`4096/b`)이 N을 나누는 가장 작은 batch. 그러면 block이 N 뒤의 0 열을 읽지 않는다. 나누는 폭이 없으면 1이다.
  Kᵀ는 N이 token 수만큼 길어지므로 N 대신 Group n 512로 판단한다.

torch 경로의 탐색(`tune_kernel_class`), 기록 조회(`select_layer_config`), compile
(`resolve_execution`, `PIMTorchConfig.kv_transposed`), packing 비용(`fx_packing._cost`)이 모두 이 spec을 쓰므로 기록 key가
일치한다. spec의 `batch`는 상한이다. GEMV는 batch 1 고정이라 spec을 바꾸지 않는다.

| GEMM (M, N, K) | 행 요구 | 열 요구 | batch | output block |
| --- | --- | --- | --- | --- |
| V `(4, 512, C)` | 4 | 8 | 8 | 8 × 512 |
| Kᵀ `(4, 4608, 128)` | 4 | 8 (Group n 512) | 8 | 8 × 512 |
| V `(4, 128, C)` | 4 | 1 | 4 | 4 × 1024 |
| V `(32, 4096, C)` | 32 | 1 | 8 | 8 × 512 |

torch 경로에서 M = 1 또는 N = 1인 GEMM은 matvec 문제로 바뀐다(`execution.gemm_problem`).
최종 config는 실측 `total_ms` 최소값이다.

| 진입점 | 용도 |
| --- | --- |
| `examples/silent_pim/autotune_gemm.py` | GEMM 탐색, `--profile-only`로 단일 FPGA profiling |
| `examples/silent_pim/autotune_gemv.py` | GEMV 탐색(rel L2 ≤ 2% 판정), `--profile-only` |
| `torch_backend` (`model_compile.tune_kernel_class`) | 모델 kernel |

GEMV 단일 FPGA profiling의 정확도 검사(`autotuner/gemv.py`)는 `x[::256] = 1`, 기대값
`ceil(K/256)`이다. ones·ones는 부분합이 1024를 넘어 vACC가 작은 곱을 버린다(§11.3).

---

## 10. 실행 조건

### 10.1 환경

| 조건 | 값 / 확인 |
| --- | --- |
| driver | `num_units`를 주지 않으면 `/dev/pl_dma*` 개수를 쓴다 (`aimx_unit_count`) |
| vendor 소스 | `export AIMX_PIM_SW=$HOME/pim_aimx_sw/pim_sw` (`pim_math.h`를 소스 트리에서 읽는다) |
| 라이브러리 | `$AIMX_PIM_SW/lib/libpim.so`를 경로로 직접 링크한다. `-lm` 필요 (`pow` 미해결) |
| 빌드 | `g++ -O3 -std=c++17 -fopenmp -Wno-unused-function -Wno-narrowing -Wno-write-strings` (driver가 수행) |
| FPGA 범위 | `[base_fpga, base_fpga + num_units)`가 보이는 FPGA 수 안이어야 한다. 단일 kernel 경로는 `aimx_runtime_init`(`aimx_require`), 모델 경로는 `pim_device_open`(메시지 후 `exit(1)`)이 검사한다 |
| 프로세스 | 상주 상태는 fork로 물려받을 수 없다 (자식에서 `_exit(1)`) |

### 10.2 launch 옵션

```python
kernel[grid](..., pim_target="aimx",
             num_units=1, base_fpga=0, batch=8,
             group_m=…, group_n=…, group_k=…,      # Block Group = Block 개수
             tile_m=…, tile_n=…, tile_k=…,          # Execution Tile = Group 개수
             p_m=…, p_n=…, p_k=…)                   # device 분할, Π ≤ num_units
```

### 10.3 커널 조건

| 조건 | 어기면 |
| --- | --- |
| host tensor dtype bf16 / f16 / f32 | 오류 (`tensor storage supports BF16/F16/F32`) |
| tile tensor rank 1 또는 2, 정적 shape | 오류 |
| 연산: matmul, matvec, identity-map elementwise add/sub/mul/extf, 상수 fill, `pim.combine` add | 그 밖은 오류 |
| K 누산은 positive-zero accumulator에서 시작 | vACC 경로 불가 → 오류 |
| mask는 §5.7 범위 | 오류 |
| 할당 하나 ≤ 1023 × 2 MiB, bank 합 ≤ 용량 | 오류 |

### 10.4 성능 조건 (padding)

| 조건 | 이유 |
| --- | --- |
| GEMM `Gn`을 4096의 배수로 | B 행이 4096 원소다. `Gn = 512`면 Group의 B가 8배다. key/value cache는 layer들이 B 행을 나눠 써서 이 padding이 없다 (§8.4) |
| GEMV `Gk`를 256의 배수로 | B 행이 256 단위로 채워진다. GEMM은 `256/b` 단위다 |
| GEMV `Gm`을 4096으로 | output block이 M 4096이다. `Gm = 32`면 lane 32/4096만 쓴다 |
| N(GEMM) 또는 M(GEMV)이 4096 미만인 행렬 | 4096까지 padding은 피할 수 없다 |

autotuner의 Group 상한(§9)이 이 크기를 1순위로 고른다.

---

## 11. FPGA로 확인된 사실

### 11.1 descriptor와 주소

| 사실 | 근거 |
| --- | --- |
| stride shift는 33 | `matmul.c`의 stride 자리가 `<< 33`. `kStrideShift`, resident runtime이 PA < 2³³을 검사 |
| `len`은 출력 byte 수. 입력 크기를 주면 그만큼만 쓰이고 나머지는 이전 내용이 남는다 | `AiMXDialect.td`의 `aimx.desc` 설명 |
| `pim_private_malloc`이 `pim_malloc`이 내준 주소를 돌려줄 수 있다 | PMM 우선 할당과 겹침 검사 (`AiMXToRuntimeStub.cpp`) |

### 11.2 행 pitch와 정렬

| 대상 | 결과 | 반영 |
| --- | --- | --- |
| GEMM B/C Group panel 행 pitch 512 (b=8) | 실행마다 결과가 다름. B와 C 중 어느 쪽 때문인지는 분리하지 않았다 | `aimx_matmul_row_alignment = 4096` |
| C stride 8 KiB, Group 8개를 같은 8행에 옆으로 이어 저장 (b=8) | 넓게 저장한 C와 bit가 같다 (`~/kangmlee/Experiment/KVLayout` `tight_c`) | Group을 옆으로 이어 저장 (§5.3) |
| B 시작 주소 1 KiB 배수 (b=8) | 그 열을 정확히 읽는다 (같은 시험 `start_address`, `layout`) | layer들이 B 행을 나눠 씀 (§8.4) |
| A = 0인 MAC이 읽는 B의 유한한 값 (b=8) | 출력 bit가 변하지 않는다 (같은 시험 `zero_a`) | padding MAC, 쓰지 않은 B 행 (§5.4) |
| GEMM A 행 pitch `4096/b` (b=8: 512) | 4096과 같은 결과 | `aimx_matmul_k_alignment = 0` (= `4096/b`). 검증 스크립트 `torch_backend/examples/aimx/verify_k_alignment.py` |
| 모델 경로 data buffer 정렬 8 KiB (b=8) | 결과가 틀림 | `OPERAND_ALIGNMENT = 256 KiB` (PMM 정렬과 같다) |

### 11.3 vACC 수치 특성

vACC lane = 부호 1 + 그룹 지수 G 5 bit + 가수 16 bit (22 bit), 값 `±가수 × 2^(8G−134)`.

| G | \|acc\| 범위 | LSB | 버려지는 곱 |
| --- | --- | --- | --- |
| 15 | < 4 | 2⁻¹⁴ | \|p\| < 2⁻¹⁵ |
| 16 | 4 ~ 1024 | 1/64 | \|p\| < 2⁻⁷ |
| 17 | 1024 ~ 262144 | 4 | \|p\| < 2 |

- G 차이 −1인 곱은 8 bit 밀어 더하고, −2 이하는 버린다. G는 커지기만 한다. 그래서 같은
  부호 부분합이 1024를 넘으면 작은 곱이 버려진다.
- 입력 0은 누산을 바꾸지 않는다. 0 padding은 결과에 영향이 없다.

정확도 (M=128, N=512, K=4096, FP64 대비 relative L2):

| 분포 | k_t=256 | 1024 | 4096 |
| --- | --- | --- | --- |
| signed N(0,1)·N(0,1) | 0.80% | 0.78% | 0.78% |
| positive \|N\|·\|N\| | 0.61% | 0.63% | **48.5%** (1024 포화) |
| llm N(0,1)·N(0,0.02) | 0.40% | 0.41% | 0.79% |

compiler는 FP32 누산이나 CPU와의 bit 일치를 약속하지 않는다.

### 11.4 Arel과 채널 (`~/kangmlee/Experiment/ChannelVecA`)

| 실험 | 결과 |
| --- | --- |
| `channel_veca` (batch 1): per_channel, rotated, sweep(lane × k 1,048,576쌍), dense K = 256/512 | 모두 PASS. dense own rel_l2 1.1~1.9% (공유 A 기준선과 같음), 다른 채널 A 기준 1.2~1.4 |
| `batch_veca` (batch 1, 2, 4, 8): layout, decode(2,097,152 검사), dense | 모두 PASS. `stripe_match=4096/4096` |

- Arel 512 B 구간 안의 32 B stripe 16개는 번호 순서대로 채널 0 ~ 15의 vecA 몫이다. `bc|tp` 재배치는 16개를 같은 값으로 복제한다.
- 출력 (행, 열)의 채널은 C 주소의 stripe `(열 ÷ 16) mod 16`이다. B 열도 같은 규칙이다.
- 채널 하나는 batch행 × (256 ÷ batch)열을 맡고, 그 batch행이 채널의 B 열을 공유한다.
- Arel 순열 (모든 batch, 원소 번호):

```text
Arel[MAC step × 4096 + 구간 × 256 + 채널 × 16 + lane] = (채널의 A)[행][축소 원소]
  MAC step = 8 KiB 단위, 구간 = 512 B 단위, 채널 = 0 ~ 15, lane = 0 ~ 15
  행        = 구간 ÷ (16 ÷ batch)
  축소 원소 = MAC step × (256 ÷ batch) + (구간 mod (16 ÷ batch)) × 16 + lane
```

모든 채널이 같은 A이면(현재 lowering) batch 1, 행 1에서 `Arel[묶음 × 256 + 채널 × 16 + lane] = A[묶음 × 16 + lane]`
(묶음 = A의 16원소 묶음 번호)이 된다.
"채널"이라는 이름은 주소 사상 `(PA >> 5) & 15` 가정이다. 이 사실은 기록으로 남기고 lowering에는 쓰지 않는다(§12 채널 unit).

---

## 12. 미구현과 알려진 결함

| 항목 | 상태 |
| --- | --- |
| GEMM batch 혼합 (예: M=12 → 8 + 4) | 미구현. 한 MAC에 batch 하나, M은 `roundup(Gm, b)`로 padding |
| V 폭이 512열보다 좁을 때의 layer 공유 (Llama-3 FPGA 4장, 8장) | 미구현. layer별 영역을 쓰고 남는 열은 padding이다. B 시작 주소 256 B, 512 B는 하드웨어 미확인 |
| 쓰지 않은 B 행을 A = 0 MAC이 읽을 때 NaN, Inf | 미확인. 유한한 값만 시험했다 (§11.2) |
| B/C 행 pitch < 4096 | 하드웨어 미확인. `matmul-row-alignment=0`(= `4096/b`)은 비교용으로만 남아 있다 |
| Group마다 다른 mask, mask가 걸린 read/write alias | 미구현 (lowering 오류) |
| GEMV 커널의 rank-1 masked x/y | 예제 커널은 full-block만 허용한다 (`examples/silent_pim/gemv.py`) |
| A 재배치 융합 / host에서 Arel 직접 생성 | 미구현. Arel은 언제나 `bc\|tp` descriptor가 chain 안에서 채운다 |
| 채널 unit (채널마다 다른 vecA, 채널마다 다른 head) | 폐기 (2026-11-03 결정). 한 FPGA의 채널 16 × bank 16 × lane 16 = lane 4096개가 descriptor 하나를 함께 실행하고, vecA는 `bc\|tp`(vendor `OPCODE_BC \| OPCODE_TP`) 재배치로 채널 16개 모두에 같은 값으로 복제된다(`~/TritonPIM/silent_pim.md` §3.4, §6.3). 그래서 채널마다 다른 입력을 주지 않는다. 서로 다른 입력은 batch 행으로만 주고, 계산 unit과 전송 단위는 FPGA다. host가 Arel을 직접 써서 채널마다 다른 A를 준 FPGA 시험은 통과했지만(§11.4) 이 경로는 쓰지 않는다 |
| 모델 session의 phase 둘 이상 | 구현, 하드웨어 실행 확인 전. AiMX 예제에 phase 둘인 것이 없고 실험 스크립트는 prefill과 decode를 따로 compile한다(`scripts/experiments/run_silent_{prefill,decode}.sh`). phase에 다시 들어가면 `enter_phase`가 `upload` 3을 부르고, Unchanged chain은 다시 만들어 보낸다. Addresses chain은 `ready`라 shadow에 남은 record의 주소만 고쳐 보낸다(§8.2). phase 영역은 offset 0부터 겹치고 다른 phase의 activation stage·unstage download·chain build도 같은 shadow offset에 쓰므로, Addresses chain의 record가 덮어써졌는지 미확인. PMM 내용이 phase를 넘어 필요한지도 미확인 |
| cache kernel의 slot 공유 | 하지 않는다. chain에 layer의 cache 주소가 들어가므로 state(chain, PMM)는 layer마다 slot 밖에 두고(`residency._plan_phase`의 `kv_kernel_state_bytes`) context도 layer마다 만든다. weight는 slot을 쓰므로 cache를 읽는 decode도 group을 여러 개로 나눌 수 있다(§8.4). group 여러 개인 AiMX decode의 하드웨어 실행은 미확인 |
| cache kernel의 FPGA 여러 장 분할 | 미구현. `AiMXDevice.bind`가 cache kernel의 devices ≠ 1, batch round ≠ 1을 거부한다. head 하나의 위치는 FPGA 한 장에 있다 |
| layer 공유 cache 영역의 operand 범위 | `AiMXDevice.kv_placements`가 `KVPlacement.tail_bytes`를 주지 않으므로, cache operand 항목은 영역 시작 + shift에서 operand bytes만큼이고 영역 끝을 shift bytes(최대 7 KiB) 넘는다. descriptor가 읽는 열은 영역 안이다. capacity 바로 아래 영역은 이 범위가 region 끝을 넘고, `aimx_resident_alloc`이 그 끝 주소까지 `VA2PA` 선형 검사를 한다(코드 판독). 영향은 미확인이고, FPGA 1장 Llama-2 32 layer 실행은 통과했다([KV cache 공통 규칙](KVCache_Common.md) §8) |
| stage와 invoke 겹치기 | 없음. `pim_exec`가 동기이고 FPGA마다 host thread 하나. 모델 경로에서 실행과 겹치는 것은 background pack(host 조립)뿐이고, 실행 중인 kernel과 .so가 같으면 `library_lock`과 stub `_host_mutex` 때문에 번갈아 돈다(§8.3) |
