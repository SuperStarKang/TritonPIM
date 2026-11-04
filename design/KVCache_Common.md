# Key/value cache 공통 규칙

decode attention이 장치에 상주시킨 key/value cache를 어떻게 저장하고, 새 위치를 어떻게 보내고,
QK와 SV를 어떻게 실행하는지 정하는 target 공통 규칙이다. UPMEM과 Silent-PIM은 같은 규칙을 쓰고,
target마다 다른 값(계산 unit, 전송 단위, 폭)만 따로 정한다.

## 1. 목표와 조건

**내용**
cache 배치는 세 조건을 함께 만족해야 한다.

1. 계산 병렬: cache 행렬 하나의 위치들이 head group의 계산 unit들에 고르게 나뉘어, QK와 SV를 그
   unit들이 동시에 계산한다.
2. 전송 균등: 새 위치를 보낼 때 모든 전송 단위가 같은 양을, 연속으로 쓸 수 있는 크기로 받는다.
   0 padding을 받는 unit이 없다.
3. 같은 배치: 한 kernel 안에서 모든 계산 unit이 같은 unit 안 주소를 읽는다. 그래서 unit마다
   다른 주소를 계산하지 않고, 모든 bank가 같은 명령을 같은 주소에 실행하는 PIM에도 맞는다.

**근거**
- UPMEM scatter-gather 전송은 DPU 집합에 시작 위치 하나와 길이 하나만 받는다. 데이터가 모자라는
  DPU에는 0을 쓴다(`/usr/include/dpu/dpu.h` `dpu_push_sg_xfer`, `DPU_SG_XFER_DISABLE_LENGTH_CHECK`).
- Silent-PIM은 lane 4096개가 descriptor 하나로 같은 연산을 한다([Silent-PIM 설계](Silent-PIM_Design.md) §1.4).
  전송은 FPGA마다 thread 하나가 따로 한다([ModelRuntime 설계](ModelRuntime_Design.md) 전송 절).
- 회전 배치(cache 행렬마다 시작 unit을 한 칸씩 미는 배치)는 조건 1, 2를 만족하지만 kernel 안에서
  unit마다 주소가 달라 조건 3을 어긴다. 이 문서의 규칙은 회전을 쓰지 않는다.

**예시**

```text
조건 1 (가로)  cache 행렬 하나의 위치 → head group의 unit 전체에 고르게
조건 2 (세로)  같은 step에 생긴 새 위치들(모든 layer의 K, V) → 모든 전송 단위에 같은 양
조건 3 (주소)  kernel 하나 = 모든 unit이 같은 unit 안 offset을 읽음
```

## 2. 용어

**내용**
이 문서에서 쓰는 용어다. 수치 예는 llama2-7B(head 32개, layer 32개, head_dim 128), UPMEM 2048 DPU,
Silent-PIM FPGA 8장이다.

**근거**
- 채널을 계산 unit으로 쓰는 Silent-PIM 설계는 [AiMX 채널 unit](AiMX_ChannelUnits.md)에 있고 보류 상태다.
  이 문서의 Silent-PIM은 지금 동작하는 FPGA 단위 경로다.

**예시**

| 용어 | 뜻 | UPMEM | Silent-PIM |
|---|---|---|---|
| 위치 | KV cache의 token 번호 | 위치 0 ~ capacity−1 | 같음 |
| cache 행렬 | layer 하나 · K 또는 V 하나 · head 하나의 `[위치 수 × head_dim]` | head 하나에 64개 (layer 32 × K, V) | 같음 |
| 계산 unit | 입력 하나를 함께 받아 자기 데이터로 계산하는 단위 | DPU | FPGA (lane 4096개가 descriptor 하나로 동시에 계산) |
| 전송 단위 | host에서 독립적으로 데이터를 받는 단위 | DPU (scatter-gather 호출 하나가 모든 DPU에 같은 길이) | FPGA (DMA thread 하나) |
| head group | head 하나의 cache 행렬을 나눠 갖는 계산 unit들 | DPU 64개 (2048 ÷ 32) | FPGA 1장 (FPGA가 이어진 KV head를 통째로 가진다) |
| lane | Silent-PIM에서 출력 원소 하나를 맡는 MAC 칸 | 해당 없음 | FPGA당 4096개 |
| 폭 | 위치 방향으로 한 번에 연속해서 쓸 수 있는 최소 위치 수 | K 1, V 1 (위치 하나 = 연속 128 B) | K: Block Group 하나의 token 수, V 1 |
| flush | host에 모아 둔 새 위치들의 K, V를 장치로 보내는 일 | | |
| flush 위치 수 (`tail`) | 한 번에 보내는 위치 수 | 64 | `512 ÷ FPGA당 KV head 수` (FPGA 8장, Llama-2: 128) |
| S (확률) | softmax 결과 `p_h[위치]`, SV의 입력 | INT8 | BF16 |

## 3. 계산 형태

**내용**
GEMV 행렬은 host 저장 순서를 그대로 두는 형태로 표현한다. 행렬의 연속 축(host 메모리에서 이웃한
원소가 놓이는 축, stride 1)이 축소 축이면 matrix-vector(`linalg.matvec`, `y = W · x`), 출력 축이면
vector-matrix(`linalg.vecmat`, `y = x · W`)다. 이 규칙은 모든 GEMV에 같다.

- QK: `score = K · q`, 행렬 `K[위치, feature]`의 연속 축 feature가 축소 축이므로 matrix-vector다.
- SV: `out = p · V`, 행렬 `V[위치, feature]`의 연속 축 feature가 출력 축이므로 vector-matrix다.

입력은 Common IR의 배포 op로 표현한다. QK의 `q_h`는 위치 축과 무관하므로 head group 전체에
broadcast한다. SV의 `p_h`는 위치 축을 따라 나뉘므로 unit마다 자기 위치 몫만 보내고(scatter), unit별
부분합은 host가 더한다(combine).

**근거**
- MLIR linalg의 `linalg.matvec`(`y[m] = Σ_k A[m,k]·x[k]`)과 `linalg.vecmat`(`y[n] = Σ_k x[k]·A[k,n]`)은
  모두 표준 named op다.
- `pim.broadcast`는 `shared_over`가 있는 입력, `pim.scatter`는 공유 없는 입력, `pim.combine`은 K partial의
  결합이다([PIM Common IR 설계](PIMCommonIR_Design.md) §2).
- 연속 축은 template 생성 시점에 정적 stride로 알 수 있다
  (`pim_backend/torch_backend/template.py` `PIMTemplateKernel`, `lowering.generate_pim_gemv_template`).
- kernel은 compile 때 받은 operand의 stride로 형태를 정한다. 그래서 GEMV의 전치 cache operand(QK의 `Kᵀ`)는
  host cache window의 전치 view로 compile한다(`torch_backend/model.py` `PIMKernel.prepare`). 이어 붙인
  weight는 업로드 때 만드는 행 우선 행렬과 같은 배치로 compile한다.

**예시**

| GEMV | torch 식 | 행렬 (host 저장) | 연속 축 | 축소 축 | 형태 |
|---|---|---|---|---|---|
| decode weight (하나) | `x · Wᵀ` | `W [출력, 입력]` (checkpoint weight의 전치 view) | 입력 | 입력 | matrix-vector |
| decode weight (packing 규칙 ②로 이어 붙임) | `x · B` | `B [입력, 출력]` (`ConcatenatedWeight`, 열 방향으로 이은 행 우선 행렬) | 출력 | 입력 | vector-matrix |
| QK | `q · Kᵀ` | `K [위치, feature]` | feature | feature | matrix-vector |
| SV | `p · V` | `V [위치, feature]` | feature | 위치 | vector-matrix |

```text
Common IR (두 target 공통)
QK:  pim.broadcast(q_h)              → linalg.matvec(K[위치, feature], q_h) → pim.gather(score)
SV:  pim.scatter(p_h, 위치 축 분할)  → linalg.vecmat(p_h, V[위치, feature]) → pim.combine(add)
```

## 4. 저장

**내용**
1. 원본: host cache `[KV head, 위치, head_dim]`가 원본이다. 위치는 token 순서 그대로이고 원소 type은
   target 장치의 type이다(UPMEM INT8, Silent-PIM BF16).
2. 배정: cache 행렬 하나는 그 head의 head group에 위치 방향으로 나뉜다. 전송 단위 사이에서는 폭
   단위로 돌아가며 배정하고, 한 전송 단위 안의 계산 unit 사이에서는 연속 구간으로 배정한다.
3. memory table: cache 영역의 행은 unit 안 offset이다. 같은 행은 모든 unit에서 같은 offset이다.
4. host 열: 행마다 unit별 host 주소를 둔다. 장치 안 순서가 host 순서와 같으면 host cache의 줄을
   직접 가리키고, 다르면 staging(장치 순서로 다시 놓은 host 사본)을 가리킨다.

kernel이 보는 행렬의 위치 순서는 target이 정한다. 돌아가며 배정하면 한 unit의 위치가 띄엄띄엄이므로,
kernel의 행 순서를 "unit 우선"으로 다시 놓아 한 unit의 위치가 tile 하나가 되게 한다. 그러면 cache
kernel이 round 1개, launch 한 번이다. score와 `p`의 순서는 host가 맞춘다.

**근거**
- Common IR의 tile 번호는 round 번호 × 분할 수 + device 번호이고 tile은 연속 위치 구간이다
  (`lib/Conversion/TTSharedToPIM/PIMMapDevicesPass.cpp` `scheduleLoop`). 순서를 다시 놓지 않으면 unit
  안 위치마다 round가 하나씩 생긴다.
- tile 안 원소 순서는 access 축 순서를 따른다(`lib/Conversion/PIMToUPMEM/PIMToUPMEMPass.cpp` `buildDMA`
  주석 "타일 축은 원본 버퍼의 rank이며 Common pim.access와 pim.place가 확정한 순서").

**예시**

```text
위치 배정 (head h. UPMEM capacity 2048, Silent-PIM capacity 1152)

UPMEM (전송 단위 = DPU, head group 64개, 폭 1)
  위치 p → DPU (p mod 64), DPU 안 순번 j = p ÷ 64
  DPU 5: 위치 5, 69, 133, …, 1989   (순번 j의 위치 = j × 64 + 5, j = 0 ~ 31)
  kernel이 보는 행 순서: [DPU 0의 위치들][DPU 1의 위치들] … [DPU 63의 위치들]

Silent-PIM (전송 단위 = 계산 unit = FPGA, FPGA당 KV head 4개, 폭 128)
  head 하나의 모든 위치가 FPGA 한 장에 있다
  V : 위치 p → B 행 p
  Kᵀ: 위치 p → Group p ÷ 128의 열 (행은 feature)
  kernel이 보는 열 순서: Group마다 head 4개가 token 128개씩 나란하다 (§8)
```

## 5. flush

**내용**
flush 위치 수는 모든 전송 단위가 같은 양을 연속으로 쓸 수 있는 크기로 받는 최소 위치 수다.

**flush 위치 수 = 폭 × head 하나의 위치가 걸쳐 있는 전송 단위 수**

- prefill이 끝나면 prompt 위치 중 flush 위치 수의 배수까지를 한 번에 보내고, 나머지는 host에 둔다.
- decode에서는 host에 남은 위치가 flush 위치 수가 될 때마다 그 위치들을 보낸다.
- host에 남은 위치는 CPU가 attention을 계산한다. 최대 (flush 위치 수 − 1)개다.
- capacity는 target의 capacity 단위(`kv_capacity_unit`)의 배수로 올린다. 올린 위치는 mask가 가린다.
  UPMEM은 DPU당 위치 수가 Group 16의 배수여야 하므로 16 × head당 DPU 수, Silent-PIM은 flush 위치 수다.
- Silent-PIM은 prompt 위치를 나머지 없이 모두 보낸다. Group 하나를 다 채우기 전에 보내면 그 Group을 host
  값으로 통째로 다시 쓰므로, flush 위치 수는 저장 배치가 강제하는 값이 아니라 전송 주기다.

**근거**
- decode는 장치 쪽 유효 위치를 `arange(capacity) < flushed`로 가린다
  (`pim_backend/torch_backend/examples/upmem/e2e/llama_generation.py` `decode_inputs`).
- host에 남은 위치 수는 decode graph의 tail 크기로 compile 시점에 정해진다
  (`examples/upmem/e2e/llama_generation.py` `kv_plan`, `examples/aimx/llama_decode.py` `flush_tokens`).

**예시**

| target | 폭 | head 하나가 걸친 전송 단위 수 | flush 위치 수 | host에 남는 최대 위치 |
|---|---|---|---|---|
| UPMEM 512 DPU | 1 | 16 | 16 | 15 |
| UPMEM 1024 DPU | 1 | 32 | 32 | 31 |
| UPMEM 2048 DPU | 1 | 64 | 64 | 63 |
| UPMEM 4096 DPU | 1 | 128 | 128 | 127 |
| Silent-PIM FPGA 1장, Llama-2 (KV head 32개) | 16 | 1 | 16 | 15 |
| Silent-PIM FPGA 8장, Llama-2 (FPGA당 KV head 4개) | 128 | 1 | 128 | 127 |
| Silent-PIM FPGA 8장, Llama-3 (FPGA당 KV head 1개) | 512 | 1 | 512 | 511 |

```text
UPMEM, prompt 1000, tail 16
  prefill이 보내는 위치   [0, 992)     992 = (1000 ÷ 16, 내림) × 16
  처음 host에 남는 위치   [992, 1000)  8개
  decode                  host에 16개가 모일 때마다 보냄
```

## 6. 실행 흐름

**내용**
decode step 하나, layer 하나의 attention은 두 target에서 같은 순서로 실행된다. 아래 그림은 UPMEM이고,
Silent-PIM은 head의 모든 위치가 FPGA 한 장에 있어 SV의 host 합이 없다(§8).

**근거**
- QK는 각 unit이 자기 위치의 score를 feature 128개에 걸쳐 끝까지 더하므로 host reduction이 없다.
  SV는 축소 축(위치)이 unit들에 나뉠 때만 unit별 부분합을 host가 더한다.

**예시**

```text
host                                  head h의 head group
q_h, k_new, v_new (weight GEMV)
host cache[위치]에 k_new, v_new 기록
          ── QK: q_h broadcast ──▶    unit마다 score[자기 위치] = K[자기 위치] · q_h
          ◀── score gather ───────
score를 위치 순서로 맞춤 + host에 남은 위치의 score
softmax → p_h
          ── SV: p_h[자기 위치] ──▶   unit마다 부분합 = p_h[자기 위치] · V[자기 위치]
          ◀── 부분합 gather ──────
부분합을 더함 + host에 남은 위치의 기여 → out_h
host에 남은 위치가 tail개가 되면 flush
```

## 7. UPMEM 대응

**내용**
계산 unit과 전송 단위가 모두 DPU다. 폭 1로 DPU 사이에 돌아가며 배정한다. QK 행렬 tile(matrix-vector)과
SV 행렬 tile(vector-matrix)이 모두 `[위치, feature]`라서, 새 위치 하나는 K와 V 모두 연속 128 B 한 줄이다.
host 열은 K, V 모두 host cache의 줄을 직접 가리키고 staging이 없다.

**근거**
- DPU matrix-vector는 tile을 `an[_m * K + _k]`로 읽는다(`lib/Target/UPMEM/UPMEMToDevice.cpp` `emitMatvec`).
  vector-matrix는 tasklet이 출력 열을 나눠 맡고 행마다 `x[k] × W[k × N + n]`을 누적한다.
- QK access tile은 위치 16 × feature 128(2 KB)이고 한 행이 위치 하나다.
- DPU당 위치 수는 Group 16의 배수다(`UPMEMModel.KV_GROUP`). 그래서 capacity는 16 × head당 DPU 수의 배수이고,
  2048 DPU에서는 1024 단위다(prompt 1024 + 출력 128 → capacity 2048).
- config는 `UPMEMModel.resident_operand_config`가 정하고 round는 1이다:
  QK `(8,1,16, 2,1,8, R/16,1,1, 64,1,1)`, SV `(8,1,16, 16,1,1, 1,1,R/16, 1,1,64)` (R = DPU당 위치 수).

**예시** — DPU 5, head 0, capacity 2048 (DPU당 위치 32개)

```text
DPU 5 MRAM cache 영역 (행렬 우선 배치)
[layer0 K: 32줄 × 128 B][layer0 V: 32줄 × 128 B][layer1 K] … [layer31 V]   = 64 × 4 KB
 줄 j = 위치 j × 64 + 5의 feature 0 ~ 127 (host cache 한 줄과 같은 순서)

memory table 행 (layer, K 또는 V, 순번 j) → offset = 그 행렬 시작 + j × 128
host 열: DPU d → host cache[layer][K 또는 V][head(d)][위치 j × 64 + d]

flush (64 step마다): DPU마다 행렬 64개 × 1줄 = 8 KB, 모든 DPU 같은 offset
                     scatter-gather 호출 64번 (행렬마다 1번), 2048 DPU 합 16 MiB, 0 없음
QK: q_0 (128 B) → DPU 0 ~ 63 broadcast,  DPU 5가 score 32개 완성 → host가 위치 순서로 맞춤
SV: p_0[위치 5, 69, …] (32 B) → DPU 5,  DPU 5가 부분합[128] → host가 DPU 64개의 부분합을 더함
```

## 8. Silent-PIM 대응

**내용**
계산 unit과 전송 단위가 모두 FPGA다. FPGA 하나가 이어진 KV head `h`개를 통째로 갖고, 그 head들의 GEMM을
하나로 묶는다. Q와 S는 A의 행으로 쌓고(0 padding 없음), 출력 행마다 자기 head의 열만 쓴다. K와 V는 padding
없이 B 행(4096열, 8 KB)을 채우며, 둘의 차이는 전치 여부뿐이다.

- V(SV): kernel `(M, h × head_dim, C)`. 행 = token, 열 = head × 원소. Group n은 layer의 V 폭이다.
- Kᵀ(QK): kernel `(M, h × C, head_dim)`. 행 = 원소, 열은 Group마다 head `h`개가 token `512 ÷ h`개씩 나란하다.
  Group n은 512, Tile n은 `h × C ÷ 512`다.
- layer 공유: layer 하나가 B 행의 Group n열을 쓴다. `4096 ÷ Group n`개 layer가 한 메모리 영역의 행을 나눠 쓰고,
  layer i는 그 행의 열 `(i mod 공유 수) × Group n`부터 읽는다. 모든 FPGA의 배치가 같다.
- 전송: 새 token을 FPGA별 host 버퍼에 쓴 뒤 그 token이 든 B 행을 8 KB 단위로 보낸다. 같은 영역을 쓰는 layer들의
  행은 offset이 같으므로 한 번만 보낸다. V는 token마다 1행, Kᵀ는 token이 든 Group마다 head_dim행이다.
- batch: Group n으로 정해진다. Kᵀ는 언제나 8이다(`AiMXModel.kernel_target`).
- 출력 C: Group을 한 행에 옆으로 이어 저장한다. 행 stride는 8 KB 그대로다.

**근거**
- FPGA 1 시험 `~/kangmlee/Experiment/KVLayout/kv_layout.c`(batch 8): 1 KB 배수 시작 열을 정확히 읽고, A = 0인 MAC이
  읽는 B 값은 결과를 바꾸지 않으며, C를 옆으로 이어 저장해도 bit가 같다.
- 시작 주소는 1 KB 배수만 확인했다. 그래서 V 폭이 512열보다 좁은 경우(Llama-3 FPGA 4장, 8장)는 layer별 영역을
  쓰고 남는 열은 padding이다.
- MAC 길이는 256행 배수여야 해서 Kᵀ(head_dim 128)는 Group마다 A = 0인 MAC이 절반이다
  ([Silent-PIM 설계](Silent-PIM_Design.md) §5.4). Kᵀ의 출력 행마다 자기 head 열만 쓰므로 유효 lane은 V와 같은 방식으로 줄어든다.
- FPGA 1 실측(Llama-2, 32 layer, C = 1152): 이전 코드와 token이 같고 logits 오차도 소수 넷째 자리까지 같다. QK는
  호출당 2.35 ms에서 6.19 ms로 늘었다. FPGA 8장은 계산값이고 측정하지 않았다.
- 채널 unit lowering은 보류 상태다([AiMX 채널 unit](AiMX_ChannelUnits.md)).

**예시** — FPGA 8장, Llama-2, capacity 1152 (FPGA당 KV head 4개, layer 8개가 한 영역)

```text
Kᵀ 영역 (FPGA 한 장, 영역 4개 × 1152행 × 8 KB = 36 MiB)     열 512개씩 layer 8개
          layer 0                         layer 1
행 0~127   │ h0 128열 │ h1 │ h2 │ h3 │      │ h0 │ h1 │ h2 │ h3 │ ...   token 0~127
행 128~255 │ h0 128열 │ h1 │ h2 │ h3 │      │ h0 │ h1 │ h2 │ h3 │ ...   token 128~255

V 영역 (영역 4개 × 1280행 × 8 KB = 40 MiB, Group 256행 × 5)
           layer 0             layer 1
token 0    │ h0 ~ h3 512열 │   │ h0 ~ h3 512열 │ ...
token 1    │ h0 ~ h3 512열 │   │ h0 ~ h3 512열 │ ...

flush (128 step마다): Kᵀ 영역 4개 × 128행, V 영역 4개 × 128행 = 8 MiB, FPGA 8장이 동시에
QK: A = 쿼리 head 4행 × 128 → 출력 Group 9개 (8행 × 512열), 행 r은 자기 head의 token 열만 쓴다
SV: A = 쿼리 head 4행 × C   → 출력 8행 × 512열, 행 r은 자기 head의 원소 열만 쓴다
```

| FPGA 수 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Llama-2 V 폭 / 영역 공유 layer / flush 위치 수 | 4096 / 1 / 16 | 2048 / 2 / 32 | 1024 / 4 / 64 | 512 / 8 / 128 |
| Llama-3 V 폭 / 영역 공유 layer / flush 위치 수 | 1024 / 4 / 64 | 512 / 8 / 128 | 256 / 1 / 256 | 128 / 1 / 512 |
| Kᵀ 영역 공유 layer (모든 경우) | 8 | 8 | 8 | 8 |

## 9. 두 target 비교

**내용**
공통 규칙(계산 형태, 저장, flush 식, 실행 흐름)은 같고, target 값만 다르다.

**근거**
- 7절, 8절의 정리다.

**예시**

| 항목 | UPMEM | Silent-PIM |
|---|---|---|
| 계산 unit / head group | DPU / 64개 | FPGA / 1장 (KV head 여러 개를 함께) |
| 위치 배정 | DPU 사이 폭 1 순환 | FPGA 한 장에 head 전체 |
| QK 입력 `q_h` | DPU 64개에 broadcast | A의 행으로 쌓음 |
| SV 입력 `p_h` | DPU마다 자기 위치 몫 | A의 행으로 쌓음 |
| K 장치 배치 / host 열 | 행 = 위치 / host cache 줄 | 행 = feature, 열 = Group × head × token / FPGA별 host 버퍼 |
| V 장치 배치 / host 열 | 행 = 위치 / host cache 줄 | 행 = 위치, 열 = head × feature / FPGA별 host 버퍼 |
| 영역 공유 | 없음 (layer마다) | layer 여러 개가 B 행을 나눠 씀 |
| flush 위치 수 / 한 번의 양 | 64 / 16 MiB (INT8) | 128 / FPGA당 8 MiB (BF16, FPGA 8장, Llama-2) |
| host reduction | QK 없음, SV 64개 합 | 없음 |
| host 순서 맞춤 | score, `p`를 순환 순서로 | 출력 행마다 자기 head 열 선택 |
| GQA | instance = query head, KV 사본이 group 수만큼 | query 행을 더 쌓음 (같은 KV head를 읽는 행) |

## 10. 구현 단계와 확인할 것

**내용**
단계마다 계획 → 승인 → 수정으로 진행한다.

**근거**
- vector-matrix는 Common IR 변경이므로 1단계에서 AiMX lowering도 같은 op를 받아야 Silent-PIM의 지금
  경로가 유지된다.

**예시**

| 단계 | 내용 | 대상 | 상태 |
|---|---|---|---|
| 1 | vector-matrix: template, Common IR 형성, UPMEM·AiMX lowering (problem·config 의미는 matvec과 같아 autotuner는 그대로) | 공통 | 완료 (UPMEM 2048 DPU token 일치 확인) |
| 2 | UPMEM cache: 회전 제거, 폭 1 순환 배정, unit 우선 행 순서, 행 단위 memory table, flush | UPMEM | 완료 (llama2 2048 DPU 17·70 step token 일치, 첫 step 전송 183.5 ms, flush 한 번 43.1 ms) |
| 3 | flush 위치 수와 capacity 단위를 target hook으로(`kv_flush_positions`, `kv_capacity_unit`), 예제의 tail·capacity·prompt 나머지 | 공통 | 완료 (UPMEM 예제, tail 64, capacity 2048) |
| 4 | Device `write_kv`를 없애고 전송을 Session으로 통일(`prepare_kv`, `kv_row` 항목) | 공통 | AiMX 완료, UPMEM 실행 확인 전 |
| 5 | Silent-PIM 행 채우기: layer 공유, Kᵀ 실제 tensor, batch 규칙, B 행 Group k 크기, C를 한 행에 이어 저장 | Silent-PIM | 완료 (FPGA 1, Llama-2 32 layer token 일치) |
| 6 | Silent-PIM 채널 unit | Silent-PIM | 보류 |

| 확인할 것 | 대상 |
|---|---|
| flush 한 번(scatter-gather 호출 64번, 16 MiB) 43.1 ms의 나머지 구성 | UPMEM |
| `write_kv` 공통화 뒤 decode token 일치 (`scripts/experiments/run_upmem_decode.sh`) | UPMEM |
| FPGA 8장 step mean 실측. 계산값은 약 170~173 ms, 이전 코드 실측은 175.2 ms | Silent-PIM |
| 쓰지 않은 B 행이 NaN, Inf bit일 때 A = 0 MAC의 출력. 유한한 값만 시험했다 | Silent-PIM |
| V 폭이 512열보다 좁은 경우의 공유. 시작 주소 256 B, 512 B 시험이 먼저 필요하다 | Silent-PIM |
