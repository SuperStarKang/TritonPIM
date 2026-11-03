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
- Silent-PIM의 채널, stripe, vecA 사실은 [AiMX 채널 unit](AiMX_ChannelUnits.md) §1의 FPGA 실측이다.

**예시**

| 용어 | 뜻 | UPMEM | Silent-PIM |
|---|---|---|---|
| 위치 | KV cache의 token 번호 | 위치 0 ~ capacity−1 | 같음 |
| cache 행렬 | layer 하나 · K 또는 V 하나 · head 하나의 `[위치 수 × head_dim]` | head 하나에 64개 (layer 32 × K, V) | 같음 |
| 계산 unit | 입력 하나를 함께 받아 자기 데이터로 계산하는 단위 | DPU | 채널 (lane 256개가 같은 입력으로 동시에 계산) |
| 전송 단위 | host에서 독립적으로 데이터를 받는 단위 | DPU (scatter-gather 호출 하나가 모든 DPU에 같은 길이) | FPGA (DMA thread 하나) |
| head group | head 하나의 cache 행렬을 나눠 갖는 계산 unit들 | DPU 64개 (2048 ÷ 32) | 채널 4개 (128 ÷ 32), 한 FPGA 안 |
| lane | Silent-PIM에서 출력 원소 하나를 맡는 MAC 칸 | 해당 없음 | 채널당 256개 |
| stripe | Silent-PIM 메모리 한 행(8 KB)에서 채널 하나의 몫. 32 B = BF16 16개 = lane 16개 | 해당 없음 | 512 B 구간마다 stripe 16개 (채널 0 ~ 15) |
| vecA | Silent-PIM에서 MAC 한 step에 채널의 lane들이 함께 받는 입력 vector | 해당 없음 | 채널마다 다른 값 가능 (실측 PASS) |
| 폭 | 위치 방향으로 한 번에 연속해서 쓸 수 있는 최소 위치 수 | K 1, V 1 (위치 하나 = 연속 128 B) | K 16 (stripe 하나), V 1 |
| flush | host에 모아 둔 새 위치들의 K, V를 장치로 보내는 일 | | |
| flush 위치 수 (`TAIL`) | 한 번에 보내는 위치 수 | 64 | 16 |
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

Silent-PIM (전송 단위 = FPGA, 그 안의 채널 4개)
  위치 p → 채널 (p ÷ 288)
  채널 0: 위치 0 ~ 287,  채널 1: 288 ~ 575,  채널 2: 576 ~ 863,  채널 3: 864 ~ 1151
  kernel이 보는 행 순서: 위치 순서 그대로
```

## 5. flush

**내용**
flush 위치 수는 모든 전송 단위가 같은 양을 연속으로 쓸 수 있는 크기로 받는 최소 위치 수다.

**flush 위치 수 = 폭 × head 하나의 위치가 걸쳐 있는 전송 단위 수**

- prefill이 끝나면 prompt 위치 중 flush 위치 수의 배수까지를 한 번에 보내고, 나머지는 host에 둔다.
- decode에서는 host에 남은 위치가 flush 위치 수가 될 때마다 그 위치들을 보낸다.
- host에 남은 위치는 CPU가 attention을 계산한다. 최대 (flush 위치 수 − 1)개다.
- capacity는 target의 capacity 단위(`kv_capacity_unit`)의 배수로 올린다. 올린 위치는 mask가 가린다.
  UPMEM은 DPU당 위치 수가 Group 16의 배수여야 하므로 16 × head당 DPU 수, Silent-PIM은 16이다.

**근거**
- decode는 장치 쪽 유효 위치를 `arange(capacity) < flushed`로 가린다
  (`pim_backend/torch_backend/examples/upmem/e2e/llama_generation.py` `decode_inputs`).
- host에 남은 위치 수는 decode graph의 tail 크기로 compile 시점에 정해진다(같은 파일 `TAIL`).

**예시**

| target | 폭 | head 하나가 걸친 전송 단위 수 | flush 위치 수 | host에 남는 최대 위치 |
|---|---|---|---|---|
| UPMEM 512 DPU | 1 | 16 | 16 | 15 |
| UPMEM 1024 DPU | 1 | 32 | 32 | 31 |
| UPMEM 2048 DPU | 1 | 64 | 64 | 63 |
| UPMEM 4096 DPU | 1 | 128 | 128 | 127 |
| Silent-PIM FPGA 8장 | 16 | 1 | 16 | 15 |

```text
prompt 1000, TAIL 16
  prefill이 보내는 위치   [0, 992)     992 = (1000 ÷ 16, 내림) × 16
  처음 host에 남는 위치   [992, 1000)  8개
  decode                  host에 16개가 모일 때마다 보냄
```

## 6. 실행 흐름

**내용**
decode step 하나, layer 하나의 attention은 두 target에서 같은 순서로 실행된다.

**근거**
- QK는 각 unit이 자기 위치의 score를 feature 128개에 걸쳐 끝까지 더하므로 host reduction이 없다.
  SV는 축소 축(위치)이 unit들에 나뉘므로 unit별 부분합을 host가 더한다.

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
host에 남은 위치가 TAIL개가 되면 flush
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
계산 unit은 채널, 전송 단위는 FPGA다. head 하나에 같은 FPGA의 채널 4개를 주고, 위치를 채널 사이에
연속 구간으로 나눈다. 하드웨어는 언제나 lane = 출력, 행 = 축소 축이므로 장치 배치가 정해진다.

- K(QK, 출력 = 위치): 행 = feature, lane = 위치. 새 위치는 128행에 2 B씩 흩어지므로 위치 16개(stripe
  하나)씩 host에서 전치한 staging으로 보낸다.
- V(SV, 출력 = feature): 행 = 위치, lane = feature. 새 위치 하나가 한 행이고 host BF16 순서와 같다.
- QK: `q_h`를 그 head 채널 4개의 vecA stripe에 같은 값으로 쓴다(broadcast).
- SV: 채널마다 자기 위치 구간의 `p_h`를 vecA stripe에 쓴다(scatter). 채널 부분합 4개를 host가 더한다.

vector-matrix는 Silent-PIM에서 GEMM batch 1(행렬 = B 그대로)과 같은 모양이다. 지금 matrix-vector over
`Vᵀ`도 장치에는 `V`(행 = 위치)로 저장하므로 물리 배치는 같고, stage의 전치 표시만 없어진다.

**근거**
- 채널마다 다른 vecA는 host가 Arel(vecA를 채널별 stripe로 담는 host 쪽 배치)에 직접 쓰면 가능하다.
  출력과 B 열의 채널은 stripe `(lane ÷ 16) mod 16`이다([AiMX 채널 unit](AiMX_ChannelUnits.md) §1).
- GEMV는 lane이 출력 방향이 되도록 행렬을 전치해 저장한다([Silent-PIM 설계](Silent-PIM_Design.md) §5.5).
- 채널 unit lowering은 보류 상태다. 지금 동작하는 경로는 unit = FPGA, 규칙 ④/⑤(0으로 채워 KV head를
  묶음)다([TorchIntegration](TorchIntegration.md) §2.7).

**예시** — FPGA 0, head 0 = 채널 0 ~ 3, capacity 1152 (채널당 위치 288개)

```text
메모리 한 행 (8 KB) = 512 B 구간 16개, 구간마다 stripe 16개 (32 B, 채널 0 ~ 15)
채널 g의 lane 256개 = 모든 구간의 stripe g

K (layer 0, head 0, 채널 0)                 V (layer 0, head 0, 채널 0)
행 = feature 0 ~ 127, lane = 위치 0 ~ 287    행 = 위치 0 ~ 287, lane = feature 0 ~ 127

flush (16 step마다, 위치 p0 ~ p0+15, 채널 c = p0 ÷ 288)
  K: 128행 × stripe 1개 (32 B) = 4 KB, 전치 staging
  V:  16행 × stripe 8개 (32 B) = 4 KB, host V 줄 그대로
  FPGA 하나: head 4개 × layer 32 × 8 KB = 1 MiB, FPGA 8장이 동시에
QK: Arel stripe 0 ~ 3 ← q_0 → 채널 c가 score[자기 위치 288개] → host가 이어 붙임
SV: Arel stripe c ← p_0[288c, 288c + 288) → 채널 c가 부분합[128] → host가 4개를 더함
```

## 9. 두 target 비교

**내용**
공통 규칙(계산 형태, 저장, flush 식, 실행 흐름)은 같고, target 값만 다르다.

**근거**
- 7절, 8절의 정리다.

**예시**

| 항목 | UPMEM | Silent-PIM |
|---|---|---|
| 계산 unit / head group | DPU / 64개 | 채널 / 4개 (FPGA 1장 안) |
| 위치 배정 | DPU 사이 폭 1 순환 | 채널 사이 연속 구간 |
| QK 입력 `q_h` | DPU 64개에 broadcast | 채널 4개의 vecA stripe에 같은 값 |
| SV 입력 `p_h` | DPU마다 자기 위치 몫 | 채널마다 자기 위치 몫 |
| K 장치 배치 / host 열 | 행 = 위치 / host cache 줄 | 행 = feature, lane = 위치 / 전치 staging |
| V 장치 배치 / host 열 | 행 = 위치 / host cache 줄 | 행 = 위치, lane = feature / host cache 줄 |
| flush 위치 수 / 한 번의 양 | 64 / 16 MiB (INT8) | 16 / 8 MiB (BF16) |
| host reduction | QK 없음, SV 64개 합 | QK 없음, SV 4개 합 |
| host 순서 맞춤 | score, `p`를 순환 순서로 | 구간을 이어 붙임 |
| GQA | instance = query head, KV 사본이 group 수만큼 | instance = KV head, query 행을 batch로 쌓음 |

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
| 4 | Silent-PIM 채널 unit: micro-benchmark 확인 후 lowering, stub, 배정 | Silent-PIM | 대기 |

| 확인할 것 | 대상 |
|---|---|
| flush 한 번(scatter-gather 호출 64번, 16 MiB) 43.1 ms의 나머지 구성 | UPMEM |
| stripe(32 B, 행 pitch 8 KB) 쓰기를 pitch 전송 하나로 할 수 있는가 | Silent-PIM |
| 채널 unit QK batch 4 묶음의 실행 시간 | Silent-PIM |
