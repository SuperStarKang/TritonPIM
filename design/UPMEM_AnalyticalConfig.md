# UPMEM analytical config: 수식과 도출

측정 없이 kernel class마다 config 하나를 정하는 규칙이다. autotuning과 같은 e2e를 config 출처만
바꿔 비교하려고 만들었다(`--config-source analytical`). 대상은 weight GEMM, attention activation
GEMM(prefill), decode weight GEMV다. decode에서 장치의 key/value cache를 읽는 GEMV(cache GEMV)는
대상이 아니다. 그 config는 target의 cache 규칙이 정하고 compile_model이 탐색 경로로 측정한다(7.5절).

| 항목 | 값 |
|---|---|
| 모델 | Llama-2-7B, Llama-3-8B, W8A8 (int8 × int8 → int32) |
| phase | prefill 1024 token, decode (prompt 1024 + 생성 128 token → cache capacity 2048 위치, 7.5절) |
| 장치 | DPU 2048개, tasklet 16, WRAM Block Group 한도 46,680 B, MRAM 62,914,560 B (60 MiB) |
| 코드 | [analytical_configs.py](../pim_backend/torch_backend/examples/upmem/analytical_configs.py) (`KernelKey.label()` → `PIMConfig`, cache GEMV entry 없음), `compile_model(configs=)` |

---

## 1. 기호

**내용**

문제의 축 크기와 config의 네 계층을 아래 기호로 쓴다. GEMV(decode의 M=1 GEMM)는 출력 feature를 M,
축소 축을 K로 두는 matvec 문제(`PIMProblem.matvec`)이고 n축 값은 모두 1이다. 문제와 config의 의미는
이것 하나지만, 50aae02부터 device 계산 leaf는 compile된 행렬의 연속 축에 따라 갈린다. 축소 축이 연속이면
`linalg.matvec`(행렬 `[M, K]`), 출력 축이 연속이면 `linalg.vecmat`(행렬 `[K, M]`)이다. Llama 예제의 decode
weight GEMV는 모두 vecmat이고, cache GEMV는 QK가 matvec, SV가 vecmat이다.

**근거**

- [types.py](../pim_backend/autotuner/types.py) `PIMConfig`, `pim_hierarchy`.
- [execution.py](../pim_backend/torch_backend/execution.py) `gemm_problem`: m = 1인 GEMM은 matvec(n, k)가 된다.
- [lowering.py](../pim_backend/torch_backend/lowering.py) `generate_pim_gemv_template`: 행렬의 출력 축
  stride가 1이고 k 축 stride가 1이 아니면 vecmat이다.
- [llama_workloads.py](../pim_backend/torch_backend/examples/upmem/e2e/llama_workloads.py)
  `CheckpointInt8Linear`: weight를 `[K, N]` 연속으로 저장한다. decode의 `x[1, K] @ W[K, N]`에서 행렬의 연속 축은
  출력 축 N이다. packing으로 이어 붙인 weight(`ConcatenatedWeight`)도 `PIMKernel.prepare`가 연속 `[K, N]`
  배치로 compile한다.
- `PIMKernel.prepare`: 전치 cache operand(QK의 K^T)는 cache window `[위치, head_dim]`의 전치 view로 compile하므로
  연속 축이 축소 축(head_dim)이다 → matvec. SV의 V window `[위치, head_dim]`은 출력 축(head_dim)이 연속 → vecmat.

**예시**

| 기호 | 뜻 |
|---|---|
| X = (M, N, K) | 문제 크기. `X_a`는 축 a ∈ {m, n, k}의 크기 |
| I | instance 수 (attention head 묶음). weight kernel은 1 |
| L | layer 수 (32) |
| B, G, T, P | Block, Group, Tile, Partition. matmul B = (8, 16, 16), GEMV B = (8, 1, 16) |
| a = (a_m, a_n, a_k) | Block Group 크기 = B·G (WRAM에 놓이는 tile) |
| E = (E_m, E_n, E_k) | Execution Tile 크기 = B·G·T (DPU 하나의 MRAM slot) |
| U | instance 하나가 쓰는 DPU 수 = P_m·P_n·P_k |
| e = (e_m, e_n, e_k) | DPU 하나가 맡는 크기 = X / P (padding이 0일 때 E와 같음) |
| ν₂(x) | x를 나누는 2의 최대 지수 (예: ν₂(22528) = 11) |

---

## 2. 계층 산술과 유효 조건

**내용**

config는 아래 계층 산술을 거쳐 round 수와 slot 크기가 정해진다. 그다음 정적 제약(V1~V9)을 모두
통과해야 한다. analytical config는 측정 전에 `ConstraintEngine.check`에 model-kernel 제약을 더해
검사하고(V1~V7, V9), 통과하지 못하면 이유를 담아 `ValueError`를 낸다. V8은 layer를 compile할 때
검사한다(2.1절).

**근거**

- [constraints.py](../pim_backend/autotuner/constraints.py) `ConstraintEngine.check` (V1~V5).
- [model_policy.py](../pim_backend/torch_backend/model_policy.py) `kernel_constraint` (V6, V7, V9).
- [execution.py](../pim_backend/torch_backend/execution.py) `select_layer_config` (V8, 그리고 V9를 한 번 더).
- [model.py](../pim_backend/autotuner/model.py) `UPMEMModel.group_reason`: tasklet은 출력 m 행을 똑같이 나눈다.
- [model.py](../pim_backend/autotuner/model.py) `UPMEMModel.resident_operand_reason`: cache GEMV의 config가
  `resident_operand_config`와 같아야 한다(V9, 7.5절).

**예시**

```text
a_a      = B_a · G_a
groups_a = ⌈X_a / a_a⌉
tiles_a  = ⌈groups_a / T_a⌉
rounds_a = ⌈tiles_a / P_a⌉
E_a      = B_a · G_a · T_a
```

| 번호 | 조건 |
|---|---|
| V1 | G_a ≤ ⌈X_a / B_a⌉, T_a ≤ groups_a, P_a ≤ tiles_a |
| V2 | a_m ≡ 0 (mod 16) — tasklet 16개가 같은 행 수 |
| V3 | WRAM: matmul a_m·a_k + a_k·a_n + 4·a_m·a_n ≤ 46,680, GEMV a_m·a_k + a_k + 4·a_m ≤ 46,680 |
| V4 | MRAM: kernel 하나의 A + B + C slot ≤ 62,914,560 |
| V5 | U ≤ 2048 |
| V6 | weight·cache kernel(label `weight`, `kv`)은 Π rounds = 1, activation kernel은 Π rounds ≤ 4 |
| V7 | cache kernel은 I·U ≤ 2048 |
| V8 | 함께 도는 instance 수 = min(I, ⌊2048 / U⌋), batch round = ⌈I / 함께 도는 instance 수⌉. weight kernel은 I = 1이고 Π rounds = 1, cache kernel은 Π rounds = 1이고 batch round = 1 |
| V9 | cache kernel의 config = `UPMEMModel.resident_operand_config` (`resident_operand_reason`, 7.5절) |

### 2.1 compile_model에서의 검사와 측정

**내용**

`--config-source analytical`이면 예제가 `ANALYTICAL_CONFIGS`를 `compile_model(configs=...)`로
넘긴다. compile_model은 weight·activation class마다 그 label의 config를 고정 config로 쓴다. 탐색하지
않고 한 번 측정해 실행 시간, 업로드 시간, footprint를 얻으며, 이 값으로 packing과 memory plan을 고르는
과정(`select_phase`)은 autotune과 같다. cache GEMV class는 configs를 보지 않고 탐색한다(7.5절).

**근거**

- 예제: `upmem_workloads.py`(prefill, `run_upmem.py`가 부름), `e2e/benchmark_model_llama_generate.py`
  (prefill + decode). 둘 다 `configs=ANALYTICAL_CONFIGS if args.config_source == "analytical" else None`.
- [model_compile.py](../pim_backend/torch_backend/model_compile.py) `tune_phase`:
  `fixed=None if configs is None or kernel_class.key.has_kv else configs[kernel_class.key.label()]`.
- `tune_kernel_class`의 fixed 경로: `ConstraintEngine.check`(model-kernel 제약 포함) → 거부면
  `ValueError` → cache에 그 config 기록이 없으면 한 번 측정해 저장 → 후보는 그 config 하나.
- `select_layer_config`는 `PIMSession.compile` → `PIMKernel.prepare`에서 compile spec(DPU 수 =
  `compile_model`의 `units`)으로 불린다. 장치를 열기 전이다.

**예시**

```text
시점: compile_model, 장치를 열기 전 (측정은 class마다 별도 프로세스가 장치를 연다)
 1 tune_phase         phase마다 첫 layer → kernel class (packed class는 member class 먼저)
 2 class마다          cache GEMV class → tune_kernel_class(fixed=None): 탐색 (7.5절)
                      그 밖            → fixed = ANALYTICAL_CONFIGS[label]
                                         label이 없으면 KeyError (예: prefill seq ≠ 1024)
                                         V1~V7 위반이면 ValueError
                                         cache에 기록이 없으면 1회 측정 (실행 시간, 업로드 시간, footprint)
 3 kv_bytes_bound     cache GEMV 측정 후보의 cache bytes로 decode의 cache 영역 예약
 4 select_phase       class마다 후보 하나(고정 config) → pack/separate 조합과 memory plan만 고른다
 5 PIMSession.compile layer마다 select_layer_config가 V1~V5, V8, V9를 다시 검사 → 위반이면 ValueError
```

---

## 3. 연산: DPU 전부를 padding 없이

**내용**

모든 축에서 X_a = P_a·E_a이면 tile 수가 P와 같아지고, round는 1, padding은 0이다. 여기에 I·U = 2048이면
DPU 하나가 계산하는 MAC 수가 하한 M·N·K·I / 2048과 같다. 이 조건을 만족하는 config라면 P를 어떻게
나누든 커널의 연산량이 같다. 따라서 P는 4~7절의 메모리와 전송으로 정한다.

**근거**

- 커널은 연산이 지배한다. unroll된 내부 loop는 MAC 하나에 load 2번, mul, add로 instruction이 약 4개다
  ([UPMEMTarget_Implementation.md](UPMEMTarget_Implementation.md) §8.5). DMA 비율은 4절에서 다룬다.
- Group과 Partition은 2의 거듭제곱만 쓴다. autotuner 탐색 공간(`GROUP_VALUES`, `legal_partitions`)과 같아서
  lowering이 거쳐 간 경로다. Tile은 정수면 된다(`heuristic_seeds`의 올림 tile과 같음).
- e_a가 16의 배수여야 한다. m은 V2 때문이고, n과 k는 B = 16 때문이다.

**예시**

```text
조건:   X_a = P_a · E_a  (모든 a),   I · U = 2048
결과:   tiles = P,  rounds = (1,1,1),  MAC_dpu = E_m·E_n·E_k = M·N·K·I / 2048
P 상한: P_a ≤ 2^(ν₂(X_a) − 4)     (e_a = X_a / P_a가 16의 배수)
```

| X_a | 분해 | P_a 상한 |
|---|---|---|
| 1024 | 2¹⁰ | 64 |
| 4096 | 2¹² | 256 |
| 2048 (decode cache capacity, 7.5절) | 2¹¹ | 128 |
| 6144 | 2¹¹·3 | 128 |
| 11008 | 2⁸·43 | 16 |
| 11264 | 2¹⁰·11 | 64 |
| 12288 | 2¹²·3 | 256 |
| 14336 | 2¹¹·7 | 128 |
| 22528 | 2¹¹·11 | 128 |
| 28672 | 2¹²·7 | 256 |

---

## 4. Group: unroll과 WRAM

**내용**

a_k는 64 이하로 둔다. 이 범위에서 계산 leaf의 K loop가 완전히 펼쳐진다. a_m과 a_n은 WRAM 안에서 DMA
bytes당 MAC이 가장 큰 조합을 고른다. GEMV는 A의 각 byte를 한 번씩만 쓰므로 a_m을 최대로 두어 반복 수를
줄인다.

**근거**

- `#pragma unroll`은 K ≤ 64일 때만 붙는다(§8.5). 펼치지 않으면 MAC마다 loop 증가, 비교, 분기가 더해진다.
- DPU 안의 loop는 (m, n) Group마다 k Group을 돌며 A와 B tile을 DMA로 읽는다(§4). 그래서 k Group 하나는
  MAC a_m·a_n·a_k에 DMA a_k·(a_m + a_n) bytes를 쓴다.
- DMA bytes당 MAC r이 16 이상이면 DMA 시간은 연산 시간의 수 % 이하다(가정: MAC당 약 4 cycle,
  MRAM→WRAM 약 2 B/cycle). 그래서 WRAM 채우기는 padding과 unroll 다음 순위다.

**예시**

```text
k Group 하나:   MAC = a_m·a_n·a_k,   DMA = a_k·(a_m + a_n),   r = a_m·a_n / (a_m + a_n)
DPU 하나의 DMA: MAC_dpu · (1/a_m + 1/a_n)        (A는 T_n번, B는 T_m번 읽힘)

a_k      = max{16·2^i ≤ 64 : a_k | e_k}
(a_m,a_n) = argmax r,  a_m ∈ {16·2^i | e_m},  a_n ∈ {16·2^j | e_n},  V3      (동률이면 a_m이 큰 쪽)
GEMV a_m = max{16·2^i | e_m, V3}
G = (a_m/8, a_n/16, a_k/16),   T = (e_m/a_m, e_n/a_n, e_k/a_k)
```

| 예 | e | 고른 (a_m, a_n, a_k) | WRAM (B) | r |
|---|---|---|---|---|
| o (1024,4096,4096), P(16,32,4) | (64, 128, 1024) | (64, 128, 64) | 4096 + 8192 + 32768 = 45,056 | 42.7 |
| QK (1024,1024,128)×32, P(8,8,1) | (128, 128, 128) | (128, 64, 64) — (64,128)과 동률 | 45,056 | 42.7 |
| down (1024,4096,11008), P(32,16,4) | (32, 256, 2752) | (32, 128, 64) — (32,256)은 51,200 > 46,680 | 26,624 | 25.6 |
| gate/up (1024,22528,4096), P(16,64,2) | (64, 352, 2048) | (64, 32, 64) — 352 = 32·11 | 14,336 | 21.3 |

---

## 5. MRAM: slot, scratch, 상주 조건

**내용**

DPU 하나의 MRAM에는 layer마다 weight slot이 쌓이고, 모든 kernel이 나눠 쓰는 input·output scratch가 하나
있다. weight GEMM은 P_m개 DPU 묶음마다 B를 복제하므로 weight bytes가 P_m에 비례한다. GEMV는 n축이 없어
복제할 수 없다. prefill은 32 layer 전부가 상주하는 것을 조건으로 둔다. 이 조건을 만족하는 범위에서
남는 MRAM을 P_m(weight 복제)에 쓴다.

**근거**

- MRAM symbol 크기 = Execution Tile 크기 × 원소 bytes (§5.1). UPMEM에는 state가 없다(`UPMEMDevice.link`의 `kernel.operands`).
- [residency.py](../pim_backend/backend/residency.py) `_plan_phase`: scratch = max input + max output, 정렬 없음.
- [model_compile.py](../pim_backend/torch_backend/model_compile.py) `select_configs`: resident는 L·slot + scratch ≤ 용량.
- 확인: llama2 prefill run log에 `32 x slot 1949696 B + scratch 221184 B`, `bytes=62611456`, `groups=1`이 찍혔다.
  7절의 예측과 같다.

**예시**

```text
A_slot = E_m·E_k      B_slot = E_k·E_n      C_slot = 4·E_m·E_n          (int8 입력, int32 출력)

weight GEMM     weight = B_slot = K·N / (P_n·P_k) = K·N·P_m / 2048,   input = A_slot,   output = C_slot
activation GEMM input  = A_slot + B_slot,                               output = C_slot
GEMV weight     weight = A_slot = M·K / 2048                            (P_n = 1이라 복제 없음)
cache GEMV      kv     = cache operand의 Execution Tile = 4,096 B (QK, SV 각각, 7.5절)

scratch  S = max(input) + max(output)                    (phase 안의 모든 kernel)
prefill  L · Σ_c n_c·weight_c + S ≤ 62,914,560           (n_c: layer 하나에 있는 class c의 kernel 수)
decode   L · Σ_c n_c·weight_c + S ≤ 62,914,560 − KV,    KV = L · Σ_c n_c·kv_c = 32 · (4,096 + 4,096) = 262,144
```

compile_model은 decode 선택 전에 KV를 `kv_bytes_bound`로 예약한다. cache class마다
`⌈L / kv_layers_per_area⌉ × n_c × 측정 후보 중 최대 kv bytes`를 더하며, UPMEM의 `kv_layers_per_area`는
1이다. cache를 처음 읽는 phase(decode)부터 phase 영역은 62,914,560 − KV이고, 그 앞 phase(prefill)는
62,914,560 전부를 쓴다(`compile_model`). cache GEMV의 측정 후보는 하나뿐이므로(7.5절) 예약값과 실제
배치값이 같다. 2026-11-07 실행 보고(`TritonPIM/results/upmem/token_sweep/llama3/d2048/s128_n1024/report.json`)의
`kv_bytes`, `kv_bytes_bound`가 모두 262,144다.

| 모델 | layer당 weight (P_m = 1, DPU당) | 32 layer, P_m = 1 | 평균 P_m 상한 |
|---|---|---|---|
| Llama-2 | 204,472,320 / 2048 = 99,840 B | 3,194,880 B | ≈ 19.6 |
| Llama-3 | 218,103,808 / 2048 = 106,496 B | 3,407,872 B | ≈ 18.4 |

---

## 6. 전송: 호출 하나의 host bytes

**내용**

호출마다 host는 activation을 DPU별로 보내고, partial 출력을 받고, P_k > 1이면 partial을 더한다. P_n이
크면 activation 복제가 늘고, P_k가 크면 partial 출력이 는다. P_m을 키우면 둘 다 늘지 않는 대신 MRAM을
쓴다. 세 항의 byte 가중치는 같다고 두었다.

**근거**

- host pool: 입력은 shared_over 축을 뺀 좌표마다 slot이 하나지만, 전송은 DPU마다 한다(§5.2). 그래서 A는
  P_n번 복제되어 나간다.
- 출력은 DPU마다 C slot을 하나씩 돌려받는다. `pim.combine`이 첫 contribution을 대입하고 나머지를 더한다(§9).

**예시**

```text
weight GEMM      H2D = P_n·M·K                  D2H = P_k·4MN            RED = (P_k − 1)·4MN
activation GEMM  H2D = I·(P_n·M·K + P_m·K·N)    D2H = I·P_k·4MN          RED = I·(P_k − 1)·4MN
GEMV (M, K)      H2D = I·P_m·K                  D2H = I·P_k·4M           RED = I·(P_k − 1)·4M

J = w_h·H2D + w_d·D2H + w_r·RED,     w_h = w_d = w_r = 1

유도 (weight GEMM): DPU 2048개가 각각 A slot (M/P_m)(K/P_k)를 받는다 → 2048·MK/(P_m·P_k) = P_n·MK
                    DPU마다 C slot (M/P_m)(N/P_n)·4를 돌려준다 → P_k·4MN
```

---

## 7. Partition 고르기

### 7.1 weight GEMM의 P_k

**내용**

P_m이 정해지면 P_n·P_k = 2048 / P_m이다. 그러면 J는 a/P_k + b·P_k 꼴이 되고, 연속 최소점은 √(a/b)다.
이 근처의 2의 거듭제곱 둘 중 J가 작은 쪽을 고르고, 3절의 상한을 확인한다. 동률이면 P_k가 작은 쪽을
고른다(host 합산이 적음).

**근거**

- P_k는 MRAM에 영향이 없다. weight/DPU = K·N·P_m/2048에 P_k가 없다.

**예시**

```text
J(P_k) = 2048·M·K / (P_m·P_k) + (2·P_k − 1)·4MN
P_k*   = √(256·K / (P_m·N))                       (가중치가 다르면 √(2048·K·w_h / (P_m·4N·(w_d + w_r))))
```

| class | P_m | P_k* | J(P_k) MiB | 고른 P |
|---|---|---|---|---|
| L2 qkv (·,12288,4096) | 16 | 2.3 | J(2)=400, J(4)=464 | (16,64,2) |
| o (·,4096,4096) | 16 | 4.0 | J(4)=240 | (16,32,4) |
| L2 gate/up (·,22528,4096) | 16 | 1.7 | J(1)=600, J(2)=520 | (16,64,2) |
| L2 down (·,4096,11008) | 32 | 4.6 | J(4)=284, J(8)=326 | (32,16,4) |
| L3 qkv (·,6144,4096) | 32 | 2.3 | J(2)=200, J(4)=232 | (32,32,2) |
| L3 gate/up (·,28672,4096) | 16 | 1.5 | J(1)=624, J(2)=592 | (16,64,2) |
| L3 down (·,4096,14336) | 16 | 7.5 | J(8)=464, J(4)=560 | (16,16,8) |

member class(packing을 풀었을 때의 GEMM)는 packed class와 같은 P_m을 쓴다. 그래서 packing 여부와 무관하게
MRAM이 같거나 줄고, 같은 식으로 P_k를 정한다. q member는 o와 label이 같아 o의 config를 쓴다.

### 7.2 weight GEMM의 P_m: MRAM 배분

**내용**

class마다 P_m ∈ {8, 16, 32, 64}이므로 조합은 4⁴개다. 5절의 상주 조건 안에서 Σ_c J*_c(P_m,c)가 가장 작은
조합을 고른다. P_m을 두 배로 올렸을 때 MRAM byte당 H2D 감소는 M/N에 비례한다. 그래서 N이 작은 class
(o, down, qkv)가 먼저 올라간다.

**근거**

- weight/DPU(class c) = K_c·N_c·P_m,c / 2048, 예산 = (62,914,560 − S) / 32.
- 표의 J*는 7.1의 P_k 최적값으로 계산했다(MiB, layer 하나에서 호출 한 번).

**예시**

Llama-2 (예산 ≈ 1,959,168 B/layer):

| class | weight B/DPU per P_m | J*(8) | J*(16) | J*(32) | J*(64) |
|---|---|---|---|---|---|
| qkv 12288×4096 | 24,576 | 592 | 400 | 272 | 176 |
| o 4096×4096 | 8,192 | 368 | 240 | 176 | 112 |
| gate/up 22528×4096 | 45,056 | 776 | 520 | 344 | 216 |
| down 4096×11008 | 22,016 | 584 | 412 | 284 | 198 |

| (qkv, o, gate/up, down) | layer당 weight B | 상주 | Σ J* |
|---|---|---|---|
| **(16, 16, 16, 32)** | **1,949,696** | **✓ 62,611,456 B (99.52%)** | **1,444** |
| (16, 32, 16, 16) | 1,728,512 | ✓ | 1,508 |
| (32, 16, 16, 16) | 1,990,656 | ✗ | — |
| gate/up = 32인 최선 (8, 16, 32, 8) | — | ✓ | 1,760 |

Llama-3 (예산 ≈ 1,958,400 B/layer):

| class | weight B/DPU per P_m | J*(8) | J*(16) | J*(32) | J*(64) |
|---|---|---|---|---|---|
| qkv 6144×4096 | 12,288 | 424 | 296 | 200 | 136 |
| o 4096×4096 | 8,192 | 368 | 240 | 176 | 112 |
| gate/up 28672×4096 | 57,344 | 848 | 592 | 368 | 240 |
| down 4096×14336 | 28,672 | 688 | 464 | 336 | 224 |

| (qkv, o, gate/up, down) | layer당 weight B | 상주 | Σ J* |
|---|---|---|---|
| **(32, 16, 16, 16)** | **1,900,544** | **✓ 61,063,168 B (97.06%)** | **1,496** |
| (16, 32, 16, 16) | 1,835,008 | ✓ | 1,528 |
| (32, 32, 16, 16) | 2,031,616 | ✗ | — |
| (16, 16, 16, 32) | 2,162,688 | ✗ | — |

### 7.3 activation GEMM (attention, instance I개)

**내용**

instance 하나가 DPU U = 2048 / I개를 쓴다(1 batch round). QK는 출력(head당 4MN)이 커서 P_k = 1로 둔다.
그러면 P_n·MK + P_m·KN이 최소가 되는 비율은 P_m / P_n = M / N이다. PV는 N = 128이라 P_n ≤ 8이고,
남은 경우를 모두 비교했다.

**근거**

- QK: P_k를 1 올릴 때 D2H와 RED가 I·8MN(= 256 MiB) 늘어난다. H2D 전체(64 MiB)보다 크다.

**예시**

```text
QK  (P_k = 1):   min P_n·MK + P_m·KN,  P_m·P_n = U   →   P_m = √(U·M/N),  P_n = U / P_m
PV:              min P_n·MK + P_m·KN + (2·P_k − 1)·4MN,   P_n ≤ N/16
```

| class | U | 고른 P | e | J (MiB, 전체 head) |
|---|---|---|---|---|
| QK (1024,1024,128)×32 | 64 | (8, 8, 1) | (128, 128, 128) | 64 + 128 = 192 |
| QK 쌓음 (4096,1024,128)×8 (L3) | 256 | (32, 8, 1) | (128, 128, 128) | 64 + 128 = 192 |
| PV (1024,128,1024)×32 | 64 | (16, 2, 2) — 다음은 6,656 KiB/head인 여러 조합 | (64, 64, 512) | 128 + 32 + 16 = 176 |
| PV 쌓음 (4096,128,1024)×8 (L3) | 256 | (64, 2, 2) | (64, 64, 512) | 128 + 32 + 16 = 176 |

### 7.4 decode GEMV

**내용**

GEMV는 weight를 복제할 수 없으므로 P_m·P_k = 2048이다. J를 P_k 하나의 함수로 놓고 최소점 근처에서 3절의
P 상한(M/P_m과 K/P_k가 16의 배수)을 만족하는 값을 고른다.

**근거**

- 6절의 GEMV 식에 P_m = 2048 / P_k를 넣는다.

**예시**

```text
J(P_k) = 2048·K / P_k + (2·P_k − 1)·4M,      P_k* = √(256·K / M)
```

| class (M, K) | P_k* | 상한 | 고른 P = (P_m, 1, P_k) | e = (e_m, e_k) | J (B) |
|---|---|---|---|---|---|
| L2 qkv (12288, 4096) | 9.2 | P_m ≤ 256 | (256, 1, 8) | (48, 512) | 1,785,856 |
| o, q member (4096, 4096) | 16 | P_m ≤ 256 | (128, 1, 16) | (32, 256) | 1,032,192 |
| L2 gate/up (22528, 4096) | 6.8 | P_m ≤ 128 → P_k ≥ 16 | (128, 1, 16) | (176, 256) | 3,317,760 |
| L2 gate/up member (11264, 4096) | 9.6 | P_m ≤ 64 → P_k ≥ 32 | (64, 1, 32) | (176, 128) | 3,100,672 |
| L2 down (4096, 11008) | 26.2 | P_k ≤ 16 | (128, 1, 16) | (32, 688) | 1,916,928 |
| L3 qkv (6144, 4096) | 13.1 | P_m ≤ 128 | (128, 1, 16) | (48, 256) | 1,286,144 |
| L3 k/v member (1024, 4096) | 32 | P_m ≤ 64 | (64, 1, 32) | (16, 128) | 520,192 |
| L3 gate/up (28672, 4096) | 6.0 | P_m ≤ 256 | (256, 1, 8) | (112, 512) | 2,768,896 |
| L3 gate/up member (14336, 4096) | 8.6 | P_m ≤ 128 → P_k ≥ 16 | (128, 1, 16) | (112, 256) | 2,301,952 |
| L3 down (4096, 14336) | 29.9 | P_k ≤ 128 | (64, 1, 32) | (64, 448) | 1,949,696 |

### 7.5 decode cache GEMV (cache 상주, head 32개): analytical 대상이 아님

**내용**

장치의 cache를 읽는 두 GEMV(QK: query × K^T, SV: 확률 × V)는 5660fb9부터 `ANALYTICAL_CONFIGS`에 entry가
없다. compile_model은 `configs`를 주어도 이 두 class를 탐색하고, 탐색의 initial 후보에
`UPMEMModel.resident_operand_config`를 넣는다. V9가 그 밖의 후보를 모두 거부하므로 측정 후보도, 선택도 그
config 하나다. 이 config는 cache 배치 규칙에서 나온다. head 하나에 DPU 64개를 두고 위치 p를 그 head의 DPU
(p mod 64)에 한 행씩(폭 1) 놓으므로, DPU 하나가 맡는 위치들이 Execution Tile 하나이고 round는 1이다
([KV cache 공통 규칙](KVCache_Common.md) §7).

**근거**

- [analytical_configs.py](../pim_backend/torch_backend/examples/upmem/analytical_configs.py) docstring:
  cache GEMV는 target의 cache 규칙(`UPMEMModel.resident_operand_config`)을 따르고 entry를 두지 않는다.
- [model_compile.py](../pim_backend/torch_backend/model_compile.py) `tune_phase`(cache class는 `fixed=None`),
  `tune_kernel_class`(cache class의 initial에 `resident_operand_config`).
- [model.py](../pim_backend/autotuner/model.py) `UPMEMModel.kv_flush_positions`, `kv_capacity_unit`,
  `resident_operand_config`(`KV_GROUP = 16`), `resident_operand_reason`.
- [llama_generation.py](../pim_backend/torch_backend/examples/upmem/e2e/llama_generation.py) `kv_plan`:
  instance는 query head(`num_attention_heads` = 32)이고, capacity는 prompt + 생성 token 수를
  `kv_capacity_unit`의 배수로 올린 값이다. `LlamaDecodeLayer`는 query head마다 GEMV 하나를 내고(GQA도
  query head h가 KV head h // group을 읽음), fx_packing은 GEMV 수(32)가 DPU 수 이하인 UPMEM에서 이들을
  묶지 않는다.
- 실행 보고(2026-11-07, `TritonPIM/results/upmem/token_sweep/llama3/d2048/s128_n1024/report.json`): 두 cache class 모두
  `measured` 1, `selected.config`가 아래 표와 같고 `footprint.kv` 4,096, `memory.kv_bytes` 262,144다.

**예시**

```text
instance I            = query head 32개 (Llama-2, Llama-3 모두)
head당 DPU U          = kv_flush_positions(32) = 2048 / 32 = 64
capacity 단위         = kv_capacity_unit(32)   = KV_GROUP 16 × 64 = 1024
capacity              = ⌈(1024 + 128) / 1024⌉ × 1024 = 2048
                        (1152처럼 1024의 배수가 아닌 위치 수를 주면 resident_operand_config가 ValueError)
DPU당 위치            = 2048 / 64 = 32 = Group 16 위치 × Tile 2
```

| class (label) | 문제 | config `PIMConfig(B, G, T, P)` | a | E | WRAM (V3) | cache B/DPU |
|---|---|---|---|---|---|---|
| QK `kv aten._int_mm.default (1, 2048, 128) x32 int8` | matvec, M = 2048 위치, K = 128, 전치 cache | (8,1,16, 2,1,8, 2,1,1, 64,1,1) | (16, 1, 128) | (32, 1, 128) | 16·128 + 128 + 4·16 = 2,240 | 32·128 = 4,096 |
| SV `kv aten._int_mm.default (1, 128, 2048) x32 int8` | matvec(device leaf는 vecmat), M = 128, K = 2048 위치 | (8,1,16, 16,1,1, 1,1,2, 1,1,64) | (128, 1, 16) | (128, 1, 32) | 128·16 + 16 + 4·128 = 2,576 | 128·32 = 4,096 |

두 config 모두 V1(QK: G_k = 8 ≤ ⌈128/16⌉, P_m = 64 = tiles_m; SV: G_m = 16 ≤ ⌈128/8⌉, P_k = 64 = tiles_k),
V2(a_m = 16, 128), V6(round 1), V7(I·U = 32·64 = 2048)을 만족한다.

KV = 32 layer × (4,096 + 4,096) = 262,144 B/DPU이다. decode weight는 Llama-2 3,194,880 B, Llama-3
3,407,872 B/DPU라서 KV와 더해도 용량의 6% 아래다((3,407,872 + 262,144) / 62,914,560 ≈ 5.8%).
capacity가 바뀌면 Tile과 cache bytes만 바뀐다. 예: 생성 2048 token이면 capacity 3072, Tile 3, cache
6,144 B/DPU, KV 393,216 B/DPU.

---

## 8. 결과 표

**내용**

7절에서 정한 P에 4절의 Group 규칙을 적용한 최종 config다. config 순서는 `PIMConfig(B m,n,k, G m,n,k,
T m,n,k, P m,n,k)`이고, B는 matmul (8,16,16), GEMV (8,1,16)이다.

**근거**

- 모든 행은 E = e(padding 0), tiles = P(1 round), V2, V3을 만족한다.

**예시**

prefill:

| label (shape) | G | T | P | WRAM B | weight B/DPU |
|---|---|---|---|---|---|
| (1024,4096,4096) o·q member | (8,8,4) | (1,1,16) | (16,32,4) | 45,056 | 131,072 |
| (1024,1024,128)×32 QK | (16,4,4) | (1,2,2) | (8,8,1) | 45,056 | — |
| (1024,128,1024)×32 PV | (8,4,4) | (1,1,8) | (16,2,2) | 24,576 | — |
| L2 (1024,12288,4096) qkv | (8,4,4) | (1,3,32) | (16,64,2) | 24,576 | 393,216 |
| L2 (1024,22528,4096) gate/up | (8,2,4) | (1,11,32) | (16,64,2) | 14,336 | 720,896 |
| L2 (1024,11264,4096) member | (8,1,4) | (1,11,32) | (16,64,2) | 9,216 | 360,448 |
| L2 (1024,4096,11008) down | (4,8,4) | (1,2,43) | (32,16,4) | 26,624 | 704,512 |
| L3 (1024,6144,4096) qkv | (4,4,4) | (1,3,32) | (32,32,2) | 14,336 | 393,216 |
| L3 (1024,1024,4096) k/v member | (4,4,4) | (1,1,16) | (32,16,4) | 14,336 | 65,536 |
| L3 (4096,1024,128)×8 QK 쌓음 | (16,4,4) | (1,2,2) | (32,8,1) | 45,056 | — |
| L3 (4096,128,1024)×8 PV 쌓음 | (8,4,4) | (1,1,8) | (64,2,2) | 24,576 | — |
| L3 (1024,28672,4096) gate/up | (8,4,4) | (1,7,32) | (16,64,2) | 24,576 | 917,504 |
| L3 (1024,14336,4096) member | (8,2,4) | (1,7,32) | (16,64,2) | 14,336 | 458,752 |
| L3 (1024,4096,14336) down | (8,8,4) | (1,2,28) | (16,16,8) | 45,056 | 458,752 |

decode (label의 shape은 (1, M, K)). cache GEMV 두 class는 analytical entry가 없어 이 표에 없다(7.5절):

| label (shape) | G | T | P | WRAM B |
|---|---|---|---|---|
| (1,4096,4096) o·q member | (4,1,4) | (1,1,4) | (128,1,16) | 2,240 |
| L2 (1,12288,4096) qkv | (2,1,4) | (3,1,8) | (256,1,8) | 1,152 |
| L2 (1,22528,4096) gate/up | (2,1,4) | (11,1,4) | (128,1,16) | 1,152 |
| L2 (1,11264,4096) member | (2,1,4) | (11,1,2) | (64,1,32) | 1,152 |
| L2 (1,4096,11008) down | (4,1,1) | (1,1,43) | (128,1,16) | 656 |
| L3 (1,6144,4096) qkv | (2,1,4) | (3,1,4) | (128,1,16) | 1,152 |
| L3 (1,1024,4096) k/v member | (2,1,4) | (1,1,2) | (64,1,32) | 1,152 |
| L3 (1,28672,4096) gate/up | (2,1,4) | (7,1,8) | (256,1,8) | 1,152 |
| L3 (1,14336,4096) member | (2,1,4) | (7,1,4) | (128,1,16) | 1,152 |
| L3 (1,4096,14336) down | (8,1,4) | (1,1,7) | (64,1,32) | 4,416 |

---

## 9. 가정과 한계

**내용**

이 규칙은 순서가 있는 목표(lexicographic)를 따른다. 연산(padding 0, DPU 전부) → unroll → WRAM → 상주 →
전송 순이다. 전송 가중치와 커널 비용은 측정하지 않은 가정이다.

**근거**

- 가중치에 민감한 곳: host 합산이 byte당 2배 비싸면(w_r = 2) Llama-3 gate/up에서 J(P_k=1) = 624 <
  J(2) = 704가 되어 P_k = 1, P = (16,128,1)이 유리해진다. Llama-2 gate/up도 같은 방향이다. 나머지 class는
  d2h를 1.4배로 두어도 결과가 그대로다.
- 커널: padding이 0이면 P와 무관하다고 보았다. DMA, barrier, (m, n)마다 C를 읽고 쓰는 비용은 r ≥ 16에서
  수 % 이하라고 가정했다. GEMV는 반복당 barrier 비용 비중이 더 크다.
- warm 요청에는 weight 업로드가 들어가지 않는다. cold 업로드는 2048·L·Σweight/DPU로, Llama-2 prefill이 약
  127.8 GB다. P_m 복제만큼 커진다.
- kv cache 배치와 write_kv 경로의 비용은 모델에 넣지 않았다. cache GEMV의 전송(J)도 6절 식으로 따지지
  않는다. 그 config는 cache 배치 규칙이 정한다(7.5절).
- 적용 범위(label 대응): prefill label은 seq를 담는다. seq가 1024가 아니면 그 label이 `ANALYTICAL_CONFIGS`에
  없어 `tune_phase`에서 `KeyError`가 난다. decode weight GEMV label `(1, M, K)`는 seq와 생성 token 수에
  관계없다. cache GEMV는 entry를 보지 않으므로 capacity가 바뀌어도 오류가 나지 않는다. label에는 DPU 수가
  없으므로 DPU 수가 달라도 label은 맞는다. 이때의 동작은 9.1절이다.

**예시**

| 순위 | 목표 | 식 |
|---|---|---|
| 1 | DPU 전부, padding 0, 1 round | X_a = P_a·E_a, I·U = 2048 |
| 2 | K loop unroll | a_k ≤ 64 |
| 3 | WRAM 재사용 | max a_m·a_n/(a_m + a_n) s.t. V3 |
| 4 | 32 layer 상주 | L·Σ weight + S ≤ 62,914,560 (− KV) |
| 5 | 전송 최소 | min Σ (H2D + D2H + RED), P_m은 열거, P_k는 √ 근처 |

### 9.1 미구현과 알려진 결함

**내용**

코드를 읽어 확인한 동작이다. 실행해 확인하지는 않았다.

**근거**

- [constraints.py](../pim_backend/autotuner/constraints.py) `ConstraintEngine.check`: `p_m·p_n·p_k > num_units`면
  거부.
- [model_compile.py](../pim_backend/torch_backend/model_compile.py) `tune_kernel_class`: fixed config 검사
  실패는 `ValueError`, fixed 측정은 `PIMConfigCache.store`로 complete entry를 만든다.
- [cache.py](../pim_backend/autotuner/cache.py) `store`, `lookup_result`; [search.py](../pim_backend/autotuner/search.py)
  `tune`(complete entry가 있으면 탐색하지 않음).

**예시**

| 경우 | 동작 |
|---|---|
| DPU < 2048 (`--units`) | weight config의 P 곱 2048이 DPU 수를 넘어, 처음 검사하는 weight class에서 `ValueError`("violates the model-kernel constraints") |
| DPU > 2048 | 검사를 통과하고 weight·activation kernel은 config가 쓰는 2048개 DPU만 쓴다. cache GEMV는 `kv_plan`과 `resident_operand_config`가 실제 DPU 수로 다시 정한다 |
| analytical 실행 뒤 같은 cache 파일로 autotune | analytical의 fixed 측정이 그 class entry를 complete로 만들고 best를 그 config로 덮는다. 같은 `--cache`로 autotune을 실행하면 그 class는 `tune`이 cache hit으로 끝나 탐색하지 않는다 ([AutoTuner 설계](AutoTuner_Design.md) 13절) |
