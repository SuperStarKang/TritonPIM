# Torch → PIM integration

Torch 모델을 PIM에서 실행하는 경로의 Torch 쪽 설계를 다룬다. 범위는 세 가지다.

1. **Torch FX graph 분석**: layer 하나의 FX graph에서 GEMM을 찾고, 독립 GEMM들을 더 큰
   GEMM으로 합치는 packing 변환(규칙 ①~⑤)을 적용한다.
2. **Torch runtime memory management**: 요청 단계(phase)마다 layer를 slot과 group에 대응시키고,
   key/value cache를 장치에 상주시키는 메모리 table과 그 실행 규칙.
3. **단일 GEMM `torch.compile` 경로** (§6): Inductor의 `aten.mm`/`aten._int_mm`을 PIM GEMM/GEMV
   template으로 바꾸는 lowering, config 선택, offline autotuning. 모델 경로의 kernel도 이 경로로 compile한다.

template 이후의 compile과 lowering(TTIR → TTShared → PIM Common IR → Target IR, stub·descriptor·program
생성)은 이 문서의 범위 밖이다. 대상 코드는 `torch_backend/`와 session
runtime(`backend/runtime.py`, `backend/residency.py`, `backend/*_device.py`)이다.
target별 차이는 autotuner의 target model(`autotuner/model.py`)이 공개하는 값과 Device가 보고하는
숫자로만 들어온다.

```text
입력: phase마다 (Torch layers, example inputs), target, unit 수, kv_inputs, repeats
                                   │
═══════════════════════ COMPILE TIME (장치 할당 없음) ═══════════════════════════
 1. Target spec        target_spec(target, num_units, **runtime_options), 용량 C
 2. FX 분석            phase마다 첫 layer: analyze_layer → export → build_layer_plan
                       (normalize → freeze → packing (§2) → instance 묶음) → kernel class
 3. 튜닝               class마다 weight(또는 cache) 상주 E, 첫 업로드 U, footprint 측정 (§4.1)
 4. cache 예약         측정 후보의 가장 큰 cache footprint로 KV 상한 (kv_bytes_bound)
 5. 선택               phase마다 packing과 class별 config (§4.2)
 6. 컴파일             PIMSession.compile: 모든 phase의 모든 layer, plan_memory (§3)
 7. 검사               layer 0이 측정한 class대로, 모든 layer가 layer 0과 같은 kernel 구성인지
═══════════════════════ RUNTIME ═════════════════════════════════════════════════
 8. open / bind        장치 할당, unit 수 확인, region 생성, kernel handle/context 생성, 첫 phase 진입
 9. write_kv           host cache 위치 범위 → 다음 cache kernel 실행 직전에 장치로 전송
10. run_model(phase)   phase가 바뀌면 phase 진입. layer 진입: (phase, group)이 바뀌면 그 group의
                       weight 업로드 (weight_upload="kernel"이면 kernel 실행 직전에 그 kernel의 weight만)
11. release / close    모델 해제(장치 유지) / 장치까지 해제
```

---

## 1. 용어

| 용어 | 정의 |
|---|---|
| unit | 장치 하나. AiMX는 FPGA, UPMEM은 DPU |
| phase | 요청 단계(prefill, decode). `PIMSession.plans[phase]`, `LayerPlan.phase` |
| kernel | `LayerPlan` 안의 PIM 실행 단위(`PIMKernel`). weight GEMM 하나, 또는 같은 shape의 독립 activation/cache GEMM 묶음 하나 |
| instance | kernel 안의 독립 GEMM 하나. `bmm`은 batch 차원이 instance |
| kernel class | `KernelKey`(`(m, n, k)`, dtype, op, weight mask, instance 수, cache mask, cache 전치)가 같은 kernel의 모음. 튜닝과 config의 단위 |
| cache kernel | operand 하나가 장치의 key/value cache 영역을 그대로 읽는 kernel(`PIMKernel.kv`가 None이 아님). 예: decode에서 query head마다 `q_h @ K[h // g]ᵀ`를 계산하는 kernel |
| cache kernel state | cache kernel의 state operand. 그 layer의 cache 주소를 담으므로 slot에 넣지 않고 layer마다 따로 둔다. 예: AiMX decode layer 32개면 descriptor chain 32벌 |
| packing | 독립 GEMM 여러 개를 GEMM 하나로 합치는 FX 변환 (§2) |
| slot | layer 하나의 kernel들이 쓰는 weight + state 영역 (cache kernel state 제외) |
| group | 함께 업로드되는 layer 묶음. layer l은 slot `l mod slots`, group `⌊l / slots⌋` |
| scratch | 모든 kernel이 처음부터 함께 쓰는 input/output 영역 |
| KV 영역 | layer마다 KEY, VALUE 영역. phase와 무관하게 같은 offset |
| E | weight(또는 cache)가 상주한 상태에서 kernel 한 번의 실행 시간 |
| U | kernel weight를 한 번 올리는 시간 (pack + 전송) |
| repeats | 한 요청이 그 phase를 실행하는 횟수. prefill 1, decode 생성 token 수 − 1 |
| C | unit 하나의 용량 = `banks_per_unit × bank_capacity_limit_bytes` |

---

## 2. Torch FX graph 분석

### 2.1 흐름

```text
analyze_layer(첫 layer, example_inputs, spec, kv, packing)           model_policy.py
  1. torch.export.export(layer, example_inputs)
  2. analyze_fx_gemms(exported, allow_bmm=True)   원래 GEMM node 목록 (linear, mm, addmm, _int_mm, bmm)
                                                  그 밖의 GEMM schema(matmul, baddbmm)가 남아 있으면 ValueError
  3. build_layer_plan(configs = 모든 GEMM에 같은 placeholder PIMTorchConfig())   model.py
       a. normalize_fx_gemms     linear / addmm → mm (run_decompositions)
       b. _freeze_graph          parameter·buffer와 weight만 읽는 view를 graph 상수로
       c. pack_gemms             CSE → ② n 잇기 → ① m 쌓기 → ③ block-diagonal → ④/⑤ cache window
                                 (packing=False면 CSE와 ④/⑤만)                fx_packing.py
       d. instance 묶음          같은 depth·op·shape·dtype·config·cache 읽기의 독립 activation GEMM → kernel 하나
                                 (packing=False면 cache를 읽는 GEMM만 묶음)
       e. split_module           CPU partition과 PIMKernel partition으로 나눈 LayerPlan
  4. kernel_key(kernel)          kernel마다 class, 원래 GEMM 이름 → class 대응(assignment)
```

compile 때(`PIMSession._build`)는 모든 layer에 같은 1~3단계를 하되, 3단계의 configs는 선택 결과(§4.2)이고
LayerPlan마다 kernel을 compile한 뒤(`plan_model`) CPU에서 한 번 실행해(`compile_cpu`, GEMM은 reference 계산)
그 출력을 다음 layer의 example input으로 쓴다.

모델 코드는 head마다 `mm`을 쓰거나 Hugging Face 방식(`repeat_kv` + `matmul`)을 그대로
쓴다. block-diagonal 같은 배치는 모델 코드가 아니라 compiler가 정한다
(`torch_backend/fx_packing.py`, `torch_backend/model.py`).

출력 행이나 열이 하나인 GEMM(`M = 1` 또는 `N = 1`)은 GEMV로 실행한다
(`execution.gemm_problem`). decode의 `x·W`, `q·Kᵀ`, `p·V`가 여기에 해당한다. GEMV template은 행렬을
host 저장 순서 그대로 읽는다. 축소 축이 연속 축이면 `linalg.matvec`(`x·Wᵀ`, `q·Kᵀ`), 출력 축이 연속 축이면
`linalg.vecmat`(`p·V`)이 된다(`lowering.generate_pim_gemv_template`의 `VECMAT`,
[KV cache 공통 규칙](KVCache_Common.md) §3). 문제(`PIMProblem.matvec`)와 config의 의미는 두 형태가 같다
(m = 출력, k = 축소 축).

### 2.2 왜 세 가지 변환인가

GEMM 두 개 `C₁ = A₁B₁`, `C₂ = A₂B₂`를 GEMM 하나로 합치려면 결과를 어느 축으로 이어 붙일지
정해야 한다. 축마다 필요한 조건이 다르고, 이 셋이 전부이다.

| 변환 | 공유하는 operand | 합치는 축 | 0 블록 | 계산량 | 모델에서 나오는 곳 |
|---|---|---|---|---|---|
| ① m 쌓기 | B | m | 없음 | 같음 | GQA의 QKᵀ, PV (query 여러 개가 KV 하나를 공유) |
| ② n 잇기 | A | n | 없음 | 같음 | q/k/v projection, gate/up projection (같은 입력) |
| ③ block-diagonal | 없음 | k (대각) | 있음 | p배, target padding이 흡수할 수 있음 | MHA의 head끼리, GQA의 KV group끼리 |

적용 순서는 CSE → ② → ① → ③ → ④/⑤이다(`pack_gemms`). CSE(`_eliminate_common_subexpressions`)는
GEMM이 아닌 순수 ATen node 중 target과 인자가 같은 것을 하나로 합친다. 0이 없는 변환을 먼저 적용해야 ③이
다루는 instance가 줄고 0 블록이 늘지 않는다. ①과 ③은 매번 `_instance_groups`로 묶음을 다시 구하고, 변환마다
`_reorder`가 node 순서를 입력 뒤로 맞춘다.

### 2.3 ① m 쌓기 (GQA)

GQA에서는 query head g개가 같은 K, V를 쓴다. query들을 m 방향으로 쌓으면 K를 한 번만 쓰는
dense GEMM 하나가 된다.

```text
repeat_kv (K를 g번 복제)                  ① m 쌓기
  Q0 @ K0ᵀ = S0                             ┌────┐                ┌────┐
  Q1 @ K0ᵀ = S1                             │ Q0 │                │ S0 │
  Q2 @ K0ᵀ = S2                             │ Q1 │  @  K0ᵀ    =   │ S1 │
  Q3 @ K0ᵀ = S3                             │ Q2 │    (D × S)     │ S2 │
                                            │ Q3 │                │ S3 │
                                            └────┘                └────┘
                                           (gS × D)              (gS × S)

PV:  [P0; P1; P2; P3] (gS × S) @ V0 (S × D) = [O0; O1; O2; O3] (gS × D)
```

**판정.** 같은 depth·op·shape·dtype의 독립 activation GEMM 묶음(`_instance_groups`) 안에서
B operand가 **같은 FX node**인 GEMM들을 쌓는다(`_stack_shared_rights`). view 계열 op를 따라
올라가 원본을 비교하지 않는다. 따라서 모델이 query head마다 같은 KV node를 쓰면(예제의
`--kv share`) 쌓이고, Hugging Face `repeat_kv`처럼 head마다 별도의 B node를 만들면(`--kv repeat`)
쌓이지 않는다. `bmm`, cache를 읽는 GEMM, `PIMTorchConfig(pack=False)`인 GEMM은 묶음 대상이 아니다.

쌓을 수 있어도 target이 쌓은 GEMM을 실행할 수 있을 때만 쌓는다. `_cost(spec, gemm_problem(rows, n, k))`가
None이 아니어야 한다. rows는 같은 B를 읽는 GEMM 수 × m이다(예: query head 4개가 각각 `(128, 128, 128)`이면
rows = 512). `_cost`는 §2.6의 정적 비용과 같은 함수이고, `kernel_target` spec의 탐색 공간에서 Block Group,
tile, partition을 하나도 얻지 못하면 None이다. None이면 그 GEMM들은 따로 남는다.
쌓은 GEMM의 origin은 `("m", ((m, n, k),), 묶음 전체의 GEMM 수)`이다.

### 2.4 ② n 잇기 (q/k/v, gate/up)와 weight 사본

같은 입력 x를 쓰는 weight GEMM은 weight를 n 방향으로 이어 GEMM 하나로 만들고, 출력을 열
방향으로 나눈다(`_concatenate_weights`). 묶는 조건은 A가 같은 FX node, 같은 op, 같은 k, 같은 weight dtype이고
`bmm`이나 `pack=False`가 아닌 것이며, 2개 이상이면 항상 묶는다. origin은 `("n", member (m, n, k)들, 1)`이다.
host에는 이어 붙인 행렬을 두지 않는다: packed B는 원래
frozen weight들의 `ConcatenatedWeight`이고, 연속 행렬은 weight 업로드(또는 reference 계산) 동안에만
`tensor()`로 만든다. kernel 실행 인자로는 weight를 넘기지 않는다.

```text
                ┌──────────┬──────┬──────┐       ┌──────────┬──────┬──────┐
  x (S × H)  @  │    Wq    │  Wk  │  Wv  │   =   │    q     │  k   │  v   │
                └──────────┴──────┴──────┘       └──────────┴──────┴──────┘
                     (H × (n_q + n_k + n_v))             → 열 방향으로 split

gate/up:  x @ [Wg | Wu] → [g | u] → silu(g) * u
```

입력 A의 전송이 1/3(q/k/v), 1/2(gate/up)로 줄고 kernel 수가 준다. AiMX는 B를 n 4096 폭으로
저장하므로(`AiMXModel._compute_unit`) n이 작은 GQA의 Wk, Wv의 저장 낭비가 줄어든다.

frozen weight는 checkpoint tensor 또는 그 전치 view일 수 있다. 사본 여부는 kernel 종류가 정한다.

| kernel | weight operand | 근거 |
|---|---|---|
| GEMM (matmul) | view를 `contiguous()` 사본으로 바꿔 compile·업로드 | `PIMKernel.prepare`, lowering의 `require_contiguous` |
| GEMV (matvec) | view를 stride대로 compile하고 업로드 때 그대로 읽음 | `lowering.make_pim_gemm_lowering` |

GEMM kernel의 사본은 frozen graph가 가진 원본과 별도로 남으므로 view weight는 host에 두 벌이 된다.

### 2.5 ③ block-diagonal

공유가 없는 instance는 A를 k 방향으로 나란히 두고 B를 대각에 둔다(`_block_diagonal`).

```text
                                ┌──────┬──────┐
  ┌──────┬──────┐               │  B1  │  0   │          ┌──────┬──────┐
  │  A1  │  A2  │       @       ├──────┼──────┤    =     │  C1  │  C2  │
  └──────┴──────┘               │  0   │  B2  │          └──────┴──────┘
     m × p·k                    └──────┴──────┘             m × p·n
                                  p·k × p·n
```

0 블록은 실제로 곱해진다. target이 그 자리를 어차피 padding으로 계산할 때만 공짜이다.
A'와 B'는 CPU partition에서 만든다(`constant_pad_nd` + `cat`).

### 2.6 ③의 판정: target model

②는 계산이 늘지 않으므로 공유가 있으면 항상 적용한다. ①도 계산이 늘지 않지만 쌓은 GEMM에 대한
`_cost`가 None이 아닐 때만 적용한다(§2.3). 둘 다 `PIMTorchConfig(pack=False)`인 GEMM은 제외한다.
③의 묶음 수 p는 autotuner 공개 API로 계산한 정적 비용으로 정한다
(`fx_packing._cost`). 실행 seed를 고르지 않으며 측정도 하지 않는다. p = 1의 비용이 None이면 ③을 하지 않는다.
③으로 묶은 GEMM은 origin이 None이므로 §4.2의 유지/분리 선택 대상이 아니다.

```text
for p in instance 수의 약수:
    problem_p  = gemm_problem(m, p·n, p·k)        (kernel_target spec으로)
    config_p   = rank_block_groups 상위 Block Group의 tile_ladder 마지막 점(최대 병렬)
                 + best_partitions 첫 partition
    compute(p) = (I / p) · useful_tiles · scheduled_compute(problem_p, config_p)
    bytes(p)   = (I / p) · useful_tiles · Σ access_allocations(problem_p, config_p)
p* = argmin (bytes(p), −p)     단, compute(p) ≤ compute(1)
```

| target | `scheduled_compute` | 결과 |
|---|---|---|
| AiMX | m은 batch, n은 4096/batch, k는 MAC 단위로 올린 값 | 0 블록이 padding 자리를 채우면 p > 1 |
| UPMEM | `prod(execution_extent)` (기본 구현) | 0도 계산으로 셈 → 대개 p = 1 |

### 2.7 key/value cache를 읽는 GEMM: ④ 전치 window, ⑤ window

**내용**
host key/value cache는 layer마다 `[kv_heads, positions, head_dim]`이다. B가 KV head 하나 `cache[h]`
(또는 그 전치)인 GEMM에는 ①~③을 적용하지 않는다. cache는 장치에 그대로 있어야 하므로 B를
잇거나 대각으로 만들 수 없다. cache kernel은 instance마다 unit 하나 이상을 쓰고 모든 instance가 한
round에 돌아야 하므로, 한 묶음의 GEMM 수가 unit 수보다 많을 때만 이어진 KV head를 읽는 GEMM끼리
묶어 B를 그 head들의 합집합 window(`cat(cache[h], dim=1)`)로 만든다. 묶음 수는 unit 수 이하의 가장
큰 약수다. window는 token-row view `[positions, kv_heads·head_dim]`의 열 범위로 적는다
(`kernel.kv_windows`, `residency.token_rows`). graph 위의 합집합 `cat` node는 표시일 뿐 실행되지 않고, kernel은
cache operand 자리에 host cache 자체를 받는다. host에서 window를 만드는 곳은 둘이다.

| 곳 | 만드는 것 | 시점 |
|---|---|---|
| `PIMKernel.kv_operand(cache, instance)` (reference 계산, `CompileModelCPU`) | instance의 window 전체(모든 위치)를 `token_rows` 또는 `token_columns`로 만든 연속 사본 | compile 때 `compile_cpu` |
| AiMX `AiMXDevice.prepare_kv` | 같은 `kernel.kv_operand`로 instance마다 window 전체의 연속 사본을 만들어 stub pack(`upload=2`)에 넘긴다. stub은 그중 대기 범위의 행·열만 region host shadow에 쓴다 | 대기열이 있을 때 cache kernel 실행 직전마다 |
| UPMEM | 만들지 않는다. `kv_row` 항목의 host 열이 host cache 줄을 직접 가리킨다(`UPMEMDevice._kv_hosts`) | – |

**근거**
- `fx_packing._pack_cache_windows`, `cache_window`. 묶은 GEMM의 origin은 None이라 member로 나눠 재지 않는다.
- packed GEMM(origin이 있는 것)이 cache를 읽으면 `build_layer_plan`이 예외를 낸다.
- 같은 KV head를 읽는 query head(GQA)는 CSE 뒤 같은 window를 읽으므로 같은 묶음 안의 행이 된다.
- `model.PIMKernel.kv_operand`, `aimx_device.AiMXDevice.prepare_kv`, `residency.token_rows`/`token_columns`.

**예시**

| 규칙 | window가 놓인 B 축 | 묶은 GEMM | 버리는 것 | 나오는 곳 |
|---|---|---|---|---|
| ④ 전치 window | n (B = `[W₁ᵀ \| W₂ᵀ]`, 열은 Group마다 head가 token 묶음씩, `residency.token_columns`) | `[A₁; A₂] @ [W₁ᵀ \| W₂ᵀ]` → 행마다 자기 열 | 교차 항 | QK (`q_h @ K_jᵀ`) |
| ⑤ window | n (B = `[W₁ \| W₂]`) | `[A₁; A₂] @ [W₁ \| W₂]` → 행마다 자기 열 | 교차 항 | PV (`p_h @ V_j`) |

두 규칙은 B의 전치 여부만 다르다. 묶은 kernel의 n은 모두 `head 수 × 멤버의 n`이다. Group 하나가 담는 token 수는 target이
정한다(`TargetModel.kv_group_tokens`, 기본은 cache 전체가 Group 하나).

| target (head 32, m = 1) | unit | 묶음 | 결과 |
|---|---|---|---|
| UPMEM | DPU 2048 | 32 ≤ 2048 → 묶지 않음 | head마다 GEMV, 0 없음 |
| AiMX | FPGA 2 | 32 → FPGA당 16 head | QK `(16, 16·C, head_dim)`, PV `(16, 16·head_dim, C)` × 2 |

두 target의 decode layer는 같은 graph다: query head h마다 `q_h @ K[h // g]ᵀ`, `p_h @ V[h // g]`,
cache는 오른쪽 operand(`examples/aimx/llama_decode.py`, `examples/upmem/e2e/llama_workloads.py`).
host cache의 위치는 토큰 위치 그대로이고 물리 배치는 Device가 정한다(§3.4).

### 2.8 config 대응

packing 후에는 원래 GEMM 여러 개가 packed GEMM 하나가 된다. `build_layer_plan`은 원래 GEMM
이름마다 config를 요구하고, 한 packing에 속한 원래 GEMM은 같은 config여야 한다(다르면 예외).
`analyze_layer`의 대응표(원래 이름 → kernel class)도 packed 기준으로 만든다. 모든 layer의
GEMM 이름이 분석한 layer와 같아야 하며, 없는 이름은 `KeyError`로 드러난다(`compile_model.configure_with`).

### 2.9 UPMEM에서의 instance 배치

UPMEM은 DPU를 instance 수만큼 나눠 실행한다. instance 하나가 쓰는 DPU 수는 config의
`p_m·p_n·p_k`이고, 동시에 실행되는 instance 수는 `p_b = min(instances, units / (p_m·p_n·p_k))`이다
(`execution.select_layer_config`). DPU 하나는 Execution Tile 하나를 맡고, 그 안에서 tasklet이 행을 나눈다.

AiMX와 packing 효과가 다른 이유는 instance를 맡는 장치 수와 계산 단위이다. AiMX는 instance 하나를
FPGA 하나가 계산할 수 있어 ①에서 B를 한 번만 받고, MAC 단위가 넓어 ③의 0이 padding에 흡수된다.
UPMEM은 instance를 DPU 여러 개로 나누므로 DPU마다 operand 사본이 필요하고, 0이 그대로 계산된다.

---

## 3. Torch runtime memory management

### 3.1 메모리 table

모든 unit이 같은 배치이므로 unit 메모리 base로부터의 offset table 하나를 쓴다
(`backend/residency.py:plan_memory`, `MemoryTable`). phase 영역은 offset 0부터 위로, key/value cache는
용량에서 아래로 쌓는다.

```text
offset 0                                                                                  kv_base                    C
│ phase 영역 (phase마다 offset 0부터, 서로 덮어씀)                                          │ key/value cache            │
│ slot0 W │ slot1 W │ … │ slot0 S │ slot1 S │ … │ L0 cache state │ L1 cache state │ … │ in │ out │ … │ L1 V │ L1 K │ L0 V │ L0 K │
  W = weight, S = state(cache kernel state 제외), cache state = 그 layer의 cache kernel state
```

| 항목 | key (`MemoryTable.entries`) | 규칙 |
|---|---|---|
| weight / state | `(phase, layer, kernel, operand)` | slot과 group에 속함. 같은 slot의 layer는 같은 offset |
| cache kernel state | `(phase, layer, kernel, operand)` | slot·group 없음(None). 모든 slot state 뒤에 layer 순서로 이어진다(`PhaseLayout.kv_kernel_state_bytes`) |
| input / output | `(phase, layer, kernel, operand)` | phase의 scratch. kernel마다 scratch 시작부터 놓으므로 크기는 kernel 최댓값 |
| KEY / VALUE operand | `(phase, layer, kernel, operand)` | 그 layer cache 항목의 offset을 그대로 씀 |
| cache | `("kv", layer, KEY/VALUE)` | phase 없음. layer마다 key, value 순서로 용량에서 아래로 |
| cache 줄 | `("kv_row", layer, KEY/VALUE, 줄)` | cache 영역을 줄로 나눈 항목. 모든 unit에서 같은 offset이고, 내용이 어디 있는지는 host 열 (UPMEM: host cache 줄, AiMX: B 행 8 KB의 region host shadow) |

- cache 영역 크기는 그 영역을 읽는 kernel operand가 보고한 unit당 bytes이며, 같은 영역을 읽는 kernel은 bytes가 같아야 한다(다르면 예외).
- target이 줄 bytes를 주면(`device.kv_rows` → `plan_memory(kv_row_bytes=…)`) cache 영역마다 줄 항목을 더 둔다.
  영역 bytes가 줄 bytes의 배수가 아니면 예외다.
- target이 `device.kv_placements`로 `KVPlacement`를 주면 같은 `area`의 layer들이 메모리 영역 하나를 나눠 쓰고, kernel operand는
  영역 시작에서 `shift_bytes` 뒤를 읽는다. 지금은 AiMX만 쓴다.
- cache를 처음 읽는 phase 전의 phase는 cache 범위까지 unit 전체를 쓰고, 그 phase부터는 `kv_base` 아래에서 끝난다.
- `bytes_per_unit`은 한 시점에 unit이 담는 최대 bytes(cache 전 phase 영역, 또는 cache + 그 뒤 phase 영역)이다.

Session은 operand bytes를 device의 `alignment`로 올려 table에 넣고, table을 `region_limit` 이하의 region으로
자른다(`PIMSession._chunks`). region은 어느 phase의 buffer나 cache 항목도 가르지 않는 경계에서만 끝난다.

| | AiMX | UPMEM |
|---|---|---|
| state | slot마다 descriptor chain(state 1, phase 진입 때 Session이 보냄), PMM(state 2, 장치만 씀). cache kernel은 layer마다 따로 | 0 (program은 IRAM) |
| `alignment` | 256 KiB (`OPERAND_ALIGNMENT`) | 8 B (binding 크기 그대로) |
| `region_limit` | `1023 × 2 MiB` | MRAM 용량 |
| region 주소 (`pim_device_region_create`) | FPGA마다 `pim_malloc` + host shadow | `MRAM_BASE + start`, 할당 없음. kernel은 launch마다 binding 주소를 metadata 머리로 받는다 (phase program) |

### 3.2 slot, group과 대응표

phase마다 slot 수를 정하고 layer를 slot과 group에 대응시킨다(`residency._plan_phase`). 입력은 phase의
kernel별 operand bytes(`PIMSession.requirements`, `alignment`로 올린 값), `shared_slot`(= `stationary=False`),
`max_slots`(compile 옵션, 미커밋 기능)이다.

```text
phase_area      = C                     cache를 처음 읽는 phase 전
                  kv_base               그 phase부터
layer_bytes(l)  = layer l의 모든 kernel의 weight + state (cache kernel state 제외)
cache_state(l)  = layer l의 cache kernel state                       (kv_kernel_state_bytes)
scratch         = kernel 중 최대 input bytes + 최대 output bytes
fixed           = Σ_l cache_state(l) + scratch                       slot 수와 무관하게 늘 놓이는 bytes

1. 모두 담기   shared_slot이 아니고, max_slots가 None이거나 ≥ layer 수이고,
               Σ_l layer_bytes(l) + fixed ≤ phase_area
               → slots = layer 수, groups = 1, slot_bytes = (layer_bytes(0), …)
               layer마다 kernel 구성이 달라도 된다
2. 그 밖       모든 layer의 operand별 (kind, bytes) 목록이 첫 layer와 같아야 한다 (다르면 ValueError)
               slots = ⌊(phase_area − fixed) / layer_bytes(0)⌋, slots < 1이면 ValueError
               max_slots가 있으면 slots = min(slots, max_slots)
               shared_slot이면 slots = 1

slot(l)  = l mod slots
group(l) = ⌊l / slots⌋        groups = ⌈layer 수 / slots⌉
```

`max_slots` 예 (layer 32개, 담을 수 있는 slot이 10개일 때):

| `max_slots` | 모두 담기 조건 | slots | groups |
|---|---|---|---|
| None | 실패 | 10 | 4 |
| 4 | 실패 | min(10, 4) = 4 | 8 |
| 40 (layer 32개가 모두 들어가는 경우) | 성공 | 32 | 1 |
| 16 (layer 32개가 모두 들어가는 경우) | `max_slots` < 32라 건너뜀 | min(담을 수 있는 수, 16) = 16 | 2 |

phase 영역은 모든 slot의 weight, 모든 slot의 state, 모든 layer의 cache kernel state(layer 순서), input
scratch, output scratch 순서다. 한 slot 안에서 같은 종류 operand는 kernel 순서로 이어진다. 한 group의 weight는
연속 범위이므로 group 업로드는 unit마다 전송 한 번(UPMEM) 또는 region마다 전송 한 번(AiMX)이다.

### 3.3 runtime 동작

**내용**
compile에서 close까지의 단계를 시점 순서로 적는다. compile은 부른 thread에서 돌고, open 뒤의 모든 단계는
session을 연 thread(이하 owner thread)에서 돈다. 그 밖의 thread는 다음 layer group을 host에서 pack하는
background thread 하나뿐이다(`GroupLoader._start_prefetch`, 이름 `pim-pack-<phase>-group<group>`). region 주소, host 열,
전송 묶음 같은 세부는 [ModelRuntime 설계 "준비 과정"](ModelRuntime_Design.md#준비-과정),
["모델 실행"](ModelRuntime_Design.md#모델-실행),
["전송: memory table의 host 열과 Device ABI"](ModelRuntime_Design.md#전송-memory-table의-host-열과-device-abi)가 다룬다.

**근거**
- `backend/runtime.py`: `PIMSession.compile`/`_build`/`_place`/`__enter__`/`_bind`/`_load_phase`/`run_model`/
  `enter_layer`/`run_kernel`/`_upload_kernel`/`release`/`_free_model`/`close`, `GroupLoader.enter`/`close`
- `backend/upmem_device.py`, `backend/aimx_device.py`: `bind`, `enter_phase`, `pack`, `drop`, `run`, `free`

**예시**

```text
 1. compile        PIMSession.compile → create_device → _build (layer마다 export, LayerPlan, kernel compile,
                   compile_cpu) → device.kv_rows, device.kv_placements → plan_memory → _place
 2. open           __enter__: resident_lock → pim_device_open(first_unit, units) → unit 수 검사
                   → _bind: unit·region마다 pim_device_region_create → kernel마다 device.bind → 첫 phase 진입
 3. phase 진입     _load_phase(phase): device.enter_phase(phase, send)
                     AiMX: kernel마다 chain 조립 → send → STATE 항목 pim_device_push → host page 반환
 4. layer 진입     enter_layer(plan) → GroupLoader.enter((phase, group(l)))      weight_upload="group"
 5. kernel 실행    PIMKernel.forward → run_kernel
                     a. cache kernel이고 대기열이 있으면: 모든 대기 kernel의 prepare_kv → kv_row 항목 push
                     b. weight_upload="kernel"이면: 이 kernel weight 구간 pack → push → drop
                     c. device.run
 6. release        _free_model: GroupLoader.close → device.free → region마다 pim_device_region_destroy
 7. close          current_session 해제 → _free_model(6과 같음) → pim_device_close → resident_lock 해제
```

| 단계 | 시점 | thread | 주체 | 데이터 이동 | 오류 조건 |
|---|---|---|---|---|---|
| 1 compile | `compile_model` 6단계 | 호출 thread | PIMSession, Device(`link`, `kv_rows`, `kv_placements`, `place`), 생성된 코드(artifact 빌드) | 장치 없음. layer마다 CPU에서 한 번 실행(`compile_cpu`, GEMM은 reference 계산) | 두 번째 compile, `weight_upload`가 "group"/"kernel"이 아님, "kernel"과 `stationary=True`, `stationary=False`와 `kv_inputs` → 예외. `plan_memory` 예외(§3.2) |
| 2 open | `with session` | owner thread가 됨 | PIMSession, C runtime(Device ABI), Device `bind` | `pim_device_open`, `pim_device_region_create`(UPMEM: 주소 계산만, AiMX: FPGA마다 `pim_malloc` + host shadow). UPMEM bind: `upmem_model_create`. AiMX bind: (phase, slot) 첫 layer의 kernel마다 job별 context(`aimx_model_create`), cache kernel은 layer마다 자기 context | 두 번째 열기, 다른 session이 열린 context에서 열기 → RuntimeError. 할당 unit 수 ≠ compile unit 수 → ValueError. AiMX: job 수 > FPGA 수, cache kernel의 devices ≠ 1 또는 batch round ≠ 1, slot을 공유하는 kernel의 operand·offset·job 수 불일치 → ValueError |
| 3 phase 진입 | open 때 첫 phase, `run_model`의 phase가 직전과 다를 때 | owner | Device `enter_phase`, PIMSession `_push_state` | UPMEM: 처음 호출이면 모든 phase program build, 그 phase program 적재(`program_load_ms`). AiMX: phase의 kernel마다 stub `upload=3`으로 descriptor chain을 region host shadow에 조립, state 1 항목의 host 열을 채움 → `send`로 Session이 그 STATE 항목 push(`state_bytes`) → stub `upload=4`로 Unchanged chain의 host page 반환 | – |
| 4 layer 진입 | `run_model`의 layer마다 | owner, background pack thread 하나 | `GroupLoader`, Device `pack`/`drop`, C runtime `pim_device_push` | (phase, group)이 직전과 같으면 없음. 다르면 아래 `GroupLoader.enter` | – |
| 5 kernel 실행 | LayerPlan의 PIMKernel partition | owner | PIMSession `run_kernel`, Device `prepare_kv`/`run`, 생성된 코드 | a: §3.4. b: 그 kernel weight 항목만. c: activation 입력 전송, 실행, 출력 회수(UPMEM은 host pool을 잡고 실행 직후 놓음. AiMX는 `.so` lock을 잡고 호출) | – |
| 6 release | 측정 후보마다(§4.1) | owner | PIMSession, Device `free` | background pack join 후 host image 해제, context·handle 해제, region 해제. 장치는 유지되고 다시 `prepare` 가능 | owner가 아닌 thread → RuntimeError |
| 7 close | `with` 종료 | owner | PIMSession, C runtime | 6에 더해 `pim_device_close` | – |

`GroupLoader.enter(key)`의 순서(key = (phase, group)):

```text
key == 직전 key                → 아무것도 하지 않음
key가 보관 목록에 있음           → pack 없이 push만 (keep_packed)
background pack이 있음          → join. 그 key가 아니면 그 결과를 drop하고 지금 pack
그 밖                           → 지금 pack (owner thread)
push → keep_packed가 아니면 drop (owner thread)
prefetch이면 실행 순서의 다음 key를 background thread에서 pack 시작 (보관 중인 key는 건너뜀)
  마지막 phase의 마지막 group 다음은 그 phase의 첫 group (decode step 반복)
```

| 경우 | pack이 도는 thread |
|---|---|
| 첫 key, `prefetch=False`, `stationary=False`(slot 공유면 prefetch를 끈다), background key 불일치 | owner, layer 진입 안에서 |
| groups = 1인 phase의 weight가 region 여러 개에 걸침(`_pack_group`이 None을 돌려줌) | owner, push 안에서 region마다 pack → push → drop |
| 그 밖 | background, 앞 group의 push 직후 시작해 앞 group의 계산과 겹친다 |

push는 같은 장치의 PIM 연산과 겹칠 수 없다. pack은 host 메모리만 쓴다.

compile 옵션 `keep_packed`, `prefetch`, `weight_upload`(미커밋 기능)이 이 단계를 바꾼다.

| 옵션 | 동작 | 근거 |
|---|---|---|
| `keep_packed=True` | pack한 group의 host image를 close까지 보관하고, 다시 들어가면 push만 한다. host가 phase weight bytes를 계속 쥔다 | `GroupLoader(keep=True)`, `kept` |
| `prefetch=False` | background pack 없이 group에 들어갈 때 pack한다 | `GroupLoader(prefetch=False)` |
| `weight_upload="kernel"` | `stationary=False`에서만 받는다(아니면 ValueError). `enter_layer`는 아무것도 올리지 않고, `run_kernel`이 kernel 실행 직전에 그 kernel의 weight 항목 구간 [최소 offset, 최대 끝)을 `device.pack` → push → `device.drop` 한다. GroupLoader를 쓰지 않으므로 `keep_packed`, `prefetch`, `group0_*` 통계는 효과가 없다 | `PIMSession.enter_layer`, `_upload_kernel` |

AiMX의 cache kernel은 layer마다 자기 context를 가지며 bind의 slot 배치 비교(`AiMXDevice.bind`의 `slot_kernel`)에
들어가지 않는다. 따라서 AiMX decode도 groups > 1을 코드상 막지 않는다(실행 확인은 미확인).

PIMSession은 pack, 업로드, phase 진입마다 `record(lane, start_ns, end_ns, **fields)`로 `timeline`에 항목 하나를
더한다(미커밋 기능). 시각은 `time.perf_counter_ns`이다.

| lane | 기록하는 곳 | 추가 필드 |
|---|---|---|
| `pack_background` | background pack thread | phase, group |
| `pack_main` | `GroupLoader.enter`, `_upload_kernel` | phase, group, `waited_background`(background pack을 기다린 구간인지), kernel 모드는 layer, kernel |
| `upload` | 같은 곳의 push 구간 | phase, group, kernel 모드는 layer, kernel |
| `program_load` | `_load_phase`의 `device.enter_phase` 구간(AiMX는 kernel마다 chain 조립, 전송, host page 반환) | phase |

`timeline`은 `release`에서 비우지 않는다.

### 3.4 key/value cache 규칙

**내용**
host cache가 원본이다. 배치 규칙은 [KV cache 공통 규칙](KVCache_Common.md)이고, 전송 세부는
[ModelRuntime 설계 "Key/value cache"](ModelRuntime_Design.md#keyvalue-cache)가 다룬다.

```text
1. 요청 (owner thread)  write_kv(layer, kind, cache, start, stop)
     그 layer에서 kind cache를 읽는 kernel마다 검사 후 kv_pending[kernel]에 (cache, start, stop) 추가
2. cache kernel 실행 직전 (run_kernel, kv_pending이 비어 있지 않을 때)
     대기 중인 모든 kernel(모든 layer)과 범위마다 device.prepare_kv(kernel, cache, start, stop) → 줄 번호
     ("kv_row", layer, kind, 줄) 항목을 offset으로 중복 없이 모아 offset 순서로 _push → pim_device_push
     kv_pending 비움, kv_push_ms·kv_bytes 누적
```

| `write_kv` 오류 조건 | 예외 |
|---|---|
| 그 layer에 kind cache를 읽는 kernel이 없음 | ValueError |
| cache shape와 `kernel.kv_windows`가 kernel operand `(rows, cols)`와 맞지 않거나 window가 cache 밖 | ValueError |
| `0 ≤ start < stop ≤ positions`가 아님 | ValueError |
| `device.kv_flush_positions`가 None이 아니고 start나 stop이 그 배수가 아님 | ValueError |
| owner가 아닌 thread·context | RuntimeError |

전송은 두 target이 같은 코드이고, host 열을 채우는 방법만 다르다. host cache는 보낼 때까지 그 위치를 유지해야 한다.

**근거**
- `PIMSession.write_kv`/`run_kernel`, `AiMXDevice`·`UPMEMDevice`의 `prepare_kv`.
- AiMX: instance마다 `kernel.kv_operand(cache, instance)`가 window 전체(모든 위치)의 연속 사본을 host에서 만들고, stub
  `upload=2`에 `kv_lo/kv_hi`(원본 행), `kv_col_lo/kv_col_hi`(원본 열 Group), `pack_hosts`(region host shadow)를 준다.
  V는 token이 B 행이고, Kᵀ는 token이 든 Group 전체를 쓴다([Silent-PIM 설계](Silent-PIM_Design.md) §8.4).
  `AiMXDevice.kv_flush_positions`는 class 속성 None이라 범위 단위 제약이 없다.
- UPMEM: 위치 p는 head group의 DPU `p mod (unit 수 / instances)`, 그 DPU의 줄 `p ÷ (unit 수 / instances)`다.
  K, V 모두 tile이 `[위치, head_dim]` host 순서라 host 열이 host cache 줄을 직접 가리킨다(`UPMEMDevice._kv_hosts`,
  host cache의 `data_ptr`이 바뀔 때만 다시 채운다). `kv_rows`가 `kv_flush_positions`를 head 하나의 DPU 수로 정하므로
  `write_kv`는 그 배수 범위만 받는다.
- 측정(`measure_kernel`)은 cache를 쓰지 않는다. E는 cache 값과 무관하다.

**예시**

```text
공통 host KV  K[h, t, f], V[h, t, f] ── write_kv(t0, t1) ──┬── AiMX : window 사본(kv_operand) → stub pack(upload=2, 행과 열 범위),
                                                           │         B 패널 배치, BF16, region host shadow에 씀
                                                           └── UPMEM: 쓰지 않음 (줄 항목의 host 열 = host cache 줄), INT8
                       Session: prepare_kv가 돌려준 줄의 kv_row 항목 → host 열에서 읽어 pim_device_push
```

| target | cache operand 조건 |
|---|---|
| AiMX | GEMM의 B operand, instance마다 FPGA 하나(devices 1), batch round 1 |
| UPMEM | config = `resident_operand_config`: 위치 축 P = unit 수 / instances, DPU당 위치 = Group 16 × tile 수, round 1. capacity는 16 × P의 배수 |

UPMEM GEMV의 행렬은 QK에서 `K[h]`(matvec), SV에서 `V[h]`(vecmat)이고 둘 다 행 = 위치다.
두 생성 예제는 장치에 위치 `[0, flushed)`를 두고, 그 뒤 위치(최대 tail − 1개)와 새 token은 decode layer가 host
cache에서 읽어 CPU에서 attention에 합친다. tail이 다 차면 `write_kv`로 한 번에 보낸다. tail은 두 예제 모두 target 규칙의
flush 위치 수다(AiMX `llama_decode.flush_tokens`: FPGA 8장, Llama-2면 128. UPMEM `llama_generation.kv_plan`: 2048 DPU, head
32개면 64). capacity는 그 배수로 올린다(`examples/aimx/llama_decode.py`, `examples/upmem/e2e/llama_generation.py`).

### 3.5 성능 식

phase 하나에서 class별 kernel 수를 `count`, 선택 후보의 E와 U를 쓰면 한 요청의 layer 하나 시간은 다음과
같다(`model_compile.select_configs`).

```text
reloaded   Σ count · repeats · (E + U)     layer group이 slot을 번갈아 씀, 실행마다 weight 재업로드
           조건: slot_bytes + 최대 input + 최대 output ≤ phase 용량
resident   Σ count · (repeats · E + U)     모든 layer가 자기 slot, weight는 한 번
           조건: layer 수 · slot_bytes + 최대 input + 최대 output ≤ phase 용량
```

slot_bytes는 class마다 count × (footprint weight + state)의 합이다. 이 식은 cache kernel state를 slot과 따로
두는 §3.2의 배치를 구분하지 않는다(cache class의 state도 slot_bytes에 들어간다). repeats = 1이면 두 식이 모두
E + U이고, 더 많은 선택이 들어가는 reloaded를 쓴다. `stationary=False`면 reloaded만 푼다.
runtime에서 groups > 1이면 phase를 실행할 때마다 모든 group을 다시 올리며, 다음 group의 pack만 계산과
겹치고 push는 겹치지 않는다. `keep_packed=True`면 두 번째 실행부터 pack이 없고 push만 남는다.
`group0_pack_ms`, `group0_upload_ms`는 가릴 앞 실행이 없는 첫 group의 비용이다.

---

## 4. Compile time

```text
compile_model(phases, *, target, units, kv_inputs, repeats, runtime_options, cache_path, …)   model_compile.py
  0. stationary=False이고 kv_inputs가 있으면 ValueError
  1. spec = target_spec(target, num_units=units, **runtime_options)
  2. tune_phase (phase마다)     analyze_layer(첫 layer, kv_inputs[phase](0, inputs), packing) (§2.1)
                                → class마다 tune_kernel_class (packed class는 member class를 먼저)
                                configs가 있으면 cache class가 아닌 class는 그 config 하나만 (§4.1)
  3. kv_bytes_bound (phase마다) Σ_cache class ⌈layers / kv_layers_per_area⌉ × count × max(후보 cache footprint)
                                KV 상한 = phase 중 최댓값
  4. capacity                   상한이 0이 아닌 첫 phase 전: C, 그 phase부터: C − KV 상한
  5. select_phase (phase마다)   packing 유지/분리 조합마다 select_configs, 가장 짧은 시간 (§4.2)
  6. PIMSession(spec), torch._dynamo.reset, session.compile(..., packing, stationary, keep_packed,
     prefetch, max_slots, weight_upload)                    장치 할당 없음
       옵션 검사 → create_device
       → _build: phase마다 layer마다 export → analyze_fx_gemms → configure(선택 config, pack 여부)
                 → build_layer_plan → plan_model(kernel.prepare: select_layer_config,
                   torch.compile, compile_invocation → device.link) → compile_cpu (다음 layer 입력)
       → device.kv_rows, device.kv_placements → plan_memory(shared_slot, kv_row_bytes, kv_placements, max_slots)
       → _place: kernel.entries, device.place, GroupLoader, _chunks (region 분할)
  7. 검사                       phase마다 layer 0의 kernel_key 개수 = 선택 class의 count (다르면 ValueError)
                                모든 layer의 (shape, instance 수, weight mask) 목록 = layer 0 (다르면 ValueError)
  8. CompiledModel(session, report)
```

`kv_layers_per_area`는 base spec의 target model이 정한다(AiMX에서 layer 여럿이 B 행 하나를 나눌 때 1보다 크다).
`compile_ms`는 6~7단계의 시간이다.

### 4.1 측정

kernel class마다 kernel 하나만 담은 Torch module(`KernelModule`)을 만들고, class 하나의 후보들을
측정 프로세스 하나에서 잰다(`KernelMeasurer`). 측정 프로세스는 spawn으로 띄우고 장치를 한 번만 연다.

```text
측정 프로세스 (class마다 1개, 첫 measure 호출에서 시작, spec = kernel_target(problem, kv_transposed))
  weight 난수 생성 1회
  PIMSession(spec) open 1회        create_device, pim_device_open (compile 전이라 bind 없음)
  후보마다 (Pipe로 config 수신)
    torch._dynamo.reset → session.prepare({"kernel": ...}, kv_inputs)   cache class는 첫 입력이 cache
      _build(packing·stationary·prefetch 켬, keep_packed 끔, max_slots 없음) → _bind
      (region 생성, bind, phase "kernel" 진입)
    kernel shape와 instance 수가 class와 같은지 검사 (다르면 ValueError)
    enter_layer (group 하나의 pack + push 시간 = U)
    run_model("kernel") × warmup(기본 1) → × repeat(기본 3), 반복마다 wall time → 중앙값 = E
    session.release (GroupLoader.close → device.free → region 해제) → 결과 송신
  config = None 수신 → close
```

측정 결과(`PIMBenchmarkResult`)는 `total_ms` = E, `correctness` = None, `timings` = `("weight_upload", U)` 다음에
E가 중앙값인 반복의 native 단계 시간(`driver._STAGE_NAMES[target]` 순서로 `kernel.library`의 `pim_timing_ms`)과
`("invoke", 그 반복의 device 호출 시간)`, `physical_allocations` = 한 kernel의 (weight, state, input, output
[, cache]) bytes이다. timing 이름 `weight_upload`는 측정 기록의 U이고, compile 옵션 `weight_upload`(§3.3)와
이름만 같다.

| 항목 | 값 |
|---|---|
| 측정값 | E, 첫 업로드(측정 기록의 timing 이름 `weight_upload`), footprint(weight, state, input, output, cache class는 cache bytes) |
| 실패 | 결과 전에 측정 프로세스가 끝나면 `correctness=False`, `exit_code`로 기록하고 선택에서 제외. 다음 후보는 새 프로세스 |
| 제약 | `kernel_constraint`: weight kernel과 cache kernel은 M/N/K round 1, cache kernel은 모든 instance가 한 batch round(`instances × P ≤ units`)이고 `resident_operand_reason`을 만족, 나머지는 round ≤ `max_initial_scheduling_rounds`(기본 4) |
| seed 공간 | `partition_axes`: target이 k를 나눌 수 없으면 k partition은 1. `instance_units = max(1, units / instances)`. weight/cache kernel의 초기 round 패턴은 (1, 1, 1)만 |
| budget | class마다 `max_benchmarks`(기본 20), `max_generations`(기본 10) |
| cache | 기본 `workspace/Experiment/Autotuner/autotune_cache.json`. context는 `<template>\|model\|<op>\|w<weight mask>\|x<instances>`, cache class는 `\|kv<mask>[t]`를 덧붙임 |

cache에 있는 후보만 쓰면 측정 프로세스를 띄우지 않는다. 측정 대상과 조회 key는
`target_model(spec).kernel_target(problem, key.kv_transposed)`(AiMX GEMM batch)이고, cache 기록 중 실패한 것
(`correctness=False`)과 지금 제약(`kernel_constraint`)을 어기는 것은 후보에서 뺀다(`tune_kernel_class`).

`configs`(class label → config, §5.1)가 주어지면 cache class가 아닌 class는 탐색하지 않는다.

| 단계 | 동작 | 오류 |
|---|---|---|
| 1 | `configs[class label]`을 읽는다. packed class는 member class를 먼저 재므로 member label도 있어야 한다 | label이 없으면 KeyError |
| 2 | `ConstraintEngine(problem, kernel_target spec, kernel_constraint)`로 검사한다 | 위반이면 측정 전에 ValueError |
| 3 | 같은 config의 측정 기록이 cache에 없을 때만 한 번 잰다 | – |
| 4 | 그 config 하나만 후보로 남긴다 | – |

cache class는 `configs`가 있어도 target 규칙(`resident_operand_config`)으로 탐색한다.

### 4.2 선택

phase마다 packed class(origin이 있는 class, 규칙 ①·②)의 유지/분리 조합(`product`)을 모두 시도한다.
`concat=False`면 규칙 ②(origin 축 n) class는 분리만 시도한다. 분리하면 그 class를 member class로 바꾸고,
member key가 다른 class와 같으면 하나로 합친다. 조합마다 `select_configs`가 class별 후보 하나를 고른다.

- reloaded와 resident 두 계획(§3.5)을 각각 푼다. slot bytes는 kernel마다 더하고 scratch는 최대 input + 최대 output이므로, slot bytes·input·output·시간 모두에서 지지 않는 부분 선택만 남기는 multiple-choice knapsack이다.
- 용량 조건을 만족하는 것 중 시간이 가장 짧은 계획을 쓴다. 들어가는 선택이 없으면 그 조합은 제외하고, 모든 조합이 제외되면 ValueError.
- `fastest_only=True`(미커밋 기능)면 class마다 E가 가장 짧은 측정 후보 하나만 `select_configs`에 넘긴다. 그러면 선택은 packing 조합과 계획(reloaded/resident)만 정하고, 그 후보가 용량을 넘는 조합은 제외된다.
- 분리를 고른 GEMM은 `PIMTorchConfig(pack=False)`로 컴파일한다. 조합별 결과는 `report["phases"][phase]["packing"]`에 남는다.
- 선택 뒤 `print_selection`이 class마다 E 최소 후보와 고른 후보, 바꿨을 때의 bytes와 시간 차이를 출력한다.

튜닝의 초기 후보는 세 가지다.

| 후보 | 재료 | 규칙 |
|---|---|---|
| 넓힌 후보 (`widened_configs`) | packing member class의 cache 최선 config | 합친 축의 tile만 packed 크기를 덮도록 키움 (member round 유지). Block m이 다르면 제외 |
| 맞춘 후보 (`fitted_configs`) | 같은 context의 비슷한 shape cache 최선 config 4개 | block, group, partition 유지. 모든 tile을 이 shape를 1 round로 덮도록 재계산 |
| 상주 후보 (`resident_operand_config`) | cache class만 | target이 정한 padding 없는 상주 B config |

---

## 5. 인터페이스

### 5.1 API

```python
from torch_backend import compile_model
from triton.backends.pim.residency import KEY, VALUE

compiled = compile_model(
    {"prefill": (prefill_layers, prefill_example), "decode": (decode_layers, decode_example)},
    target="upmem", units=2048,
    kv_inputs={"decode": decode_kv_inputs},          # kv(index, inputs) -> {KEY: cache, VALUE: cache}
    repeats={"prefill": 1, "decode": new_tokens - 1},
    runtime_options={"nr_tasklets": 16}, cache_path=..., max_benchmarks=20,
    packing=True, stationary=True,
)
compiled.report   # §5.1 report 표
with compiled.session as session:
    session.write_kv(layer, KEY, key_cache, start, stop)
    hidden = session.run_model("prefill", *inputs)
    hidden = session.run_model("decode", *inputs)
    rows = session.memory_table()
```

`compile_model`의 인자 전체(`model_compile.compile_model`). `phases` 뒤는 모두 keyword 인자다.

| 인자 | 기본값 | 동작 |
|---|---|---|
| `phases` | 필수 | phase 이름 → (layers, example_inputs), 실행 순서 |
| `target`, `units` | 필수 | `target_spec(target, num_units=units, **runtime_options)` |
| `kv_inputs` | None | phase → `kv(index, inputs) -> {KEY/VALUE: host cache}`. 없으면 cache는 host에 남는다 |
| `repeats` | None | phase → 한 요청이 그 phase를 실행하는 횟수. None이면 모두 1 |
| `runtime_options` | None | target runtime option (UPMEM `nr_tasklets` 등) |
| `cache_path` | `DEFAULT_CACHE_PATH` | autotuner cache 파일 |
| `max_benchmarks`, `max_generations` | 20, 10 | class마다 탐색 예산(`SearchBudget`) |
| `warmup`, `repeat` | 1, 3 | 측정 반복(§4.1) |
| `seed` | 0 | 탐색 seed |
| `packing` | True | False면 FX packing ①②③과 instance 묶음 없이 GEMM마다 kernel 하나 (CSE와 cache 묶음 ④⑤는 유지) |
| `stationary` | True | False면 phase마다 slot 하나를 모든 layer가 차례로 씀(layer마다 weight 재업로드, prefetch 없음), reloaded 계획만 선택. `kv_inputs`와 함께 주면 ValueError |
| `concat` | True | False면 규칙 ② class를 항상 분리(§4.2) |
| `keep_packed` | False | True면 pack한 group host image를 보관하고 다시 들어가면 push만(§3.3) |
| `prefetch` | True | False면 background pack 없이 group 진입 때 pack(§3.3) |
| `configs` | None | class label(`KernelKey.label()`, 예: `"weight aten._int_mm.default (1024, 4096, 4096) x1 int8"`, `examples/upmem/analytical_configs.py`) → config. 탐색 없이 그 config를 한 번 잰다. cache class는 제외. label이 없으면 KeyError, 제약 위반이면 측정 전 ValueError(§4.1) |
| `fastest_only` | False | (미커밋) True면 class마다 E 최소 후보 하나로만 선택(§4.2) |
| `max_slots` | None | (미커밋) phase마다 slot 수 상한, 곧 group 하나의 layer 수 상한(§3.2) |
| `weight_upload` | `"group"` | (미커밋) `"kernel"`이면 kernel 실행 직전에 그 kernel weight만 업로드. `stationary=False`에서만(§3.3) |

예제 `examples/upmem/upmem_workloads.py`는 `--fastest-only`, `--layers-per-group`(→ `max_slots`),
`--weight-upload group|kernel`로 미커밋 옵션 셋을 넘긴다.

| `report` 항목 | 내용 |
|---|---|
| `target`, `units`, `spec` | 인자와 `asdict(spec)` |
| `packing`, `stationary`, `concat`, `keep_packed`, `prefetch`, `fastest_only`, `max_slots`, `weight_upload` | 인자 그대로 |
| `fixed_configs` | `configs`가 주어졌는지 |
| `memory` | `kv_bytes`, `kv_base`, `kv_bytes_bound`(4단계 KV 상한), `phase_capacity_bytes`, `kv_regions`(layer, kind, offset, bytes), `bytes_per_unit`, `capacity_bytes`, `phases`(slots, groups, slot_of_layer, group_of_layer, slot_bytes, scratch_bytes, bytes) |
| `compile_ms` | `session.compile`과 7단계 검사 시간 |
| `phases[phase]` | `layers`, `repeats`, `plan`(`"reloaded"`/`"resident"`), `estimated_execution_ms`(layer 수 × Σ count × 선택 E, 업로드·CPU 제외), `analysis_ms`, `tuning_ms`, `selection_ms`, `packing`(조합마다 `separated`, `layer_ms`, `slot_bytes`, `scratch_bytes`, `plan`), `kernel_classes` |
| `kernel_classes[]` | `label`, `mnk`, `op`, `weight_mask`, `instances`, `kernels_per_layer`, `measured`(후보 수), `selected`·`fastest`(각각 `config`, `execution_ms`, `first_upload_ms`, `footprint`) |

`memory_table(units=None)` 행: unit(기본은 모든 unit)과 table 항목마다
`unit, kind, phase, layer, kernel, operand, slot, group, offset, bytes, address`(그 unit의 장치 물리 주소 `pa`).

### 5.2 PIMSession과 Device 계약

PIMSession이 모델 전체(장치, table, region, plans, group 업로드, phase state, cache 대기열, 통계)를 소유하고,
Device는 target 고유 동작만 구현한다([AddingTarget.md](AddingTarget.md) §7).

| PIMSession | 시점 | 하는 일 | 부르는 Device 멤버 |
|---|---|---|---|
| `compile(phases, *, kv_inputs, packing, stationary, keep_packed, prefetch, max_slots, weight_upload)` | compile | 옵션 검사, `create_device`, layer마다 LayerPlan(kernel compile 포함), `kv_rows`·`kv_placements` → `plan_memory`, `_place`(table 항목, GroupLoader, region 분할) | 생성자, `library`(ABI 선언), `link`, `kv_rows`, `kv_placements`, `alignment`, `place`, `region_limit` |
| `compile_invocation(kernel, inputs)` | compile (`PIMKernel.prepare`) | Triton launch를 가로채 pointer·scalar 인자를 정리하고 artifact 연결 | `link` |
| `__enter__` | open | `resident_lock`, `pim_device_open`, unit 수 검사, compile된 경우 `_bind`(region 생성, bind, 첫 phase 진입) | `first_unit`, `library`, `num_units`(설정), `bind`, `enter_phase`, `spec`(실제 unit 수로 교체) |
| `prepare(phases, *, kv_inputs)` | 열린 session (측정) | `_build`(packing, stationary, prefetch 켬, keep_packed 끔, max_slots 없음, weight_upload는 "group") + `_bind` | 위 둘 |
| `run_model(phase, *inputs, after_layer=None)` | 요청 | phase가 바뀌면 `_load_phase`, layer마다 `enter_layer` → LayerPlan 실행 → `after_layer(index, outputs)` | `enter_phase`, `library`(STATE push) |
| `enter_layer(plan)` | layer 진입 | `weight_upload="group"`이면 `GroupLoader.enter((phase, group))`, `"kernel"`이면 없음 | `pack`/`drop`, `library`(push) |
| `run_kernel(kernel, matrices, output)` | kernel 실행 (`PIMKernel.forward`) | cache 대기열 push, `"kernel"` 모드면 그 kernel weight 업로드, kernel 호출, `kernel_times[(이름, shape)]`에 calls·`invoke_ms`·`kv_push_ms` | `prepare_kv`, `pack`/`drop`, `library`(push), `run` |
| `write_kv(layer, kind, cache, start, stop)` | 요청 | 검사 후 대기열(§3.4) | `kv_flush_positions` |
| `record(lane, start_ns, end_ns, **fields)` | pack·업로드·phase 진입마다 | `timeline`에 항목 하나(§3.3). background thread도 부른다 | – |
| `requirements(plans)`, `memory_table(units=None)` | compile / open 뒤 | operand별 bytes, table 행과 장치 주소 | `alignment` |
| `release()` | 측정 후보마다 | `_free_model`: GroupLoader.close → `device.free` → region마다 `pim_device_region_destroy`, 모델 상태 비움(장치 유지) | `free`, `library` |
| `close()` / `__exit__` | close | current_session 해제 → `_free_model` → `pim_device_close` → `resident_lock` 해제, `kv_table` 비움 | `free`, `library` |
| `stats(native=True)` | open 뒤 언제든 | session + GroupLoader + device 누적 통계 | `stats` |
| `reserve_kv`, `append_kv`, `kv_view` | 언제든 | 장치와 무관한 layer별 CPU KV 저장소(`kv_table`). `write_kv` 경로와 연결되지 않는다 | – |

`run_model`, `write_kv`, `prepare`, `release`, `memory_table`, `close`는 session을 연 thread와 context에서만 부를 수
있다(`_check_owner`, 아니면 RuntimeError).

### 5.3 모듈

| 모듈 | 역할 |
|---|---|
| `torch_backend/fx_analysis.py`, `fx_normalization.py` | GEMM 찾기, `linear`/`addmm` → `mm` |
| `torch_backend/fx_packing.py` | CSE, 규칙 ①~⑤, ③의 target model 판정, `ConcatenatedWeight` |
| `torch_backend/model.py` | `_freeze_graph`, `build_layer_plan`, `LayerPlan`, `PIMKernel`, `CompileModelCPU` |
| `torch_backend/model_policy.py` | `KernelKey`, `analyze_layer`, `kernel_constraint` |
| `torch_backend/model_compile.py` | `KernelMeasurer`, `measure_kernel`, `tune_phase`, `tune_kernel_class`, `kv_bytes_bound`, `select_configs`, `select_phase`, `compile_model` |
| `torch_backend/execution.py` | `gemm_problem`, `resolve_execution`, `select_layer_config` |
| `torch_backend/lowering.py`, `template.py`, `backend.py` | `mm`/`_int_mm` → PIM GEMM/GEMV template, Inductor 설정 override |
| `backend/residency.py` | `plan_memory`, `_plan_phase`, `MemoryTable`, `PhaseLayout`, `KVPlacement`, `token_rows`, `token_columns` |
| `backend/runtime.py` | `PIMSession`(`record`, `timeline` 포함), `Device` 계약, `CompileInvocation`, `GroupLoader`, `group_order`, `resident_lock` |
| `backend/upmem_device.py`, `aimx_device.py` | target Device: 장치·region, 생성 코드 연결, bind, group pack/push, cache 쓰기, 통계 |

---

## 6. 단일 GEMM `torch.compile` 경로

### 6.1 흐름

**내용**
tensor는 계속 CPU에 있다. PIM은 tensor device가 아니라 GEMM template의 compile·실행 backend다.
`PIMInductorBackend`가 `compile_fx` 호출 하나 동안 GEMM lowering과 scheduling을 바꾸고, 나가면서 되돌린다.
GEMM은 PIM template(Triton 소스 → PIMBackend)으로, 나머지 node는 stock Inductor C++(`cpu_backend="cpp"`)로 간다.

**근거**
- `torch_backend/backend.py` (`PIMInductorBackend`, `_inductor_overrides`), `lowering.py` (`PIMGemmLowering`),
  `scheduling.py` (`PIMCombinedScheduling`: PIM template → TritonScheduling, 그 밖 → CppScheduling)

**예시**
```text
torch.compile(fn, backend=PIMInductorBackend(PIMTorchConfig(...)), fullgraph=True, dynamic=False)
  aten.mm (FP32 → FP32, BF16 → BF16) / aten._int_mm (INT8 → INT32)
    → validate_pim_gemm      rank 2, dtype, CPU, static 양의 M/N/K
    → gemm_problem           M = 1 또는 N = 1이면 matvec, 아니면 matmul
    → resolve_execution      kernel_target spec, config 선택 (§6.3), ConstraintEngine 검사
    → matmul: require_contiguous(A, B) → pim_gemm_template
      matvec: stride 그대로 → pim_gemv_template (행렬의 연속 축이 출력 축이면 VECMAT)
    → Triton source → TTIR → TTShared → PIM Common IR → UPMEM | AiMX
  출력 C[M, N] (CPU tensor)
```

### 6.2 template

**내용**
source grid는 출력 block(M, N)만 나눈다. K는 한 번의 완전한 reduction으로 적고, K를 나누는 `tile_k`와
`p_k`는 backend option으로만 Common IR에 전달한다. 그래서 source grid, constexpr, 출력 ABI에는 나타나지
않는다. 서로 다른 K 조각의 결합은 Common `pim.combine`과 target lowering이 맡는다.

**근거**
- `torch_backend/template.py`: `pim_gemm_grid`("independent M/N output blocks"), `pim_gemv_grid`(출력 행 block),
  누산 dtype `ACC_TYPE`(INT8은 `tl.int32`), `TORCH_GEMM_TEMPLATE_VERSION = "torch-gemm-semantic-k-v2"`
- Block 크기와 `ACC_TYPE`은 template constexpr, `group_*`/`tile_*`/`p_*`는 backend option이다 (`execution.py`).

### 6.3 config 선택

**내용**
`PIMTorchConfig`가 config를 정하는 방법은 우선순위 순서로 셋이다. 어느 경로든 결과는 `ConstraintEngine`을
통과해야 하고, lowering이 값을 보정하지 않는다.

**근거**
- `torch_backend/config.py` (`PIMTorchConfig`), `execution.resolve_execution`

**예시**

| 순서 | 필드 | 동작 |
|---|---|---|
| 1 | `config=PIMConfig(...)` | 그대로 쓴다. autotuner가 후보를 잴 때 쓰는 통로 |
| 2 | `autotune_cache_path=...` | 그 cache의 best. 없으면 예외 (seed로 넘어가지 않음) |
| 3 | (둘 다 없음) | `heuristic_seeds`의 첫 후보 |

| 그 밖의 필드 | 내용 |
|---|---|
| `spec` | target spec. None이면 기본 UPMEM spec (`backend/target.py`) |
| `pack` | False면 `fx_packing`이 이 GEMM을 묶지 않는다 (model compile의 분리 선택) |
| `kv_transposed` | 이 GEMM의 operand가 cache window의 전치(AiMX QK의 Kᵀ)이면 True. `resolve_execution`과 `select_layer_config`가 `kernel_target(problem, kv_transposed)`로 넘긴다(AiMX는 batch를 N 대신 Kᵀ Group n으로 정함). 모델 경로에서는 `PIMKernel.prepare`가 `kernel.kv`로 채운다 |
| `num_warps`, `num_stages` | triton.compile 옵션 스키마를 채우는 값 (PIM에는 의미 없음) |
| `force_single_compile_thread`, `disable_fx_graph_cache` | compile worker subprocess에는 runtime patch가 없고, FX graph cache는 lowering 교체를 key에 넣지 않으므로 둘 다 막는다 |

backend option key는 `config.PIM_OPTION_KEYS`에 있는 것만 받는다(`validate_pim_options`). 모르는 key는
`PIMBackend.parse_options`가 조용히 버리기 때문이다.

### 6.4 runtime 연결

**내용**
tensor device는 CPU인데 compile target은 PIM이므로 Torch runtime의 driver 선택을 세 곳에서 monkeypatch한다
(`runtime_compat.install`, `PIMInductorBackend.__call__`이 처음 불릴 때 한 번 걸고 되돌리지 않는다).
PIM backend를 쓰지 않은 프로세스는 stock torch 그대로다.

**근거**
- `torch_backend/runtime_compat.py`
  - `triton_helpers.set_driver_to_backend(name)`(새로 심는 함수): backend를 이름으로 고른다. `PIMDriver.is_active()`는 항상 False라 자동 선택되지 않는다.
  - `CachingAutotuner._precompile_config`: `triton_meta["compile_backend"] == "pim"`이면 tensor device 대신 PIM driver로 `triton.compile`하고, backend option을 `validate_pim_options`로 검사해 넣는다.
  - `CachingAutotuner._make_launchers`: PIM template이면 launcher를 만들기 전에 PIM driver를 active로 둔다(compile 결과를 cache에서 되살려 `_precompile_config`를 건너뛴 경우).

### 6.5 offline autotuning

**내용**
Inductor lowering 안에는 fake tensor뿐이라 잴 입력이 없다. `examples/autotune_torch.py`가 config 후보마다
`torch.compile`을 새로 만들어 Torch 경로 전체(Inductor wrapper, layout 처리 포함)를 재고, 그 결과를 autotuner
cache에 남긴다. cache context에 Torch template version이 들어가므로, 같은 cache 파일을 직접 Triton 예제와
함께 써도 서로 덮어쓰지 않는다.

**근거**
- `examples/autotune_torch.py` (`--target upmem|aimx`, `--num-units`, `--dtype int8|float32|bfloat16`, `--m/--n/--k`, `--retune`)
- 기본 cache 경로: `autotuner/artifacts.py` `DEFAULT_CACHE_PATH` (`workspace/Experiment/Autotuner/autotune_cache.json`)
- 모델 경로는 이 측정이 아니라 kernel class마다 weight 상주 상태로 따로 잰다 (§4.1).
- 기록 key와 조회 key가 다르다(코드 판독, 실행 안 함). 기록은 `target_spec(...)` 그대로와 matmul
  `PIMProblem(M, N, K)`이고, 조회(`resolve_execution` → `_cached_config`, `select_layer_config`)는
  `kernel_target(problem, kv_transposed)`와 `gemm_problem`(출력 행이나 열이 하나면 matvec)이다. cache context가
  `compute_kind`와 runtime config(AiMX batch)를 포함하므로, 출력 행·열이 하나인 GEMM과 `kernel_target`이 batch를
  바꾸는 AiMX matmul은 기록을 찾지 못한다 (§7.1).

**예시**
```bash
python examples/autotune_torch.py --m 1024 --n 4096 --k 4096                          # UPMEM, INT8
python examples/autotune_torch.py --target aimx --num-units 1 --dtype bfloat16 --m 1024 --n 4096 --k 4096
```

### 6.6 지원 범위

| 항목 | 범위 | 근거 |
|---|---|---|
| op와 dtype | `aten.mm`: FP32 → FP32, BF16 → BF16. `aten._int_mm`: INT8 → INT32 | `PIMGemmLowering.__enter__` |
| 입력 | rank 2, CPU tensor, 두 입력 dtype이 같음 | `validate_pim_gemm` |
| shape | static 양의 정수 M/N/K (`dynamic=False`) | `_static_int` |
| layout | GEMM은 row-major 연속이 아니면 복사를 끼움. GEMV는 stride 그대로 | `make_pim_gemm_lowering` |
| fusion | template 주변 prologue/epilogue fusion 없음 | `scheduling.py` |
| 실패 | 지원 범위 밖이면 `UnsupportedPIMGemm`. CPU fallback 없음 | `config.py` |

| 모듈 | 역할 |
|---|---|
| `torch_backend/backend.py` | `torch.compile` backend entry, Inductor 설정 override |
| `torch_backend/config.py` | `PIMTorchConfig`, backend option key 검사 |
| `torch_backend/lowering.py` | `mm`/`_int_mm` → PIM GEMM/GEMV template |
| `torch_backend/template.py` | GEMM/GEMV template과 version |
| `torch_backend/scheduling.py` | PIM template은 Triton, 나머지는 C++ scheduling |
| `torch_backend/runtime_compat.py` | driver 선택 monkeypatch |
| `torch_backend/execution.py` | `gemm_problem`, `resolve_execution`, `select_layer_config` |
| `torch_backend/_autotuner.py` | autotuner 객체의 import 지점 |

---

## 7. 제한

- 한 phase의 모든 layer는 분석한 첫 layer와 kernel 구성이 같아야 한다. 같은 class의 kernel은 같은 config를 쓴다.
- slot을 공유하는(groups > 1) layer는 operand별 종류와 bytes가 같아야 한다.
- cache kernel state는 slot을 공유하지 않고 layer마다 놓인다. AiMX cache kernel은 layer마다 자기 context를 가지므로
  bind가 groups > 1을 막지 않는다. AiMX는 phase마다 `enter_phase`에서 descriptor chain을 다시 만들므로 Session 하나에
  phase 여럿을 둔다.
- cache kernel은 M/N/K round 1, 모든 instance가 batch round 1이어야 한다. AiMX는 instance마다 FPGA 하나를 쓴다.
- weight를 가진 `bmm`은 지원하지 않는다.
- 측정은 kernel을 하나씩 실행한다. kernel 사이의 host 작업 겹침은 반영하지 않는다.
- group의 push는 PIM 연산과 겹치지 않는다. 겹치는 것은 다음 group의 host pack뿐이다.
- `weight_upload="kernel"`은 `stationary=False`에서만 쓸 수 있다.
- compile 결과는 프로세스 메모리(`CompiledModel.session`)에 있다. 프로세스 사이의 저장은 지원하지 않는다.

### 7.1 미구현과 알려진 결함

모두 코드 판독 결과이며 실행으로 확인하지 않았다.

| 항목 | 실제 동작 | 근거 |
|---|---|---|
| offline autotuning 기록을 lowering이 찾지 못하는 경우 | `examples/autotune_torch.py`는 `target_spec(...)` 그대로와 matmul `PIMProblem(M, N, K)`로 기록한다. lowering은 `kernel_target(problem, kv_transposed)`와 `gemm_problem`으로 조회한다. 출력 행이나 열이 하나인 GEMM(조회는 matvec), `kernel_target`이 batch를 바꾸는 AiMX matmul(조회 spec의 batch가 다름)은 context key가 달라 `_cached_config`가 `UnsupportedPIMGemm`(cache miss)을 낸다. `select_layer_config`로 같은 cache를 읽으면 후보가 없어 ValueError다 | `autotune_torch.main`, `execution.resolve_execution`/`_cached_config`/`select_layer_config`, `autotuner/cache.py` `_context_key` |
| `weight_upload="kernel"`과 다른 옵션 | `keep_packed`, `prefetch`를 함께 줘도 검사나 경고가 없고 효과도 없다(GroupLoader를 쓰지 않음). report에는 준 값이 그대로 남는다. `group0_pack_ms`, `group0_upload_ms`는 0이다 | `PIMSession.enter_layer`, `_upload_kernel`, `compile_model` report |
| AiMX cache window의 host 사본 | 설계는 host에서 window를 만들지 않는 것이었으나, `prepare_kv`가 flush마다 instance별 window 전체(모든 위치)를 `kv_operand`로 복사해 stub에 넘긴다. 복사량은 대기 범위가 아니라 capacity에 비례한다 | `AiMXDevice.prepare_kv`, `PIMKernel.kv_operand` |
| 선택 식과 배치의 cache kernel state 차이 | `select_configs`는 cache class의 state도 slot bytes에 넣어 reloaded 조건을 slot 하나로 본다. `_plan_phase`는 cache kernel state를 모든 layer 몫으로 늘 놓는다. AiMX cache kernel state가 있는 phase에서 reloaded를 고르면 선택은 들어간다고 보고 `plan_memory`가 ValueError를 낼 수 있다 | `model_compile.select_configs`, `residency._plan_phase` |
| slot 공유 경로의 0 bytes layer | 모두 담기에 실패한 phase에서 첫 layer의 weight + state(cache kernel state 제외)가 0이면 `(phase_area − fixed) // 0`으로 ZeroDivisionError가 난다(의도한 ValueError가 아님) | `residency._plan_phase` |
| AiMX decode groups > 1 | 코드상 막지 않지만 실행 확인은 미확인 | `AiMXDevice.bind` |
