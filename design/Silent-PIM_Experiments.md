# Silent-PIM (AiMX) 실험과 실행 방법

AiMX FPGA에서 돌리는 실험의 종류, 각 실험의 입력과 측정 범위, 실행 명령과 결과 위치를 정리한다. 기준은 `decode`
branch의 작업 트리다. target 구현은 [Silent-PIM 설계](Silent-PIM_Design.md), 모델 session과 상주 정책은
[Model Runtime 설계](ModelRuntime_Design.md)가 다룬다. 요청 안에서 session이 하는 일(group 업로드, background pack,
key/value 전송 대기열)은 [Model Runtime 설계 "모델 실행"](ModelRuntime_Design.md#모델-실행)과
["Key/value cache"](ModelRuntime_Design.md#keyvalue-cache), 계수 이름은 ["통계"](ModelRuntime_Design.md#통계)를 따른다.

| 근거 | 경로 |
| --- | --- |
| 환경, 실험 스크립트 | `scripts/env.sh`, `scripts/README.md`, `scripts/experiments/run_{gemm,prefill,decode}.sh` |
| Llama layer (prefill) | `pim_backend/torch_backend/examples/aimx/llama_workloads.py` (`LlamaAimxLayer`, `LlamaAimxAttention`, `PrefillLinear`) |
| Llama layer (decode) | `examples/aimx/llama_decode.py` (`LlamaAimxDecodeLayer`, `CheckpointLinear`, `generate`) |
| compile, breakdown 공통 | `examples/aimx/experiment_common.py` |
| prefill / decode 측정 | `examples/aimx/e2e/benchmark_e2e.py`, `examples/aimx/e2e/benchmark_decode.py` |
| GEMM, attention, layer | `examples/aimx/gemm/benchmark_gemm.py`, `attention/benchmark_attention.py`, `layer/benchmark_layer.py` |
| session, device | `pim_backend/backend/runtime.py` (`PIMSession`, `GroupLoader`), `pim_backend/backend/aimx_device.py` (`AiMXDevice`), `pim_backend/torch_backend/model_compile.py` (`compile_model`, `select_configs`) |
| kernel 단위 | `pim_backend/examples/silent_pim/` |

---

## 1. 공통 조건

| 항목 | 값 | 근거 |
| --- | --- | --- |
| 장치 | FPGA `--fpgas N`장, `--base-fpga 0`부터 | `experiment_common.add_device_arguments`. `[base, base+N)`이 감지된 장치 수 안이어야 한다 (`backend/compiler.py`) |
| GEMM | BF16 × BF16 → BF16 | AiMX 저장·연산 형식 (`llama_workloads.py` docstring) |
| CPU 부분 | FP32 (RMSNorm, RoPE, softmax, SwiGLU, residual) | `llama_workloads.py` |
| head packing | 컴파일러가 결정 (`--qk-heads 1 --pv-heads 1` 기본) | `torch_backend/fx_packing.py` 규칙 (1)(3), decode는 (4)(5) |
| KV 공유 | `--kv share` (query head h가 KV head h // group을 읽음) | `llama_workloads.py` |
| autotune | kernel class마다 최대 `--max-benchmarks`(50)회, 실행마다 `--cache`. config 선택은 prefill을 요청당 3회(`repeats={"prefill": 3}`), decode를 생성 token 수 − 1회 실행하는 것으로 본다 | `experiment_common.compile_session`, `benchmark_decode.main`, `scripts/experiments/*.sh` |
| CPU thread | 측정 프로세스는 `torch.set_num_threads(8)`. 두 스크립트 모두 `OMP_NUM_THREADS=8`, `OMP_DYNAMIC=false`를 export하므로 autotune 측정 프로세스(spawn)도 8 thread다 | `benchmark_e2e.main`, `benchmark_decode.main`, `run_silent_prefill.sh`, `run_silent_decode.sh` |
| lm_head | 마지막 행만 CPU FP32 | `benchmark_e2e.py`, `benchmark_decode.py` |
| prompt | `examples/upmem/e2e/prompt.txt` 앞에서 N token | 실험 스크립트 |

실행 환경은 `source triton_shared/scripts/env.sh`가 만든다 (`conda activate pim_triton`, `MODELS_DIR`,
AiMX SW 경로 `AIMX_PIM_SW`). `scripts/experiments/*.sh`는 이 파일을 직접 불러오며, 결과를 `$ROOT/results/` 아래에 둔다
(`ROOT` = `triton_shared`의 상위 디렉터리). AiMX kernel build는 `AIMX_PIM_SW`가 없으면 `RuntimeError`로 멈춘다
(`backend/driver.py`). 지금 작업 트리의 `env.sh`는 `export AIMX_PIM_SW=…` 줄이 주석 처리돼 있고 `CONDA_BASE`,
`MODELS_DIR`를 이 서버의 경로로 덮어쓴다(미커밋, 서버 전용 수정). AiMX 서버에서는 `AIMX_PIM_SW`를 그 서버의
`pim_sw` 경로로 설정해야 한다.

### 1.1 측정 구간 이름

모든 시각은 `time.perf_counter_ns`다. checkpoint 로드, 기준 출력 계산, compile, session open/close는 어느 구간에도
들어가지 않는다.

| 구간 | 시작 | 끝 | 실험 |
| --- | --- | --- | --- |
| `ttft_ms` | tokenize 직전 | 첫 token ID를 `.item()`으로 받은 직후 | prefill |
| `first_token_ms` | embedding 직전 (`ttft_ms` − tokenize) | 같음 | prefill |
| `layers_ms` | 첫 layer 진입 | 마지막 layer 끝 (`session.run_model` 한 번) | prefill, decode step마다 |
| `step_ms` | decode step의 embedding 직전 | 그 step token `.item()` 직후 | decode |

---

## 2. 실험 목록

| # | 실험 | 스크립트 | 입력 | 결과 (`$ROOT/results/…`) |
| --- | --- | --- | --- | --- |
| 1, 3 | GEMM 성능, autotune 수렴 | `experiments/run_gemm.sh <model> <fpgas…>` | prefill GEMM (M = 1024) | `gemm/<model>/f<N>/report.json` |
| 4 | Attention | 실험 스크립트 없음 (`run_attention.sh`는 f7422bd에서 삭제). `examples/aimx/attention/benchmark_attention.py --checkpoint … --prompt-file … --fpgas <N>`을 직접 실행 | `--layer`(0)의 QKV → QKᵀ → softmax → PV, 1024 token | `--report-dir` |
| 5 | e2e prefill (1024 token) | `experiments/run_silent_prefill.sh --fpgas <N,…> --models <model>` | 32 layer | `prefill/<model>/f<N>/s1024/report.json` |
| 6 | prefill (128/256/512/1024) | `experiments/run_silent_prefill.sh --fpgas <N,…> --seq 128,256,512,1024` | llama2/3 × 4 길이, 32 layer | `prefill/<model>/f<N>/s<seq>/` |
| 7 | decode (128/256/512/1024 뒤) | `experiments/run_silent_decode.sh --fpgas <N,…> --seq 128,256,512,1024` | llama2/3 × 4 길이, 128 token 생성 | `decode/<model>/f<N>/s<seq>/` |
| 8 | ablation: 상주(S)와 FX packing(P) | `run_silent_prefill.sh` / `run_silent_decode.sh --fpgas <N,…> --variant base,S,P,all` | 구성 base/S/P/all × 모델 × 길이 | `<phase>/<model>/f<N>_<variant>/s<seq>/` (`all`은 `f<N>`) |

옵션: `run_silent_prefill.sh`는 `--base-fpga`, `--repeat`, `--variant`, `--no-prefetch`, `--tag`, `run_silent_decode.sh`는
`--base-fpga`, `--new-tokens`, `--steps`, `--variant`, `--keep-packed`, `--no-concat`, `--no-prefetch`, `--tag`를 받는다.
결과 폴더 이름 규칙은 [scripts/README.md](../scripts/README.md)와 각 스크립트 머리 주석에 있다. 모델은 llama2(Llama-2-7b-hf),
llama3(Meta-Llama-3-8B)만 받는다.

모든 실험이 결과 폴더에 `autotune_cache.json`과 `log.txt`를 함께 둔다.

예제 단위의 실험과 검증 스크립트 (`examples/aimx/`):

| 스크립트 | 내용 |
| --- | --- |
| `layer/benchmark_layer.py --residency upload\|resident` | layer 하나: 요청마다 weight upload vs 상주 |
| `verify_llama_layer.py` | layer 하나: AiMX vs HF FP32 |
| `verify_kv_attention.py` | decode attention: 장치 상주 KV를 읽는 QK/PV vs torch BF16 |
| `verify_kv_layout.py` | layer 여러 개가 KV 메모리 영역을 공유할 때의 QK/PV vs torch BF16, 전송 bytes |
| `e2e/verify_decode_model.py` | 모델 전체 decode, KV 상주 |
| `verify_bf16_gemm.py`, `verify_k_alignment.py` | BF16 host GEMM, A의 K pitch 정렬 |
| `benchmark_llama_ttft.py` | 32 layer, 1024 token TTFT와 첫 token |

---

## 3. 실험 6: prefill (`run_silent_prefill.sh` → `e2e/benchmark_e2e.py`)

### 3.1 흐름

`run_silent_prefill.sh --fpgas 4,8 --seq 128,256,512,1024`이면 f4, f8 × llama2, llama3 × 4 길이 = 16회이고, 실행마다 python
프로세스 하나다.

| # | 단계 | 하는 일 | 측정 |
| --- | --- | --- | --- |
| 1 | `run_silent_prefill.sh` | `env.sh`, `PYTHONFAULTHANDLER=1`(OMP 환경변수는 export하지 않음). 조합마다 `python benchmark_e2e.py --fpgas <N> --base-fpga <B> --layers 32 --seq <길이> --repeat <R> --variant <구성> [--no-prefetch] --checkpoint … --prompt-file examples/upmem/e2e/prompt.txt --cache <결과 폴더>/autotune_cache.json --report-dir <결과 폴더>`, 출력은 `log.txt` | 밖 |
| 2 | 준비 | `torch.set_num_threads(8)`. HF checkpoint를 BF16으로 로드(`load_llama`), `--seq` 길이의 RoPE cos/sin, 최종 norm과 lm_head의 FP32 사본 | 밖 |
| 3 | 기준 출력 | prompt tokenize → embedding FP32 → layer마다 HF layer의 FP32 사본(`reference_layer`) → 기준 logits와 token | 밖 |
| 4 | layer 생성 | layer마다 `LlamaAimxLayer`(projection 7개는 `PrefillLinear`: [in, padded out] 연속 BF16 사본 하나), HF layer는 Identity로 바꿔 해제 | 밖 |
| 5 | compile | `compile_session` → `compile_model({"prefill": …}, target="aimx", units=FPGA 수, repeats={"prefill": 3}, runtime_options={"base_fpga"}, cache, max_benchmarks 50, stationary·packing(`--variant`), prefetch)`. kernel class별 autotune → packing·config 선택(§7의 계획 비교) → 32 layer compile → 메모리 배치 | 밖 (`compile_ms`) |
| 6 | session open | FPGA 열기, memory table 범위마다 FPGA별 region(`pim_malloc` + host shadow), context bind(같은 slot의 layer는 slot 첫 layer의 context를 공유), prefill phase 진입: descriptor chain을 host shadow에 만들어 push. weight는 올리지 않는다 | 밖 (`session_open_ms`, `chain_build_ms`) |
| 7 | 요청 | 첫 요청 1 + `--repeat`(3)회 (§3.2) | `ttft_ms` 등 |
| 8 | 파일 | `report.json`, `forward_breakdown.csv`, `gemm.csv`, `attention.csv` (§3.4) | 밖 |

### 3.2 요청 하나

| 순서 | 하는 일 | 들어가는 구간 (`detail_*` 열) |
| --- | --- | --- |
| 1 | `session.stats()`로 시작 계수 | 밖 |
| 2 | tokenize (`prompt_ids`, 정확히 `--seq` token이 아니면 `ValueError`) | `ttft_ms` (`detail_tokenization_ms`) |
| 3 | embedding → FP32 | `ttft_ms`, `first_token_ms` (`detail_embedding_ms`) |
| 4 | `session.run_model("prefill")`: group이 바뀌면 weight pack·push(§3.3), PIM GEMM 호출, CPU 연산 | `ttft_ms`, `first_token_ms`, `layers_ms` (`detail_weight_upload_ms`, `detail_pack_wait_ms`, `detail_run_*_ms`, `detail_run_other_ms`, `detail_cpu_layers_ms`) |
| 5 | `lm_head(norm(마지막 행))` FP32 → argmax `.item()` | `ttft_ms`, `first_token_ms` (`detail_lm_head_ms`) |
| 6 | `session.stats()` 차이(`request_breakdown`), 기준 token 비교, `logits_cosine` | 밖 |

`detail_pack_wait_ms`는 PIM 호출이 같은 stub `.so`를 쓰는 background pack 호출이 끝나기를 기다린 시간이다(호출 시간
`run_wall_ms` 밖, `AiMXDevice.run`). `detail_cpu_layers_ms` = `layers_ms` − (pack + push + pack 대기 + PIM 호출 wall)이다.

### 3.3 측정 기준: group 0이 미리 올라가 있다고 본 TTFT

weight가 FPGA에 다 들어가지 않으면(groups > 1) 요청마다 모든 group을 다시 올린다. 한 group이 실행되는 동안 다음
group의 pack이 background thread에서 진행되고(`runtime.GroupLoader`), 마지막 group에 들어갈 때 다음 요청을 위해
group 0의 pack을 background에서 시작한다. 그래서 첫 요청은 group 0을 main thread에서 pack하고, 두 번째 요청부터는
group 0의 pack이 앞 요청의 마지막 group이 실행되는 동안 시작돼 있으므로 main thread의 "pack g0" 구간은 그 완료를
기다리는 시간이다. 실험은 group 0 진입의 main thread pack(또는 대기) 구간과 push를 뺀 값을 TTFT로 본다. 이 값은 첫 요청과
이후 요청에서 같은 방식으로 계산되며, 이후 요청 3개의 중앙값을 쓴다.

```text
첫 요청:    [pack g0 | push g0 | run g0 (‖ pack g1) | pack g1 대기 | push g1 | run g1 ... | run 마지막 group (‖ 다음 요청의 pack g0)]
이후 요청:  [pack g0 대기 | push g0 | run g0 (‖ pack g1) | ...]
group0_load_ms = group 0 진입의 main thread pack(또는 대기) + push g0      (GroupLoader group0_pack_ms + group0_upload_ms)
TTFT = ttft_ms − group0_load_ms   (= ttft_without_group0_load_ms)
```

| 경우 | 업로드 |
| --- | --- |
| groups = 1 | 첫 요청만 group 0을 올린다. 이후 요청은 업로드가 없고 `group0_load_ms` = 0 |
| `--no-prefetch` | 모든 group을 들어갈 때 main thread에서 pack한다 |
| S off (base, P) | slot 하나를 모든 layer가 차례로 쓴다. layer마다 main thread에서 pack·push, background pack 없음. `group0_load_ms`는 layer 0 하나의 업로드 |
| phase의 유일한 group이 region 여러 개에 걸침 | pack을 push 안에서 region마다 한다(`PIMSession._pack_group`, `_push_group`). 이 pack 시간은 push 시간(`upload_wall_ms`)에 들어간다 |

### 3.4 결과 파일

| 파일 | 행 | 주요 열 |
| --- | --- | --- |
| `forward_breakdown.csv` | 요청별 (iter 0 = 첫 요청), `warm_mean`, `warm_median` (iter 1부터 열마다 평균, 중앙값) | `phase`, `ttft_ms`, `group0_load_ms`, `ttft_without_group0_load_ms`, `first_token_ms`, `layers_ms`, `h2d_ms`/`pim_ms`/`d2h_ms`/`cpu_ms`와 비율, `detail_*` |
| `gemm.csv` | weight GEMM kernel별 (q/k/v/o, gate/up, down. packing 후 이름) | `calls`, `wall_ms`, native 8칸, `other_ms` (32 layer 합, 이후 요청 평균. `--repeat 0`이면 첫 요청) |
| `attention.csv` | activation GEMM kernel별 (QKᵀ, PV) | 같음 |
| `report.json` | — | `memory` (slots, groups), `config_report`, `memory_table`, `kernels`, `calls`(요청마다 시간, 계수, `kinds`, `breakdown`), `summary`(이후 요청의 중앙값과 첫 요청 값), `compile_ms`, `session_open_ms`, `chain_build_ms` |
| `log.txt` | — | 선택된 config, `matches=`, `logits_cosine=` |

PIM-LLM 항목: `h2d` = weight pack + push + `pack_wait_ms` + `desc_h2d` + `h2d` + `h2d_const`, `pim` = `invoke`, `d2h` = `d2h`,
`cpu` = `first_token_ms`에서 나머지. `detail_*` 합은 각 요청 행의 `ttft_ms`다. `warm_median`은 열마다 따로
고른 중앙값이라 합이 맞지 않을 수 있다. breakdown을 group 0 기준으로 보려면 `h2d_ms`와
`detail_weight_upload_ms`에서 `group0_load_ms`를 뺀다.

native 단계 (`backend/driver.py` `_STAGE_NAMES["aimx"]`): `alloc`, `build`, `desc_h2d`, `layout_in`, `h2d`,
`invoke`, `d2h`, `layout_out`, `h2d_const`. `h2d`는 activation 입력(padding 포함), `h2d_const`는 출력을 0으로 시작하는
상수의 전송이다. 이 상수를 C로 복사하는 시간은 PIM 실행이라 `invoke`에 들어간다. FPGA thread마다 잰 값을 job 수로
나눈 thread 평균이다(`AiMXDevice.run`).

---

## 4. 실험 7: decode (`run_silent_decode.sh` → `e2e/benchmark_decode.py`)

decode 측정은 decode phase만 compile한다. prompt는 HF 모델이 CPU에서 prefill해 KV를 채운다(측정 밖).

### 4.1 key/value cache 규칙

host cache는 layer마다 key(RoPE 뒤)와 value BF16 `[KV head, capacity, head_dim]`이다(`llama_decode.empty_caches`).
tail은 장치로 보내지 않고 host cache에만 있는 최근 위치의 최대 개수이고, tail만큼 위치가 모이면 한꺼번에 보낸다.

| 값 | S, all (상주) | base, P (상주 없음) |
| --- | --- | --- |
| tail | 512 ÷ FPGA당 KV head 수 (`llama_decode.flush_tokens`, K^T Group 열 512개를 그 FPGA의 KV head가 나눔) | 16 (장치 cache가 없으므로 CPU tail 계산에만 쓴다) |
| capacity | (prompt + `--new-tokens`)를 tail의 배수로 올림 | prompt + `--new-tokens` |
| 장치 cache | 있음. prompt 위치 전체를 보낸다(`flushed` = prompt) | 없음. cache GEMM이 host cache(capacity 위치 전체)를 operand로 매 step 보낸다 |

예 (prompt 1024, 생성 128):

| 모델, FPGA 수 | FPGA당 KV head | tail | capacity (S, all) |
| --- | --- | --- | --- |
| Llama-2 (KV head 32), 8장 | 4 | 128 | 1152 |
| Llama-2, 4장 | 8 | 64 | 1152 |
| Llama-3 (KV head 8), 8장 | 1 | 512 | 1536 |
| Llama-3, 4장 | 2 | 256 | 1280 |

새 token의 위치가 `position`인 step에서 장치는 [0, `flushed`)를, host는 tail [`flushed`, `position`)을 가진다. QK와 PV는
장치 cache 전체(capacity 위치, `flushed` 이상은 CPU에서 mask)를 PIM으로, tail과 새 token 자신의 key/value를 CPU로
계산한다(`LlamaAimxDecodeLayer.forward`). step이 끝나 `position` + 1 − `flushed` = tail이면 모든 layer의
[`flushed`, `position` + 1)을 `store` → `session.write_kv`로 대기열에 넣는다. 전송은 다음 step의 첫 cache kernel 직전에
일어나고 그 step의 `detail_kv_push_ms`에 들어간다.

### 4.2 흐름

| # | 단계 | 하는 일 | 측정 |
| --- | --- | --- | --- |
| 1 | `run_silent_decode.sh` | `env.sh`, `OMP_NUM_THREADS=8`, `OMP_DYNAMIC=false`, `PYTHONFAULTHANDLER=1`. 조합마다 `python benchmark_decode.py --fpgas <N> --base-fpga <B> --prompt-tokens <길이> --new-tokens <128> --steps <0> --variant <구성> [--keep-packed] [--no-concat] [--no-prefetch] --checkpoint … --prompt-file examples/upmem/e2e/prompt.txt --cache … --report-dir …`, 출력은 `log.txt`. `--keep-packed`의 Llama-2는 BF16 checkpoint 사본을 읽는다 | 밖 |
| 2 | 인자 | `torch.set_num_threads(8)`. `--new-tokens` ≥ 3, `--steps`는 0 또는 [2, `--new-tokens`). 실행하는 step 수 = `--steps`(0이면 `--new-tokens` − 1). capacity와 compile repeats는 `--new-tokens`를 따른다 | 밖 |
| 3 | 준비 | BF16 checkpoint 로드, prompt tokenize(길이 검사), tail·capacity(§4.1), norm·lm_head의 FP32 사본 | 밖 |
| 4 | CPU prefill | `prefill_caches`: HF 모델이 prompt를 CPU에서 prefill(`use_cache=True`), 첫 token = 마지막 logits의 argmax, layer마다 host cache의 [0, prompt)에 key·value 복사 | 밖 |
| 5 | decode layer, CPU 기준 | layer마다 `LlamaAimxDecodeLayer`(`CheckpointLinear`: checkpoint BF16 weight의 전치 view, 복사 없음). 같은 layer를 cache 사본 위에서 eager로 같은 step 수만큼 돌려 기준 token·logits를 만든다(`generate`, store 없음) | 밖 |
| 6 | compile | `compile_model({"decode": …}, kv_inputs={"decode": decode_kv_inputs}(S, all만), repeats={"decode": --new-tokens − 1}, base_fpga, cache, max_benchmarks, stationary, packing, concat(`--no-concat`), keep_packed, prefetch)` | 밖 |
| 7 | session open | FPGA, region, context, decode phase의 descriptor chain을 만들어 push. S/all이면 모든 layer의 prompt 위치 [0, prompt)를 `write_kv`(대기열만, 전송은 step 0) | 밖 |
| 8 | free run | `generate(…, run_decode, store)`: 자기 argmax를 다음 입력으로 쓰며 step을 실행 (§4.3) | `step_ms` (`step_breakdown.csv`의 대상) |
| 9 | teacher-forced run | S/all이면 prompt cache 사본의 [0, capacity)를 다시 `write_kv`. CPU 기준 token을 입력으로 같은 step 수를 실행한다. 계수와 시간을 CSV에 쓰지 않는다 | 측정 안 함 (정확도 비교용) |
| 10 | 파일 | `log.txt`에 free 일치 수, forced argmax 일치 수와 logits `rel_l2`. `step_breakdown.csv`, `gemm.csv`, `attention.csv` (§4.4). `report.json`은 쓰지 않는다 | 밖 |

### 4.3 decode step 하나 (`step_ms`)

| 순서 | 하는 일 | 들어가는 `detail_*` 열 |
| --- | --- | --- |
| 1 | embedding (FP32) | `cpu_outside_layers_ms` |
| 2 | `decode_inputs`: 위치의 RoPE, 장치 위치 mask, tail 위치 index | `cpu_outside_layers_ms` |
| 3 | `run_decode`: `session.stats(native=False)`(Python 계수만), `session.run_model("decode")`, 계수 차이 | `run_model` 구간이 `layers_ms` |
| 3a | group 진입 업로드: step 0은 group 0을 main thread에서 pack + push. groups > 1이면 매 step 모든 group(group 0의 pack은 앞 step 마지막 group 중 background, `--keep-packed`면 둘째 step부터 push만). base/P는 layer마다 pack + push | `weight_upload_ms` (안의 `torch.cat` 시간은 `weight_concat_ms`로 따로) |
| 3b | 첫 cache kernel 직전: 대기열 전송. step 0은 S/all의 prompt 위치 전체, 이후는 앞 step에서 tail이 찼을 때만 | `kv_push_ms` |
| 3c | PIM 호출 (projection GEMV, QK, PV) | `run_*_ms`(native 8칸), `run_other_ms` |
| 3d | PIM 호출이 같은 `.so`의 background pack 호출을 기다린 시간 | `pack_wait_ms` |
| 3e | layer 안 나머지: CPU 연산(norm, RoPE, tail·자기 위치 attention, softmax, SwiGLU, residual)과 partition 사이 처리 | `cpu_layers_ms` |
| 4 | 새 위치 key·value를 모든 layer의 host cache에 쓰기 | `cpu_outside_layers_ms` |
| 5 | tail이 차면 모든 layer `store` (S/all: `write_kv` 대기열만) | `cpu_outside_layers_ms` |
| 6 | `lm_head(norm)` FP32 → argmax `.item()` | `cpu_outside_layers_ms` |

| | step 0 | step 1 이후 |
| --- | --- | --- |
| weight | 모든 group push. group 0은 main thread에서 pack, 나머지는 앞 group 실행 중 background pack (base/P는 layer마다 main thread에서 pack) | groups = 1이면 없음. groups > 1이면 모든 group (base/P는 매 step 모든 layer) |
| key/value 전송 | S/all: prompt 위치 전체 | 앞 step에서 tail이 찼을 때만 그 tail 위치 |
| descriptor chain | 없음 (session open에서 만듦) | 없음 |

step 0은 평균에서 뺀다. cache 배치를 대조하던 단계는 없다(95f0bc9에서 제거).

### 4.4 결과 파일

| 파일 | 행 | 주요 열 |
| --- | --- | --- |
| `step_breakdown.csv` | step별 + `mean_after_first` (step 1부터 열마다 평균) | `step`, `position`, `step_ms`, `layers_ms`, `h2d_ms`/`pim_ms`/`d2h_ms`/`cpu_ms`와 비율, `detail_cpu_outside_layers_ms`, `detail_weight_upload_ms`, `detail_pack_wait_ms`, `detail_kv_push_ms`, `detail_run_*`, `detail_run_other_ms`, `detail_cpu_layers_ms`, `weight_concat_ms` |
| `gemm.csv` | weight GEMV kernel별 | step 1부터의 step 평균 |
| `attention.csv` | KV 상주 QK, PV kernel별 | 같음 |
| `log.txt` | — | `free: match=`, `forced: argmax match=`, `rel_l2` |

PIM-LLM 항목은 UPMEM과 같은 규칙이다: `h2d` = weight upload + `pack_wait_ms` + `desc_h2d` + `h2d` + `h2d_const`, KV
전송(`kv_push`)은 `cpu`에 들어가고 `detail_kv_push_ms`로 따로 본다. `detail_*` 합은 각 step의 `step_ms`다
(`weight_concat_ms`, `weight_pack_ms`, `weight_push_ms`, `entry_pack_ms`, `entry_upload_ms`는 `detail_weight_upload_ms`
안의 시간이라 `detail_` 접두어 없이 따로 둔다).

---

## 5. 실험 8: ablation (`run_silent_prefill.sh` / `run_silent_decode.sh --variant` → `benchmark_e2e.py` / `benchmark_decode.py --variant`)

**내용**
CPU + Silent-PIM 구조는 그대로 두고 두 최적화를 켜고 끈다. 구성마다 그 실행 방식으로 autotuning한
config를 쓴다. S off는 상주 없이 slot 하나를 모든 layer가 차례로 쓰므로 layer에 들어갈 때마다 그 layer의
weight를 다시 올리고(다음 layer의 background pack도 없음), config는 reloaded 계획(실행 횟수 × (실행 + 업로드))으로만 고른다.
KV cache는 host에 두고 GEMM이 operand로 보낸다(decode capacity는 prompt + 생성 수 그대로, tail 16). P off는 FX
packing(①②③)과 instance 묶음을 하지 않아 GEMM 하나가 PIM 호출 하나가 된다. 장치 KV를 읽는 GEMM의 묶음(④⑤)은
KV 상주의 조건이므로 S에 속한다.

**근거**
- `experiment_common.VARIANTS`, `compile_model(stationary=, packing=)`, `PIMSession.compile`
- S: `residency.plan_memory(shared_slot=)`, `PIMSession._place`(shared slot이면 `GroupLoader` prefetch 끔), `model_compile.select_configs(stationary=)`, `benchmark_decode.main`(tail, capacity, `write_kv`)
- P: `fx_packing.pack_gemms(packing=)`, `model.build_layer_plan(packing=)`

**예시**

| 구성 | S | P | 실행 |
|---|---|---|---|
| `base` | off | off | GEMM마다 호출 하나, weight·activation(·KV)을 매번 보냄 |
| `S` | on | off | GEMM마다 호출 하나, weight·KV 상주 |
| `P` | off | on | packing·묶음 후 kernel마다 호출, 매번 보냄 |
| `all` | on | on | 실험 6, 7과 같음 |

```bash
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 4,8 --variant base,S,P,all
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 4,8 --variant base,S,P,all
# 범위 줄이기
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 8 --variant base,all --models llama2 \
  --seq 128,1024 --new-tokens 17
```

| 비교 값 | prefill | decode |
|---|---|---|
| 시간 | `forward_breakdown.csv` `warm_median` `ttft_ms` (모든 전송 포함) | `step_breakdown.csv` `mean_after_first` `step_ms` |
| 원인 | `gemm.csv` + `attention.csv` 행 수와 `calls`, `h2d_ms`, `pim_ms`, `detail_weight_upload_ms` | 같음 + `detail_kv_push_ms` |

S off 구성의 `group0_load_ms`는 layer 0 하나의 업로드이므로, 구성끼리 비교할 때는 `ttft_ms`를 쓴다.

---

## 6. 실행 순서 (FPGA 8장 서버)

코드는 `experiment` branch에 있다. 45abab2 뒤의 C++ 변경은 UPMEM 파일뿐이므로, 693248d(`h2d_const` 칸) 이후로 빌드한
서버는 `git pull`만 하고 다시 빌드하지 않는다. 그보다 앞선 빌드라면 `3_build_triton.sh`로 다시 설치한다(`CC=gcc CXX=g++`,
`llvm_toolchain` env는 zstd 경로만 쓴다). `scripts/env.sh`의 `AIMX_PIM_SW`는 그 서버의 pim_sw 경로여야 한다.
2026-12-01 전의 autotune cache는 `weight_push` 기록이 없어 쓸 수 없으므로 실행마다 새 `--tag`를 준다.
모든 실행은 `--keep-packed`로 weight group을 요청 전에 pack해 둔다(선택 수식의 U는 push만이다). 같은 FPGA를 쓰고
CPU 경합이 측정을 바꾸므로 한 번에 하나씩, 위에서부터 차례로 실행한다. 스크립트는 실패하면 멈추므로(`set -e`) FPGA 개수마다
나눠 실행한다.

```bash
# 0) 확인: merge 뒤 코드(Qwen3, load_inclusive, h2d_const, part_* 열)를 짧게 돌린다
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 2 --seq 128 --models qwen3 --repeat 1 --keep-packed --rule load_inclusive --tag smoke
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 2 --seq 128 --models qwen3 --new-tokens 17 --steps 2 --keep-packed --rule load_inclusive --tag smoke
# 1) scalability: FPGA 1·2·4·8 × 3모델 × 4규칙, prefill 1024, decode 1024 + 128
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 1 --models llama2,llama3,qwen3 --keep-packed --rule optimal,fastest,smallest,load_inclusive --tag rules
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 2 --models llama2,llama3,qwen3 --keep-packed --rule optimal,fastest,smallest,load_inclusive --tag rules
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 4 --models llama2,llama3,qwen3 --keep-packed --rule optimal,fastest,smallest,load_inclusive --tag rules
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 8 --models llama2,llama3,qwen3 --keep-packed --rule optimal,fastest,smallest,load_inclusive --tag rules
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 1 --models llama2,llama3,qwen3 --new-tokens 128 --keep-packed --rule optimal --tag rules
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 1 --models llama2,llama3,qwen3 --new-tokens 128 --steps 33 --keep-packed --rule fastest,smallest,load_inclusive --tag rules
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 2 --models llama2,llama3,qwen3 --new-tokens 128 --keep-packed --rule optimal,fastest,smallest,load_inclusive --tag rules
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 4 --models llama2,llama3,qwen3 --new-tokens 128 --keep-packed --rule optimal,fastest,smallest,load_inclusive --tag rules
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 8 --models llama2,llama3,qwen3 --new-tokens 128 --keep-packed --rule optimal,fastest,smallest,load_inclusive --tag rules
# 2) 길이: FPGA 8, optimal. 입력 sweep(prefill), 문맥 sweep(decode, 출력 128), 출력 sweep(입력 1024, 출력 2048의
#    앞 n step 합). 입력 1024의 prefill과 (1024, 128) decode는 1)의 f8 optimal을 쓴다
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 8 --models llama2,llama3,qwen3 --seq 128,256,512,2048 --keep-packed --tag length
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 8 --models llama2,llama3,qwen3 --seq 128,256,512,2048 --new-tokens 128 --keep-packed --tag out128
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 8 --models llama2,llama3,qwen3 --seq 1024 --new-tokens 2048 --keep-packed --tag out2048
```

f1 decode는 step 하나가 약 9 s라 optimal만 127 step을 모두 돌리고 나머지 규칙은 33 step(UPMEM decode 규칙 실험과 같다)으로
돌린다. optimal run의 "step 0 + 126 × (step 1~32 평균)"과 실제 합을 비교해 외삽 오차를 본다. 결과 폴더 이름에는 생성
token 수가 없으므로 출력 128과 2048은 `--tag`로 나눈다.

---

## 7. 제약과 확인할 것

| 항목 | 내용 | 근거 |
| --- | --- | --- |
| FPGA 수 | 인자로 준 수보다 감지된 장치가 적으면 실패 | `backend/compiler.py` `base_fpga` 주석 |
| 호스트 RAM | groups > 1이면 group 하나의 weight 전체를 host에서 pack한다. prefetch가 켜져 있으면 실행 중인 group과 다음 group의 image를 함께 가질 수 있다. checkpoint(약 13 GB)에 group image가 더해진다. phase의 유일한 group이 region 여러 개에 걸치면 region 하나씩 pack한다 | `runtime.GroupLoader`, `PIMSession._pack_group`, `AiMXDevice.pack` |
| decode의 groups | slot을 공유하지 않는 것은 cache를 읽는 kernel의 state(context, descriptor chain)뿐이다. layer마다 따로 두고, weight는 다른 kernel처럼 group으로 나눌 수 있다. 32 layer weight가 다 들어가지 않으면 매 step 모든 group을 다시 올린다. f1에서의 실제 실행은 미확인 | `residency._plan_phase`(`kv_kernel_state_bytes`), `AiMXDevice.bind` |
| 장치 할당 한도 | FPGA당 runtime heap `0x1FEE00000` (8 GB − 18 MB) | [Silent-PIM 설계](Silent-PIM_Design.md) §1 |
| prefill config 선택 | `--prefill-repeats`(기본 1)가 R이다. T = R·L·E(group 하나) 또는 R·L·(E + U)(group 여럿)라 R은 선택을 바꾸지 않고 T̂의 크기만 바꾼다. phase 진입 push는 setup이라 T에 없다 | `experiment_common.compile_session`, `model_compile.select_configs` |
| CPU thread | 두 스크립트 모두 `OMP_NUM_THREADS=8`을 export한다. autotune 측정 프로세스는 spawn으로 시작해 `torch.set_num_threads(8)`을 물려받지 않으므로 이 환경변수로 맞춘다. 2026-12-02 전의 `run_silent_prefill.sh` 결과는 측정 프로세스가 torch 기본 thread 수였다 | `run_silent_prefill.sh`, `run_silent_decode.sh`, `model_compile.KernelMeasurer` |
| 주석과 동작 | `benchmark_decode.py`의 docstring과 주석은 첫 step에 cache 배치 대조가 있다고 적지만 그 동작은 95f0bc9에서 제거됐다 | `benchmark_decode.main` |
| 정확도 | prefill `logits_cosine`, decode `rel_l2`. 짧은 seq(128)는 처음 실행할 때 확인 | `log.txt` |
| 재실행 | 같은 결과 폴더면 cache 재사용. 새로 튜닝하려면 폴더 삭제 | `--cache $out/autotune_cache.json` |

---

## 8. UPMEM과 비교할 때

| 항목 | Silent-PIM | UPMEM ([UPMEM 실험](UPMEM_Experiments.md)) |
| --- | --- | --- |
| GEMM dtype | BF16 | INT8 → INT32 |
| prefill 기준 값 | `warm_median` `ttft_without_group0_load_ms` | `warm_mean` (대개 groups = 1, warm upload 0) |
| decode 기준 값 | `mean_after_first` | `mean_after_first` |
| decode 실행 | HF CPU prefill 뒤 decode만 compile | prefill과 decode를 한 session에서 함께 compile |
| cache capacity, tail | S/all만 tail의 배수로 올리고 prompt 위치 전체를 장치로 보낸다 | 모든 구성에서 16 × tail의 배수, prompt 중 tail 배수까지만 장치로 |
| prefill KV | 출력 안 함 | layer마다 CPU에 보관 |
| lm_head | 마지막 행, CPU FP32 | 같음 |
