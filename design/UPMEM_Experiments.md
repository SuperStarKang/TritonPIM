# UPMEM 실험과 실행 방법

UPMEM에서 돌리는 실험의 종류, 각 실험의 입력과 측정 범위, 실행 명령과 결과 위치를 정리한다.
target lowering은 [UPMEM Target 구현](UPMEMTarget_Implementation.md), 모델 session과 상주
정책은 [Model Runtime 설계](ModelRuntime_Design.md)가 다룬다.

| 근거 | 경로 |
| --- | --- |
| 실행 스크립트 | `scripts/experiments/run_upmem_prefill.sh`, `scripts/experiments/run_upmem_decode.sh` |
| 실행 wrapper | `pim_backend/torch_backend/examples/upmem/cmd.sh` |
| prefill breakdown | `examples/upmem/run_upmem.py`, `examples/upmem/upmem_workloads.py` |
| prefill + decode | `examples/upmem/e2e/benchmark_model_llama_generate.py`, `e2e/llama_generation.py` |
| Llama layer | `examples/upmem/e2e/llama_workloads.py` (`LlamaPrefillLayer`), `e2e/benchmark_model_llama_ttft.py` (`ModelPrefillLayer`) |
| block 단위 | `examples/upmem/attention/`, `examples/upmem/transformer/`, `examples/upmem/model_benchmark_common.py` |
| kernel 단위 | `pim_backend/examples/upmem/` |

---

## 1. 공통 조건

| 항목 | 값 | 근거 |
| --- | --- | --- |
| 장치 | DPU 2048개, tasklet 16 | `run_upmem.py` `RUNTIME_OPTIONS = {"nr_tasklets": 16}`, `--units 2048` |
| GEMM | INT8 × INT8 → INT32 (W8A8) | weight는 출력 채널별 absmax/127, activation은 token별 absmax/127 (`e2e/llama_workloads.py`) |
| CPU 부분 | FP32, Inductor C++ (`cpu_backend="cpp"`) | `run_upmem.py` `INDUCTOR_OVERRIDES` |
| WRAM | `--local-capacity-limit-bytes 46680` (Block Group buffer, 나머지는 tasklet stack) | `run_upmem_{prefill,decode}.sh` |
| CPU thread | `OMP_NUM_THREADS=8`, `OMP_DYNAMIC=false` | `run_upmem_{prefill,decode}.sh` |
| lm_head | 마지막 행만 CPU FP32 | `upmem_workloads.run_request` |
| 실행 | `./cmd.sh <script> …` = `sudo -E … UPMEM_BACKEND=hw LD_LIBRARY_PATH=<override> python …` | `cmd.sh` (LD_LIBRARY_PATH의 override 경로는 서버마다 맞춘다) |

U5~U7은 `scripts/experiments/run_upmem_{prefill,decode}.sh`로 실행한다(`scripts/env.sh`가 conda env와 경로를
잡는다). 두 스크립트는 DPU 개수, prompt 길이, 모델, 구성(`--variant`), config 출처 등을 옵션으로 받고, 결과는
`$ROOT/results/upmem/{prefill,decode}/<model>/d<N>[_<구성>…]/s<seq>/`에 둔다(옵션 전체는 스크립트 머리 주석).

---

## 2. 실험 목록

| # | 실험 | 스크립트 | 입력 | 결과 |
| --- | --- | --- | --- | --- |
| U1 | GEMM / GEMV kernel | `pim_backend/examples/upmem/{gemm,gemv,autotune_gemm,autotune_gemv,benchmark_gemv}.py` | shape 인자 | stdout, autotune cache |
| U2 | Attention kernel | `attention/benchmark_model_attention_kernel.py --heads 1\|32` | 합성 INT8, seq 1024 | `attention/model_kernel_*/report.json` |
| U3 | Attention layer | `attention/benchmark_model_attention_layer.py` | 합성, Q/K/V/O projection 포함 | `attention/model_attention_layer_*/` |
| U4 | Transformer block | `transformer/benchmark_model_transformer_block.py` | 합성, projection 7개 상주 | `transformer/model_block_*/` |
| U5 | Llama prefill TTFT breakdown | `run_upmem_prefill.sh` (`run_upmem.py llama`) | checkpoint, prompt S token | `report.json`, `forward_breakdown.csv`, `gemm.csv` |
| U6 | Llama prefill + decode | `run_upmem_decode.sh` (`e2e/benchmark_model_llama_generate.py`) | checkpoint, S token + 127 step | `report.json`, `step_breakdown.csv`, `gemm.csv` |
| U7 | 길이·DPU 수·구성 sweep (U5, U6) | 두 스크립트의 `--seq`, `--units`, `--variant` 등 | llama2/3 × 128/256/512/1024 | `results/upmem/{prefill,decode}/…` |
| U8 | 정확도 | `e2e/verify_llama_layer.py`, `e2e/check_llama_accuracy.py`, `e2e/check_llama_generate_cpu.py`, `e2e/verify_decode_gemv.py` | checkpoint 또는 U6 report | stdout, report |

U2~U4의 `--gemm-config`는 `baseline`(head 하나에 DPU 2048개)과 `batched`(head당 64 DPU,
32 head를 한 batch round)를 고른다 (`model_benchmark_common.add_benchmark_arguments`).
`--warmup`, `--repeat`, `--report-dir`도 같은 곳에서 받는다.

---

## 3. U5: prefill TTFT breakdown (`run_upmem.py`)

### 3.1 흐름

```text
checkpoint 로드 (FP32) → 32 ModelPrefillLayer (INT8 weight)
→ compile_model({"prefill": …}, target="upmem", units=2048)      [측정 밖]
→ session open                                                  [측정 밖]
→ 요청 --repeat 회 (0번 cold, 1번부터 warm)
     tokenize → embed → 32 layer (layer마다 KV를 CPU에 보관) → norm/lm_head(마지막 행) → argmax
→ report.json, forward_breakdown.csv, gemm.csv
```

`--repeat`는 2 이상이어야 한다 (cold 1 + warm 1 이상). 측정 중 재compile이 일어나면 오류로
멈춘다 (`torch._dynamo.config.patch(error_on_recompile=True)`).

### 3.2 breakdown

요청마다 `PartitionTimer`가 top-level partition의 wall time과 PIM 호출의 native 단계를 잰다.

| 항목 | 내용 |
| --- | --- |
| `cpu_ms` | tokenize + embedding + lm_head + CPU partition |
| `weight_upload_ms` | group weight pack + push (cold 요청, 또는 groups > 1) |
| `program_load_ms`, `kv_push_ms` | phase program 적재(phase가 바뀔 때만), KV 전송 |
| `h2d_ms`, `kernel_ms`, `d2h_ms`, `reduction_ms` | native 단계 |
| `host_layout_ms` | 전송·launch·합산을 뺀 native 단계 (host pool 준비, layout 변환) |
| `invoke_outside_native_ms`, `other_ms` | invoke 중 native 밖, 나머지 |

`forward_breakdown.csv`는 요청마다 한 행과 `warm_mean` 행이다. `first_token_ms`(embedding부터
첫 token까지, tokenize 제외)를 PIM-LLM 항목 h2d(weight upload 포함) / d2h / pim(kernel) /
cpu(나머지)로 나누고, 그 뒤에 `detail_*`로 모든 breakdown 항목을 둔다 (합 = `ttft_ms`).
`gemm.csv`는 PIM partition마다 warm 요청의 평균이다.

### 3.3 실행

```bash
./triton_shared/scripts/experiments/run_upmem_prefill.sh --units 2048 --models llama2 --seq 1024
# -> results/upmem/prefill/llama2/d2048/s1024/  (첫 요청 1회 + 이후 요청 3회 = run_upmem.py --repeat 4)
```

---

## 4. U6: prefill + decode (`benchmark_model_llama_generate.py`)

### 4.1 흐름

prefill과 decode를 **한 session에서 함께 compile**한다 (`repeats={"decode": max_new_tokens - 1}`).
decode config는 요청 하나에서 decode를 그만큼 반복하는 비용으로 고른다.

```text
compile_model({"prefill": …, "decode": …})                       [측정 밖]
→ 요청 하나: prefill (PIM) → 첫 token → decode step × (max_new_tokens − 1)
     step = embed → decode layer (KV는 MRAM 상주, tail 위치는 CPU) → host cache 쓰기
            → TAIL step마다 cache 전송 대기열 → norm/lm_head → argmax
     첫 step: decode weight upload (prefill weight를 덮어씀) + prefill KV 전송 + layout 대조 1회
→ report.json, step_breakdown.csv, gemm.csv
```

### 4.2 결과

| 파일 | 내용 |
| --- | --- |
| `step_breakdown.csv` | step마다 한 행 + `mean_after_first`. PIM-LLM 항목과 `detail_*` |
| `gemm.csv` | step마다 PIM partition (첫 step 제외 평균) |
| `report.json` | `first_token_ms`, `step_ms`, `token_ids`, `transfers`, `decode_step_breakdown` |

### 4.3 실행

```bash
./triton_shared/scripts/experiments/run_upmem_decode.sh --units 2048 --models llama2 --seq 512
# -> results/upmem/decode/llama2/d2048/s512/  (--steps 4면 처음 4 step만, 이름에 _steps4)
```

---

## 5. U7: 길이·DPU 수·구성 sweep

두 스크립트가 목록 옵션의 모든 조합(DPU 개수 × 모델 × 길이 × 구성)을 차례로 돈다. 이전의 길이 sweep,
e2e prefill, ablation, DPU scaling 스크립트는 이 옵션으로 대신한다.

```bash
E=./triton_shared/scripts/experiments
$E/run_upmem_prefill.sh --units 2048 --seq 128,256,512,1024              # 길이 sweep
$E/run_upmem_decode.sh  --units 2048 --seq 128,256,512,1024
$E/run_upmem_prefill.sh --units 2048 --variant base,S,P,all --prefill-repeats 3   # ablation
$E/run_upmem_decode.sh  --units 2048 --variant base,S,P,all --steps 4
$E/run_upmem_decode.sh  --units 1024,512,256 --steps 4 --triton-cache $ROOT/dump  # DPU scaling
$E/run_upmem_prefill.sh --units 2048 --config-source analytical                    # analytical config
```

| 옵션 | 결과 폴더 이름 (기본값이면 생략) |
| --- | --- |
| `--units N` | `d<N>` |
| `--variant V` | `_<V>` (all 생략) |
| `--prefill-repeats R` (prefill) | `_r<R>` (1 생략) |
| `--steps N` (decode) | `_steps<N>` (0 = 전부 생략) |
| `--max-benchmarks B` | `_b<B>` (20 생략) |
| `--config-source analytical` | `_analytical` |
| `--no-prefetch` (다음 group·phase의 weight를 미리 pack하지 않음) | `_noprefetch` |
| `--tag T` | `_<T>` |

`summarize_compare.py`는 이전 배치(`e2e/compare/<model>_s<seq>_{prefill,decode}/`)를 읽는다. 새 결과 위치를
읽게 바꾸기 전에는 `--ours`에 그 배치로 모은 폴더를 준다. prefill 비교는 둘 다 tokenize를 뺀 값이다
(PIM-LLM은 측정한 forward 평균, TritonPIM은 `warm_mean` 행). PIM-LLM은 lm_head를 모든 prompt 행에 대해
DPU에서 계산하고 TritonPIM은 마지막 행만 CPU에서 계산하므로, layers 열은 decoder layer만 비교한다.

---

## 6. U8: 정확도 확인

| 스크립트 | 비교 |
| --- | --- |
| `e2e/verify_llama_layer.py --layer L` | layer 하나: UPMEM vs CPU W8A8 vs HF FP32 |
| `e2e/check_llama_accuracy.py` | CPU만: W8A8 layer가 FP32 모델과 어디서 달라지는지 (prefill·decode) |
| `e2e/check_llama_generate_cpu.py --report <U6 report.json>` | 같은 요청을 CPU layer로 생성해 token ID 비교 |
| `e2e/verify_decode_gemv.py` | decode shape(token 하나) GEMV: UPMEM vs CPU |

---

## 7. 다른 target과 비교할 때

| 항목 | UPMEM | 비교 시 |
| --- | --- | --- |
| prefill 기준 값 | `forward_breakdown.csv` `warm_mean` | weight가 전부 상주(groups = 1)면 warm 요청의 upload는 0. Silent-PIM은 `ttft_without_group0_load_ms`와 맞춘다 ([Silent-PIM 실험](Silent-PIM_Experiments.md)) |
| decode 기준 값 | `step_breakdown.csv` `mean_after_first` | 같은 행 이름 |
| prefill의 KV | layer마다 CPU에 보관 | Silent-PIM prefill은 KV를 출력하지 않는다 |
| decode의 prefill | 같은 session에서 PIM으로 실행 | Silent-PIM decode는 HF CPU prefill 뒤 decode만 compile |
