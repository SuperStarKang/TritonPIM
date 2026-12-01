# UPMEM 실험과 실행 방법

UPMEM에서 돌리는 실험의 종류, 각 실험의 입력과 측정 범위, 실행 명령과 결과 위치를 정리한다. 기준은 `decode`
branch의 작업 트리다(아래 근거 표의 "미커밋"·"미추적" 파일 포함). target lowering은
[UPMEM Target 구현](UPMEMTarget_Implementation.md), 모델 session과 상주 정책은 [Model Runtime 설계](ModelRuntime_Design.md)가
다룬다. 요청 안에서 session이 하는 일(group 업로드, background pack, key/value 전송 대기열)은
[Model Runtime 설계 "모델 실행"](ModelRuntime_Design.md#모델-실행)과
["Key/value cache"](ModelRuntime_Design.md#keyvalue-cache), 계수 이름은 ["통계"](ModelRuntime_Design.md#통계)를 따른다.

| 근거 | 경로 |
| --- | --- |
| 실행 스크립트 | `scripts/experiments/run_upmem_prefill.sh`, `run_upmem_decode.sh` (Qwen3 추가는 미커밋), `run_upmem_residency_timeline.sh`, `summarize_residency_timeline.py`, `run_upmem_token_sweep.sh`, `run_upmem_config_rules.sh`, `summarize_config_rules.py`, `run_upmem_decode_rules.sh`, `summarize_decode_rules.py` (일곱 파일은 미추적) |
| 실행 wrapper | `pim_backend/torch_backend/examples/upmem/cmd.sh` |
| prefill breakdown | `examples/upmem/run_upmem.py`, `examples/upmem/upmem_workloads.py` (timeline, `--fastest-only`, `--smallest-only`, `--layers-per-group`, `--even-groups`, `--weight-upload`는 미커밋) |
| prefill + decode | `examples/upmem/e2e/benchmark_model_llama_generate.py`, `e2e/llama_generation.py` |
| Llama·Qwen3 layer | `examples/upmem/e2e/llama_workloads.py` (`LlamaPrefillLayer`, `LlamaDecodeLayer`; Qwen3는 미커밋), `e2e/benchmark_model_llama_ttft.py` (`ModelPrefillLayer`) |
| compile, session | `pim_backend/torch_backend/model_compile.py` (`compile_model`, `select_configs`), `pim_backend/backend/runtime.py` (`PIMSession`, `GroupLoader`), `backend/upmem_device.py` (`UPMEMDevice`) |
| block 단위 | `examples/upmem/attention/`, `examples/upmem/transformer/`, `examples/upmem/model_benchmark_common.py` |
| kernel 단위 | `pim_backend/examples/upmem/` |

---

## 1. 공통 조건

| 항목 | 값 | 근거 |
| --- | --- | --- |
| 모델 | `llama2` = Llama-2-7b-hf (32 layer, query head 32, KV head 32), `llama3` = Meta-Llama-3-8B (32 layer, query head 32, KV head 8), `qwen3` = Qwen3-8B (36 layer, query head 32, KV head 8, RoPE 전에 query·key head마다 head_dim 축 RMSNorm `q_norm`·`k_norm`) | 스크립트의 모델 case, checkpoint `config.json`, `llama_workloads.LlamaPrefillLayer` |
| 장치 | DPU `--units`개 (실험 기본 2048), tasklet 16 | `run_upmem.py` `RUNTIME_OPTIONS`, `benchmark_model_llama_generate.py` `runtime_options` |
| GEMM | INT8 × INT8 → INT32 (W8A8). weight는 출력 채널별 absmax/127, activation은 token별 absmax/127. gate/up은 출력 열을 1024의 배수로 0 채움 (Llama-2 11008 → 11264) | `llama_workloads.CheckpointInt8Linear`, `quantize_rows` |
| attention | prefill의 QKᵀ, PV도 INT8 GEMM(PIM). query·key·value는 (head, token)마다 scale 하나 | `LlamaPrefillLayer.forward` |
| CPU 부분 | FP32 (RMSNorm, RoPE, softmax, SwiGLU, residual). U5·U9는 `INDUCTOR_OVERRIDES`(cpu_backend `cpp`, max-autotune 꺼짐, cpp_wrapper 꺼짐, `cpp.enable_kernel_profile` 켬)를 patch한다. U6·U10은 patch하지 않으며, 설치된 torch의 기본값이 앞의 세 값과 같고 kernel profile만 꺼져 있다 | `run_upmem.py`, `upmem_workloads.main`, `torch/_inductor/config.py` |
| WRAM | `--local-capacity-limit-bytes 46680` (Block Group buffer, 나머지는 tasklet stack) | 모든 UPMEM 스크립트 |
| CPU thread | `OMP_NUM_THREADS=8`, `OMP_DYNAMIC=false`. torch thread 수가 이 값을 따르고, autotune 측정 프로세스(spawn)도 환경변수로 같은 값을 받는다 | 스크립트 export, `model_compile.KernelMeasurer` |
| lm_head | 마지막 행만 CPU FP32 (eager) | `upmem_workloads.run_request`, `llama_generation.generate` |
| autotune | kernel class마다 새로 측정할 config 수의 상한 `--max-benchmarks`(20). cache(`--cache`)에 그 class 기록이 있으면 탐색하지 않고, 아직 재지 않은 초기 후보만 잰다 | `model_compile.tune_kernel_class` |
| 실행 | `./cmd.sh <script> …` = `sudo -E env PATH=… HOME=… PYTHONPATH=… UPMEM_BACKEND=hw LD_LIBRARY_PATH=<override>:… python …`. U10·U11은 root 계정에서 `cmd.sh` 없이 실행한다 (§9, §11) | `cmd.sh` (override 경로는 서버마다 맞춘다), `run_upmem_token_sweep.sh`, `run_upmem_config_rules.sh` |

U5~U7은 `scripts/experiments/run_upmem_{prefill,decode}.sh`, U9는 `run_upmem_residency_timeline.sh`, U10은
`run_upmem_token_sweep.sh`로 실행한다(`scripts/env.sh`가 conda env와 경로를 잡는다). 앞의 두 스크립트는 DPU 개수,
prompt 길이, 모델, 구성(`--variant`), config 출처 등을 옵션으로 받고, 결과는
`$ROOT/results/upmem/{prefill,decode}/<model>/d<N>[_<구성>…]/s<seq>/`에 둔다(옵션 전체는 스크립트 머리 주석).
UPMEM은 sudo로 실행하므로 결과 파일은 root 소유가 된다.

### 1.1 측정 구간 이름

모든 시각은 `time.perf_counter_ns`다. checkpoint 로드, 양자화, compile, session open/close는 어느 구간에도 들어가지 않는다.

| 구간 | 시작 | 끝 | 실험 |
| --- | --- | --- | --- |
| `ttft_ms` | tokenize 직전 | 첫 token ID를 `.item()`으로 받은 직후 | U5, U9 |
| `first_token_ms` (U5 CSV, report의 `model_to_token_ms`) | embedding 직전 (tokenize 뒤) | 같음 | U5, U9 |
| `first_token_ms` (U6) | embedding 직전 (tokenize는 요청 전에 끝남) | 첫 token `.item()` 직후 | U6, U10 |
| `step_ms` | decode step의 embedding 직전 | 그 step token `.item()` 직후 | U6, U10 |
| `layers_ms` | 첫 layer 진입 | 마지막 layer 끝 (`session.run_model` 한 번) | U5 (prefill), U6 (decode step마다) |

cold 요청은 session을 연 뒤 첫 요청(0번)이고 weight의 첫 업로드를 포함한다. warm 요청은 1번부터다.
예: `--repeat 4`면 cold 1개(0번) + warm 3개(1~3번).

---

## 2. 실험 목록

| # | 실험 | 스크립트 | 입력 | 결과 |
| --- | --- | --- | --- | --- |
| U1 | GEMM / GEMV kernel | `pim_backend/examples/upmem/{gemm,gemv,autotune_gemm,autotune_gemv,benchmark_gemv}.py` | shape 인자 | stdout, autotune cache |
| U2 | Attention kernel | `attention/benchmark_model_attention_kernel.py --heads 1\|32` | 합성 INT8, seq 1024 | `--report-dir`/`report.json` (기본 `attention/model_attention_kernel_report/`. 저장소의 `model_kernel_1head/`, `model_kernel_32head/`는 `--report-dir`로 준 이름) |
| U3 | Attention layer | `attention/benchmark_model_attention_layer.py` | 합성, Q/K/V/O projection 포함 | 기본 `attention/model_attention_layer_report/` (저장소에 `model_attention_layer_batched*/`도 있다) |
| U4 | Transformer block | `transformer/benchmark_model_transformer_block.py` | 합성, projection 7개 상주 | 기본 `transformer/model_transformer_block_report/` (저장소의 `model_block_batched/`는 `--report-dir`로 준 이름) |
| U5 | prefill TTFT breakdown | `run_upmem_prefill.sh` (`run_upmem.py llama`) | checkpoint, prompt `--seq` token | `report.json`, `forward_breakdown.csv`, `gemm.csv`, `timeline.json` |
| U6 | prefill + decode | `run_upmem_decode.sh` (`e2e/benchmark_model_llama_generate.py`) | checkpoint, prompt + 생성 128 token (decode 127 step) | `report.json`, `step_breakdown.csv`, `gemm.csv` |
| U7 | 길이·DPU 수·구성 sweep (U5, U6) | 두 스크립트의 `--seq`, `--units`, `--variant` 등 | llama2/llama3/qwen3 × 128/256/512/1024 | `results/upmem/{prefill,decode}/…` |
| U8 | 정확도 | `e2e/verify_llama_layer.py`, `e2e/check_llama_accuracy.py`, `e2e/check_llama_generate_cpu.py`, `e2e/verify_decode_gemv.py` | checkpoint 또는 U6 report | stdout, report |
| U9 | weight 상주·교체 방식 timeline | `run_upmem_residency_timeline.sh` (`run_upmem.py llama`) | llama2 또는 llama3, 1024 token, 2048 DPU, 구성 4개 | `results/upmem/residency_timeline/<model>/d2048/s1024/{<구성>/, summary.csv}` |
| U11 | config 선택 규칙 비교 | `run_upmem_config_rules.sh` (`run_upmem.py llama`) | llama2 또는 llama3, 1024 token, DPU 2048·1024·512, 규칙 3개 | `results/upmem/config_rules/{summary.csv, <model>/d<N>/s1024/{autotune_cache.json, <규칙>/}}` |
| U12 | decode config 선택 규칙 비교 | `run_upmem_decode_rules.sh` (`benchmark_model_llama_generate.py --decode-rule`) | llama2 또는 llama3, 1024 + 128 token(처음 33 step 실행), DPU 2048·1024·512, 규칙 3개 | `results/upmem/decode_rules/{summary.csv, <model>/d<N>/s1024_n<T>/{autotune_cache.json, <규칙>/}}` |
| U10 | prompt·생성 token 수 sweep | `run_upmem_token_sweep.sh` (`benchmark_model_llama_generate.py`) | 모델 × prompt 128~2048 × 생성 128~2048 | `results/upmem/token_sweep/{summary.csv, <model>/d<N>[_steps<S>]/s<seq>_n<new>/}` |

U2~U4의 `--gemm-config`는 `baseline`(head 하나에 DPU 2048개)과 `batched`(head당 64 DPU,
32 head를 한 batch round, 기본값)를 고른다 (`model_benchmark_common.add_benchmark_arguments`).
`--warmup`(3), `--repeat`(10), `--report-dir`도 같은 곳에서 받는다.

---

## 3. U5: prefill TTFT breakdown (`run_upmem.py`)

### 3.1 흐름

| # | 단계 | 하는 일 | 측정 |
| --- | --- | --- | --- |
| 1 | `run_upmem_prefill.sh` | 옵션 목록의 모든 조합(DPU 수 × 모델 × prompt 길이 × 구성)마다 `cmd.sh run_upmem.py llama --units <DPU 수> --seq <길이> --repeat <--repeat + 1> --variant <구성> --prefill-repeats <값> --max-benchmarks <값> --config-source <값> [--no-prefetch] --checkpoint … --prompt-file e2e/prompt.txt --local-capacity-limit-bytes 46680 --cache <결과 폴더>/autotune_cache.json --report-dir <결과 폴더>`를 실행하고 출력을 `log.txt`에 남긴다. 조합마다 python 프로세스 하나. `--fastest-only`, `--layers-per-group`, `--weight-upload`는 넘기지 않는다(§3.5) | 밖 |
| 2 | `upmem_workloads.main` | `--repeat` ≥ 2 검사, `torch.manual_seed(0)`, `torch.no_grad`, `INDUCTOR_OVERRIDES` patch, 재컴파일 한도를 넘으면 오류(`fail_on_recompile_limit_hit`) | 밖 |
| 3 | 준비 (`run_llama`) | tokenizer, FP32 checkpoint(`attn_implementation="eager"`) 로드, `--seq` 길이의 RoPE cos/sin과 causal mask, layer마다 `ModelPrefillLayer`(projection 7개를 INT8로 양자화한 사본) | 밖 (`preparation_ms`로 기록) |
| 4 | compile | `compile_model({"prefill": …}, target="upmem", units, repeats={"prefill": --prefill-repeats}, stationary·packing(`--variant`), prefetch, configs(analytical이면 `ANALYTICAL_CONFIGS`), fastest_only, max_slots, weight_upload)`. 첫 layer를 kernel class로 나누고, class마다 측정 프로세스에서 weight를 올린 시간(업로드)과 weight가 상주한 실행 시간을 잰다(autotune은 후보를 탐색하고, analytical은 정해진 config 하나를 한 번 잰다). `select_configs`가 layer 하나의 요청 시간이 가장 작은 조합을 고른다: resident 계획 = 실행 횟수 × 실행 + 업로드 (모든 layer가 unit 하나에 들어가야 함), reloaded 계획 = 실행 횟수 × (실행 + 업로드). resident는 시간이 더 작을 때만 고른다. 그 config로 모든 layer를 compile하고 `plan_memory`가 slot·group을 정한다 | 밖 (`compile.compile_ms`) |
| 5 | session open | `with compiled.session`: DPU 할당(`pim_device_open`, compile한 DPU 수와 다르면 `ValueError`), memory table region 생성, kernel bind, 첫 phase 진입. 첫 진입이 모든 phase의 DPU program을 build하고(Triton cache에 있으면 재사용, 없으면 `device_compiles` 증가) prefill program을 IRAM에 적재한다. weight는 올리지 않는다 | 밖 (`resource_open_ms`) |
| 6 | 요청 `--repeat`회 | `run_request` (§3.2). 0번 cold, 1번부터 warm. 측정 중 재compile이 일어나면 오류로 멈춘다 (`error_on_recompile=True`) | `ttft_ms` 등 |
| 7 | 파일 | `report.json`, `forward_breakdown.csv`, `gemm.csv`, `timeline.json` (§3.4) | 밖 |

slot은 MRAM에서 layer 하나의 weight가 놓이는 자리이고, group은 slot을 함께 차지하는 layer 묶음이다. 예: 32 layer에
slot 8이면 group 4개(layer 0~7, 8~15, 16~23, 24~31)이고, group이 바뀔 때마다 그 group의 weight를 올린다
(`residency._plan_phase`의 `group_of_layer`).

### 3.2 요청 하나 (`upmem_workloads.run_request`)

| 순서 | 하는 일 | 들어가는 구간 |
| --- | --- | --- |
| 1 | `timer.reset()`, `session.stats()`(native 계수 포함)로 시작 계수 | 밖 |
| 2 | tokenize (`truncation=True`, `max_length=--seq`). 결과가 정확히 `--seq` token이 아니면 `ValueError` | `ttft_ms` (`cpu_ms`의 tokenization) |
| 3 | `embed_tokens` | `ttft_ms`, `first_token_ms` (`cpu_ms`) |
| 4 | `session.run_model("prefill", hidden, ())`: layer마다 `enter_layer`(group이 바뀌면 weight pack·push) → partition 실행 → `after_layer`가 layer 시간과 timeline 사건 기록. layer는 key(RoPE 뒤)와 value를 FP32로 돌려주고 cache tuple에 쌓는다(CPU 보관, `kv_cache_bytes`) | `ttft_ms`, `first_token_ms`, `layers_ms` |
| 5 | `norm` → `lm_head`(마지막 행) → argmax `.item()` | `ttft_ms`, `first_token_ms` (`cpu_ms`의 head) |
| 6 | timeline 정리, `session.stats()` 차이(`transfers`), breakdown 계산 | 밖 |

요청마다 weight 업로드는 배치와 옵션에 따라 다르다 (`GroupLoader.enter`, `PIMSession._upload_kernel`).

| 경우 | cold 요청 (0번) | warm 요청 (1번부터) |
| --- | --- | --- |
| groups = 1 | group 0을 main thread에서 pack, push | 없음 (이미 올라간 group이면 `enter`가 아무것도 하지 않는다) |
| groups > 1, prefetch 켬 (기본) | group 0을 main thread에서 pack, push. 한 group이 실행되는 동안 다음 group을 background thread에서 pack | 모든 group을 다시 push. 마지막 group에 들어갈 때 다음 요청의 group 0 pack을 background에서 시작하므로, group 0 진입의 main thread pack 구간은 그 완료를 기다리는 시간이다 |
| groups > 1, `--no-prefetch` | 모든 group을 들어갈 때 main thread에서 pack | 같음 |
| `--variant base`, `P` (shared slot) | 모든 layer가 slot 하나를 차례로 쓴다 (groups = layer 수). layer마다 main thread에서 pack, push. background pack 없음 | 같음 |
| `--weight-upload kernel` (base, P만) | layer 진입 때 올리지 않는다. kernel 실행 직전에 그 kernel의 weight만 pack, push (PIM partition 호출 안) | 같음 |

U5는 phase가 prefill 하나라 요청 중 program 적재가 없고(`program_load_ms` = 0), cache를 읽는 kernel이 없어
key/value 전송도 없다(`kv_push_ms` = 0).

### 3.3 breakdown

요청마다 `PartitionTimer`가 top-level partition(CPU partition, PIM partition)마다 forward hook으로 wall time을 재고,
PIM partition은 호출 직후 kernel library의 `pim_timing_ms`(native 단계 시간)를 읽는다. 같은 이름의 partition은
layer끼리 합친다.

| 항목 | 내용 |
| --- | --- |
| `cpu_ms` | tokenize + embedding + head + CPU partition wall 합 |
| `weight_upload_ms` | `pack_wall_ms` + `upload_wall_ms`: 요청 경로에서 pack한 시간(background pack을 기다린 시간 포함)과 push 시간 |
| `program_load_ms`, `kv_push_ms` | phase program 적재(phase가 바뀔 때만), 대기열 key/value 전송. U5는 둘 다 0 |
| `h2d_ms`, `kernel_ms`, `d2h_ms`, `reduction_ms` | PIM 호출 native 단계 합 |
| `host_layout_ms` | 나머지 native 단계 합: `prepare`, `buffer_alloc`, `buffer_free`, `acquire`, `buffer_init`, `layout_a`, `layout_b`, `layout_other`, `layout_c` (`HOST_LAYOUT_STAGES`) |
| `invoke_outside_native_ms` | `UPMEMDevice.run`의 호출 시간(`invoke_ms`) − native 합 |
| `other_ms` | `ttft_ms` − 위 항목 합: Python, partition 사이 FX 처리, PIMKernel의 입력 contiguous·출력 할당 |

`forward_breakdown.csv`는 `first_token_ms`(tokenize 제외)를 PIM-LLM 항목으로 나눈다: `h2d` = native `h2d` +
`weight_upload_ms`, `d2h`, `pim` = `kernel`, `cpu` = 나머지(program 적재, key/value 전송, reduction, host layout 포함).
그 뒤 `detail_*`로 모든 breakdown 항목을 둔다. `detail_*`의 합은 tokenize를 포함한 `ttft_ms`다.

### 3.4 결과 파일

| 파일 | 내용 | 평균 규칙 |
| --- | --- | --- |
| `report.json` | 설정(`variant`, `stationary`, `packing`, `config_source`, `fastest_only`, `layers_per_group`, `weight_upload`, `prefetch`, `omp_num_threads`, `torch_threads`, `slots`, `groups`), `preparation_ms`, `compile`(`compile_ms`, dynamo 단계 `phases_s`, `model_compile`: class별 선택·최단 실행 후보·memory 배치), `resource_open_ms`, `resource_close_ms`, `cold_ttft_ms`, `warm_ttft_ms`(mean, min, max), `requests[]`(요청마다 tokenization, embedding, `layer_ms[]`, `layers_ms`, head, `model_to_token_ms`, `ttft_ms`, token, `kv_cache_bytes`, `native_ms`, `breakdown`, `transfers`, `partitions`) | warm = 요청 1번부터 |
| `forward_breakdown.csv` | 요청마다 한 행(`iter` 0 = cold) + `warm_mean` | `warm_mean`은 `iter` 1부터 열마다 평균 |
| `gemm.csv` | PIM partition 이름마다 한 행: kernel, m/n/k, instances, calls, wall_ms, h2d/kernel/d2h/reduction/host_layout | warm 요청의 평균 |
| `timeline.json` | 요청마다 사건 목록 (아래) | 평균 없음 |
| `autotune_cache.json`, `log.txt` | 측정 기록, stdout (선택 config, 요청별 TTFT·breakdown) | — |

`timeline.json`의 사건은 `start_ms`, `end_ms`(요청 시작 = tokenize 직전부터의 ms)와 lane을 갖는다. 시계는 모든
thread에서 같은 `perf_counter_ns`(CLOCK_MONOTONIC)다. session이 기록한 pack·업로드 사건(`session.timeline`) 중
[요청 시작, 첫 token]과 겹치는 것을 넣으므로, 앞 요청 끝에 시작한 background pack은 `start_ms`가 음수다.

| lane | 사건 | thread | 필드 |
| --- | --- | --- | --- |
| `host` | tokenize, embedding, head | main | `name` |
| `layer` | decoder layer 하나 (앞 layer 끝부터, 그 layer 진입 업로드 포함) | main | `layer` |
| `cpu` | CPU partition 호출 하나 | main | `layer`, `partition` |
| `gemm` | PIM partition 호출 하나. native 단계 시간은 시작 시각 없이 합만 둔다. `--weight-upload kernel`이면 그 kernel의 pack·업로드도 이 구간 안 | main | `layer`, `partition`, `kernel`, `mnk`, `instances`, `native_ms` |
| `pack_main` | main thread의 pack, 또는 background pack 대기(`waited_background` true) | main | `phase`, `group` (kernel 업로드면 `layer`, `kernel`도) |
| `pack_background` | 다음 group의 pack | `pim-pack-<phase>-group<g>` | `phase`, `group` |
| `upload` | weight push | main | `phase`, `group` (kernel 업로드면 `layer`, `kernel`도) |

session은 phase program 적재도 `program_load` 사건으로 기록한다(`PIMSession._load_phase`). U5는 session open에서만
program을 적재하므로 요청 구간과 겹치는 `program_load` 사건이 없고, 파일의 `lanes` 설명에도 없다.

### 3.5 측정 옵션 (`run_upmem.py`)

| 옵션 | 동작 | 근거 |
| --- | --- | --- |
| `--fastest-only` | class마다 측정 후보 중 실행 시간이 가장 짧은 것 하나만 `select_configs`에 넘긴다. 선택은 packing(packed class를 나눌지)과 resident/reloaded 계획만 정한다 | `model_compile.select_phase` |
| `--smallest-only` | class마다 측정 후보 중 weight·state bytes가 가장 작은 것(같으면 입력·출력 bytes, 그다음 실행 시간) 하나만 넘긴다. `--fastest-only`와 함께 주면 오류 | `model_compile.select_phase` |
| `--layers-per-group <layer 수>` | slot 수(group 하나의 layer 수)의 상한. 모든 layer가 들어가도 이 값으로 자른다. 예: 32 layer, 8 → slot 8, group 4 (8 layer가 들어갈 때) | `residency._plan_phase` (`max_slots`) |
| `--even-groups` | slot 공유 경로에서 slot 수를 그 이하인 layer 수의 약수 중 가장 큰 값으로 낮춘다. 예: 32 layer, 10개 들어감 → slot 8, group 4 | `residency._plan_phase` (`even_groups`) |
| `--weight-upload kernel` | layer 진입 때 group을 올리지 않고, kernel 실행 직전에 그 kernel의 weight 항목 구간만 pack·push·해제한다. `--variant base`나 `P`에서만 된다(아니면 `ValueError`) | `PIMSession.compile`, `run_kernel`, `_upload_kernel` |

`run_upmem_prefill.sh`는 이 세 옵션을 넘기지 않는다. U5·U7은 모든 후보, slot 제한 없음, group 업로드다. 세 옵션은
U9(§8)가 쓴다.

### 3.6 실행

```bash
./triton_shared/scripts/experiments/run_upmem_prefill.sh --units 2048 --models llama2 --seq 1024
# -> results/upmem/prefill/llama2/d2048/s1024/  (cold 1회 + warm 3회 = run_upmem.py --repeat 4)
```

---

## 4. U6: prefill + decode (`benchmark_model_llama_generate.py`)

prefill과 decode를 **한 session에서 함께 compile**하고 생성 요청 하나를 잰다.

### 4.1 key/value cache 규칙

decode는 prompt와 생성 token의 key(RoPE 뒤)·value를 host cache에 INT8로 쓴다. layer마다 key와 value가
`[KV head, capacity, head_dim]`, scale이 `[KV head, capacity]`다(`llama_generation.empty_caches`). 상주 구성(S, all)은
그중 앞 위치를 장치(MRAM 위쪽 cache 영역)로 보내고, decode의 QK·SV GEMV가 장치 영역을 그대로 읽는다. scale은 host에 남는다.

| 값 | 정의 | 2048 DPU, query head 32 | 근거 |
| --- | --- | --- | --- |
| tail (flush 위치 수) | head 하나가 쓰는 DPU 수 = DPU 수 ÷ query head 수. 이만큼 위치가 모이면 한꺼번에 보낸다(DPU마다 cache 행렬 줄 하나) | 64 | `llama_generation.kv_plan`, `UPMEMModel.kv_flush_positions` |
| capacity 단위 | 16 × tail | 1024 | `UPMEMModel.kv_capacity_unit` (`KV_GROUP` 16) |
| capacity | (prompt + `--max-new-tokens`)를 capacity 단위의 배수로 올린 위치 수. 모든 구성에서 같다 | 1024 + 128 = 1152 → 2048 | `kv_plan` |
| prefill이 보내는 위치 | [0, prompt ÷ tail × tail). 나머지는 처음부터 host tail이다 | prompt 1024 → 0~1023 / prompt 1000 → 0~959 (960~999의 40개는 host) | `generate` |

새 token의 위치가 `position`인 decode step에서 장치는 [0, `flushed`)를, host는 tail [`flushed`, `position`)(최대
tail − 1개)를 가진다. decode layer는 cache 전체(capacity 위치, `flushed` 이상은 CPU에서 mask)를 PIM으로, tail과 새 token
자신의 key/value를 CPU로 계산한다(`LlamaDecodeLayer.forward`). base, P는 같은 계산을 host cache를 operand로 보내서
한다(§4.5). step이 끝나 `position` + 1 − `flushed` = tail이면 모든 layer의 [`flushed`, `position` + 1)을 대기열에
넣는다. 전송은 다음 step의 첫 cache kernel 직전이다. 예: prompt 1024, tail 64면 step 63(위치 1087)이 위치 1024~1087을
대기열에 넣고 step 64가 보낸다.

### 4.2 흐름

| # | 단계 | 하는 일 | 측정 |
| --- | --- | --- | --- |
| 1 | `run_upmem_decode.sh` | 조합마다 `cmd.sh e2e/benchmark_model_llama_generate.py --units <DPU 수> --prompt-tokens <길이> --max-new-tokens <--new-tokens, 128> --run-steps <--steps, 0이면 생성 수 − 1> --variant <구성> --max-benchmarks <값> --config-source <값> [--no-prefetch] --checkpoint … --prompt-file e2e/prompt.txt --local-capacity-limit-bytes 46680 --cache <결과 폴더>/autotune_cache.json --report-dir <결과 폴더>`, 출력은 `log.txt` | 밖 |
| 2 | 인자 | `--run-steps`는 [2, 생성 수 − 1] 안이어야 한다(첫 step은 평균에서 빠지므로). config 선택과 capacity는 `--max-new-tokens`를 따른다 | 밖 |
| 3 | 준비 | tokenizer, FP32 checkpoint, `kv_plan`(tail, capacity), `generation_layers`: prefill layer `GenerationPrefillLayer`(`LlamaPrefillLayer` + key·value를 (head, 위치)마다 INT8로 양자화해 cache tuple에 더함), decode layer `LlamaDecodeLayer`(prefill layer의 INT8 weight를 공유) | 밖 |
| 4 | compile | `compile_model({"prefill": …, "decode": …}, kv_inputs={"decode": decode_kv_inputs}(S, all만), repeats={"prefill": 1, "decode": 생성 수 − 1}, …)`. decode config는 요청 하나에서 decode를 그만큼 반복하는 비용으로 고른다. cache kernel의 config는 target 규칙(`resident_operand_config`)이 정하고 탐색하지 않는다. cache 영역은 MRAM 위쪽에 두고, prefill phase는 cache를 쓰기 전에 끝나므로 MRAM 전체를 쓸 수 있다 | 밖 |
| 5 | session open | U5와 같다. prefill program을 적재하고 weight는 올리지 않는다 | 밖 |
| 6 | tokenize | 결과가 `--prompt-tokens`가 아니면 `ValueError` | 밖 |
| 7 | `generate` 한 번 | 첫 token(§4.3) → decode step × run_steps(§4.4) | `first_token_ms`, `step_ms` |
| 8 | 검사 | `weight_pushes` = prefill groups + (decode groups가 1이면 1, 아니면 decode groups × run_steps), `launches` = prefill launch 수 + run_steps × decode launch 수, `device_compiles` = 0. 어긋나면 `AssertionError`로 멈추고 결과 파일을 쓰지 않는다 | 밖 |
| 9 | 파일 | `report.json`, `step_breakdown.csv`, `gemm.csv` (§4.6) | 밖 |

### 4.3 첫 token 구간 (`first_token_ms`)

| 순서 | 하는 일 |
| --- | --- |
| 1 | embedding |
| 2 | `run_model("prefill")`: 첫 prefill group 진입 때 prefill weight를 main thread에서 pack, push한다(session open은 weight를 올리지 않으므로 cold 값이다). 상주 구성에서 prefetch가 켜져 있으면 push 직후 실행 순서의 다음 group(다음 prefill group, prefill group이 하나면 decode group 0)의 pack을 background thread에서 시작한다. 그래서 decode group 0의 pack이 마지막 prefill group의 실행과 겹친다. base, P는 layer마다 main thread에서 pack, push한다 |
| 3 | layer마다 `after_layer`(`write_prefill`): prompt key·value·scale을 host cache에 복사하고, S/all이면 `session.write_kv`로 [0, flushed)를 대기열에 넣는다(전송하지 않음) |
| 4 | `norm` → `lm_head`(마지막 행) → argmax `.item()` |

tokenize, host cache 할당(`empty_caches`), compile, session open/close는 들어가지 않는다. prefill partition에는
`PartitionTimer`를 걸지 않으므로 첫 token 구간은 합계만 있고 breakdown이 없다.

### 4.4 decode step (`step_ms`)

| 순서 | 하는 일 | breakdown 항목 |
| --- | --- | --- |
| 1 | embedding (앞 token) | `cpu_ms` |
| 2 | `decode_inputs`: 위치의 RoPE, 장치 위치 mask, tail 위치 index | `cpu_ms` |
| 3 | `run_decode`: `timer.reset()`, `session.stats(native=False)`(Python 계수만), `session.run_model("decode")`, 계수 차이 | `run_model` 구간이 `layers_ms` |
| 3a | step 0만: phase가 바뀌므로 decode program을 IRAM에 적재 | `program_load_ms` |
| 3b | decode group 진입: step 0은 decode weight push(background pack 대기 또는 pack 후 push). prefill weight 자리를 덮어쓴다. decode groups > 1이면 매 step 모든 group | `weight_upload_ms` |
| 3c | 첫 cache kernel(layer 0의 QK) 직전: 대기열의 모든 layer 위치 전송. step 0은 prefill 위치 전체, 이후는 앞 step에서 tail이 찼을 때만 | `kv_push_ms` |
| 3d | layer: projection GEMV, QK·SV(장치 cache)는 PIM, tail·자기 위치 attention과 softmax·norm 등은 CPU | native 단계, `cpu_ms`(CPU partition), `other_ms` |
| 4 | 새 위치 key·value·scale을 모든 layer의 host cache에 쓰기 | `cpu_ms` |
| 5 | tail이 차면 모든 layer `write_kv` (S/all, 대기열만) | `cpu_ms` |
| 6 | `norm` → `lm_head` → argmax `.item()` | `cpu_ms` |

breakdown은 U5와 같은 항목이고(`step_breakdown`), `cpu_ms` = `step_ms` − `layers_ms` + CPU partition wall,
`other_ms` = `step_ms` − 나머지 합이다. 계수 읽기(`stats(native=False)`)는 native 호출을 하지 않는다.

| | step 0 | step 1 이후 |
| --- | --- | --- |
| program 적재 | decode program | 없음 |
| weight | decode group 진입 업로드 | decode groups = 1이면 없음, > 1이면 모든 group (group 0 pack은 앞 step 마지막 group 중 background) |
| key/value 전송 | S/all: prefill이 대기열에 넣은 모든 layer 위치 | tail이 찬 다음 step에만 tail 위치 |

prefill cache의 배치를 대조하던 단계는 없다(95f0bc9에서 제거).

### 4.5 구성별 차이

| | S, all (상주) | base, P (상주 없음) |
| --- | --- | --- |
| weight | phase마다 group 단위. decode group이 1개면 step 0에만 업로드 | shared slot: groups = layer 수. layer에 들어갈 때마다 pack·push, background pack 없음. 첫 token에 layer 수만큼, step마다 layer 수만큼 업로드 |
| cache | `kv_inputs`로 cache operand가 장치 영역을 읽는다. `store`가 `write_kv`를 부른다 | `kv_inputs` 없음, `store`는 시간만 기록한다. cache GEMM이 host cache(capacity 위치 전체)를 operand로 매 step 보낸다(native `h2d`). capacity와 tail 규칙은 같다 |
| config 계획 | resident, reloaded 중 작은 쪽 | reloaded만 |
| 기대 weight push (검사 8) | prefill groups + 1 (decode groups = 1) | layer 수 + layer 수 × run_steps |

P와 base의 차이는 FX packing과 instance 묶음이다 (`compile_model(packing=)`).

### 4.6 결과 파일과 평균 규칙

| 파일 | 내용 | 평균 규칙 |
| --- | --- | --- |
| `step_breakdown.csv` | step마다 한 행(`step`, `position`, `step_ms`, `layers_ms`, PIM-LLM 항목과 비율, `detail_*`) + `mean_after_first` | `mean_after_first`는 step 1부터 열마다 평균 |
| `gemm.csv` | decode PIM partition 이름마다 한 행 (U5와 같은 열) | step 1부터 평균 |
| `report.json` | `first_token_ms`, `first_step_ms`, `step_ms[]`, `step_ms_median_after_first`, `total_ms`(= `first_token_ms` + `step_ms` 합), `token_ids`, `text`, `transfers`(요청 전체의 계수 차이), `first_step_breakdown`, `decode_step_breakdown`, `first_step_kv_push_ms`, `cache_positions`(capacity), `kv_tail`, `prefill_groups`, `decode_groups`, `expected_weight_pushes`, `expected_launches`, `compile`, `cpu_threads`, `omp_num_threads` | 아래 |

`decode_step_breakdown`의 `step_ms`, `decode_layers_ms`와 breakdown 항목은 step 1부터의 평균이다. 그 안의 `kernels[]`
(kernel마다 `calls_per_step`, `invoke_ms`, `kv_push_ms`)는 step 0을 포함한 전체 합을 run_steps로 나눈 값이다.
`kv_push_ms_per_flush`는 전송이 일어난 step(prefill이 보낸 위치 + tail − prompt번째부터 tail 간격, prompt 1024·tail 64면
step 64, 128, …)의 `kv_push_ms` 평균이고, `kv_queue_ms_per_store`는 decode 중 `store` 한 번의 대기열 시간 평균이다.
run_steps가 첫 전송 step 이하면 두 값이 없다.

PIM-LLM 항목은 U5와 같다: `h2d` = native `h2d` + `weight_upload_ms`, 대기열 전송(`kv_push_ms`)과 program 적재는
`cpu`에 들어가고 `detail_kv_push_ms`, `detail_program_load_ms`로 따로 본다. `detail_*` 합은 각 step의 `step_ms`다.

### 4.7 실행

```bash
./triton_shared/scripts/experiments/run_upmem_decode.sh --units 2048 --models llama2 --seq 512
# -> results/upmem/decode/llama2/d2048/s512/  (--steps 4면 처음 4 step만, 이름에 _steps4)
```

---

## 5. U7: 길이·DPU 수·구성 sweep

두 스크립트가 목록 옵션의 모든 조합(DPU 개수 × 모델 × 길이 × 구성)을 차례로 돈다. 이전의 길이 sweep,
e2e prefill, ablation, DPU scaling 스크립트는 이 옵션으로 대신한다. 조합 하나의 흐름은 U5(§3) 또는 U6(§4)과 같다.
`--models`는 `llama2`, `llama3`, `qwen3`(Qwen3-8B, 36 layer)를 받는다. `qwen3`과 1024가 아닌 prompt 길이는
`--config-source analytical`로 돌릴 수 없다(§10).

```bash
E=./triton_shared/scripts/experiments
$E/run_upmem_prefill.sh --units 2048 --seq 128,256,512,1024              # 길이 sweep
$E/run_upmem_decode.sh  --units 2048 --seq 128,256,512,1024
$E/run_upmem_prefill.sh --units 2048 --models qwen3                      # Qwen3-8B (autotune만)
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

`--triton-cache DIR`은 `env.sh`의 `TRITON_ALWAYS_COMPILE=1`을 끄고 DIR을 Triton kernel cache로 쓴다(폴더 이름에는 넣지 않는다).

`summarize_compare.py`는 이전 배치(`e2e/compare/<model>_s<seq>_{prefill,decode}/`)를 읽는다. 새 결과 위치를
읽게 바꾸기 전에는 `--ours`에 그 배치로 모은 폴더를 준다. prefill 비교는 둘 다 tokenize를 뺀 값이다
(PIM-LLM은 측정한 forward 평균, TritonPIM은 `warm_mean` 행). PIM-LLM은 lm_head를 모든 prompt 행에 대해
DPU에서 계산하고 TritonPIM은 마지막 행만 CPU에서 계산하므로, layers 열은 decoder layer만 비교한다.

---

## 6. U8: 정확도 확인

| 스크립트 | 비교 | 상태 |
| --- | --- | --- |
| `e2e/verify_llama_layer.py --layer L` | layer 하나: UPMEM vs CPU W8A8 vs HF FP32 | — |
| `e2e/check_llama_accuracy.py` | CPU만: W8A8 layer가 FP32 모델과 어디서 달라지는지 (C4, C3b, C2 prefill 대 decode, C3a) | 알려진 결함: C2에서 `TypeError` (§10) |
| `e2e/check_llama_generate_cpu.py --report <U6 report.json>` | 같은 요청을 CPU layer로 생성해 token ID 비교 | 알려진 결함: `generate` 호출에서 `TypeError` (§10) |
| `e2e/verify_decode_gemv.py` | decode shape(token 하나) GEMV: UPMEM vs CPU | — |

---

## 7. 다른 target과 비교할 때

| 항목 | UPMEM | 비교 시 |
| --- | --- | --- |
| prefill 기준 값 | `forward_breakdown.csv` `warm_mean` | weight가 전부 상주(groups = 1)면 warm 요청의 upload는 0. Silent-PIM은 `ttft_without_group0_load_ms`와 맞춘다 ([Silent-PIM 실험](Silent-PIM_Experiments.md)) |
| decode 기준 값 | `step_breakdown.csv` `mean_after_first` | 같은 행 이름 |
| prefill의 KV | U5: layer마다 FP32로 CPU에 보관. U6: INT8로 양자화해 host cache에 쓰고 S/all이면 대기열에 넣음 | Silent-PIM prefill은 KV를 출력하지 않는다 |
| decode의 prefill | 같은 session에서 PIM으로 실행 | Silent-PIM decode는 HF CPU prefill 뒤 decode만 compile |
| cache capacity | 모든 구성에서 16 × tail의 배수, prompt 중 tail 배수까지만 장치로 | Silent-PIM은 S/all에서만 tail 배수로 올리고 prompt 전체를 장치로 보낸다 |

---

## 8. U9: weight 상주·교체 방식 timeline (`run_upmem_residency_timeline.sh`)

2048 DPU, 1024 token prefill을 weight 배치·업로드 방식이 다른 네 구성으로 재고, 요청마다 연산별 시작·끝 시각
(`timeline.json`, §3.4)을 남긴다. 네 구성은 같은 측정 기록(이전 ablation run의 autotune cache 사본)에서 config를 고른다.

### 8.1 네 구성

| 구성 | `run_upmem.py` 옵션 | config | weight 배치와 업로드 |
| --- | --- | --- | --- |
| `resident` | `--variant all` | autotune 선택 (`--prefill-repeats 3`: resident 계획 = 3 × 실행 + 업로드, reloaded 계획 = 3 × (실행 + 업로드)) | 고른 config로 32 layer가 다 들어가면 groups = 1이고 warm 요청은 업로드가 없다. 실제 groups는 `summary.csv`의 `groups` 열 |
| `fastest_group_pipeline` | `--variant all --fastest-only --layers-per-group <스크립트의 --layers-per-group, 기본 8>` | class마다 실행 시간이 가장 짧은 후보 | slot ≤ 8이므로 8 layer가 들어가면 32 layer는 group 4. 요청마다 모든 group push. 다음 group의 pack은 지금 group 실행 중 background thread에서 (push는 실행과 겹치지 않음) |
| `fastest_group_serial` | 위 + `--no-prefetch` | 같음 | 같은 group. 모든 pack을 group에 들어갈 때 main thread에서 |
| `fastest_per_kernel` | `--variant P --fastest-only --weight-upload kernel` | 같음 (packed class를 나눌지는 구성마다 `select_configs`가 정한다) | shared slot, 상주 없음. layer 진입 업로드 없이 kernel 실행 직전에 그 kernel의 weight만 pack·push·해제 |

네 구성 모두 `--units 2048 --seq 1024 --repeat <--repeat + 1, 기본 4> --prefill-repeats 3 --local-capacity-limit-bytes 46680`이다.

### 8.2 흐름

| # | 하는 일 | 측정 |
| --- | --- | --- |
| 1 | 옵션: `--models`(llama2, llama3; 기본 llama3), `--measurements`(네 이름, 기본 전부), `--layers-per-group`(8), `--repeat`(3). `env.sh`, `OMP_NUM_THREADS=8`, `OMP_DYNAMIC=false` | 밖 |
| 2 | 모델마다 cache 원본 = `$ROOT/results/upmem/ablation/prefill/<model>/d2048/s1024/all_r3/autotune_cache.json` | 밖 |
| 3 | 구성마다 `sudo cp`로 원본을 `<결과 폴더>/autotune_cache.json`에 복사(구성마다 같은 cache에서 시작) → `cmd.sh run_upmem.py llama …` (흐름은 §3.1~§3.4) → 출력은 `log.txt` → `sudo chmod -R a+rX <결과 폴더>` | 요청마다 `ttft_ms` 등 (§3.2) |
| 4 | 모델의 구성이 끝나면 사용자 권한으로 `summarize_residency_timeline.py <모델 폴더> <구성…>` → `summary.csv` | 밖 |

결과: `$ROOT/results/upmem/residency_timeline/<model>/d2048/s1024/<구성>/`에 `report.json`, `timeline.json`,
`forward_breakdown.csv`, `gemm.csv`, `autotune_cache.json`, `log.txt`, 모델 폴더에 `summary.csv`.

### 8.3 `summary.csv`

구성마다 한 행이고 모두 `report.json`에서 읽는다. 시간은 초, 실수는 소수 셋째 자리다. warm 값은 요청 1번부터의 평균이다.

| 열 | 출처 |
| --- | --- |
| `measurement` | 구성 이름 |
| `plan` | `compile.model_compile.phases.prefill.plan` (resident 또는 reloaded) |
| `slots`, `groups` | `compile.model_compile.memory.phases.prefill` |
| `prefetch`, `weight_upload` | `compile_model`에 넘긴 값. shared slot(P)과 kernel 업로드에서는 `prefetch`가 true여도 background pack이 없다 (`PIMSession._place`) |
| `weight_bytes_per_dpu_per_layer` | class마다 `kernels_per_layer` × 선택 후보 footprint의 weight bytes 합 |
| `kernel_classes` | class 수 |
| `cold_ttft_s` | `cold_ttft_ms` |
| `warm_ttft_mean_s`, `warm_ttft_min_s`, `warm_ttft_max_s` | `warm_ttft_ms` |
| `warm_weight_gb` | `transfers.weight_bytes` 평균 ÷ 10⁹ |
| `warm_weight_uploads` | `transfers.weight_uploads` 평균 (group 업로드 수, kernel 업로드면 kernel 수) |
| `warm_pack_wall_s`, `warm_upload_wall_s` | `transfers.pack_wall_ms`, `upload_wall_ms` 평균 |
| `warm_background_pack_s` | `transfers.background_pack_ms` 평균. background pack은 main thread가 그 결과를 받을 때 더하므로, 앞 요청 끝에 시작한 group 0 pack은 다음 요청에 들어간다 |
| `warm_kernel_s`, `warm_cpu_s` | `breakdown.kernel_ms`, `cpu_ms` 평균 |
| `first_token_id`, `same_token_every_request` | 요청 0의 token, 모든 요청의 token이 같은지 |

### 8.4 실행

```bash
./triton_shared/scripts/experiments/run_upmem_residency_timeline.sh
./triton_shared/scripts/experiments/run_upmem_residency_timeline.sh --models llama2 --measurements resident,fastest_per_kernel
```

---

## 9. U10: prompt·생성 token 수 sweep (`run_upmem_token_sweep.sh`)

생성 요청 하나(U6, §4)를 prompt token 수 × 생성 token 수 조합마다 재고 prefill·decode·e2e 시간을 `summary.csv`로 모은다.

### 9.1 실행 환경

| # | 하는 일 |
| --- | --- |
| 1 | root 계정이 아니면(`id -u` ≠ 0) 종료한다 |
| 2 | 처음 실행이면 `env -i`로 환경을 비우고 자기 자신을 다시 실행한다: `HOME` = 스크립트 파일 소유자의 home, `USER`·`LOGNAME` = root, `LANG=C.UTF-8`, `TERM`, `PATH` = system 표준 경로, `TOKEN_SWEEP_CLEAN_ENV=1`. root profile의 `PYTHONPATH`, `LD_*`, `CONDA_*`, `OMP_*`, `UPMEM_*` 등은 남지 않는다 |
| 3 | `env.sh`(conda `pim_triton`, `TRITON_ALWAYS_COMPILE=1`, `TRITON_CACHE_DIR=$ROOT/dump`) 뒤에 `UPMEM_BACKEND=hw`, `LD_LIBRARY_PATH=$HOME/.local/lib/upmem-override:/lib:/usr/lib`, `LIBRARY_PATH=/lib`, `OMP_NUM_THREADS=8`, `OMP_DYNAMIC=false`, `PYTHONDONTWRITEBYTECODE=1`, `umask 022`. `cmd.sh`와 sudo를 거치지 않는다 |
| 4 | 검사: `python`이 conda env의 것인지, `gcc`, `g++`, `pkg-config`, `dpu-pkg-config`, `dpu-upmem-dpurte-clang`이 있는지, upmem-override 폴더가 있는지 |
| 5 | `trap finish EXIT`: 정상 종료든 오류든 끝에 `summary.csv`를 쓰고 결과 폴더와 `TRITON_CACHE_DIR`를 소유자에게 `chown`한 뒤 원래 종료 코드로 끝낸다 |

### 9.2 흐름

| # | 하는 일 | 측정 |
| --- | --- | --- |
| 1 | 옵션: `--models`(llama2, llama3, qwen3; 기본 llama2,llama3), `--seq`(128,256,512,1024,2048), `--new-tokens`(128,256,512,1024,2048), `--units`(2048), `--steps`(0) | 밖 |
| 2 | `e2e/prompt.txt`를 두 번 이어 붙여 `$SWEEP/prompt.txt`로 쓴다 (2048 token 입력용. 원본 뒤에 덧붙이므로 앞부분 글자는 원본과 같다). 모든 조합이 이 파일을 쓴다 | 밖 |
| 3 | 모델마다 tokenizer로 그 파일의 token 수를 세어 `--seq` 최댓값보다 적으면 `ValueError` (benchmark의 길이 검사는 compile 뒤에 있으므로 미리 한다) | 밖 |
| 4 | 모델 × prompt × 생성 수마다 `python benchmark_model_llama_generate.py --units --prompt-tokens --max-new-tokens --run-steps --checkpoint --prompt-file $SWEEP/prompt.txt --local-capacity-limit-bytes 46680 --cache $SWEEP/<model>/d<N>.autotune_cache.json --report-dir <결과 폴더>`, 출력은 `log.txt`. `--variant`, `--config-source`, `--no-prefetch`를 넘기지 않으므로 all, autotune, prefetch 켬이다. run_steps = 생성 수 − 1이고 `--steps`가 그보다 작으면 `--steps` | 조합마다 U6 구간 (§4.3, §4.4) |
| 5 | 한 조합이 실패하면 `pipefail`로 sweep이 멈추고 trap이 끝난 조합까지 모은다 | 밖 |

autotune cache는 모델마다 하나이고 모든 조합이 함께 쓴다. 이미 잰 kernel class shape는 다시 재지 않고, config 선택은
조합마다 그 repeats(decode = 생성 수 − 1)로 다시 한다.

### 9.3 `summary.csv`

`$SWEEP` 아래 모든 `<model>/<이름>/s*_n*/report.json`(경로 순서)에서 한 행씩 만든다. 이전 실행에서 다른 `--steps`나
`--units`로 만든 폴더도 함께 들어간다.

| 열 | 계산 |
| --- | --- |
| `model` | 경로의 모델 폴더 |
| `units`, `prompt_tokens`, `new_tokens`, `capacity`, `run_steps` | report의 `units`, `prompt_tokens`, `max_new_tokens`, `cache_positions`, `run_steps` |
| `decode_steps` | `max_new_tokens` − 1 |
| `prefill_s` | `first_token_ms` ÷ 1000. cold 값이다(prefill weight 첫 업로드 포함, tokenize 제외) |
| `decode_s` | (`first_step_ms` + (`decode_steps` − 1) × `decode_step_breakdown.step_ms`) ÷ 1000. 평균은 step 1부터이므로 모든 step을 실행했으면 `step_ms` 합과 같다 |
| `e2e_s` | `prefill_s` + `decode_s` (compile, open/close 제외) |
| `estimated` | `run_steps` ≠ `decode_steps`: 일부 step만 실행해 나머지를 평균으로 채운 행 |
| `first_step_ms`, `step_mean_ms` | report 값 (소수 첫째 자리) |

예: 생성 128, `--steps 17`이면 17 step을 실행하고 `decode_s` = 첫 step + 126 × (step 1~16 평균)이다.

### 9.4 실행

```bash
sudo bash ./triton_shared/scripts/experiments/run_upmem_token_sweep.sh
sudo bash ./triton_shared/scripts/experiments/run_upmem_token_sweep.sh --models llama2 --seq 1024 --new-tokens 128 --steps 17
# -> results/upmem/token_sweep/llama2/d2048_steps17/s1024_n128/, results/upmem/token_sweep/summary.csv
```

---

## 10. 제약과 알려진 결함

| 항목 | 내용 | 근거 |
| --- | --- | --- |
| 알려진 결함: `check_llama_generate_cpu.py` | `generate()`를 keyword 인자 `tail`, `capacity` 없이 부른다. `generate`는 둘을 필수 keyword로 받으므로 `TypeError`로 멈춘다. 서명 비교로 확인했고 실행하지 않았다. 5660fb9에서 `generate` 서명이 바뀐 뒤부터다 | `check_llama_generate_cpu.main`, `llama_generation.generate` |
| 알려진 결함: `check_llama_accuracy.py` | C2 단계가 `decode_inputs`를 인자 5개로 부르지만 6개(`tail_positions`)가 필요해 `TypeError`로 멈춘다(C4, C3b 출력 뒤). 서명 비교, 실행 안 함. 5660fb9부터 | `check_llama_accuracy.main`, `llama_generation.decode_inputs` |
| analytical config | `analytical_configs.py`는 llama2·llama3의 1024 token prefill과 decode weight GEMV entry만 갖는다. 다른 prompt 길이나 qwen3은 class label이 없어 `KeyError`로 멈춘다 | `analytical_configs` docstring, `compile_model` |
| U9 cache 원본 | 원본 경로가 `results/upmem/ablation/prefill/<model>/d2048/s1024/all_r3/`로 고정이다. 지금 `run_upmem_prefill.sh`의 이름 규칙(`results/upmem/prefill/<model>/d2048_r3/s1024/`)과 다르며, 파일이 없으면 `sudo cp`가 실패해 스크립트가 멈춘다. 모델은 llama2, llama3만 받는다 | `run_upmem_residency_timeline.sh` |
| U9 `resident` | groups = 1은 선택 결과에 달려 있다(resident 계획이 더 작고 모든 layer가 들어갈 때). 스크립트 주석은 32 layer 상주라고 적는다 | `select_configs`, `_plan_phase` |
| 주석과 동작 | `benchmark_model_llama_generate.py`의 평균 계산 주석은 첫 step에 "배치 대조"가 있다고 적지만 그 동작은 95f0bc9에서 제거됐다 | `benchmark_model_llama_generate.main` |
| autotune 측정 시간 제한 | 측정 프로세스의 결과나 종료를 시간 제한 없이 기다린다. DPU launch가 돌아오지 않으면 compile이 끝나지 않는다 | `model_compile.KernelMeasurer.measure` |
| 미커밋 상태 | timeline, `--fastest-only`, `--smallest-only`, `--layers-per-group`, `--even-groups`, `--weight-upload`, Qwen3 layer와 스크립트의 `qwen3`은 작업 트리에만 있고, U9·U10 스크립트는 미추적이다. 다른 서버에서 branch만 받으면 없다 | `git status` |

---

## 11. U11: config 선택 규칙 비교 (`run_upmem_config_rules.sh`)

prefill 1024 token을 DPU 개수(2048, 1024, 512)마다 config 선택 규칙 세 가지로 잰다. DPU 개수마다 autotuning을
처음부터 하고(빈 cache), 첫 측정이 채운 cache를 나머지 규칙이 읽으므로 세 규칙이 같은 측정값에서 고른다.

| 규칙 | `run_upmem.py` 옵션 | class마다 고르는 config |
| --- | --- | --- |
| optimal | (없음) | `select_configs`: 시간과 bank 사용량을 함께 보고 resident/reloaded 중 요청 시간(prefill 반복 3회)이 짧은 쪽 |
| fastest | `--fastest-only` | 측정 후보 중 실행 시간이 가장 짧은 것 |
| smallest | `--smallest-only` | 측정 후보 중 weight bytes가 가장 작은 것 |

공통 옵션은 `--variant all --even-groups --prefill-repeats 3 --repeat <warm 수 + 1>`이다. 고른 config가 bank에 다
들어가면 32 layer 상주, 아니면 group 교체(다음 group pack은 background, upload는 겹치지 않음)다. root 계정에서
`cmd.sh` 없이 실행하고(U10과 같은 환경 정리), 끝나면 결과와 `dump/`를 저장소 소유자에게 돌려준다.
`summarize_config_rules.py`가 `summary.csv`(warm 평균 시간과 pim·h2d weight·h2d activation·d2h·cpu reduction·
cpu layout·cpu packing·cpu other ops, background pack)를 쓴다.

```bash
sudo bash ./triton_shared/scripts/experiments/run_upmem_config_rules.sh
sudo bash ./triton_shared/scripts/experiments/run_upmem_config_rules.sh --units 512 --rules optimal
```

---

## 12. U12: decode config 선택 규칙 비교 (`run_upmem_decode_rules.sh`)

U11(§11)과 같은 세 규칙을 decode에만 적용한다. 생성 요청 하나(prefill 1024 token 뒤 decode)를 DPU 개수(2048, 1024,
512)마다 재며, prefill은 세 규칙 모두 기본 선택이다(`--decode-rule`이 `compile_model(rule_phases=("decode",))`로
간다). config 선택의 decode 반복 수와 cache 크기는 `--max-new-tokens`(128)로 정하고, 실제로는 처음 `--run-steps`(33)
step만 실행한다. step 시간은 첫 step(decode weight 업로드와 prefill cache 전송 포함)을 뺀 평균이다.

| 규칙 | `--decode-rule` | decode class마다 고르는 config |
| --- | --- | --- |
| optimal | `optimal` | `select_configs` (decode 반복 수 기준) |
| fastest | `fastest` | 측정 후보 중 실행 시간이 가장 짧은 것 |
| smallest | `smallest` | 측정 후보 중 weight bytes가 가장 작은 것 |

DPU 개수마다 cache 하나를 세 규칙이 함께 쓴다. 처음 만들 때 같은 DPU 개수의 U11 cache를 복사하므로 prefill은 다시
재지 않고, decode class는 처음부터 잰다. root 계정에서 `cmd.sh` 없이 실행한다(U10·U11과 같은 환경 정리).
`summarize_decode_rules.py`가 `summary.csv`(decode 배치, step 시간과 그 구성, 생성 token이 optimal과 같은지)를 쓴다.

```bash
sudo bash ./triton_shared/scripts/experiments/run_upmem_decode_rules.sh
sudo bash ./triton_shared/scripts/experiments/run_upmem_decode_rules.sh --units 512 --rules optimal
```
