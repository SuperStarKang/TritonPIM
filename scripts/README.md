# AiMX 실험 환경 구성

## 사전 준비 (서버마다 1회)

| 항목 | 내용 |
|---|---|
| Miniconda | `~/miniconda3`에 설치 (다른 위치면 `env.sh`의 `CONDA_BASE`와 `1_setup_conda.sh` 수정) |
| gcc / g++ | 시스템 gcc (triton 빌드, AiMX stub `-fopenmp` 빌드) |
| AiMX SW | `$AIMX_PIM_SW`(기본 `~/pim_aimx_sw/pim_sw`)에 `lib/libpim.so`, `include/pim.h`, `src/pim_math_src/pim_math.h` |
| AiMX 드라이버 | `pim_mem_probe.c`의 PCI 버스를 `lspci -d 10ee:` 결과에 맞추고, 부팅 후 1회만 로드 |
| Hugging Face | meta-llama/Llama-2-7b-hf, meta-llama/Meta-Llama-3-8B 접근 승인 후 `hf auth login` |
| 디스크 | LLVM 약 16GB, 모델 약 30GB |

## 디렉터리 구조

```
TritonPIM/            ← ROOT
├── triton_shared/    ← 이 리포 (폴더 이름은 반드시 triton_shared)
├── triton/           ← 2_build_llvm.sh가 받음
├── llvm/             ← 2_build_llvm.sh가 빌드
└── dump/             ← TRITON_CACHE_DIR
```

## 순서

```bash
mkdir TritonPIM && cd TritonPIM
git clone -b experiment https://github.com/SuperStarKang/TritonPIM.git triton_shared

./triton_shared/scripts/1_setup_conda.sh       # pim_triton, llvm_toolchain env 생성
./triton_shared/scripts/2_build_llvm.sh        # triton clone + 패치, LLVM 빌드
./triton_shared/scripts/3_build_triton.sh      # triton + triton_shared + pim_backend 설치
./triton_shared/scripts/4_download_models.sh   # ~/models에 Llama 모델 다운로드
```

각 스크립트는 이미 만들어진 env/디렉터리가 있으면 실패한다. 다시 돌리려면 해당 env나 디렉터리를 지우고 실행한다.

## 실험

모델은 `llama2` = Llama-2-7b-hf, `llama3` = Meta-Llama-3-8B.

| # | 실험 | 스크립트 | 주요 결과 |
|---|---|---|---|
| 1 | GEMM 성능 | `experiments/run_gemm.sh` | `gemms[].wall_ms`, `config` |
| 2 | GEMV 성능 | (AiMX GEMV autotune 준비 후) | |
| 3 | Autotuning 수렴 곡선 | `experiments/run_gemm.sh` (1과 같은 실행) | `gemms[].tuning[].best_ms` |
| 4 | Attention | `experiments/run_attention.sh` | `summary.attention_ms`, `summary.kinds` |
| 5 | e2e prefill (1024 token) | `experiments/run_silent_prefill.sh` | `report.json`의 `summary.ttft_ms`, `per_layer_ms` |
| 6 | prefill (128/256/512/1024 token) | `experiments/run_silent_prefill.sh --seq ...` | `forward_breakdown.csv` warm_median `ttft_without_group0_load_ms`, `gemm.csv`, `attention.csv` |
| 7 | decode (128/256/512/1024 token 뒤) | `experiments/run_silent_decode.sh --seq ...` | `step_breakdown.csv` mean_after_first `step_ms`, `gemm.csv`, `attention.csv` |
| 8 | ablation: 상주(S)·FX packing(P) 켜고 끄기 | `run_silent_prefill.sh` / `run_silent_decode.sh --variant ...` | 구성(`base`/`S`/`P`/`all`)별 위 6, 7의 결과 |

1, 3, 4는 첫 인자로 모델, 그 뒤에 FPGA 개수들을 준다 (예: `llama3 4 8`). 결과는 `results/<실험>/<model>/f<N>/{report.json,log.txt}`.

```bash
for model in llama2 llama3; do
  ./triton_shared/scripts/experiments/run_gemm.sh $model 4 8
  ./triton_shared/scripts/experiments/run_attention.sh $model 4 8
done
```

5~8은 `run_silent_prefill.sh`, `run_silent_decode.sh` 두 스크립트가 옵션으로 받는다. 여러 값은 쉼표로 잇고, 스크립트는
FPGA 개수 × 모델 × 길이 × 구성을 차례로 돈다. 옵션 전체와 기본값은 각 스크립트 머리 주석에 있다.

| 옵션 | 기본값 | prefill | decode |
|---|---|---|---|
| `--fpgas N[,N...]` | (필수) | O | O |
| `--seq S[,S...]` | 1024 | O | O |
| `--models M[,M...]` | `llama2,llama3` | O | O |
| `--base-fpga B` | 0 | O | O |
| `--variant V[,V...]` | `all` | O | O |
| `--tag T` | | O | O |
| `--repeat R` (첫 요청 뒤 요청 수) | 3 | O | |
| `--new-tokens T` (prefill token 포함) | 128 | | O |
| `--steps N` (처음 N step만, 0은 전부) | 0 | | O |
| `--prefill-repeats R` (config 선택의 R, UPMEM과 같음) | 1 | O | |
| `--keep-packed` (모든 weight group을 첫 요청·step 전에 pack해 두고 push만 함) | 끔 | O | O |
| `--no-concat` | 끔 | | O |
| `--no-prefetch` (다음 weight group을 미리 pack하지 않음) | 끔 | O | O |
| `--rule R[,R...]` (config 선택 규칙 `optimal`, `fastest`, `smallest`, `load_inclusive`) | (`optimal`) | O | O |

결과는 `results/<phase>/<model>/<이름>/s<seq>/`이다. 이름은 `f<N>` 뒤에 옵션이 붙는다:
`_fpga<B>`(base-fpga가 0이 아닐 때), `_<variant>`(all이 아닐 때), prefill의 `_r<R>`(1이 아닐 때), `_keep`,
decode의 `_noconcat`, `_noprefetch`, 마지막에 `_<tag>`. `--rule`을 주면 결과는 규칙마다 `s<seq>/<rule>/`에 있고,
규칙들이 `s<seq>/autotune_cache.json`을 함께 읽는다.

```bash
# 5, 6, 7
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 4,8 --models llama3                # prefill/llama3/f4/s1024 ...
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 4,8 --seq 128,256,512,1024
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 4,8 --seq 128,256,512,1024
# 8
./triton_shared/scripts/experiments/run_silent_prefill.sh --fpgas 4,8 --variant base,S,P,all          # f4_base, f4_S, f4_P, f4
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 8 --variant base,all --seq 128,1024 --new-tokens 17
# FPGA 1번 한 장, decode 4 step(첫 step + 측정 3), group image 보관        -> decode/<model>/f1_fpga1_keep/s1024
./triton_shared/scripts/experiments/run_silent_decode.sh --fpgas 1 --base-fpga 1 --steps 4 --keep-packed
```

`--keep-packed`의 Llama-2는 원본 checkpoint를 읽는다(보관한 image와 checkpoint가 host RAM에 함께 있어야 한다).
RAM이 30 GB인 서버에서는 `run_silent_decode.sh`에서 checkpoint를 고르는 곳의 주석을 풀어
BF16으로 저장한 사본(`$MODELS_DIR/Llama-2-7b-hf-bf16`)을 읽게 한다.

autotune cache가 결과 폴더에 저장되므로, 같은 폴더로 다시 돌리면 탐색 없이 측정만 한다. 수렴 곡선을 다시 얻거나 새로 튜닝하려면 폴더를 지우고 실행한다.

## 확인

```bash
source triton_shared/scripts/env.sh
python -c "import triton.backends as b; print(list(b.backends))"   # pim 포함
ls $TRITON_SHARED_OPT_PATH $TRITON_SHARED_TRANSLATE_PATH
ls $AIMX_PIM_SW/lib/libpim.so $AIMX_PIM_SW/include/pim.h $AIMX_PIM_SW/src/pim_math_src/pim_math.h
ls $MODELS_DIR/Llama-2-7b-hf $MODELS_DIR/Meta-Llama-3-8B
```
