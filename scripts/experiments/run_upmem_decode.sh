#!/bin/bash
# UPMEM LLM decode: Llama-2와 Llama-3 32 layer decode를 DPU 개수, prompt 길이, 구성마다 측정한다
# (examples/upmem/e2e/benchmark_model_llama_generate.py). Silent-PIM과 달리 prefill과 decode를 한 session에서 함께
# compile하고 prefill도 PIM에서 돌린 뒤 생성 요청 하나를 잰다. autotune cache는 결과 폴더에 둔다(있으면 탐색 없이
# 측정만 한다). UPMEM은 sudo가 필요하므로 examples/upmem/cmd.sh로 실행한다 (결과 파일은 root 소유가 된다).
#
#   --units N[,N...]       DPU 개수 (필수)
#   --seq S[,S...]         prompt token 수 (1024)
#   --models M[,M...]      llama2, llama3, qwen3 (llama2,llama3). qwen3은 Qwen3-8B 36 layer이고 --config-source
#                          analytical에 그 shape가 없으므로 autotune으로만 돈다
#   --variant V[,V...]     weight·KV cache 상주(S)·FX packing(P) 구성 base, S, P, all (all, upmem_workloads.VARIANTS).
#                          S가 없으면 cache는 host에 남고 decode step마다 operand로 보낸다
#   --new-tokens T         prefill의 token을 포함해 생성할 token 수 (128). cache capacity와 config 선택이 이 값을 따른다
#   --steps N              처음 N decode step만 실행한다 (0: 전부, T - 1). 첫 step은 평균에서 빠지므로 측정 step + 1
#   --max-benchmarks B     kernel class마다 새로 측정할 config 수의 상한 (20)
#   --config-source C      autotune, analytical (autotune). analytical은 examples/upmem/analytical_configs.py
#                          (2048 DPU, 1024 token + 128 생성 기준)를 측정 없이 쓴다
#   --triton-cache DIR     env.sh의 TRITON_ALWAYS_COMPILE=1을 끄고 DIR을 Triton kernel cache로 쓴다. pim backend
#                          cache key는 lowering 변경을 반영하지 않으므로 지금 빌드로 compile한 kernel만 있는 DIR을 준다
#   --no-prefetch          다음 weight group을 앞 group(또는 앞 phase) 실행 중에 미리 pack하지 않고, 들어갈 때 pack한다
#   --tag T                결과 폴더 이름 끝에 붙인다
# 결과: $ROOT/results/upmem/decode/<model>/d<N>[_<variant>][_steps<N>][_b<B>][_analytical][_noprefetch][_<tag>]/s<seq>/
#       variant all, steps 0, max-benchmarks 20, autotune은 이름에 넣지 않는다.
#   report.json, step_breakdown.csv(mean_after_first 행의 step_ms), gemm.csv, autotune_cache.json, log.txt
# 예:
#   run_upmem_decode.sh --units 2048 --seq 128,256,512,1024
#   run_upmem_decode.sh --units 2048 --variant base,S,P,all --steps 4
#   run_upmem_decode.sh --units 1024,512,256 --steps 4 --triton-cache $ROOT/dump
set -eo pipefail
usage() {
  echo "usage: $0 --units N[,N...] [--seq S[,S...]] [--models M[,M...]] [--variant V[,V...]] [--new-tokens T]" \
       "[--steps N] [--max-benchmarks B] [--config-source C] [--triton-cache DIR] [--no-prefetch] [--tag T]" >&2
  exit 1
}
units_list=
seqs=1024
models=llama2,llama3
variants=all
new_tokens=128
steps=0
max_benchmarks=20
config_source=autotune
triton_cache=
no_prefetch=
tag=
while [ $# -gt 0 ]; do
  case $1 in
    --no-prefetch) no_prefetch=$1; shift; continue ;;
    --units) units_list=${2:?$1 needs a value} ;;
    --seq) seqs=${2:?$1 needs a value} ;;
    --models) models=${2:?$1 needs a value} ;;
    --variant) variants=${2:?$1 needs a value} ;;
    --new-tokens) new_tokens=${2:?$1 needs a value} ;;
    --steps) steps=${2:?$1 needs a value} ;;
    --max-benchmarks) max_benchmarks=${2:?$1 needs a value} ;;
    --config-source) config_source=${2:?$1 needs a value} ;;
    --triton-cache) triton_cache=${2:?$1 needs a value} ;;
    --tag) tag=${2:?$1 needs a value} ;;
    *) usage ;;
  esac
  shift 2
done
[ -n "$units_list" ] || usage
source "$(dirname "$0")/../env.sh"
if [ -n "$triton_cache" ]; then
  unset TRITON_ALWAYS_COMPILE
  export TRITON_CACHE_DIR=$triton_cache
fi
# torch CPU thread와 OpenMP pool 크기를 고정한다. autotuning 측정 프로세스도 같은 값을 쓴다.
export OMP_NUM_THREADS=8
export OMP_DYNAMIC=false
UPMEM=$ROOT/triton_shared/pim_backend/torch_backend/examples/upmem
# WRAM 중 Block Group buffer에 쓰는 bytes. 나머지는 tasklet stack이다 (UPMEM_Experiments.md §1).
LOCAL_CAPACITY_LIMIT_BYTES=46680
run_steps=$steps
[ $steps != 0 ] || run_steps=$((new_tokens - 1))

for units in ${units_list//,/ }; do
  for model in ${models//,/ }; do
    case $model in
      llama2) checkpoint=Llama-2-7b-hf ;;
      llama3) checkpoint=Meta-Llama-3-8B ;;
      qwen3) checkpoint=Qwen3-8B ;;
      *) echo "model must be llama2, llama3 or qwen3: $model" >&2; exit 1 ;;
    esac
    for seq in ${seqs//,/ }; do
      for variant in ${variants//,/ }; do
        name=d$units
        [ $variant = all ] || name=${name}_$variant
        [ $steps = 0 ] || name=${name}_steps$steps
        [ $max_benchmarks = 20 ] || name=${name}_b$max_benchmarks
        [ $config_source = autotune ] || name=${name}_$config_source
        [ -z "$no_prefetch" ] || name=${name}_noprefetch
        [ -z "$tag" ] || name=${name}_$tag
        out=$ROOT/results/upmem/decode/$model/$name/s$seq
        mkdir -p $out
        $UPMEM/cmd.sh $UPMEM/e2e/benchmark_model_llama_generate.py --units $units \
          --prompt-tokens $seq --max-new-tokens $new_tokens --run-steps $run_steps --variant $variant \
          --max-benchmarks $max_benchmarks --config-source $config_source $no_prefetch \
          --checkpoint $MODELS_DIR/$checkpoint --prompt-file $UPMEM/e2e/prompt.txt \
          --local-capacity-limit-bytes $LOCAL_CAPACITY_LIMIT_BYTES \
          --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
      done
    done
  done
done
