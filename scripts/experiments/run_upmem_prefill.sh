#!/bin/bash
# UPMEM LLM prefill: Llama-2와 Llama-3 32 layer prefill(examples/upmem/run_upmem.py)을 DPU 개수, prompt 길이,
# 구성마다 측정한다. prefill phase만 compile하고 첫 요청 1회와 이후 요청 R회를 잰다. autotune cache는 결과 폴더에
# 둔다(있으면 탐색 없이 측정만 한다). UPMEM은 sudo가 필요하므로 examples/upmem/cmd.sh로 실행한다
# (결과 파일은 root 소유가 된다).
#
#   --units N[,N...]       DPU 개수 (필수)
#   --seq S[,S...]         prompt token 수 (1024)
#   --models M[,M...]      llama2, llama3, qwen3 (llama2,llama3). qwen3은 Qwen3-8B 36 layer이고 --config-source
#                          analytical에 그 shape가 없으므로 autotune으로만 돈다
#   --variant V[,V...]     weight 상주(S)·FX packing(P) 구성 base, S, P, all (all, upmem_workloads.VARIANTS)
#   --repeat R             첫 요청 뒤 요청 수 (3)
#   --prefill-repeats R    config 선택에서 weight 업로드 한 번을 나눠 쓰는 prefill 실행 수 (1)
#   --max-benchmarks B     kernel class마다 새로 측정할 config 수의 상한 (20)
#   --config-source C      autotune, analytical (autotune). analytical은 examples/upmem/analytical_configs.py
#                          (2048 DPU, 1024 token + 128 생성 기준)를 측정 없이 쓴다
#   --triton-cache DIR     env.sh의 TRITON_ALWAYS_COMPILE=1을 끄고 DIR을 Triton kernel cache로 쓴다. pim backend
#                          cache key는 lowering 변경을 반영하지 않으므로 지금 빌드로 compile한 kernel만 있는 DIR을 준다
#   --no-prefetch          다음 weight group을 앞 group(또는 앞 phase) 실행 중에 미리 pack하지 않고, 들어갈 때 pack한다
#   --tag T                결과 폴더 이름 끝에 붙인다
# 결과: $ROOT/results/upmem/prefill/<model>/d<N>[_<variant>][_r<R>][_b<B>][_analytical][_noprefetch][_<tag>]/s<seq>/
#       variant all, prefill-repeats 1, max-benchmarks 20, autotune은 이름에 넣지 않는다.
#   report.json, forward_breakdown.csv(warm_mean 행의 first_token_ms), gemm.csv, autotune_cache.json, log.txt
# 예:
#   run_upmem_prefill.sh --units 2048 --seq 128,256,512,1024
#   run_upmem_prefill.sh --units 2048 --variant base,S,P,all --prefill-repeats 3
#   run_upmem_prefill.sh --units 1024,512,256 --models llama3 --config-source analytical
set -eo pipefail
usage() {
  echo "usage: $0 --units N[,N...] [--seq S[,S...]] [--models M[,M...]] [--variant V[,V...]] [--repeat R]" \
       "[--prefill-repeats R] [--max-benchmarks B] [--config-source C] [--triton-cache DIR] [--no-prefetch]" \
       "[--tag T]" >&2
  exit 1
}
units_list=
seqs=1024
models=llama2,llama3
variants=all
repeat=3
prefill_repeats=1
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
    --repeat) repeat=${2:?$1 needs a value} ;;
    --prefill-repeats) prefill_repeats=${2:?$1 needs a value} ;;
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
# e2e/prompt.txt를 두 번 이어 붙인 prompt(2937 token 이상)라 --seq 2048도 돈다. 앞 1024 token은 e2e/prompt.txt와 같다.
PROMPT=$ROOT/results/upmem/token_sweep/prompt.txt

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
        [ $prefill_repeats = 1 ] || name=${name}_r$prefill_repeats
        [ $max_benchmarks = 20 ] || name=${name}_b$max_benchmarks
        [ $config_source = autotune ] || name=${name}_$config_source
        [ -z "$no_prefetch" ] || name=${name}_noprefetch
        [ -z "$tag" ] || name=${name}_$tag
        out=$ROOT/results/upmem/prefill/$model/$name/s$seq
        mkdir -p $out
        $UPMEM/cmd.sh $UPMEM/run_upmem.py llama --units $units --seq $seq --repeat $((repeat + 1)) \
          --variant $variant --prefill-repeats $prefill_repeats --max-benchmarks $max_benchmarks \
          --config-source $config_source $no_prefetch \
          --checkpoint $MODELS_DIR/$checkpoint --prompt-file $PROMPT \
          --local-capacity-limit-bytes $LOCAL_CAPACITY_LIMIT_BYTES \
          --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
      done
    done
  done
done
