#!/bin/bash
# Silent-PIM LLM prefill: Llama-2, Llama-3(32 layer)와 Qwen3(36 layer) prefill(e2e/benchmark_e2e.py)을 FPGA 개수, prompt 길이, 구성마다 측정한다.
# kv share, head packing과 config는 컴파일러가 고르고, autotune cache는 결과 폴더에 둔다(있으면 탐색 없이
# 측정만 한다). prefill phase만 compile하고, 첫 요청 1회 + 이후 요청 --repeat회를 잰다 (warm_median).
#
#   --fpgas N[,N...]     FPGA 개수 (필수)
#   --seq S[,S...]       prompt token 수 (1024)
#   --models M[,M...]    llama2, llama3, qwen3 (llama2,llama3)
#   --base-fpga B        첫 FPGA 번호 (0)
#   --repeat R           첫 요청 뒤 요청 수 (3). 0이면 첫 요청만 잰다
#   --variant V[,V...]   상주(S)·FX packing(P) 구성 base, S, P, all (all, experiment_common.VARIANTS)
#   --no-prefetch        다음 weight group을 앞 group(또는 앞 phase) 실행 중에 미리 pack하지 않고, 들어갈 때 pack한다
#   --prefill-repeats R  config 선택에서 weight 업로드 한 번을 나눠 쓰는 prefill 실행 수 (1, run_upmem_prefill.sh와 같다)
#   --keep-packed        모든 weight group을 첫 요청 전에 pack해 host에 두고, 요청은 push만 한다
#   --rule R[,R...]      config 선택 규칙 optimal, fastest, smallest, load_inclusive (experiment_common.RULES). 주면
#                        규칙마다 s<seq>/<rule>/에 결과를 두고, 모든 규칙이 s<seq>/autotune_cache.json 하나를 함께
#                        읽는다 (첫 규칙이 튜닝해 채운 측정값에서 나머지 규칙이 고른다). 없으면 optimal 하나를 s<seq>/에 둔다
#   --tag T              결과 폴더 이름 끝에 붙인다
# 결과: $ROOT/results/prefill/<model>/f<N>[_fpga<B>][_<variant>][_r<R>][_keep][_noprefetch][_<tag>]/s<seq>/[<rule>/]
#       base-fpga 0, variant all, prefill-repeats 1은 이름에 넣지 않는다.
#   report.json, forward_breakdown.csv, gemm.csv, attention.csv, log.txt (autotune_cache.json은 s<seq>/에 있다)
# 예:
#   run_silent_prefill.sh --fpgas 4,8 --seq 128,256,512,1024
#   run_silent_prefill.sh --fpgas 1 --base-fpga 1 --tag retune     -> prefill/<model>/f1_fpga1_retune/s1024
#   run_silent_prefill.sh --fpgas 8 --variant base,S,P,all          -> prefill/<model>/f8_base/s1024 ... f8/s1024
#   run_silent_prefill.sh --fpgas 2 --rule optimal,fastest,smallest --tag rules
#                                                                  -> prefill/<model>/f2_rules/s1024/optimal ... smallest
set -eo pipefail
usage() {
  echo "usage: $0 --fpgas N[,N...] [--seq S[,S...]] [--models M[,M...]] [--base-fpga B] [--repeat R]" \
       "[--variant V[,V...]] [--no-prefetch] [--prefill-repeats R] [--keep-packed] [--rule R[,R...]] [--tag T]" >&2
  exit 1
}
fpgas_list=
seqs=1024
models=llama2,llama3
base_fpga=0
repeat=3
variants=all
no_prefetch=
prefill_repeats=1
keep_packed=
rules=
tag=
while [ $# -gt 0 ]; do
  case $1 in
    --no-prefetch) no_prefetch=$1; shift; continue ;;
    --keep-packed) keep_packed=$1; shift; continue ;;
    --prefill-repeats) prefill_repeats=${2:?$1 needs a value} ;;
    --fpgas) fpgas_list=${2:?$1 needs a value} ;;
    --seq) seqs=${2:?$1 needs a value} ;;
    --models) models=${2:?$1 needs a value} ;;
    --base-fpga) base_fpga=${2:?$1 needs a value} ;;
    --repeat) repeat=${2:?$1 needs a value} ;;
    --variant) variants=${2:?$1 needs a value} ;;
    --rule) rules=${2:?$1 needs a value} ;;
    --tag) tag=${2:?$1 needs a value} ;;
    *) usage ;;
  esac
  shift 2
done
[ -n "$fpgas_list" ] || usage
source "$(dirname "$0")/../env.sh"
EXAMPLES=$ROOT/triton_shared/pim_backend/torch_backend/examples
# torch CPU thread와 OpenMP pool 크기를 고정한다. autotune 측정 프로세스(spawn)도 같은 값을 쓰므로, stub의
# OpenMP layout이 측정(E)과 실행에서 같은 thread 수로 돈다 (run_silent_decode.sh, run_upmem_prefill.sh와 같다).
export OMP_NUM_THREADS=8
export OMP_DYNAMIC=false
# 종료 시 segfault가 나면 그 순간의 Python stack을 남긴다.
export PYTHONFAULTHANDLER=1

for fpgas in ${fpgas_list//,/ }; do
  for model in ${models//,/ }; do
    case $model in
      llama2) checkpoint=Llama-2-7b-hf; layers=32 ;;
      llama3) checkpoint=Meta-Llama-3-8B; layers=32 ;;
      qwen3) checkpoint=Qwen3-8B; layers=36 ;;
      *) echo "model must be llama2, llama3 or qwen3: $model" >&2; exit 1 ;;
    esac
    for seq in ${seqs//,/ }; do
      for variant in ${variants//,/ }; do
        name=f$fpgas
        [ $base_fpga = 0 ] || name=${name}_fpga$base_fpga
        [ $variant = all ] || name=${name}_$variant
        [ $prefill_repeats = 1 ] || name=${name}_r$prefill_repeats
        [ -z "$keep_packed" ] || name=${name}_keep
        [ -z "$no_prefetch" ] || name=${name}_noprefetch
        [ -z "$tag" ] || name=${name}_$tag
        base=$ROOT/results/prefill/$model/$name/s$seq
        # --rule이 없으면 optimal 하나를 base에 둔다
        selected_rules=${rules:-optimal}
        for rule in ${selected_rules//,/ }; do
          out=$base
          [ -z "$rules" ] || out=$base/$rule
          mkdir -p $out
          python $EXAMPLES/aimx/e2e/benchmark_e2e.py --fpgas $fpgas --base-fpga $base_fpga \
            --layers $layers --seq $seq --repeat $repeat --variant $variant --rule $rule $no_prefetch $keep_packed \
            --prefill-repeats $prefill_repeats \
            --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
            --cache $base/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
        done
      done
    done
  done
done
