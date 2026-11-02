#!/bin/bash
# FPGA 1장, prompt 1024 token: Llama-2와 Llama-3 32 layer의 prefill 또는 decode를 측정한다.
# 인자는 실험 6, 7의 run_prefill.sh / run_decode.sh와 같고(kv share, packing은 컴파일러, 실행마다
# autotune cache) FPGA 수와 길이만 고정한다. 같은 FPGA를 쓰므로 prefill과 decode는 차례로 실행한다.
# 환경 변수 NEW_TOKENS (기본 128): decode가 prefill을 포함해 생성할 token 수
# 결과: $ROOT/results/<phase>/<model>/f1/s1024/
#   prefill  report.json, forward_breakdown.csv, gemm.csv, attention.csv, autotune_cache.json, log.txt
#   decode   step_breakdown.csv, gemm.csv, attention.csv, autotune_cache.json, log.txt
# 같은 폴더로 다시 실행하면 autotune cache를 재사용해 탐색 없이 측정만 한다.
set -eo pipefail
[ $# -eq 1 ] && { [ "$1" = prefill ] || [ "$1" = decode ]; } || {
  echo "usage: $0 <prefill|decode>  (예: $0 prefill, NEW_TOKENS=17 $0 decode)" >&2
  exit 1
}
phase=$1
source "$(dirname "$0")/../env.sh"
EXAMPLES=$ROOT/triton_shared/pim_backend/torch_backend/examples
NEW_TOKENS=${NEW_TOKENS:-128}

for model in llama3; do
  case $model in
    llama2) checkpoint=Llama-2-7b-hf ;;
    llama3) checkpoint=Meta-Llama-3-8B ;;
  esac
  out=$ROOT/results/$phase/$model/f1/s1024
  mkdir -p $out
  if [ $phase = prefill ]; then
    python $EXAMPLES/aimx/e2e/benchmark_e2e.py --fpgas 1 --layers 32 --seq 1024 \
      --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
      --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
  else
    # torch CPU thread와 OpenMP pool 크기를 고정한다 (run_decode.sh와 같다).
    OMP_NUM_THREADS=8 OMP_DYNAMIC=false \
      python $EXAMPLES/aimx/e2e/benchmark_decode.py --fpgas 1 --prompt-tokens 1024 --new-tokens $NEW_TOKENS \
      --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
      --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
  fi
done
