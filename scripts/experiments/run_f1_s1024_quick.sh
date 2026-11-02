#!/bin/bash
# FPGA 1장(기본 FPGA 1번), prompt 1024 token: Llama-2와 Llama-3를 빠르게 본다. run_f1_s1024.sh와 같은 실행에서
#   prefill  요청 1회만 잰다 (--repeat 0)
#   decode   cache capacity와 compile은 128 token 기준 그대로 두고 처음 STEPS step만 돌린다 (--steps)
# 결과 폴더에 autotune cache가 없으면 FPGA 0번 결과(results/<phase>/<model>/f1/s1024)의 cache를 base_fpga만
# 바꿔 복사한다. 튜닝 없이 같은 config로 재므로 FPGA 0번 결과와 바로 비교할 수 있다.
# 환경 변수 (기본값은 괄호): BASE_FPGA (1)  STEPS (3)  MODELS ("llama2 llama3")
# 결과: $ROOT/results/<phase>/<model>/f1_fpga<BASE_FPGA>/s1024/
set -eo pipefail
[ $# -eq 1 ] && { [ "$1" = prefill ] || [ "$1" = decode ]; } || {
  echo "usage: $0 <prefill|decode>  (예: $0 prefill, STEPS=5 MODELS=llama3 $0 decode)" >&2
  exit 1
}
phase=$1
source "$(dirname "$0")/../env.sh"
EXAMPLES=$ROOT/triton_shared/pim_backend/torch_backend/examples
BASE_FPGA=${BASE_FPGA:-1}
STEPS=${STEPS:-3}
MODELS=${MODELS:-"llama2 llama3"}

for model in $MODELS; do
  case $model in
    llama2) checkpoint=Llama-2-7b-hf ;;
    llama3) checkpoint=Meta-Llama-3-8B ;;
    *) echo "model must be llama2 or llama3: $model" >&2; exit 1 ;;
  esac
  out=$ROOT/results/$phase/$model/f1_fpga$BASE_FPGA/s1024
  mkdir -p $out
  if [ ! -f $out/autotune_cache.json ]; then
    sed "s/('base_fpga', 0)/('base_fpga', $BASE_FPGA)/g" $ROOT/results/$phase/$model/f1/s1024/autotune_cache.json \
      > $out/autotune_cache.json
  fi
  if [ $phase = prefill ]; then
    python $EXAMPLES/aimx/e2e/benchmark_e2e.py --fpgas 1 --base-fpga $BASE_FPGA --layers 32 --seq 1024 --repeat 0 \
      --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
      --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
  else
    # torch CPU thread와 OpenMP pool 크기를 고정한다 (run_decode.sh와 같다). 종료 시 segfault가 나면
    # 그 순간의 Python stack을 남긴다.
    OMP_NUM_THREADS=8 OMP_DYNAMIC=false PYTHONFAULTHANDLER=1 \
      python $EXAMPLES/aimx/e2e/benchmark_decode.py --fpgas 1 --base-fpga $BASE_FPGA \
      --prompt-tokens 1024 --new-tokens 128 --steps $STEPS \
      --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
      --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
  fi
done
