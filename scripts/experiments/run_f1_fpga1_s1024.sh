#!/bin/bash
# FPGA 1번 한 장, prompt 1024 token: Llama-2와 Llama-3 32 layer의 prefill 또는 decode를 새 autotune으로 측정한다.
#   prefill  첫 요청 1회 + 이후 요청 3회 (warm_median)
#   decode   compile과 cache capacity는 128 token 기준, step 4개(첫 step + 측정 3 step)만 실행.
#            weight가 1장에 다 들어가지 않아 step마다 group을 다시 올린다. pack한 group image를 host에
#            보관해(--keep-packed) 첫 step만 pack하고 이후 step은 업로드만 한다.
# 결과: $ROOT/results/prefill/<model>/f1_fpga1_retune/s1024/, $ROOT/results/decode/<model>/f1_fpga1_keep/s1024/
# decode llama2는 BF16으로 저장한 checkpoint 사본($MODELS_DIR/Llama-2-7b-hf-bf16)이 있어야 한다.
set -eo pipefail
[ $# -eq 1 ] && { [ "$1" = prefill ] || [ "$1" = decode ]; } || {
  echo "usage: $0 <prefill|decode>" >&2
  exit 1
}
phase=$1
source "$(dirname "$0")/../env.sh"
EXAMPLES=$ROOT/triton_shared/pim_backend/torch_backend/examples

for model in llama2 llama3; do
  case $model in
    llama2) checkpoint=Llama-2-7b-hf ;;
    llama3) checkpoint=Meta-Llama-3-8B ;;
  esac
  case $phase in
    prefill) out=$ROOT/results/prefill/$model/f1_fpga1_retune/s1024 ;;
    decode) out=$ROOT/results/decode/$model/f1_fpga1_keep/s1024 ;;
  esac
  mkdir -p $out
  if [ $phase = prefill ]; then
    python $EXAMPLES/aimx/e2e/benchmark_e2e.py --fpgas 1 --base-fpga 1 --layers 32 --seq 1024 \
      --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
      --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
  else
    # 보관한 image와 checkpoint가 host RAM(30 GB)에 함께 있어야 한다. FP16 checkpoint(llama2)는 BF16으로
    # 바꿀 때 메모리로 복사되므로 BF16 사본을 읽는다. BF16 checkpoint는 파일 mmap이라 밀려날 수 있다.
    if [ $model = llama2 ]; then
      checkpoint=Llama-2-7b-hf-bf16
    fi
    # 첫 step(weight pack·업로드 + prompt KV 전송)은 평균에서 빠지므로 측정 3 step + 1
    OMP_NUM_THREADS=8 OMP_DYNAMIC=false PYTHONFAULTHANDLER=1 \
      python $EXAMPLES/aimx/e2e/benchmark_decode.py --fpgas 1 --base-fpga 1 \
      --prompt-tokens 1024 --new-tokens 128 --steps 4 --keep-packed \
      --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
      --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
  fi
done
