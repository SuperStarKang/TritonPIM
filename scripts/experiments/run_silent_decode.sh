#!/bin/bash
# Silent-PIM LLM decode: Llama-2, Llama-3(32 layer)와 Qwen3(36 layer) decode(e2e/benchmark_decode.py)를 FPGA 개수, prompt 길이, 구성마다 측정한다.
# decode phase만 compile한다(AiMX는 phase 하나만 배치한다). prompt는 Hugging Face 모델이 CPU에서 prefill해
# key/value cache를 채운다(측정 밖). autotune cache는 결과 폴더에 둔다(있으면 탐색 없이 측정만 한다).
#
#   --fpgas N[,N...]     FPGA 개수 (필수)
#   --seq S[,S...]       prompt token 수 (1024)
#   --models M[,M...]    llama2, llama3, qwen3 (llama2,llama3)
#   --base-fpga B        첫 FPGA 번호 (0)
#   --new-tokens T       prefill의 token을 포함해 생성할 token 수 (128). cache capacity와 compile이 이 값을 따른다
#   --steps N            처음 N decode step만 실행한다 (0: 전부, T - 1). 첫 step은 평균에서 빠지므로 측정 step + 1
#   --variant V[,V...]   상주(S)·FX packing(P) 구성 base, S, P, all (all, experiment_common.VARIANTS)
#   --keep-packed        pack한 weight group image를 host에 보관해 첫 step만 pack한다 (weight group이 둘 이상일 때)
#   --no-concat          weight를 이어 붙이지 않는다 (FX packing 규칙 ②)
#   --no-prefetch        다음 weight group을 앞 group(또는 앞 phase) 실행 중에 미리 pack하지 않고, 들어갈 때 pack한다
#   --rule R[,R...]      config 선택 규칙 optimal, fastest, smallest, load_inclusive (experiment_common.RULES). 주면 규칙마다
#                        s<seq>/<rule>/에 결과를 두고, 모든 규칙이 s<seq>/autotune_cache.json 하나를 함께 읽는다
#                        (첫 규칙이 튜닝해 채운 측정값에서 나머지 규칙이 고른다). 없으면 optimal 하나를 s<seq>/에 둔다
#   --tag T              결과 폴더 이름 끝에 붙인다
# 결과: $ROOT/results/decode/<model>/f<N>[_fpga<B>][_<variant>][_keep][_noconcat][_noprefetch][_<tag>]/s<seq>/[<rule>/]
#       base-fpga 0과 variant all은 이름에 넣지 않는다.
#   step_breakdown.csv(mean_after_first 행의 step_ms), gemm.csv, attention.csv, log.txt
#   (autotune_cache.json은 s<seq>/에 있다)
# --keep-packed의 Llama-2는 원본 checkpoint를 읽는다. RAM이 30 GB인 서버에서는 checkpoint를 고르는 곳의
# 주석을 풀어 BF16 사본($MODELS_DIR/Llama-2-7b-hf-bf16)을 읽게 한다.
# 예:
#   run_silent_decode.sh --fpgas 4,8 --seq 128,256,512,1024
#   run_silent_decode.sh --fpgas 1 --base-fpga 1 --steps 4 --keep-packed     -> decode/<model>/f1_fpga1_keep/s1024
#   run_silent_decode.sh --fpgas 8 --variant base,S,P,all --new-tokens 17
#   run_silent_decode.sh --fpgas 2 --rule optimal,fastest,smallest --tag rules
#                                                         -> decode/<model>/f2_rules/s1024/optimal ... smallest
set -eo pipefail
usage() {
  echo "usage: $0 --fpgas N[,N...] [--seq S[,S...]] [--models M[,M...]] [--base-fpga B] [--new-tokens T]" \
       "[--steps N] [--variant V[,V...]] [--keep-packed] [--no-concat] [--no-prefetch] [--rule R[,R...]]" \
       "[--tag T]" >&2
  exit 1
}
fpgas_list=
seqs=1024
models=llama2,llama3
base_fpga=0
new_tokens=128
steps=0
variants=all
keep_packed=
no_concat=
no_prefetch=
rules=
tag=
while [ $# -gt 0 ]; do
  case $1 in
    --keep-packed) keep_packed=$1; shift; continue ;;
    --no-concat) no_concat=$1; shift; continue ;;
    --no-prefetch) no_prefetch=$1; shift; continue ;;
    --fpgas) fpgas_list=${2:?$1 needs a value} ;;
    --seq) seqs=${2:?$1 needs a value} ;;
    --models) models=${2:?$1 needs a value} ;;
    --base-fpga) base_fpga=${2:?$1 needs a value} ;;
    --new-tokens) new_tokens=${2:?$1 needs a value} ;;
    --steps) steps=${2:?$1 needs a value} ;;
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
# torch CPU thread와 OpenMP pool 크기를 고정한다. autotuning 측정 프로세스도 같은 값을 쓴다.
# FPGA job thread는 stub이 FPGA 수만큼 연다 (같은 pool의 worker를 다시 쓴다).
export OMP_NUM_THREADS=8
export OMP_DYNAMIC=false
# 종료 시 segfault가 나면 그 순간의 Python stack을 남긴다.
export PYTHONFAULTHANDLER=1

for fpgas in ${fpgas_list//,/ }; do
  for model in ${models//,/ }; do
    case $model in
      llama2) checkpoint=Llama-2-7b-hf ;;
      llama3) checkpoint=Meta-Llama-3-8B ;;
      qwen3) checkpoint=Qwen3-8B ;;
      *) echo "model must be llama2, llama3 or qwen3: $model" >&2; exit 1 ;;
    esac
    # 보관한 image와 checkpoint가 host RAM에 함께 있어야 한다. FP16 checkpoint(Llama-2)는 BF16으로
    # 바꿀 때 메모리로 복사된다. RAM이 30 GB인 서버에서 --keep-packed를 쓰면 아래 주석을 풀어 BF16 사본을
    # 읽는다(BF16 checkpoint는 파일 mmap이라 밀려날 수 있다). 지금은 RAM이 충분한 서버용으로 원본을 읽는다.
    # if [ -n "$keep_packed" ] && [ $model = llama2 ]; then
    #   checkpoint=Llama-2-7b-hf-bf16
    # fi
    for seq in ${seqs//,/ }; do
      for variant in ${variants//,/ }; do
        name=f$fpgas
        [ $base_fpga = 0 ] || name=${name}_fpga$base_fpga
        [ $variant = all ] || name=${name}_$variant
        [ -z "$keep_packed" ] || name=${name}_keep
        [ -z "$no_concat" ] || name=${name}_noconcat
        [ -z "$no_prefetch" ] || name=${name}_noprefetch
        [ -z "$tag" ] || name=${name}_$tag
        base=$ROOT/results/decode/$model/$name/s$seq
        # --rule이 없으면 optimal 하나를 base에 둔다
        selected_rules=${rules:-optimal}
        for rule in ${selected_rules//,/ }; do
          out=$base
          [ -z "$rules" ] || out=$base/$rule
          mkdir -p $out
          python $EXAMPLES/aimx/e2e/benchmark_decode.py --fpgas $fpgas --base-fpga $base_fpga \
            --prompt-tokens $seq --new-tokens $new_tokens --steps $steps --variant $variant --rule $rule \
            $keep_packed $no_concat $no_prefetch \
            --checkpoint $MODELS_DIR/$checkpoint --prompt-file $EXAMPLES/upmem/e2e/prompt.txt \
            --cache $base/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
        done
      done
    done
  done
done
