#!/bin/bash
# UPMEM weight 상주와 교체 방식 비교: 2048 DPU, 1024 token prefill을 네 구성으로 재고, 요청마다 연산별
# 시작·끝 시각(timeline.json)을 남긴다. 네 구성은 이전 run의 autotune cache를 복사해 같은 측정값으로 고른다.
#   resident                  autotune 선택(prefill repeats 3), 32 layer가 bank에 상주
#   fastest_group_pipeline    class마다 실행 시간이 가장 짧은 config, group당 L layer,
#                             다음 group의 pack을 지금 group 실행 중 background thread에서 한다 (upload는 겹치지 않음)
#   fastest_group_serial      같은 config와 group, group에 들어갈 때 pack한다 (--no-prefetch)
#   fastest_per_kernel        같은 config, 상주 없음(variant P), kernel 실행 직전에 그 kernel의 weight만 pack·upload
# UPMEM은 sudo가 필요하므로 examples/upmem/cmd.sh로 실행하고, 측정이 끝나면 결과 파일을 읽을 수 있게 연다.
#
#   --models M[,M...]          llama2, llama3 (llama3)
#   --measurements X[,X...]    위 네 이름 (네 개 모두)
#   --layers-per-group L       fastest_group_* 의 group당 layer 수 (8)
#   --repeat R                 첫 요청 뒤 요청 수 (3)
# 결과: $ROOT/results/upmem/residency_timeline/<model>/d2048/s1024/<measurement>/
#   report.json, timeline.json, forward_breakdown.csv, gemm.csv, autotune_cache.json, log.txt
#   그리고 $ROOT/results/upmem/residency_timeline/<model>/d2048/s1024/summary.csv
# 예:
#   run_upmem_residency_timeline.sh
#   run_upmem_residency_timeline.sh --models llama2
set -eo pipefail
usage() {
  echo "usage: $0 [--models M[,M...]] [--measurements X[,X...]] [--layers-per-group L] [--repeat R]" >&2
  exit 1
}
models=llama3
measurements=resident,fastest_group_pipeline,fastest_group_serial,fastest_per_kernel
layers_per_group=8
repeat=3
while [ $# -gt 0 ]; do
  case $1 in
    --models) models=${2:?$1 needs a value} ;;
    --measurements) measurements=${2:?$1 needs a value} ;;
    --layers-per-group) layers_per_group=${2:?$1 needs a value} ;;
    --repeat) repeat=${2:?$1 needs a value} ;;
    *) usage ;;
  esac
  shift 2
done
source "$(dirname "$0")/../env.sh"
# torch CPU thread와 OpenMP pool 크기를 고정한다 (run_upmem_prefill.sh와 같다).
export OMP_NUM_THREADS=8
export OMP_DYNAMIC=false
UPMEM=$ROOT/triton_shared/pim_backend/torch_backend/examples/upmem
# WRAM 중 Block Group buffer에 쓰는 bytes. 나머지는 tasklet stack과 metadata다 (UPMEM_Experiments.md §1).
LOCAL_CAPACITY_LIMIT_BYTES=46680
UNITS=2048
SEQ=1024
# config 선택에서 weight 업로드 한 번을 나눠 쓰는 prefill 실행 수. cache를 만든 all_r3 run과 같다.
PREFILL_REPEATS=3

for model in ${models//,/ }; do
  # cache는 같은 모델·DPU 수·token 수의 prefill all_r3 run(10-28 llama2, 10-30 llama3)에서 가져온다
  case $model in
    llama2)
      checkpoint=Llama-2-7b-hf
      cache_source=$ROOT/results/upmem/ablation/prefill/llama2/d2048/s1024/all_r3/autotune_cache.json ;;
    llama3)
      checkpoint=Meta-Llama-3-8B
      cache_source=$ROOT/results/upmem/ablation/prefill/llama3/d2048/s1024/all_r3/autotune_cache.json ;;
    *) echo "model must be llama2 or llama3: $model" >&2; exit 1 ;;
  esac
  base=$ROOT/results/upmem/residency_timeline/$model/d$UNITS/s$SEQ
  for measurement in ${measurements//,/ }; do
    case $measurement in
      resident) options="--variant all" ;;
      fastest_group_pipeline) options="--variant all --fastest-only --layers-per-group $layers_per_group" ;;
      fastest_group_serial) options="--variant all --fastest-only --layers-per-group $layers_per_group --no-prefetch" ;;
      fastest_per_kernel) options="--variant P --fastest-only --weight-upload kernel" ;;
      *) echo "measurement must be resident, fastest_group_pipeline, fastest_group_serial or" \
              "fastest_per_kernel: $measurement" >&2; exit 1 ;;
    esac
    out=$base/$measurement
    mkdir -p $out
    # 이전 run의 결과가 root 소유로 남아 있어도 덮어쓸 수 있게 sudo로 복사한다
    sudo cp $cache_source $out/autotune_cache.json
    $UPMEM/cmd.sh $UPMEM/run_upmem.py llama --units $UNITS --seq $SEQ --repeat $((repeat + 1)) \
      --prefill-repeats $PREFILL_REPEATS $options \
      --checkpoint $MODELS_DIR/$checkpoint --prompt-file $UPMEM/e2e/prompt.txt \
      --local-capacity-limit-bytes $LOCAL_CAPACITY_LIMIT_BYTES \
      --cache $out/autotune_cache.json --report-dir $out 2>&1 | tee $out/log.txt
    # root가 만든 결과 파일(autotune_cache.json은 600)을 읽을 수 있게 한다
    sudo chmod -R a+rX $out
  done
  python $ROOT/triton_shared/scripts/experiments/summarize_residency_timeline.py $base ${measurements//,/ }
done
