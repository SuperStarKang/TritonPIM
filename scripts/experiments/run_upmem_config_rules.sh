#!/bin/bash
# UPMEM Llama prefill(1024 token)을 config 선택 규칙 네 가지로 DPU 개수마다 재고 summary.csv로 모은다.
#   optimal   기본 선택: kernel class마다 시간과 bank 사용량을 함께 보고, 32 layer 상주와 group 교체 중
#             요청 시간이 짧은 쪽 (prefill 반복 3회 기준)
#   fastest   kernel class마다 측정한 config 중 실행 시간이 가장 짧은 것 (--fastest-only)
#   smallest  kernel class마다 측정한 config 중 weight bytes가 가장 작은 것 (--smallest-only)
#   load_inclusive  kernel class마다 측정한 config 중 실행 시간 + weight push 시간(E + U)이 가장 작은 것
#             (--load-inclusive-only)
#   fully     32 layer가 모두 bank에 상주하는 조합 중 실행 시간 합이 가장 짧은 것, upload는 보지 않는다
#             (--fully-resident). 어떤 조합도 32 layer가 들어가지 않으면(Llama-3 256 DPU) 오류로 멈춘다
# optimal·fastest·smallest는 고른 config가 bank에 다 들어가면 32 layer를 상주시키고, 아니면 layer group을 교체한다.
# 교체할 때는 다음 group의 pack을 background에서 하고(upload는 겹치지 않음), group마다 layer 수가 같다
# (--even-groups: 들어가는 수 이하인 layer 수의 약수 중 가장 큰 값).
# DPU 개수마다 autotuning을 처음부터 한다. 첫 측정이 빈 cache를 채우고, 나머지 규칙은 같은 cache를 읽으므로
# 모든 규칙이 같은 측정값에서 고른다. cache가 이미 있으면 이어서 쓴다(중단한 뒤 다시 실행할 때).
# root 계정으로 실행한다. sudo와 cmd.sh를 거치지 않고, root의 환경변수는 물려받지 않는다.
#
#   --models M[,M...]   llama2, llama3, qwen3 (llama3)
#   --units N[,N...]    DPU 개수 (2048,1024,512)
#   --rules R[,R...]    optimal, fastest, smallest, load_inclusive, fully (optimal,fastest,smallest)
#   --repeat R          첫 요청(cold) 뒤 warm 요청 수 (3)
#   --keep-packed       weight group을 cold 요청에서 한 번만 pack해 두고, warm 요청은 push만 한다.
#                       결과와 cache는 config_rules_prepack/에 따로 쓴다
#
# 결과: $ROOT/results/upmem/config_rules/ (--keep-packed면 config_rules_prepack/)
#   summary.csv                                    모델 × DPU 개수 × 규칙마다 한 행
#   <model>/d<N>/s1024/autotune_cache.json         그 DPU 개수의 튜닝 측정값 (모든 규칙이 함께 씀)
#   <model>/d<N>/s1024/<rule>/                     report.json, timeline.json, forward_breakdown.csv, gemm.csv, log.txt
# 예:
#   bash run_upmem_config_rules.sh
#   bash run_upmem_config_rules.sh --units 512 --rules optimal
set -eo pipefail
[ "$(id -u)" = 0 ] || { echo "$0: root 계정으로 실행한다" >&2; exit 1; }
SCRIPT=$(readlink -f "$0")
OWNER=$(stat -c %U "$SCRIPT")
OWNER_HOME=$(getent passwd "$OWNER" | cut -d: -f6)
[ -n "$OWNER_HOME" ] || { echo "$0: $OWNER의 home을 찾지 못했다" >&2; exit 1; }
# root profile의 값(PYTHONPATH, LD_*, CONDA_*, OMP_*, UPMEM_* 등)을 지우고 다시 시작한다. HOME은 저장소 소유자의
# home이다: conda 설정과 python user site가 사용자 계정 실행과 같아진다.
if [ "$CONFIG_RULES_CLEAN_ENV" != 1 ]; then
  exec env -i CONFIG_RULES_CLEAN_ENV=1 HOME="$OWNER_HOME" USER=root LOGNAME=root LANG=C.UTF-8 TERM="$TERM" \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin bash "$SCRIPT" "$@"
fi

usage() {
  echo "usage: $0 [--models M[,M...]] [--units N[,N...]] [--rules R[,R...]] [--repeat R] [--keep-packed]" >&2
  exit 1
}
models=llama3
units_list=2048,1024,512
rules=optimal,fastest,smallest
repeat=3
keep_packed=
while [ $# -gt 0 ]; do
  case $1 in
    --keep-packed) keep_packed=--keep-packed; shift; continue ;;
    --models) models=${2:?$1 needs a value} ;;
    --units) units_list=${2:?$1 needs a value} ;;
    --rules) rules=${2:?$1 needs a value} ;;
    --repeat) repeat=${2:?$1 needs a value} ;;
    *) usage ;;
  esac
  shift 2
done

source "$(dirname "$SCRIPT")/../env.sh"
# cmd.sh의 실행 환경과 같다. env.sh는 AIMX_PIM_SW가 없으면 끝에 빈 항목(현재 폴더)을 남기므로 경로를 직접 정한다.
export UPMEM_BACKEND=hw
export LD_LIBRARY_PATH=$HOME/.local/lib/upmem-override:/lib:/usr/lib
export LIBRARY_PATH=/lib
# torch CPU thread와 OpenMP pool 크기를 고정한다. autotuning 측정 프로세스도 같은 값을 쓴다.
export OMP_NUM_THREADS=8
export OMP_DYNAMIC=false
# 저장소 안에 root 소유 __pycache__를 만들지 않는다.
export PYTHONDONTWRITEBYTECODE=1
umask 022

[ "$(command -v python)" = "$CONDA_PREFIX/bin/python" ] || { echo "$0: python이 $CONDA_PREFIX에 없다" >&2; exit 1; }
for tool in gcc g++ pkg-config dpu-pkg-config dpu-upmem-dpurte-clang; do
  command -v $tool > /dev/null || { echo "$0: $tool을 찾지 못했다" >&2; exit 1; }
done
[ -d "$HOME/.local/lib/upmem-override" ] || { echo "$0: $HOME/.local/lib/upmem-override가 없다" >&2; exit 1; }

UPMEM=$ROOT/triton_shared/pim_backend/torch_backend/examples/upmem
RESULTS=$ROOT/results/upmem/config_rules${keep_packed:+_prepack}
SEQ=1024
# WRAM 중 Block Group buffer에 쓰는 bytes. 나머지는 tasklet stack과 metadata다 (UPMEM_Experiments.md §1).
LOCAL_CAPACITY_LIMIT_BYTES=46680
# config 선택에서 weight 업로드 한 번을 나눠 쓰는 prefill 실행 수 (residency_timeline 측정과 같다)
PREFILL_REPEATS=3
mkdir -p "$RESULTS"

# 중간에 멈춰도 끝난 측정을 모으고, root가 만든 파일을 저장소 소유자에게 돌려준다.
finish() {
  local status=$?
  set +e
  python "$ROOT/triton_shared/scripts/experiments/summarize_config_rules.py" "$RESULTS"
  chown -R "$OWNER:" "$RESULTS" "$TRITON_CACHE_DIR"
  exit $status
}
trap finish EXIT

for model in ${models//,/ }; do
  case $model in
    llama2) checkpoint=Llama-2-7b-hf ;;
    llama3) checkpoint=Meta-Llama-3-8B ;;
    qwen3) checkpoint=Qwen3-8B ;;
    *) echo "model must be llama2, llama3 or qwen3: $model" >&2; exit 1 ;;
  esac
  for units in ${units_list//,/ }; do
    base=$RESULTS/$model/d$units/s$SEQ
    mkdir -p "$base"
    for rule in ${rules//,/ }; do
      case $rule in
        optimal) options="" ;;
        fastest) options="--fastest-only" ;;
        smallest) options="--smallest-only" ;;
        load_inclusive) options="--load-inclusive-only" ;;
        fully) options="--fully-resident" ;;
        *) echo "rule must be optimal, fastest, smallest, load_inclusive or fully: $rule" >&2; exit 1 ;;
      esac
      out=$base/$rule
      mkdir -p "$out"
      echo "=== $model d$units $rule ($(date '+%m-%d %H:%M:%S'))"
      python "$UPMEM/run_upmem.py" llama --units "$units" --seq $SEQ --repeat $((repeat + 1)) \
        --prefill-repeats $PREFILL_REPEATS --variant all --even-groups $options $keep_packed \
        --checkpoint "$MODELS_DIR/$checkpoint" --prompt-file "$UPMEM/e2e/prompt.txt" \
        --local-capacity-limit-bytes $LOCAL_CAPACITY_LIMIT_BYTES \
        --cache "$base/autotune_cache.json" --report-dir "$out" 2>&1 | tee "$out/log.txt"
    done
  done
done
