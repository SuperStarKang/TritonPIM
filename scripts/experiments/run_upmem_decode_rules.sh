#!/bin/bash
# UPMEM Llama 생성 요청(prefill 뒤 decode)을 decode config 선택 규칙 세 가지로 DPU 개수마다 재고 summary.csv로 모은다.
# prefill은 세 규칙 모두 기본 선택이고, decode만 규칙이 다르다 (benchmark_model_llama_generate.py --decode-rule).
#   optimal   기본 선택: decode class마다 시간과 bank 사용량을 함께 보고 상주와 group 교체 중 요청 시간이 짧은 쪽
#             (decode step 수 = 생성 token 수 - 1 기준)
#   fastest   decode class마다 측정한 config 중 실행 시간이 가장 짧은 것
#   smallest  decode class마다 측정한 config 중 weight bytes가 가장 작은 것
#   load_inclusive  decode class마다 측정한 config 중 실행 시간 + weight push 시간(E + U)이 가장 작은 것
# 교체할 때는 group마다 layer 수가 같다 (--even-groups). decode step은 처음 --run-steps개만 실행하고,
# step 시간은 첫 step(decode weight 업로드와 prefill cache 전송 포함)을 뺀 평균이다.
# 튜닝: DPU 개수마다 cache 하나를 세 규칙이 함께 쓴다. 처음 만들 때 같은 DPU 개수의 config_rules cache
# (run_upmem_config_rules.sh의 prefill 측정값)를 복사해 시작하므로 prefill은 다시 재지 않고, decode class는
# 그 cache에 없어 처음부터 잰다. 이미 있으면 이어서 쓴다(중단한 뒤 다시 실행할 때).
# root 계정으로 실행한다. sudo와 cmd.sh를 거치지 않고, root의 환경변수는 물려받지 않는다.
#
#   --models M[,M...]   llama2, llama3 (llama3)
#   --units N[,N...]    DPU 개수 (2048,1024,512)
#   --rules R[,R...]    optimal, fastest, smallest, load_inclusive (optimal,fastest,smallest)
#   --new-tokens T      생성 token 수 (128). config 선택의 decode 반복 수와 cache 크기도 이 값으로 정한다
#   --run-steps S       실제로 실행하는 decode step 수 (33)
#   --keep-packed       weight group을 한 번만 pack해 두고 다시 들어갈 때는 push만 한다. 결과와 cache는
#                       decode_rules_prepack/에 쓰고, 시작 cache는 config_rules_prepack/에서 복사한다
#
# 결과: $ROOT/results/upmem/decode_rules/ (--keep-packed면 decode_rules_prepack/)
#   summary.csv                                         모델 × DPU 개수 × 규칙마다 한 행
#   <model>/d<N>/s1024_n<T>/autotune_cache.json         그 DPU 개수의 튜닝 측정값 (세 규칙이 함께 씀)
#   <model>/d<N>/s1024_n<T>/<rule>/                     report.json, step_breakdown.csv, gemm.csv, log.txt
# 예:
#   bash run_upmem_decode_rules.sh
#   bash run_upmem_decode_rules.sh --units 512 --rules optimal
set -eo pipefail
[ "$(id -u)" = 0 ] || { echo "$0: root 계정으로 실행한다" >&2; exit 1; }
SCRIPT=$(readlink -f "$0")
OWNER=$(stat -c %U "$SCRIPT")
OWNER_HOME=$(getent passwd "$OWNER" | cut -d: -f6)
[ -n "$OWNER_HOME" ] || { echo "$0: $OWNER의 home을 찾지 못했다" >&2; exit 1; }
# root profile의 값(PYTHONPATH, LD_*, CONDA_*, OMP_*, UPMEM_* 등)을 지우고 다시 시작한다. HOME은 저장소 소유자의
# home이다: conda 설정과 python user site가 사용자 계정 실행과 같아진다.
if [ "$DECODE_RULES_CLEAN_ENV" != 1 ]; then
  exec env -i DECODE_RULES_CLEAN_ENV=1 HOME="$OWNER_HOME" USER=root LOGNAME=root LANG=C.UTF-8 TERM="$TERM" \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin bash "$SCRIPT" "$@"
fi

usage() {
  echo "usage: $0 [--models M[,M...]] [--units N[,N...]] [--rules R[,R...]] [--new-tokens T] [--run-steps S] [--keep-packed]" >&2
  exit 1
}
models=llama3
units_list=2048,1024,512
rules=optimal,fastest,smallest
new_tokens=128
run_steps=33
keep_packed=
while [ $# -gt 0 ]; do
  case $1 in
    --keep-packed) keep_packed=--keep-packed; shift; continue ;;
    --models) models=${2:?$1 needs a value} ;;
    --units) units_list=${2:?$1 needs a value} ;;
    --rules) rules=${2:?$1 needs a value} ;;
    --new-tokens) new_tokens=${2:?$1 needs a value} ;;
    --run-steps) run_steps=${2:?$1 needs a value} ;;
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
RESULTS=$ROOT/results/upmem/decode_rules${keep_packed:+_prepack}
PROMPT_TOKENS=1024
# WRAM 중 Block Group buffer에 쓰는 bytes. 나머지는 tasklet stack과 metadata다 (UPMEM_Experiments.md §1).
LOCAL_CAPACITY_LIMIT_BYTES=46680
mkdir -p "$RESULTS"

# 중간에 멈춰도 끝난 측정을 모으고, root가 만든 파일을 저장소 소유자에게 돌려준다.
finish() {
  local status=$?
  set +e
  python "$ROOT/triton_shared/scripts/experiments/summarize_decode_rules.py" "$RESULTS"
  chown -R "$OWNER:" "$RESULTS" "$TRITON_CACHE_DIR"
  exit $status
}
trap finish EXIT

for model in ${models//,/ }; do
  case $model in
    llama2) checkpoint=Llama-2-7b-hf ;;
    llama3) checkpoint=Meta-Llama-3-8B ;;
    *) echo "model must be llama2 or llama3: $model" >&2; exit 1 ;;
  esac
  for units in ${units_list//,/ }; do
    base=$RESULTS/$model/d$units/s${PROMPT_TOKENS}_n$new_tokens
    mkdir -p "$base"
    # prefill 측정값은 같은 DPU 개수의 config_rules cache에서 가져온다 (decode class는 그 cache에 없다)
    if [ ! -f "$base/autotune_cache.json" ]; then
      source_cache=$ROOT/results/upmem/config_rules${keep_packed:+_prepack}/$model/d$units/s$PROMPT_TOKENS/autotune_cache.json
      [ -f "$source_cache" ] || { echo "$0: $source_cache가 없다 (run_upmem_config_rules.sh를 먼저 실행)" >&2; exit 1; }
      cp "$source_cache" "$base/autotune_cache.json"
    fi
    for rule in ${rules//,/ }; do
      case $rule in
        optimal|fastest|smallest|load_inclusive) ;;
        *) echo "rule must be optimal, fastest, smallest or load_inclusive: $rule" >&2; exit 1 ;;
      esac
      out=$base/$rule
      mkdir -p "$out"
      echo "=== $model d$units decode $rule ($(date '+%m-%d %H:%M:%S'))"
      python "$UPMEM/e2e/benchmark_model_llama_generate.py" \
        --checkpoint "$MODELS_DIR/$checkpoint" --prompt-file "$UPMEM/e2e/prompt.txt" --report-dir "$out" \
        --units "$units" --prompt-tokens $PROMPT_TOKENS --max-new-tokens "$new_tokens" --run-steps "$run_steps" \
        --variant all --even-groups --decode-rule "$rule" $keep_packed \
        --local-capacity-limit-bytes $LOCAL_CAPACITY_LIMIT_BYTES \
        --cache "$base/autotune_cache.json" 2>&1 | tee "$out/log.txt"
    done
  done
done
