#!/bin/bash
# Silent-PIM 예측 점검 (FPGA 필요, 수 분): 끝난 run의 kernel class마다 같은 kernel을 compile_model처럼 따로 재고
# (compile, long, cpu_before, fresh_inputs 네 조건), 그 run의 모델 안 호출당 시간과 나란히 보여 준다.
# 자세한 것은 diagnose_silent_isolation.py.
#
#   diagnose_silent_isolation.sh <prefill|decode> <FPGA 개수> <run 폴더>
#
# run 폴더는 partition_wall_ms를 기록한 run이어야 하고, FPGA 개수는 그 run과 같아야 한다.
# 결과: <run 폴더>/isolation.csv, isolation_log.txt
# 예:
#   diagnose_silent_isolation.sh decode 2 ~/kangmlee/TritonPIM/results/decode/llama3/f2_keep_pwall/s1024
set -eo pipefail
[ $# = 3 ] || { echo "usage: $0 <prefill|decode> <FPGA 개수> <run 폴더>" >&2; exit 1; }
source "$(dirname "$0")/../env.sh"
# run_silent_*.sh와 같은 thread 수로 잰다
export OMP_NUM_THREADS=8
export OMP_DYNAMIC=false
export PYTHONFAULTHANDLER=1
python $ROOT/triton_shared/scripts/experiments/diagnose_silent_isolation.py "$1" "$2" "$3" 2>&1 \
  | tee "$3/isolation_log.txt"
