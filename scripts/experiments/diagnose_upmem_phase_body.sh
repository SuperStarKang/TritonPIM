#!/bin/bash
# UPMEM DPU program 비교 (DPU와 sudo 불필요, 수 초): 같은 GEMM kernel을 튜닝 때의 단독 program과 모델 실행 때의
# phase program으로 각각 -O2 assembly로 만들고 MAC loop의 곱셈당 명령 수를 비교한다. 두 값이 같아야 한다.
# kernel은 $ROOT/dump(모델 run이 남긴 bundle)에서 config로 찾는다. 자세한 것은 diagnose_upmem_phase_body.py.
# 결과: $ROOT/results/upmem/residency_timeline/diagnose_after_fix/summary.csv 와 kernel마다 .c, .s, *_mac_block.s
#   (수정 전 결과는 $ROOT/results/upmem/residency_timeline/diagnose/ 에 그대로 둔다)
# triton_shared를 다시 빌드한 뒤 실행한다 (--upmem-to-model-device 출력이 바뀌었다).
# 예:
#   diagnose_upmem_phase_body.sh
set -eo pipefail
source "$(dirname "$0")/../env.sh"
command -v dpu-upmem-dpurte-clang > /dev/null || { echo "$0: dpu-upmem-dpurte-clang을 찾지 못했다" >&2; exit 1; }
# triton-shared-translate는 triton-shared-opt와 같은 빌드 폴더에 있다 (compiler._translate_path와 같다)
translate=${TRITON_SHARED_OPT_PATH//triton-shared-opt/triton-shared-translate}
python $ROOT/triton_shared/scripts/experiments/diagnose_upmem_phase_body.py \
  $translate $ROOT/dump $ROOT/results/upmem/residency_timeline/diagnose_after_fix
