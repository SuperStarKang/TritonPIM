"""UPMEM DPU program 비교: 같은 GEMM kernel을 두 가지 program으로 만들어 -O2 assembly를 비교한다.

  device   튜닝 때 쓰는 단독 program (--upmem-to-device). WRAM buffer가 서로 다른 전역 배열이다.
  phase    모델 실행 때 쓰는 phase program에 body 하나만 넣은 것 (--upmem-to-model-device).

11-10 수정 전: phase body가 WRAM buffer를 struct 포인터 하나(pim_wram->)로 읽고 써서, MAC loop의 곱셈당 명령이
device의 1.06~1.71배였다 (results/upmem/residency_timeline/diagnose/summary.csv). restrict 매개변수는 효과가 없었고,
buffer마다 전역 이름을 두는 방식은 device와 같았다. 수정 후 phase body는 그 방식이므로 두 program이 같아야 한다.

DPU도 sudo도 쓰지 않는다. kernel은 모델 run이 dump에 남긴 bundle(.pimobj의 target_ir)에서 config로 찾는다.
곱셈 명령이 가장 많은 basic block(MAC loop)에서 명령 수, 메모리 읽기 수, 곱셈 수를 세어 summary.csv에 쓴다.
곱셈 하나당 명령 수가 실행 시간에 비례한다.

usage: diagnose_upmem_phase_body.py <triton-shared-translate> <dump 폴더> <결과 폴더>
"""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

TRANSLATE = sys.argv[1]
DUMP = Path(sys.argv[2])
OUT = Path(sys.argv[3])
# 이름: (group, tile, parallel), 11-10 수정 전 측정에서 모델 실행 DPU kernel 시간 / 튜닝 DPU kernel 시간
KERNELS = {
    "resident_O": (("4,4,1", "4,2,32", "8,32,8"), 1.88),
    "resident_gate_up": (("4,1,2", "2,56,32", "16,32,4"), 1.56),
    "fastest_down": (("4,4,4", "1,4,56", "32,16,4"), 1.52),
    "fastest_gate_up": (("2,8,2", "1,14,64", "64,16,2"), 1.11),
}


def find_bundle(group, tile, parallel):
    """config가 같은 bundle 중 가장 최근 것."""
    matches = []
    for path in DUMP.glob("*/*.pimobj"):
        # 컴파일이 끝나지 않은 폴더(10-27 등)에는 config를 적은 .json이 없어 고를 수 없다
        if not path.with_suffix(".json").exists():
            continue
        options = json.loads(path.with_suffix(".json").read_text())
        if (",".join(str(options[key]) for key in ("group_m", "group_n", "group_k")) == group
                and ",".join(str(options[key]) for key in ("tile_m", "tile_n", "tile_k")) == tile
                and ",".join(str(options[key]) for key in ("p_m", "p_n", "p_k")) == parallel):
            matches.append(path)
    newest = max(matches, key=lambda path: path.stat().st_mtime)
    return newest, json.loads(newest.read_text())


def translate(target_ir_path, option):
    return subprocess.run([TRANSLATE, option, str(target_ir_path)], check=True, capture_output=True,
                          text=True).stdout


def phase_source(body):
    """upmem_artifact._build_phase_program이 만드는 source와 같다 (body 하나, kind 0).
    offset 확인(_Static_assert)과 link 옵션(--defsym)은 -S에 필요 없어 뺐다."""
    return "\n".join([
        "// phase program: main runs the body named by the metadata header (pim_kind)",
        "#include <stdint.h>", "#include <mram.h>", "#include <defs.h>", "",
        "#define PIM_BODY(name) pim_body0_##name", body, "#undef PIM_BODY", "",
        "union pim_wram {", "  struct pim_body0_wram b0;", "};",
        "__dma_aligned union pim_wram pim_wram_arena;", "",
        "union pim_metadata {", "  struct pim_body0_metadata b0;", "};",
        "__host union pim_metadata _pim_metadata;",
        "__host uint32_t _pim_model_active = 1;", "",
        "int main() {",
        "  if (!_pim_model_active) return 0;",
        "  switch (_pim_metadata.b0.pim_kind) {",
        "  case 0: return pim_body0_run(&_pim_metadata.b0);",
        "  }",
        "  halt();",
        "}", ""])


def mac_block(assembly):
    """곱셈 명령이 가장 많은 basic block의 줄들. block은 함수 이름과 .LBB label에서만 나눈다
    (debug 정보의 .Ltmp label은 block 경계가 아니다)."""
    blocks = [[]]
    for line in assembly.splitlines():
        if re.match(r"^(\.LBB\d+_\d+|[A-Za-z_]\w*):", line):
            blocks.append([])
        blocks[-1].append(line)
    return max(blocks, key=lambda block: sum(mnemonic.startswith("mul") for mnemonic in mnemonics(block)))


def mnemonics(block):
    return [line.split()[0].rstrip(",") for line in block
            if line.strip() and line.startswith(("\t", " ")) and not line.strip().startswith((".", "//", "#", ";"))]


rows = []
for name, ((group, tile, parallel), measured_ratio) in KERNELS.items():
    bundle_path, bundle = find_bundle(group, tile, parallel)
    directory = OUT / name
    directory.mkdir(parents=True, exist_ok=True)
    target_ir_path = directory / "target_ir.mlir"
    target_ir_path.write_text(bundle["target_ir"])
    sources = {
        "device": translate(target_ir_path, "--upmem-to-device"),
        "phase": phase_source(translate(target_ir_path, "--upmem-to-model-device")),
    }
    for variant, source in sources.items():
        (directory / f"{variant}.c").write_text(source)
        subprocess.run(["dpu-upmem-dpurte-clang", "-O2", f"-DNR_TASKLETS={bundle['nr_tasklets']}", "-S",
                        str(directory / f"{variant}.c"), "-o", str(directory / f"{variant}.s")], check=True)
        block = mac_block((directory / f"{variant}.s").read_text())
        (directory / f"{variant}_mac_block.s").write_text("\n".join(block) + "\n")
        names = mnemonics(block)
        loads = sum(mnemonic.startswith(("lbs", "lbu", "lhs", "lhu", "lw", "ld")) and not mnemonic.startswith("ldma")
                    for mnemonic in names)
        multiplies = sum(mnemonic.startswith("mul") for mnemonic in names)
        rows.append({"kernel": name, "group": group, "tile": tile, "parallel": parallel,
                     "measured_model_over_tuning_before_fix": measured_ratio, "variant": variant,
                     "mac_block_instructions": len(names), "loads": loads, "multiplies": multiplies,
                     "instructions_per_multiply": f"{len(names) / multiplies:.2f}",
                     "loads_per_multiply": f"{loads / multiplies:.2f}", "bundle": bundle_path.parent.name})

with open(OUT / "summary.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"{'kernel':<18}{'ratio':>7}  {'variant':<10}{'instructions':>13}{'loads':>7}{'multiplies':>12}"
      f"{'instr/mul':>11}{'loads/mul':>11}")
for row in rows:
    print(f"{row['kernel']:<18}{row['measured_model_over_tuning_before_fix']:>7}  {row['variant']:<10}"
          f"{row['mac_block_instructions']:>13}{row['loads']:>7}{row['multiplies']:>12}"
          f"{row['instructions_per_multiply']:>11}{row['loads_per_multiply']:>11}")
print(f"wrote {OUT}/summary.csv and <kernel>/{{device,phase}}.{{c,s}}, *_mac_block.s")
