"""UPMEM kernel artifacts: MRAM bindings of a model kernel and the DPU program of a phase.

The model host of a kernel exports its bindings (Kernel ABI operand table,
runtime.kernel_operands). Its DPU body (--upmem-to-model-device) reads the MRAM address
of every binding from the metadata header, so one program per phase holds the bodies of
all its kernels and is linked without addresses.
"""

import ctypes
import hashlib
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from triton.runtime.cache import get_cache_manager


MRAM_BASE = 0x08000000
WEIGHT = 1
INPUT = 2
OUTPUT = 3
# upmem_resident.h UPMEM_RESIDENT_KV: MRAM의 key/value cache 영역을 그대로 읽는 입력
KV = 4


@dataclass(frozen=True)
class Binding:
    """One MRAM binding of a model kernel: its per-DPU bytes and upmem_model role."""

    size: int
    role: int


class TransferStats(ctypes.Structure):
    # upmem_resident.h upmem_resident_stats. weight와 cache 전송은 PIMSession이 센다.
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "activation_bytes", "output_bytes", "metadata_bytes", "launches", "program_loads", "activation_hits")]


def _check_device_elf(data):
    if data[:7] != b"\x7fELF\x01\x01\x01":
        raise ValueError("resident UPMEM linking requires a little-endian ELF32 file")
    header = struct.unpack_from("<16sHHIIIIIHHHHHH", data)
    program_offset, section_offset = header[5], header[6]
    program_size, program_count = header[9], header[10]
    section_size, section_count = header[11], header[12]
    for index in range(program_count):
        program = struct.unpack_from("<IIIIIIII", data, program_offset + index * program_size)
        kind, _, virtual, physical, file_bytes, memory_bytes, _, _ = program
        if kind == 1 and (file_bytes or memory_bytes):
            for start in (virtual, physical):
                if start < MRAM_BASE + 64 * 1024 * 1024 and start + memory_bytes > MRAM_BASE:
                    raise ValueError("device ELF has a loadable MRAM segment that can overwrite resident data")
    sections = [struct.unpack_from("<IIIIIIIIII", data, section_offset + i * section_size)
                for i in range(section_count)]
    for section in sections:
        if (section[2] & 2 and section[5]
                and section[3] < MRAM_BASE + 64 * 1024 * 1024
                and section[3] + section[5] > MRAM_BASE):
            raise ValueError("device ELF retains an MRAM allocation outside the resident address plan")


def _build_phase_program(bodies, nr_tasklets, *, stats):
    """The DPU program of one phase. bodies[kind] is the --upmem-to-model-device source of the
    kernels whose metadata header carries kind; main runs that body. The WRAM buffers and the
    metadata of the bodies share one union each, so the program needs the largest body's WRAM."""
    kinds = range(len(bodies))
    lines = ["// phase program: main runs the body named by the metadata header (pim_kind)",
             "#include <stdint.h>", "#include <mram.h>", "#include <defs.h>", ""]
    for kind, body in enumerate(bodies):
        lines += [f"#define PIM_BODY(name) pim_body{kind}_##name", body, "#undef PIM_BODY", ""]
    lines += ["union pim_wram {", *[f"  struct pim_body{kind}_wram b{kind};" for kind in kinds], "};",
              "__dma_aligned union pim_wram pim_wram_arena;", "",
              "union pim_metadata {", *[f"  struct pim_body{kind}_metadata b{kind};" for kind in kinds], "};",
              "__host union pim_metadata _pim_metadata;",
              "__host uint32_t _pim_model_active = 1;", "",
              "int main() {",
              "  if (!_pim_model_active) return 0;",
              "  // 모든 body의 metadata는 같은 머리(pim_kind, pim_address)로 시작한다.",
              "  switch (_pim_metadata.b0.pim_kind) {",
              *[f"  case {kind}: return pim_body{kind}_run(&pim_wram_arena.b{kind}, &_pim_metadata.b{kind});"
                for kind in kinds],
              "  }",
              "  // 이 program에 없는 kind: DPU fault로 launch를 실패시킨다.",
              "  halt();",
              "}", ""]
    source = "\n".join(lines)
    cache = get_cache_manager(hashlib.sha256(f"{source}|{nr_tasklets}".encode()).hexdigest())
    path = cache.get_file("phase.elf")
    if path is not None:
        _check_device_elf(Path(path).read_bytes())
        return path
    with tempfile.TemporaryDirectory() as build_dir:
        source_path = Path(build_dir, "phase.c")
        binary = Path(build_dir, "phase.elf")
        source_path.write_text(source)
        subprocess.check_call(["dpu-upmem-dpurte-clang", "-O2", f"-DNR_TASKLETS={nr_tasklets}",
                               str(source_path), "-o", str(binary)])
        data = binary.read_bytes()
        _check_device_elf(data)
        stats["device_compiles"] += 1
        return cache.put(data, "phase.elf", binary=True)
