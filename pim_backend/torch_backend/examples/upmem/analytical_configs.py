"""Kernel class configs of the Llama-2-7B and Llama-3-8B INT8 prefill (1024 tokens) and decode
(cache of 1024 + 128 positions) on 2048 DPUs, derived without measurement
(--config-source analytical of run_upmem.py and e2e/benchmark_model_llama_generate.py).
Keyed by KernelKey.label(); a shape both models share has one entry.

compute   every config fills the 2048 DPUs in one M/N/K round (a head instance takes
          2048 / instances DPUs, so all heads run in one batch round) with no padding: each
          DPU's extent is a multiple of the Block Group. The Block Group K is the largest
          of 16·2^i <= 64 (the matmul/matvec leaf unrolls K <= 64) that divides the DPU's K;
          its M rows split evenly over the 16 tasklets, and its M x N takes the most of the
          46,680 B WRAM (A + B + 4·C bytes).
capacity  all 32 layers of a phase stay resident: 32 x weight bytes per DPU + the largest
          input + the largest output <= 62,914,560 B (decode: minus the key/value cache).
          Per call the host sends p_n·M·K activation bytes (+ p_m·K·N for an activation B),
          reads p_k·M·N·4 and adds (p_k - 1)·M·N·4; weight bytes per DPU are K·N·p_m / 2048.
          Prefill p_m spends the MRAM left over on weight copies that cut the activation
          copies p_n, and p_k balances p_n against partial outputs. A decode GEMV (M = output
          features, no n axis) cannot copy weights: p_m·p_k = 2048 and p_k minimizes
          p_m·K + (2·p_k - 1)·4·M.
"""

from torch_backend._autotuner import PIMConfig


# PIMConfig(Block m, n, k, Group m, n, k, Tile m, n, k, P m, n, k)
ANALYTICAL_CONFIGS = {
    # ---- prefill, 두 모델 공통 ----
    # o (q/k/v member도 같은 class): DPU당 (64, 128, 1024), WRAM 45,056 B, weight 131,072 B
    "weight aten._int_mm.default (1024, 4096, 4096) x1 int8": PIMConfig(8, 16, 16, 8, 8, 4, 1, 1, 16, 16, 32, 4),
    # QK head 32개: head마다 DPU 64개, DPU당 (128, 128, 128), WRAM 45,056 B
    "activation aten._int_mm.default (1024, 1024, 128) x32 int8": PIMConfig(8, 16, 16, 16, 4, 4, 1, 2, 2, 8, 8, 1),
    # PV head 32개: head마다 DPU 64개, DPU당 (64, 64, 512), WRAM 24,576 B
    "activation aten._int_mm.default (1024, 128, 1024) x32 int8": PIMConfig(8, 16, 16, 8, 4, 4, 1, 1, 8, 16, 2, 2),

    # ---- prefill, Llama-2 (32 x slot 1,949,696 B + scratch 221,184 B = 62,611,456 B) ----
    # q/k/v 묶음: DPU당 (64, 192, 2048), WRAM 24,576 B, weight 393,216 B
    "weight aten._int_mm.default (1024, 12288, 4096) x1 int8": PIMConfig(8, 16, 16, 8, 4, 4, 1, 3, 32, 16, 64, 2),
    # gate/up 묶음: DPU당 (64, 352, 2048), N 352 = 32·11이라 Group n은 32, WRAM 14,336 B, weight 720,896 B
    "weight aten._int_mm.default (1024, 22528, 4096) x1 int8": PIMConfig(8, 16, 16, 8, 2, 4, 1, 11, 32, 16, 64, 2),
    # gate/up member: DPU당 (64, 176, 2048), N 176 = 16·11이라 Group n은 16, WRAM 9,216 B, weight 360,448 B
    "weight aten._int_mm.default (1024, 11264, 4096) x1 int8": PIMConfig(8, 16, 16, 8, 1, 4, 1, 11, 32, 16, 64, 2),
    # down: DPU당 (32, 256, 2752), K 2752 = 64·43, WRAM 26,624 B, weight 704,512 B
    "weight aten._int_mm.default (1024, 4096, 11008) x1 int8": PIMConfig(8, 16, 16, 4, 8, 4, 1, 2, 43, 32, 16, 4),

    # ---- prefill, Llama-3 (32 x slot 1,900,544 B + scratch 245,760 B = 61,063,168 B) ----
    # q/k/v 묶음: DPU당 (32, 192, 2048), WRAM 14,336 B, weight 393,216 B
    "weight aten._int_mm.default (1024, 6144, 4096) x1 int8": PIMConfig(8, 16, 16, 4, 4, 4, 1, 3, 32, 32, 32, 2),
    # k/v member: DPU당 (32, 64, 1024), WRAM 14,336 B, weight 65,536 B
    "weight aten._int_mm.default (1024, 1024, 4096) x1 int8": PIMConfig(8, 16, 16, 4, 4, 4, 1, 1, 16, 32, 16, 4),
    # QK, KV head 하나를 읽는 query head 4개를 M으로 쌓은 8개: head마다 DPU 256개, DPU당 (128, 128, 128)
    "activation aten._int_mm.default (4096, 1024, 128) x8 int8": PIMConfig(8, 16, 16, 16, 4, 4, 1, 2, 2, 32, 8, 1),
    # PV, 같은 방식으로 쌓은 8개: head마다 DPU 256개, DPU당 (64, 64, 512)
    "activation aten._int_mm.default (4096, 128, 1024) x8 int8": PIMConfig(8, 16, 16, 8, 4, 4, 1, 1, 8, 64, 2, 2),
    # gate/up 묶음: DPU당 (64, 448, 2048), N 448 = 64·7, WRAM 24,576 B, weight 917,504 B
    "weight aten._int_mm.default (1024, 28672, 4096) x1 int8": PIMConfig(8, 16, 16, 8, 4, 4, 1, 7, 32, 16, 64, 2),
    # gate/up member: DPU당 (64, 224, 2048), N 224 = 32·7, WRAM 14,336 B, weight 458,752 B
    "weight aten._int_mm.default (1024, 14336, 4096) x1 int8": PIMConfig(8, 16, 16, 8, 2, 4, 1, 7, 32, 16, 64, 2),
    # down: DPU당 (64, 256, 1792), WRAM 45,056 B, weight 458,752 B
    "weight aten._int_mm.default (1024, 4096, 14336) x1 int8": PIMConfig(8, 16, 16, 8, 8, 4, 1, 2, 28, 16, 16, 8),

    # ---- decode GEMV (M = 출력 feature, K), 두 모델 공통 ----
    # o (q member도 같은 class): DPU당 (32, 256)
    "weight aten._int_mm.default (1, 4096, 4096) x1 int8": PIMConfig(8, 1, 16, 4, 1, 4, 1, 1, 4, 128, 1, 16),
    # key cache x query, head마다 DPU 64개: DPU당 (144 위치, 16), 위치 1152 = 16·72라 p_m <= 8
    "kv aten._int_mm.default (1, 1152, 128) x32 int8": PIMConfig(8, 1, 16, 2, 1, 1, 9, 1, 1, 8, 1, 8),
    # value cache x 확률, head마다 DPU 64개: DPU당 (16, 144 위치)
    "kv aten._int_mm.default (1, 128, 1152) x32 int8": PIMConfig(8, 1, 16, 2, 1, 1, 1, 1, 9, 8, 1, 8),

    # ---- decode GEMV, Llama-2 ----
    # q/k/v 묶음: DPU당 (48, 512), M 12288이라 p_m <= 256
    "weight aten._int_mm.default (1, 12288, 4096) x1 int8": PIMConfig(8, 1, 16, 2, 1, 4, 3, 1, 8, 256, 1, 8),
    # gate/up 묶음: DPU당 (176, 256), M 22528 = 16·1408이라 p_m <= 128
    "weight aten._int_mm.default (1, 22528, 4096) x1 int8": PIMConfig(8, 1, 16, 2, 1, 4, 11, 1, 4, 128, 1, 16),
    # gate/up member: DPU당 (176, 128)
    "weight aten._int_mm.default (1, 11264, 4096) x1 int8": PIMConfig(8, 1, 16, 2, 1, 4, 11, 1, 2, 64, 1, 32),
    # down: DPU당 (32, 688), K 688 = 16·43이라 Group k는 16
    "weight aten._int_mm.default (1, 4096, 11008) x1 int8": PIMConfig(8, 1, 16, 4, 1, 1, 1, 1, 43, 128, 1, 16),

    # ---- decode GEMV, Llama-3 ----
    # q/k/v 묶음: DPU당 (48, 256)
    "weight aten._int_mm.default (1, 6144, 4096) x1 int8": PIMConfig(8, 1, 16, 2, 1, 4, 3, 1, 4, 128, 1, 16),
    # k/v member: DPU당 (16, 128)
    "weight aten._int_mm.default (1, 1024, 4096) x1 int8": PIMConfig(8, 1, 16, 2, 1, 4, 1, 1, 2, 64, 1, 32),
    # gate/up 묶음: DPU당 (112, 512)
    "weight aten._int_mm.default (1, 28672, 4096) x1 int8": PIMConfig(8, 1, 16, 2, 1, 4, 7, 1, 8, 256, 1, 8),
    # gate/up member: DPU당 (112, 256)
    "weight aten._int_mm.default (1, 14336, 4096) x1 int8": PIMConfig(8, 1, 16, 2, 1, 4, 7, 1, 4, 128, 1, 16),
    # down: DPU당 (64, 448)
    "weight aten._int_mm.default (1, 4096, 14336) x1 int8": PIMConfig(8, 1, 16, 8, 1, 4, 1, 1, 7, 64, 1, 32),
}
