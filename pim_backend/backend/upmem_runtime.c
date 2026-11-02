#include "upmem_runtime.h"

#include <dpu_management.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static int g_have = 0;
static uint32_t g_num_units = 0;
static struct dpu_set_t g_set;
static char g_loaded[1024];  // 현재 적재된 binary 경로 (reload 필요 판단용)
static int g_atexit_done = 0;
static int g_session_open = 0;

void upmem_bind_devices(struct dpu_set_t set, uint32_t num_axes,
                        const uint32_t *partitions,
                        const uint32_t *device_mapping,
                        uint32_t *logical_for_dpu) {
    uint32_t units = 1, allocated;
    for (uint32_t d = 0; d < num_axes; ++d)
        units *= partitions[d];
    DPU_ASSERT(dpu_get_nr_dpus(set, &allocated));
    if (allocated != units) {
        fprintf(stderr, "UPMEM assignment: expected %u DPUs, got %u\n", units, allocated);
        abort();
    }
    upmem_bind_instances(set, num_axes, partitions, device_mapping, 1, logical_for_dpu);
}

void upmem_bind_instances(struct dpu_set_t set, uint32_t num_axes,
                          const uint32_t *partitions,
                          const uint32_t *device_mapping, uint32_t instances,
                          uint32_t *logical_for_dpu) {
    uint32_t units = 1, group_size = 1, allocated;
    for (uint32_t d = 0; d < num_axes; ++d) {
        units *= partitions[d];
        group_size *= device_mapping[d];
    }
    DPU_ASSERT(dpu_get_nr_dpus(set, &allocated));
    if ((uint64_t)instances * units > allocated) {
        fprintf(stderr, "UPMEM assignment exceeds the allocated DPU set\n");
        abort();
    }

    struct dpu_set_t rank, dpu;
    uint32_t ordinal = 0, index;
    // 완전한 member부터 배정해 비활성 DPU가 다른 묶음의 정렬을 밀지 않게 한다.
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t rank_base = 0;
        DPU_RANK_FOREACH(set, rank) {
            uint32_t physical[64];
            for (uint32_t slot = 0; slot < 64; ++slot)
                physical[slot] = UINT32_MAX;
            uint32_t active = 0;
            DPU_FOREACH(rank, dpu, index) {
                uint32_t member = dpu_get_member_id(dpu.dpu);
                uint32_t ci = dpu_get_slice_id(dpu.dpu);
                if (member >= 8 || ci >= 8 || physical[member * 8 + ci] != UINT32_MAX) {
                    fprintf(stderr, "UPMEM assignment: invalid rank/member/CI topology\n");
                    abort();
                }
                physical[member * 8 + ci] = rank_base + index;
                ++active;
            }
            for (uint32_t member = 0; member < 8; ++member) {
                uint32_t recipients = 0;
                for (uint32_t ci = 0; ci < 8; ++ci)
                    recipients += physical[member * 8 + ci] != UINT32_MAX;
                if ((recipients == 8) != (pass == 0))
                    continue;
                for (uint32_t ci = 0; ci < 8; ++ci) {
                    if (physical[member * 8 + ci] == UINT32_MAX)
                        continue;
                    if (ordinal >= instances * units) {
                        logical_for_dpu[physical[member * 8 + ci]] = UINT32_MAX;
                        ++ordinal;
                        continue;
                    }
                    uint32_t outer = (ordinal % units) / group_size;
                    uint32_t inner = (ordinal % units) % group_size;
                    uint32_t logical = 0, stride = 1;
                    for (uint32_t d = num_axes; d-- > 0;) {
                        uint32_t blocks = partitions[d] / device_mapping[d];
                        uint32_t coordinate = (outer % blocks) * device_mapping[d] +
                                              inner % device_mapping[d];
                        logical += coordinate * stride;
                        stride *= partitions[d];
                        outer /= blocks;
                        inner /= device_mapping[d];
                    }
                    logical_for_dpu[physical[member * 8 + ci]] =
                        (ordinal / units) * units + logical;
                    ++ordinal;
                }
            }
            rank_base += active;
        }
    }
    if (ordinal != allocated) {
        fprintf(stderr, "UPMEM assignment: physical enumeration size mismatch\n");
        abort();
    }
}

static void upmem_free_set(void) {
    if (g_have) {
        DPU_ASSERT(dpu_free(g_set));
        g_have = 0;
        g_num_units = 0;
        g_loaded[0] = '\0';
    }
}

struct dpu_set_t upmem_runtime_reserve(uint32_t num_units) {
    if (g_session_open && (!g_have || g_num_units != num_units)) {
        fprintf(stderr, "UPMEM session cannot replace its allocated device set\n");
        abort();
    }
    if (!g_atexit_done) {
        atexit(upmem_free_set);
        g_atexit_done = 1;
    }

    if (g_have && g_num_units == num_units) {
        return g_set;
    }

    // 처음이거나 num_units이 다르면 기존 set을 비우고 새로 예약+적재.
    upmem_free_set();
    // layer group의 weight는 DPU마다 여러 host block을 MRAM 연속 영역으로 보낸다(dpu_push_sg_xfer).
    DPU_ASSERT(dpu_alloc(num_units, "sgXferEnable=true,sgXferMaxBlocksPerDpu=1024", &g_set));
    DPU_ASSERT(dpu_get_nr_dpus(g_set, &g_num_units));
    g_loaded[0] = '\0';
    g_have = 1;
    return g_set;
}

// ── Device ABI (pim_device.h) ──────────────────────────────────────────────────
// unit은 SDK 열거 순서의 DPU 번호다 (DPU_FOREACH index, upmem_model의 physical 번호와 같다).

// symbol 주소 공간의 MRAM 시작 (upmem_artifact.MRAM_BASE)
#define UPMEM_MRAM_BASE 0x08000000ull
#define UPMEM_MRAM_BYTES (64ull << 20)
// dpu_alloc의 sgXferMaxBlocksPerDpu. SG 전송 하나에 DPU마다 담을 수 있는 block 수다.
#define UPMEM_SG_MAX_BLOCKS 1024

uint32_t pim_device_open(uint32_t first, uint32_t units) {
    // DPU 집합은 번호를 골라 잡지 않으므로 첫 unit은 0이다.
    if (first != 0 || !units || g_session_open || g_have) {
        fprintf(stderr, "UPMEM device open requires first unit 0, units > 0 and an unallocated runtime\n");
        abort();
    }
    upmem_runtime_reserve(units);
    g_session_open = 1;
    return g_num_units;
}

void pim_device_close(void) {
    if (!g_session_open || !g_have) {
        fprintf(stderr, "UPMEM device close requires an open device\n");
        abort();
    }
    upmem_free_set();
    g_session_open = 0;
}

struct upmem_region {
    uint32_t unit;
    uint64_t start, bytes;
};

void *pim_device_region_create(uint32_t unit, uint64_t start, uint64_t bytes, uint64_t alignment,
                               uint64_t *va, uint64_t *pa, void **host) {
    // 모든 DPU의 MRAM이 같은 symbol 주소 공간이므로 region은 table 구간 그대로이고 할당하지 않는다.
    if (!g_session_open || unit >= g_num_units || !bytes || !alignment || start % alignment
            || start + bytes > UPMEM_MRAM_BYTES) {
        fprintf(stderr, "UPMEM region [%llu, +%llu) on unit %u is outside the MRAM of an open device\n",
                (unsigned long long)start, (unsigned long long)bytes, unit);
        abort();
    }
    struct upmem_region *region = malloc(sizeof(*region));
    if (region == NULL) {
        fprintf(stderr, "UPMEM region allocation failed\n");
        abort();
    }
    region->unit = unit;
    region->start = start;
    region->bytes = bytes;
    *va = UPMEM_MRAM_BASE + start;
    *pa = UPMEM_MRAM_BASE + start;
    *host = NULL;
    return region;
}

void pim_device_region_destroy(void *region) {
    free(region);
}

void *pim_device_image_create(uint64_t bytes) {
    void *image = bytes ? mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                               -1, 0) : MAP_FAILED;
    if (image == MAP_FAILED) {
        fprintf(stderr, "UPMEM host image of %llu bytes failed\n", (unsigned long long)bytes);
        abort();
    }
    return image;
}

void pim_device_image_destroy(void *image, uint64_t bytes) {
    munmap(image, bytes);
}

// SG 전송 하나의 block 표: DPU dpu의 block번째 block은 rows[block]의 그 DPU host 주소다.
struct upmem_push_blocks {
    const struct pim_device_row *rows;
    uint32_t count;
    uint8_t *zeros;
};

static bool upmem_push_block(struct sg_block_info *out, uint32_t dpu, uint32_t block, void *args) {
    const struct upmem_push_blocks *blocks = args;
    if (block >= blocks->count)
        return false;
    const struct pim_device_row *row = &blocks->rows[block];
    uint8_t *host = row->hosts[dpu];
    // 이 항목을 쓰지 않는 DPU에도 같은 구간을 보내야 집합 전체를 한 번에 민다. 그 자리는 0이다.
    out->addr = host ? host + row->start : blocks->zeros;
    out->length = (uint32_t)row->bytes;
    return true;
}

uint64_t pim_device_push(const struct pim_device_row *rows, size_t count) {
    if (!g_session_open) {
        fprintf(stderr, "UPMEM push requires an open device\n");
        abort();
    }
    uint64_t sent = 0;
    size_t first = 0;
    while (first < count) {
        // MRAM에서 이어지는 행들을 SG 전송 하나로 보낸다 (DPU마다 block 상한까지).
        uint64_t base = rows[first].offset + rows[first].start;
        uint64_t bytes = 0, largest = 0;
        size_t last = first;
        while (last < count && last - first < UPMEM_SG_MAX_BLOCKS
               && rows[last].offset + rows[last].start == base + bytes) {
            if (!rows[last].bytes || rows[last].bytes > UINT32_MAX || rows[last].hosts == NULL) {
                fprintf(stderr, "UPMEM push row %zu needs 1 .. 2^32 - 1 bytes and a host column\n", last);
                abort();
            }
            bytes += rows[last].bytes;
            if (rows[last].bytes > largest)
                largest = rows[last].bytes;
            ++last;
        }
        if (base + bytes > UPMEM_MRAM_BYTES) {
            fprintf(stderr, "UPMEM push [%llu, +%llu) exceeds the MRAM\n",
                    (unsigned long long)base, (unsigned long long)bytes);
            abort();
        }
        uint8_t *zeros = calloc(1, largest);
        if (zeros == NULL) {
            fprintf(stderr, "UPMEM push zero block allocation failed\n");
            abort();
        }
        struct upmem_push_blocks blocks = {rows + first, (uint32_t)(last - first), zeros};
        get_block_t get = {upmem_push_block, &blocks, sizeof(blocks)};
        struct dpu_symbol_t symbol = {(uint32_t)(UPMEM_MRAM_BASE + base), (uint32_t)bytes};
        DPU_ASSERT(dpu_push_sg_xfer_symbol(g_set, DPU_XFER_TO_DPU, symbol, 0, bytes, &get,
                                           DPU_SG_XFER_DEFAULT));
        free(zeros);
        sent += (uint64_t)g_num_units * bytes;
        first = last;
    }
    return sent;
}

uint32_t upmem_session_num_units(void) {
    return g_num_units;
}

struct dpu_set_t upmem_session_devices(void) {
    return g_set;
}

int upmem_runtime_load(const char *binary_path) {
    if (strlen(binary_path) >= sizeof(g_loaded)) {
        fprintf(stderr, "UPMEM binary path exceeds runtime capacity\n");
        abort();
    }
    if (strcmp(g_loaded, binary_path) == 0)
        return 0;
    DPU_ASSERT(dpu_load(g_set, binary_path, NULL));
    strcpy(g_loaded, binary_path);
    return 1;
}

struct dpu_set_t upmem_acquire(uint32_t num_units, const char *binary_path) {
    if (g_session_open) {
        fprintf(stderr, "UPMEM session execution requires a bound resident layer\n");
        abort();
    }
    struct dpu_set_t set = upmem_runtime_reserve(num_units);
    upmem_runtime_load(binary_path);
    return set;
}
