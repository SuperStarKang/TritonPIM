#ifndef UPMEM_RESIDENT_H
#define UPMEM_RESIDENT_H

#include <stdint.h>

enum upmem_resident_role {
    UPMEM_RESIDENT_WEIGHT = 1,
    UPMEM_RESIDENT_INPUT = 2,
    UPMEM_RESIDENT_OUTPUT = 3,
    // 매 호출 보내지 않고 MRAM의 key/value cache 영역을 그대로 읽는 입력 (model path)
    UPMEM_RESIDENT_KV = 4
};

struct upmem_resident_stats {
    uint64_t weight_bytes;
    uint64_t activation_bytes;
    uint64_t output_bytes;
    uint64_t metadata_bytes;
    uint64_t launches;
    uint64_t program_loads;
    uint64_t activation_hits;  // Retained in the stats ABI; always zero.
    uint64_t kv_bytes;         // key/value cache writes (model path)
};

#endif
