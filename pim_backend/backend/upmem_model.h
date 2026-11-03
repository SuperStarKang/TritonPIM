#ifndef UPMEM_MODEL_H
#define UPMEM_MODEL_H

#include "upmem_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

// upmem_model_arguments의 upload_weights 값. PACK은 weight를 pool에 배치만 하고 보내지 않는다.
// KV_WRITE는 key/value cache operand의 위치 범위만 job마다 host 사본(upmem_model_kv_write)에 쓴다.
// 둘 다 DPU에 접근하지 않는다.
#define UPMEM_MODEL_PACK 2
#define UPMEM_MODEL_KV_WRITE 3
// symbol 주소 공간의 MRAM 시작 (upmem_artifact.MRAM_BASE). addresses는 이 기준의 주소이고, DPU 코드의
// MRAM 포인터는 MRAM 안 offset이다 (linker가 MRAM symbol 참조를 이 값을 뺀 값으로 고친다).
#define UPMEM_MODEL_MRAM_BASE 0x08000000u

struct upmem_model_kernel {
    // phase program에서 이 kernel의 body 번호. 생성 host가 addresses와 함께 metadata 머리에 쓴다.
    uint32_t kind;
    struct dpu_set_t set;
    struct dpu_set_t *dpus;
    uint32_t units;
    uint32_t logical_units;
    uint32_t instances;
    uint32_t batch_size;
    uint32_t batch_base;
    uint32_t upload_weights;
    uint32_t *mapping;
    uint32_t *active;
    uint32_t roles[3];
    uint32_t addresses[3];
    uint32_t sizes[3];
    void **pointers[3];
    // host 조립 pool. upmem_model_pools_acquire가 잡고 release가 놓는다 (그 사이에만 kernel 호출 가능).
    void **pools;
    uint64_t *pool_bytes;
    uint32_t pool_count;
    void *metadata;
    uint32_t metadata_bytes;
    // 이 stage가 쓰지 않는 DPU의 전송 버퍼 (operand와 metadata 중 가장 큰 크기, 0으로 시작)
    void *spare;
    void **arguments;
    uint32_t argument_count;
    // KV_WRITE: job마다 cache operand를 쓸 host 사본의 자리 [batch_size * logical_units], job을
    // 맡은 DPU가 없으면 NULL. 위치는 원본 행렬의 행(kv_axis 0) 또는 열(1)이고, 범위는 [kv_lo, kv_hi)다.
    // 쓴 byte 구간(operand 안)을 kv_first, kv_last에 모은다.
    void **kv_targets;
    uint32_t kv_axis;
    int64_t kv_columns;
    int64_t kv_lo, kv_hi;
    uint64_t kv_first, kv_last;
    struct upmem_resident_stats stats;
};

struct upmem_model_kernel *upmem_model_create(
    uint32_t kind, uint32_t instances, uint32_t batch_size, const uint32_t *partitions,
    const uint32_t *device_mapping, const uint32_t *roles,
    const uint32_t *addresses, const uint32_t *sizes,
    const uint64_t *pool_bytes, uint32_t pool_count, uint32_t metadata_bytes,
    uint32_t argument_count);
void upmem_model_arguments(struct upmem_model_kernel *kernel, void **arguments,
                           uint32_t upload_weights);
int upmem_model_wants(struct upmem_model_kernel *kernel, uint32_t binding, uint32_t job);
// KV_WRITE 준비: DPU마다 host 사본 copy + DPU 번호 * unit_bytes + offset을 그 DPU job의 쓸 자리로 두고
// 위치 범위를 정한다. columns는 원본 행렬의 열 수다.
void upmem_model_kv_write(struct upmem_model_kernel *kernel, uint8_t *copy, uint64_t unit_bytes,
                          uint64_t offset, uint32_t axis, int64_t columns, int64_t lo, int64_t hi);
// 생성 host 코드가 job마다 쓴 byte 구간을 더한다.
void upmem_model_kv_span(struct upmem_model_kernel *kernel, uint64_t first, uint64_t last);
void upmem_model_kv_written(struct upmem_model_kernel *kernel, uint64_t *first, uint64_t *last);
void upmem_model_transfer(struct upmem_model_kernel *kernel, uint32_t binding,
                          int output);
void upmem_model_metadata(struct upmem_model_kernel *kernel, const char *symbol);
// memory table host 열: DPU마다 binding의 host 주소 (job이 없는 DPU는 NULL). PACK 뒤에 읽는다.
void upmem_model_unit_hosts(struct upmem_model_kernel *kernel, uint32_t binding, void **hosts);
void upmem_model_launch(struct upmem_model_kernel *kernel);
void upmem_model_stats(struct upmem_model_kernel *kernel,
                       struct upmem_resident_stats *stats);
void upmem_model_mapping(struct upmem_model_kernel *kernel, uint32_t *mapping);
void upmem_model_pools_acquire(struct upmem_model_kernel *kernel);
void upmem_model_pools_release(struct upmem_model_kernel *kernel);
void upmem_model_close(struct upmem_model_kernel *kernel);

#ifdef __cplusplus
}
#endif
#endif
