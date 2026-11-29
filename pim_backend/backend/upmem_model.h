#ifndef UPMEM_MODEL_H
#define UPMEM_MODEL_H

#include "upmem_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

// upmem_model_arguments의 upload_weights 값. PACK은 weight를 pool에 배치만 하고 보내지 않는다
// (DPU에 접근하지 않는다).
#define UPMEM_MODEL_PACK 2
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
    // host 조립 pool. 이 kernel은 host memory를 잡지 않는다: weight pool은 pack마다 memory table이 넘기는
    // weight 버퍼 안의 자리, 입력·출력 pool은 모든 kernel이 함께 쓰는 host scratch 안의 자리다.
    void **pools;
    uint64_t *pool_bytes;
    // pool을 쓰는 binding 번호 (생성 host의 pim_model_pool_bindings)
    uint32_t *pool_bindings;
    uint32_t pool_count;
    void *metadata;
    uint32_t metadata_bytes;
    // 이 stage가 쓰지 않는 DPU의 전송 버퍼 (operand와 metadata 중 가장 큰 크기, 0으로 시작)
    void *spare;
    void **arguments;
    uint32_t argument_count;
    struct upmem_resident_stats stats;
};

struct upmem_model_kernel *upmem_model_create(
    uint32_t kind, uint32_t instances, uint32_t batch_size, const uint32_t *partitions,
    const uint32_t *device_mapping, const uint32_t *roles,
    const uint32_t *addresses, const uint32_t *sizes,
    const uint64_t *pool_bytes, const uint32_t *pool_bindings, uint32_t pool_count,
    uint32_t metadata_bytes, uint32_t argument_count);
void upmem_model_arguments(struct upmem_model_kernel *kernel, void **arguments,
                           uint32_t upload_weights);
// 이번 호출에서 binding을 pack하는지: PACK이면 weight, 실행이면 입력. 상주 cache는 pack하지 않는다.
int upmem_model_wants(struct upmem_model_kernel *kernel, uint32_t binding);
void upmem_model_transfer(struct upmem_model_kernel *kernel, uint32_t binding,
                          int output);
void upmem_model_metadata(struct upmem_model_kernel *kernel, const char *symbol);
// memory table host 열: DPU마다 binding의 host 주소 (job이 없는 DPU는 NULL). PACK 뒤에 읽는다.
void upmem_model_unit_hosts(struct upmem_model_kernel *kernel, uint32_t binding, void **hosts);
void upmem_model_launch(struct upmem_model_kernel *kernel);
void upmem_model_stats(struct upmem_model_kernel *kernel,
                       struct upmem_resident_stats *stats);
void upmem_model_mapping(struct upmem_model_kernel *kernel, uint32_t *mapping);
// 이 kernel의 입력·출력 pool이 host scratch에서 차지하는 bytes (pool마다 page 단위로 올림)
uint64_t upmem_model_scratch_bytes(struct upmem_model_kernel *kernel);
// 이 kernel의 weight pool이 weight 버퍼에서 차지하는 bytes (pool마다 page 단위로 올림)
uint64_t upmem_model_weight_bytes(struct upmem_model_kernel *kernel);
// 입력·출력 pool을 scratch 안의 자리로, weights가 NULL이 아니면 weight pool을 그 안의 자리로 정한다.
// kernel 호출 전에 부른다. 버퍼는 호출자(memory table)가 잡고 놓는다.
void upmem_model_pools_acquire(struct upmem_model_kernel *kernel, void *scratch, void *weights);
void upmem_model_close(struct upmem_model_kernel *kernel);

#ifdef __cplusplus
}
#endif
#endif
