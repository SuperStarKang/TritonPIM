#include "upmem_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *model_allocate(size_t bytes) {
    void *memory = calloc(1, bytes);
    if (memory == NULL) {
        fprintf(stderr, "UPMEM model allocation failed\n");
        abort();
    }
    return memory;
}

struct upmem_model_kernel *upmem_model_create(
    uint32_t kind, uint32_t instances, uint32_t batch_size, const uint32_t *partitions,
    const uint32_t *device_mapping, const uint32_t *roles,
    const uint32_t *addresses, const uint32_t *sizes,
    const uint64_t *pool_bytes, const uint32_t *pool_bindings, uint32_t pool_count,
    uint32_t metadata_bytes, uint32_t argument_count) {
    struct upmem_model_kernel *kernel = model_allocate(sizeof(*kernel));
    kernel->kind = kind;
    kernel->set = upmem_session_devices();
    kernel->units = upmem_session_num_units();
    kernel->logical_units = partitions[0] * partitions[1] * partitions[2];
    kernel->instances = instances;
    kernel->batch_size = batch_size;
    kernel->metadata_bytes = metadata_bytes;
    kernel->argument_count = argument_count;
    kernel->dpus = model_allocate(kernel->units * sizeof(*kernel->dpus));
    kernel->mapping = model_allocate(kernel->units * sizeof(*kernel->mapping));
    kernel->active = model_allocate(kernel->units * sizeof(*kernel->active));
    kernel->metadata = model_allocate((size_t)batch_size * kernel->logical_units * metadata_bytes);
    upmem_bind_instances(kernel->set, 3, partitions, device_mapping, batch_size, kernel->mapping);
    struct dpu_set_t dpu;
    uint32_t index;
    DPU_FOREACH(kernel->set, dpu, index)
        kernel->dpus[index] = dpu;
    for (uint32_t binding = 0; binding < 3; ++binding) {
        kernel->roles[binding] = roles[binding];
        kernel->addresses[binding] = addresses[binding];
        kernel->sizes[binding] = sizes[binding];
        kernel->pointers[binding] = model_allocate(
            (size_t)batch_size * kernel->logical_units * sizeof(void *));
    }
    uint32_t spare_bytes = metadata_bytes;
    for (uint32_t binding = 0; binding < 3; ++binding)
        if (sizes[binding] > spare_bytes)
            spare_bytes = sizes[binding];
    kernel->spare = model_allocate(spare_bytes);
    kernel->pool_count = pool_count;
    kernel->pools = model_allocate(pool_count * sizeof(void *));
    kernel->pool_bytes = model_allocate(pool_count * sizeof(uint64_t));
    kernel->pool_bindings = model_allocate(pool_count * sizeof(uint32_t));
    for (uint32_t pool = 0; pool < pool_count; ++pool) {
        kernel->pool_bytes[pool] = batch_size * pool_bytes[pool];
        kernel->pool_bindings[pool] = pool_bindings[pool];
    }
    return kernel;
}

static int model_pool_weight(struct upmem_model_kernel *kernel, uint32_t pool) {
    return kernel->roles[kernel->pool_bindings[pool]] == UPMEM_RESIDENT_WEIGHT;
}

// scratch나 weight 버퍼 안에서 pool이 차지하는 bytes. pool마다 page 경계에서 시작한다.
static uint64_t model_pool_span(struct upmem_model_kernel *kernel, uint32_t pool) {
    return (kernel->pool_bytes[pool] + 4095) & ~(uint64_t)4095;
}

static uint64_t model_pools_bytes(struct upmem_model_kernel *kernel, int weight) {
    uint64_t bytes = 0;
    for (uint32_t pool = 0; pool < kernel->pool_count; ++pool)
        if (model_pool_weight(kernel, pool) == weight)
            bytes += model_pool_span(kernel, pool);
    return bytes;
}

uint64_t upmem_model_scratch_bytes(struct upmem_model_kernel *kernel) {
    return model_pools_bytes(kernel, 0);
}

uint64_t upmem_model_weight_bytes(struct upmem_model_kernel *kernel) {
    return model_pools_bytes(kernel, 1);
}

void upmem_model_pools_acquire(struct upmem_model_kernel *kernel, void *scratch, void *weights) {
    uint64_t scratch_offset = 0;
    uint64_t weight_offset = 0;
    for (uint32_t pool = 0; pool < kernel->pool_count; ++pool) {
        if (!model_pool_weight(kernel, pool)) {
            kernel->pools[pool] = (unsigned char *)scratch + scratch_offset;
            scratch_offset += model_pool_span(kernel, pool);
        } else if (weights != NULL) {
            kernel->pools[pool] = (unsigned char *)weights + weight_offset;
            weight_offset += model_pool_span(kernel, pool);
        }
    }
}

void upmem_model_arguments(struct upmem_model_kernel *kernel, void **arguments,
                           uint32_t upload_weights) {
    kernel->arguments = arguments;
    kernel->upload_weights = upload_weights;
}

static int model_binding_sent(struct upmem_model_kernel *kernel, uint32_t binding) {
    return kernel->roles[binding] == (kernel->upload_weights
        ? UPMEM_RESIDENT_WEIGHT : UPMEM_RESIDENT_INPUT);
}

int upmem_model_wants(struct upmem_model_kernel *kernel, uint32_t binding) {
    return model_binding_sent(kernel, binding);
}

static int model_active(struct upmem_model_kernel *kernel, uint32_t physical) {
    uint32_t logical = kernel->mapping[physical];
    return logical != UINT32_MAX
        && kernel->batch_base + logical / kernel->logical_units < kernel->instances;
}

void upmem_model_transfer(struct upmem_model_kernel *kernel, uint32_t binding,
                          int output) {
    // PACK은 pool만 채운다. 전송은 session이 memory table로 한다.
    if (kernel->upload_weights == UPMEM_MODEL_PACK)
        return;
    if (output ? kernel->upload_weights : !model_binding_sent(kernel, binding))
        return;
    struct dpu_symbol_t symbol = {kernel->addresses[binding], kernel->sizes[binding]};
    dpu_xfer_t direction = output ? DPU_XFER_FROM_DPU : DPU_XFER_TO_DPU;
    // 쓰지 않는 DPU에도 spare를 주어 집합 전체를 한 번에 민다. DPU마다 따로 밀면 DPU마다 고정 비용이 든다.
    // 그 DPU는 _pim_model_active가 0이라 kernel을 건너뛰므로, 보낸 0과 받아 온 값은 쓰이지 않는다.
    uint32_t active = 0;
    for (uint32_t physical = 0; physical < kernel->units; ++physical) {
        if (model_active(kernel, physical)) {
            DPU_ASSERT(dpu_prepare_xfer(kernel->dpus[physical],
                kernel->pointers[binding][kernel->mapping[physical]]));
            ++active;
        } else {
            DPU_ASSERT(dpu_prepare_xfer(kernel->dpus[physical], kernel->spare));
        }
    }
    DPU_ASSERT(dpu_push_xfer_symbol(kernel->set, direction, symbol, 0,
                                  symbol.size, DPU_XFER_DEFAULT));
    uint64_t bytes = (uint64_t)active * symbol.size;
    if (output)
        kernel->stats.output_bytes += bytes;
    else
        kernel->stats.activation_bytes += bytes;
}

void upmem_model_unit_hosts(struct upmem_model_kernel *kernel, uint32_t binding, void **hosts) {
    // memory table host 열: DPU마다 PACK이 pool에 배치한 이 binding의 host 주소. job이 없는 DPU는 NULL이다.
    // pool은 batch slot 하나 분량만 weight를 담으므로 weight kernel은 batch 하나여야 한다.
    if (kernel->instances > kernel->batch_size) {
        fprintf(stderr, "UPMEM model: weight kernel spans %u instances in batches of %u\n",
                kernel->instances, kernel->batch_size);
        abort();
    }
    for (uint32_t physical = 0; physical < kernel->units; ++physical) {
        uint32_t logical = kernel->mapping[physical];
        int active = logical != UINT32_MAX && logical / kernel->logical_units < kernel->instances;
        hosts[physical] = active ? kernel->pointers[binding][logical] : NULL;
    }
}

void upmem_model_metadata(struct upmem_model_kernel *kernel, const char *symbol) {
    if (kernel->upload_weights)
        return;
    // upmem_model_transfer와 같이 쓰지 않는 DPU에는 spare를 주고 집합 전체를 한 번에 민다.
    uint32_t active = 0;
    for (uint32_t physical = 0; physical < kernel->units; ++physical) {
        if (model_active(kernel, physical)) {
            DPU_ASSERT(dpu_prepare_xfer(kernel->dpus[physical],
                (unsigned char *)kernel->metadata
                    + (size_t)kernel->mapping[physical] * kernel->metadata_bytes));
            ++active;
        } else {
            DPU_ASSERT(dpu_prepare_xfer(kernel->dpus[physical], kernel->spare));
        }
    }
    DPU_ASSERT(dpu_push_xfer(kernel->set, DPU_XFER_TO_DPU, symbol, 0,
                            kernel->metadata_bytes, DPU_XFER_DEFAULT));
    kernel->stats.metadata_bytes += (uint64_t)active * kernel->metadata_bytes;
}

void upmem_model_launch(struct upmem_model_kernel *kernel) {
    if (kernel->upload_weights)
        return;
    for (uint32_t physical = 0; physical < kernel->units; ++physical) {
        kernel->active[physical] = model_active(kernel, physical);
        DPU_ASSERT(dpu_prepare_xfer(kernel->dpus[physical], &kernel->active[physical]));
    }
    DPU_ASSERT(dpu_push_xfer(kernel->set, DPU_XFER_TO_DPU, "_pim_model_active", 0,
                            sizeof(uint32_t), DPU_XFER_DEFAULT));
    kernel->stats.metadata_bytes += (uint64_t)kernel->units * sizeof(uint32_t);
    DPU_ASSERT(dpu_launch(kernel->set, DPU_SYNCHRONOUS));
    ++kernel->stats.launches;
}

void upmem_model_stats(struct upmem_model_kernel *kernel,
                       struct upmem_resident_stats *stats) {
    *stats = kernel->stats;
}

void upmem_model_mapping(struct upmem_model_kernel *kernel, uint32_t *mapping) {
    memcpy(mapping, kernel->mapping, kernel->units * sizeof(*mapping));
}

void upmem_model_close(struct upmem_model_kernel *kernel) {
    for (uint32_t binding = 0; binding < 3; ++binding)
        free(kernel->pointers[binding]);
    free(kernel->pools);
    free(kernel->pool_bytes);
    free(kernel->pool_bindings);
    free(kernel->metadata);
    free(kernel->spare);
    free(kernel->mapping);
    free(kernel->active);
    free(kernel->dpus);
    free(kernel);
}
