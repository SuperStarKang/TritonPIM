#include "upmem_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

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
    const uint64_t *pool_bytes, uint32_t pool_count, uint32_t metadata_bytes,
    uint32_t argument_count) {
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
    kernel->kv_targets = model_allocate((size_t)batch_size * kernel->logical_units * sizeof(void *));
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
    // pool은 쓰는 동안에만 잡는다 (upmem_model_pools_acquire).
    kernel->pool_count = pool_count;
    kernel->pools = model_allocate(pool_count * sizeof(void *));
    kernel->pool_bytes = model_allocate(pool_count * sizeof(uint64_t));
    for (uint32_t pool = 0; pool < pool_count; ++pool)
        kernel->pool_bytes[pool] = batch_size * pool_bytes[pool];
    return kernel;
}

void upmem_model_pools_acquire(struct upmem_model_kernel *kernel) {
    // mmap은 0 page를 주고 건드린 page만 host memory를 쓴다. stage가 쓰지 않는 pool은 비용이 없다.
    for (uint32_t pool = 0; pool < kernel->pool_count; ++pool) {
        if (kernel->pools[pool] != NULL || kernel->pool_bytes[pool] == 0)
            continue;
        void *memory = mmap(NULL, kernel->pool_bytes[pool], PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (memory == MAP_FAILED) {
            fprintf(stderr, "UPMEM model pool allocation failed\n");
            abort();
        }
        kernel->pools[pool] = memory;
    }
}

void upmem_model_pools_release(struct upmem_model_kernel *kernel) {
    for (uint32_t pool = 0; pool < kernel->pool_count; ++pool) {
        if (kernel->pools[pool] == NULL)
            continue;
        munmap(kernel->pools[pool], kernel->pool_bytes[pool]);
        kernel->pools[pool] = NULL;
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

int upmem_model_wants(struct upmem_model_kernel *kernel, uint32_t binding, uint32_t job) {
    if (kernel->upload_weights == UPMEM_MODEL_KV_WRITE)
        return kernel->roles[binding] == UPMEM_RESIDENT_KV && kernel->kv_targets[job] != NULL;
    return model_binding_sent(kernel, binding);
}

void upmem_model_kv_write(struct upmem_model_kernel *kernel, uint8_t *copy, uint64_t unit_bytes,
                          uint64_t offset, uint32_t axis, int64_t columns, int64_t lo, int64_t hi) {
    // cache를 읽는 kernel은 instance를 한 batch에 모두 돈다 (batch_base 0).
    if (kernel->instances > kernel->batch_size || axis > 1 || columns < 1) {
        fprintf(stderr, "UPMEM model: a cache write needs one batch, axis 0/1 and columns > 0\n");
        abort();
    }
    memset(kernel->kv_targets, 0, (size_t)kernel->batch_size * kernel->logical_units * sizeof(void *));
    for (uint32_t physical = 0; physical < kernel->units; ++physical) {
        uint32_t logical = kernel->mapping[physical];
        if (logical != UINT32_MAX && logical / kernel->logical_units < kernel->instances)
            kernel->kv_targets[logical] = copy + (size_t)physical * unit_bytes + offset;
    }
    kernel->kv_axis = axis;
    kernel->kv_columns = columns;
    kernel->kv_lo = lo;
    kernel->kv_hi = hi;
    kernel->kv_first = UINT64_MAX;
    kernel->kv_last = 0;
}

void upmem_model_kv_span(struct upmem_model_kernel *kernel, uint64_t first, uint64_t last) {
    if (first < kernel->kv_first)
        kernel->kv_first = first;
    if (last > kernel->kv_last)
        kernel->kv_last = last;
}

void upmem_model_kv_written(struct upmem_model_kernel *kernel, uint64_t *first, uint64_t *last) {
    *first = kernel->kv_first;
    *last = kernel->kv_last;
}

static int model_active(struct upmem_model_kernel *kernel, uint32_t physical) {
    uint32_t logical = kernel->mapping[physical];
    return logical != UINT32_MAX
        && kernel->batch_base + logical / kernel->logical_units < kernel->instances;
}

void upmem_model_transfer(struct upmem_model_kernel *kernel, uint32_t binding,
                          int output) {
    // PACK은 pool만, KV_WRITE는 cache의 host 사본만 채운다. 전송은 session이 memory table로 한다.
    if (kernel->upload_weights == UPMEM_MODEL_PACK || kernel->upload_weights == UPMEM_MODEL_KV_WRITE)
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
    upmem_model_pools_release(kernel);
    for (uint32_t binding = 0; binding < 3; ++binding)
        free(kernel->pointers[binding]);
    free(kernel->pools);
    free(kernel->pool_bytes);
    free(kernel->metadata);
    free(kernel->spare);
    free(kernel->kv_targets);
    free(kernel->mapping);
    free(kernel->active);
    free(kernel->dpus);
    free(kernel);
}
