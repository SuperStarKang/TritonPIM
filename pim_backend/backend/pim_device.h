#ifndef PIM_DEVICE_H
#define PIM_DEVICE_H

// Device ABI: the device functions every PIM target's native runtime implements with these
// names. PIMSession calls them in the order of its memory table. A unit is a session unit
// number, 0 .. units - 1; the target maps it to its device (UPMEM DPU, AiMX FPGA first + unit).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One transfer of a memory-table entry: the device bytes [offset + start, offset + start + bytes)
// of every unit come from hosts[unit] + start, the entry's host column. A NULL host means the
// unit does not use the entry; a target that sends to every unit at once sends zeros there.
struct pim_device_row {
    uint64_t offset;    // the entry's table offset
    uint64_t start;     // first byte of the transfer inside the entry
    uint64_t bytes;
    void *const *hosts; // [units]
};

// Allocates units units starting at device first and returns how many it allocated.
uint32_t pim_device_open(uint32_t first, uint32_t units);
void pim_device_close(void);
// The table range [start, start + bytes) of one unit: its device addresses (va, pa) and its
// host shadow (NULL when the target keeps none). start is a multiple of alignment.
void *pim_device_region_create(uint32_t unit, uint64_t start, uint64_t bytes, uint64_t alignment,
                               uint64_t *va, uint64_t *pa, void **host);
void pim_device_region_destroy(void *region);
// A host layout buffer; pages never written read as zero and use no host memory.
void *pim_device_image_create(uint64_t bytes);
void pim_device_image_destroy(void *image, uint64_t bytes);
// Sends rows in order; rows that continue each other on the device may go in one transfer.
// Returns the bytes sent, summed over units.
uint64_t pim_device_push(const struct pim_device_row *rows, size_t count);

#ifdef __cplusplus
}
#endif

#endif  // PIM_DEVICE_H
