/* SPDX-License-Identifier: Apache-2.0 */
#ifndef XYLOQ_H
#define XYLOQ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct xyloq_handle xyloq_handle;
typedef struct xyloq_mapping xyloq_mapping;

typedef struct {
    const uint8_t *data;
    size_t length;
} xyloq_bytes;

enum {
    XYLOQ_OK = 0,
    XYLOQ_NOT_FOUND = 1,
    XYLOQ_INVALID = 2,
    XYLOQ_UNSUPPORTED = 3,
    XYLOQ_POLICY = 4,
    XYLOQ_LIMIT = 5,
    XYLOQ_IO = 6,
    XYLOQ_ARGUMENT = 7,
    XYLOQ_INTERNAL = 8
};

enum {
    XYLOQ_BLOB = 0, XYLOQ_BOOL, XYLOQ_U8, XYLOQ_I8, XYLOQ_I16, XYLOQ_U16,
    XYLOQ_I32, XYLOQ_I64, XYLOQ_F16, XYLOQ_BF16, XYLOQ_F32, XYLOQ_F64,
    XYLOQ_U32, XYLOQ_U64
};

enum { XYLOQ_REQUIRE_SIGNATURE = 1 };

typedef struct {
    uint64_t metadata_budget;        /* zero selects the default */
    const uint8_t (*public_keys)[32]; /* array of raw Ed25519 public keys */
    size_t public_key_count;
    const uint8_t (*expected_root)[32]; /* NULL or one raw root */
    uint32_t flags;
} xyloq_open_options;

typedef struct {
    uint64_t offset; /* byte offset within the part payload */
    uint64_t length;
    uint32_t shape[8]; /* unused dimensions are zero */
    uint16_t part;
    uint8_t dtype; /* XYLOQ_BLOB through XYLOQ_U64 */
    uint8_t rank;
} xyloq_row;

typedef struct {
    xyloq_bytes name;
    xyloq_bytes function;
    xyloq_bytes backend;
    xyloq_bytes schedule;
    uint32_t version;
    uint32_t devices;
} xyloq_program;

/*
 * Slices and output pointers must be valid for their declared size and aligned
 * for their type. Output storage must not alias other arguments. A slice holds
 * exactly its given bytes. Strings have no terminating NUL.
 *
 * A handle supports concurrent operations with independent output buffers.
 * Close each handle once, after all its operations and borrowed strings finish.
 * A file and its part directory are pinned according to the XyloQ reader rules.
 */
int32_t xyloq_open(xyloq_bytes path, const xyloq_open_options *options, xyloq_handle **out);
void xyloq_close(xyloq_handle *handle);
int32_t xyloq_verify(const xyloq_handle *handle);
int32_t xyloq_find_row(const xyloq_handle *handle, xyloq_bytes name, xyloq_row *out);
/* A failed read may have copied an already verified prefix into output. */
int32_t xyloq_read_range(const xyloq_handle *handle, xyloq_bytes row, uint64_t offset,
                         uint8_t *output, size_t length);
/* Iterate from index zero through program_count - 1. Fields borrow the handle. */
int32_t xyloq_program_count(const xyloq_handle *handle, size_t *out);
int32_t xyloq_program_at(const xyloq_handle *handle, size_t index, xyloq_program *out);
/*
 * Returned bytes borrow the mapping and may be shared across threads.
 * A mapping owns its region and may outlive the reader. Unmap it once, after
 * all operations and byte borrows are complete. Offsets and lengths are bytes
 * within an unpadded row. Each consumed block is checked before the view is returned.
 *
 * xyloq_map_range requires Linux write, grow and shrink seals for nonempty ranges.
 * With xyloq_map_immutable_range the caller guarantees that the selected inode
 * keeps its contents and size throughout the call and the mapping's lifetime.
 * This covers any external part inode selected by the row.
 */
int32_t xyloq_map_range(const xyloq_handle *handle, xyloq_bytes row, uint64_t offset,
                       uint64_t length, xyloq_mapping **out);
int32_t xyloq_map_immutable_range(const xyloq_handle *handle, xyloq_bytes row, uint64_t offset,
                                 uint64_t length, xyloq_mapping **out);
int32_t xyloq_mapping_bytes(const xyloq_mapping *mapping, xyloq_bytes *out);
void xyloq_unmap(xyloq_mapping *mapping);

typedef struct {
    uint32_t slot;
    uint64_t address;
} xyloq_placement;

typedef struct {
    const xyloq_placement *data;
    size_t count;
} xyloq_placements;

typedef struct {
    uint8_t *data;
    size_t length;
} xyloq_buffer;

/*
 * Placements are sorted by slot, with unique slot numbers. Output must be an
 * initialized, writable buffer of the image length. Discard it on any error.
 */
int32_t xyloq_relocate_into(const xyloq_handle *handle, xyloq_bytes program, uint32_t variant,
                            uint32_t image, xyloq_placements placed, xyloq_buffer output);

enum { XYLOQ_STATE_READ = 0, XYLOQ_STATE_WRITE = 1 };
#define XYLOQ_UNBOUND_SLOT UINT32_MAX

typedef struct {
    xyloq_bytes name;
    xyloq_bytes initializer;
    size_t position;         /* function signature position */
    uint32_t slot;           /* XYLOQ_UNBOUND_SLOT for a portable entry */
    uint64_t maximum_bytes;  /* a bound slot reserves at least one byte */
    uint32_t initial[8];
    uint32_t maximum[8];
    uint8_t rank;
    uint8_t dtype;
} xyloq_state_binding;

/* The program slice can be empty to select the portable entry. Strings borrow the handle. */
int32_t xyloq_state_binding_count(const xyloq_handle *handle, xyloq_bytes entry,
                                   uint32_t direction, size_t *out);
int32_t xyloq_state_binding_at(const xyloq_handle *handle, xyloq_bytes entry, xyloq_bytes program,
                                uint32_t variant, uint32_t direction, size_t index,
                                xyloq_state_binding *out);

/* Error text lasts until the next status-returning call on this thread. */
const char *xyloq_last_error(void);
uint32_t xyloq_abi_version(void);

#ifdef __cplusplus
}
#endif
#endif
