#define _POSIX_C_SOURCE 200809L
#include "xyloq.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static xyloq_bytes bytes(const char *s) {
    return (xyloq_bytes){(const uint8_t *)s, strlen(s)};
}

static void expect(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "%s (%s)\n", message, xyloq_last_error());
        exit(1);
    }
}

static double elapsed_ns(struct timespec start, struct timespec end) {
    return (end.tv_sec - start.tv_sec) * 1e9 + (end.tv_nsec - start.tv_nsec);
}

int main(int argc, char **argv) {
    expect(argc == 4, "usage requires the exact, stateful and relocation example paths");
    xyloq_handle *model = NULL;
    xyloq_open_options policy = {0};
    expect(xyloq_abi_version() == 1, "ABI version");
    policy.flags = XYLOQ_REQUIRE_SIGNATURE;
    expect(xyloq_open(bytes(argv[1]), &policy, &model) == XYLOQ_POLICY && !model,
           "signed-only refused unsigned");
    expect(xyloq_open(bytes(argv[1]), NULL, &model) == XYLOQ_OK, "open");
    expect(xyloq_verify(model) == XYLOQ_OK, "verify");
    xyloq_row row;
    expect(xyloq_find_row(model, bytes("absent"), &row) == XYLOQ_NOT_FOUND, "absent row");
    size_t n;
    expect(xyloq_program_count(model, &n) == XYLOQ_OK && n == 3, "program count");
    xyloq_program program;
    for (size_t i = 0; i < n; ++i) {
        expect(xyloq_program_at(model, i, &program) == XYLOQ_OK, "program at");
        expect(program.name.length && program.schedule.length && program.version == 1, "program fields");
    }
    expect(xyloq_program_at(model, n, &program) == XYLOQ_NOT_FOUND, "end of programs");
    expect(xyloq_find_row(model, bytes("weight"), &row) == XYLOQ_OK, "weight row");
    expect(row.length == 8 && row.dtype == XYLOQ_U8 && row.rank == 1 && row.shape[0] == 8, "row metadata");
    uint8_t block[3];
    expect(xyloq_read_range(model, bytes("weight"), 8, block, 1) == XYLOQ_INVALID, "range refusal");
    expect(xyloq_read_range(model, bytes("weight"), 8, NULL, 0) == XYLOQ_OK, "empty range");
    expect(xyloq_read_range(model, bytes("weight"), 1, block, 3) == XYLOQ_OK, "range");
    expect(!memcmp(block, (uint8_t[]){0x77, 0x88, 0x88}, 3), "range bytes");

    xyloq_mapping *mapping = NULL;
    int status = xyloq_map_range(model, bytes("weight"), 1, 3, &mapping);
    expect((status == XYLOQ_POLICY || status == XYLOQ_UNSUPPORTED) && !mapping, "unsealed mapping refusal");
    expect(xyloq_map_immutable_range(model, bytes("weight"), 1, 3, &mapping) == XYLOQ_OK, "immutable mapping");
    xyloq_bytes view;
    expect(xyloq_mapping_bytes(mapping, &view) == XYLOQ_OK && view.length == 3, "mapping bytes");
    expect(!memcmp(view.data, block, 3), "mapped range matches positional read");

    struct timespec start, mid, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int i = 0; i < 100000; ++i)
        expect(xyloq_find_row(model, bytes("weight"), &row) == XYLOQ_OK, "repeated lookup");
    clock_gettime(CLOCK_MONOTONIC, &mid);
    for (int i = 0; i < 10000; ++i)
        expect(xyloq_read_range(model, bytes("weight"), 1, block, 3) == XYLOQ_OK, "repeated range");
    clock_gettime(CLOCK_MONOTONIC, &end);
    xyloq_close(model);
    expect(!memcmp(view.data, block, 3), "view stays live after model close");
    xyloq_unmap(mapping);

    expect(xyloq_open(bytes(argv[2]), NULL, &model) == XYLOQ_OK, "open stateful example");
    expect(xyloq_state_binding_count(model, bytes("model"), XYLOQ_STATE_READ, &n) == XYLOQ_OK && n == 2,
           "state binding count");
    xyloq_state_binding binding;
    expect(xyloq_state_binding_at(model, bytes("model"), bytes(""), 0, XYLOQ_STATE_READ, 0, &binding) == XYLOQ_OK
           && binding.slot == XYLOQ_UNBOUND_SLOT, "portable state binding");
    expect(xyloq_state_binding_at(model, bytes("model"), bytes("model"), 1, XYLOQ_STATE_READ, 0,
                                 &binding) == XYLOQ_OK,
           "bound state");
    expect(binding.name.length == 7 && !memcmp(binding.name.data, "model.K", 7) &&
           binding.dtype == XYLOQ_F32 && binding.rank == 2 &&
           binding.position == 1 && binding.slot == 1 &&
           binding.initial[0] == 0 && binding.initial[1] == 4 &&
           binding.maximum[0] == 8 && binding.maximum[1] == 4 &&
           binding.maximum_bytes == 128, "state metadata");
    xyloq_close(model);

    expect(xyloq_open(bytes(argv[3]), NULL, &model) == XYLOQ_OK, "open relocation example");
    xyloq_placement placements[] = {{6, 0}, {7, 0}, {8, UINT64_C(0x30000000c)}, {10, UINT64_C(0x30000001c)}};
    uint8_t image[16] = {0};
    expect(xyloq_relocate_into(model, bytes("p"), 0, 6, (xyloq_placements){placements, 4},
                              (xyloq_buffer){image, sizeof(image)}) == XYLOQ_OK,
           "relocate into caller buffer");
    expect(!memcmp(image, (uint8_t[]){0x0c, 0x12, 0x90, 0x78, 0x56, 0x34, 0x12, 0x30}, 8), "relocated word");
    xyloq_close(model);

    printf("C ABI OK. lookup %.1f ns/call, verified range %.1f ns/call\n",
           elapsed_ns(start, mid) / 100000.0, elapsed_ns(mid, end) / 10000.0);
    return 0;
}
