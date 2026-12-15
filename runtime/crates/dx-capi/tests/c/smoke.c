/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
 *
 * C ABI check on DX-M1 hardware. Build against the static library:
 *   cc -O2 -I include tests/c/smoke.c target/release/libdx_open.a -lm -o smoke
 * Usage: smoke MODEL INPUT.bin EXPECTED_OUTPUT.bin [PACK GRAPHS IDS TOKENS CTX]
 * The model must have one input and one output; EXPECTED_OUTPUT is dx_open_rt's output for
 * INPUT. With an LLM pack, the greedy tokens must equal the dx_open_llm .tokens file. */
#include "dx_open.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *data = malloc(*len + 1);
    if (data && fread(data, 1, *len, f) != *len) { free(data); data = NULL; }
    if (data) data[*len] = 0; /* text files are parsed with strtok */
    fclose(f);
    return data;
}

#define CHECK(call) do { DxStatus s_ = (call); if (s_ != DX_STATUS_OK) { \
    fprintf(stderr, "%s failed (%d): %s\n", #call, (int)s_, dx_last_error()); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc != 4 && argc != 9) { fprintf(stderr, "usage: smoke MODEL IN OUT [PACK GRAPHS IDS TOKENS CTX]\n"); return 2; }
    printf("dx_open %s\n", dx_version());
    DxCapabilities caps;
    CHECK(dx_driver_capabilities(&caps));
    printf("exec_abi=%u channels=%u\n", caps.version, caps.channels);

    size_t in_len, out_len;
    unsigned char *input = slurp(argv[2], &in_len), *expected = slurp(argv[3], &out_len);
    if (!input || !expected) { fprintf(stderr, "cannot read %s or %s\n", argv[2], argv[3]); return 1; }

    DxRuntime *rt = dx_runtime_open(argv[1], DX_SUBMISSION_AUTOMATIC, 250);
    if (!rt) { fprintf(stderr, "dx_runtime_open: %s\n", dx_last_error()); return 1; }
    char in_name[128], out_name[128];
    size_t in_bytes, out_bytes;
    CHECK(dx_runtime_tensor(rt, 0, 0, in_name, sizeof in_name, &in_bytes));
    CHECK(dx_runtime_tensor(rt, 1, 0, out_name, sizeof out_name, &out_bytes));
    CHECK(dx_runtime_set_input(rt, in_name, input, in_len));
    DxResponse r;
    CHECK(dx_runtime_run(rt, &r));
    unsigned char *output = malloc(out_bytes);
    CHECK(dx_runtime_get_output(rt, out_name, output, out_bytes));
    int same = out_bytes == out_len && memcmp(output, expected, out_len) == 0;
    printf("runtime %s -> %s: %zu bytes, firmware %u us, matches dx_open_rt: %s\n", in_name, out_name, out_bytes, r.inf_time_us, same ? "yes" : "no");
    dx_runtime_close(rt);
    if (!same) return 1;

    const char *graphs[] = {argv[1]};
    DxSession *session = dx_session_open(graphs, 1, DX_SUBMISSION_FAST, 250);
    if (!session) { fprintf(stderr, "dx_session_open: %s\n", dx_last_error()); return 1; }
    size_t n_in, n_out;
    CHECK(dx_session_io(session, 0, &n_in, &n_out));
    if (n_in * 4 == in_len && n_out * 4 == out_len) {
        float *y = calloc(n_out, sizeof *y);
        CHECK(dx_session_run_f32(session, 0, (const float *)input, n_in, y, n_out, &r));
        printf("session run_f32 matches: %s\n", memcmp(y, expected, out_len) == 0 ? "yes" : "no");
        if (memcmp(y, expected, out_len)) return 1;
        free(y);
    }
    DxResidency res;
    CHECK(dx_session_residency(session, &res));
    printf("session graphs=%zu device_bytes=%llu mapped_bytes=%zu\n", res.graphs, (unsigned long long)res.device_bytes, res.mapped_bytes);
    dx_session_close(session);

    if (argc == 9) {
        size_t ids_len, tok_len;
        char *ids = (char *)slurp(argv[6], &ids_len), *toks = (char *)slurp(argv[7], &tok_len);
        if (!ids || !toks) { fprintf(stderr, "cannot read ids or tokens\n"); return 1; }
        int32_t prompt[4096], want[4096], got[4096];
        size_t np = 0, nw = 0, ng = 0;
        for (char *p = strtok(ids, " \n"); p && np < 4096; p = strtok(NULL, " \n")) prompt[np++] = atoi(p);
        for (char *p = strtok(toks, " \n"); p && nw < 4096; p = strtok(NULL, " \n")) want[nw++] = atoi(p);
        DxLlm *llm = dx_llm_open(argv[4], argv[5], 0, (size_t)atoi(argv[8]), DX_SUBMISSION_AUTOMATIC, 250, 1);
        if (!llm) { fprintf(stderr, "dx_llm_open: %s\n", dx_last_error()); return 1; }
        CHECK(dx_llm_generate(llm, prompt, np, nw, 0.0f, 0, 1, got, &ng));
        int tokens_same = ng == nw && memcmp(got, want, nw * sizeof *got) == 0;
        size_t vocab;
        const float *logits = dx_llm_logits(llm, &vocab);
        printf("llm prompt %zu tokens, generate %zu tokens, matches dx_open_llm: %s (vocab %zu, logit[0]=%g)\n", np, ng, tokens_same ? "yes" : "no", vocab, logits ? logits[0] : 0.0);
        dx_llm_close(llm);
        if (!tokens_same) return 1;
    }
    puts("c abi ok");
    return 0;
}
