/* SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0 */
/*
 * PCIe NPU card Open Runtime - C ABI Header (libnpu40_open_rt)
 *
 * Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
 */

#ifndef NPU40_OPEN_RT_H
#define NPU40_OPEN_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Npu40OpenRuntime Npu40OpenRuntime;
typedef struct Npu40OpenModel   Npu40OpenModel;

typedef enum Npu40OpenStatus {
    NPU40_OPEN_OK              = 0,
    NPU40_OPEN_ERR_NULL_PTR    = -1,
    NPU40_OPEN_ERR_INVALID_ARG = -2,
    NPU40_OPEN_ERR_IO          = -3,
    NPU40_OPEN_ERR_RUNTIME     = -4,
    NPU40_OPEN_ERR_BUF_TOO_SMALL = -5
} Npu40OpenStatus;

typedef enum Npu40OpenCoreMode {
    NPU40_OPEN_MODE_AUTO    = 0,
    NPU40_OPEN_MODE_SINGLE  = 1,
    NPU40_OPEN_MODE_MULTI   = 2,
    NPU40_OPEN_MODE_GLOBAL4 = 3,
    NPU40_OPEN_MODE_GLOBAL8 = 4
} Npu40OpenCoreMode;

typedef struct Npu40OpenTelemetry {
    int32_t temp_c;
    int32_t temp_misc_c;
    float   power_w;
    float   voltage_v;
    float   current_a;
    int32_t npu_clock_mhz;
    int32_t noc_clock_mhz;
    int32_t fan_duty_percent;
    int32_t chip_id;
    int32_t active_fds;
    uint32_t dram_gb;
    uint32_t fast_abi_version;
} Npu40OpenTelemetry;

typedef struct Npu40OpenN40Info {
    uint16_t format_version;
    uint16_t num_inputs;
    uint16_t num_outputs;
    uint16_t num_kv_caches;
    uint32_t model_tag_id;
    uint32_t static_blob_count;
    uint32_t instruction_blob_count;
    uint64_t file_size;
    uint64_t ddr_required_bytes;
} Npu40OpenN40Info;

/* Returns static NUL-terminated library version string. */
const char *npu40_open_rt_version(void);

/* Returns thread-local NUL-terminated error message from the last failed call. */
const char *npu40_open_rt_last_error(void);

/* Inspect an .n40 file on disk without opening hardware. */
int32_t npu40_open_rt_inspect_n40(const char *path,
                                  int32_t verify_checksums,
                                  Npu40OpenN40Info *out_info);

/* Open a simulated in-process MockDevice runtime handle. */
Npu40OpenRuntime *npu40_open_rt_open_mock(void);

/* Open a real Linux /dev/npu40_<N> runtime handle. */
Npu40OpenRuntime *npu40_open_rt_open_device(const char *device_path);

/* Close and release a runtime handle. */
void npu40_open_rt_close(Npu40OpenRuntime *rt);

/* Read hardware or mock telemetry into out_tel. */
int32_t npu40_open_rt_telemetry(const Npu40OpenRuntime *rt, Npu40OpenTelemetry *out_tel);

/* Load an .n40 model into NPU DDR under the requested core mode. */
Npu40OpenModel *npu40_open_rt_load_model(const Npu40OpenRuntime *rt,
                                         const char *n40_path,
                                         int32_t core_mode);

/* Unload a model and free its on-card NPU DDR allocation. */
void npu40_open_rt_unload_model(Npu40OpenModel *model);

/* Query input/output tensor counts and per-tensor logical float32 element counts. */
int32_t npu40_open_rt_input_count(const Npu40OpenModel *model);
size_t  npu40_open_rt_input_len(const Npu40OpenModel *model, size_t input_index);
int32_t npu40_open_rt_output_count(const Npu40OpenModel *model);
size_t  npu40_open_rt_output_len(const Npu40OpenModel *model, size_t output_index);

/* Run synchronous FP32 inference (quantize -> DMA -> NPU -> DMA -> dequantize). */
int32_t npu40_open_rt_infer_f32(const Npu40OpenModel *model,
                                const float *input,
                                size_t input_len,
                                float *output,
                                size_t output_cap,
                                size_t *out_written);

/* Run synchronous FP32 inference returning all output tensors into caller-provided buffers. */
int32_t npu40_open_rt_infer_f32_multi(const Npu40OpenModel *model,
                                      const float *input,
                                      size_t input_len,
                                      float *const *outputs,
                                      const size_t *output_caps,
                                      size_t num_outputs,
                                      size_t *out_written);

/* Run synchronous FP32 inference with multiple inputs and multiple outputs. */
int32_t npu40_open_rt_infer_multi_f32(const Npu40OpenModel *model,
                                      const float *const *inputs,
                                      const size_t *input_lens,
                                      size_t num_inputs,
                                      float *const *outputs,
                                      const size_t *output_caps,
                                      size_t num_outputs,
                                      size_t *out_written);

/* Enable PCIe NPU card Open Profiler on rt (interval_ms = 0 disables background telemetry polling). */
int32_t npu40_open_rt_profile_start(Npu40OpenRuntime *rt, uint64_t interval_ms);

/* Stop profiling and telemetry polling while retaining captured trace data for export. */
int32_t npu40_open_rt_profile_stop(Npu40OpenRuntime *rt);

/* Export captured Perfetto / Chrome Trace Event Format JSON to out_path. */
int32_t npu40_open_rt_profile_export_trace(const Npu40OpenRuntime *rt, const char *out_path);

/* Allocate a JSON ProfileSummary string (caller must free with npu40_open_rt_free_string). */
char *npu40_open_rt_profile_summary_json(const Npu40OpenRuntime *rt, size_t top_n);

/* Free a string returned by npu40_open_rt_profile_summary_json. */
void npu40_open_rt_free_string(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* NPU40_OPEN_RT_H */
