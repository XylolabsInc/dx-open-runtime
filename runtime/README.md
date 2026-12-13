# dx-open-rt

Run a single NPU graph from a DXNN v9 file on a DEEPX DX-M1. The C++20 runtime talks to `/dev/dxrt0` through the Linux driver and links only system libraries.

## Build and run

Use 64-bit little-endian Linux with a C++20 compiler, the DX-M1 driver and device firmware. Use trusted models and reserve the device for one process. The driver exposes shared device memory. The advisory lock only coordinates processes that honor it.

```sh
make
ldd ./dx_open_rt
./dx_open_rt --info
./dx_open_rt --dma-test
./dx_open_rt --run model.dxnn inputs outputs 30
./dx_open_rt --bench model.dxnn 100 inputs
```

Each file holds one contiguous little-endian FP32 tensor in graph shape. Name files `<tensor>_<frame>.bin`, starting at frame zero. The runtime pads the last encoded dimension to 64 elements and handles `CHANNEL_FIRST_TO_LAST` in both directions.

The DMA test overwrites 4 MiB starting 64 MiB below the end of device memory. It compares every byte and reports decimal GB/s per direction.

The benchmark repeats frame zero, or zeros if you omit the input directory. After 10 warmups it times packing, both DMA transfers, inference and unpacking in one stream. Model loading and file I/O are outside the timer. `device_ms` is the mean firmware inference time.

## C++ API

Run `make libdx_open_rt.a` and link the archive after your object files.

```cpp
#include "dx_open_rt.hpp"

void infer() {
    dx::Runtime rt("model.dxnn");
    for (const auto& t : rt.model().inputs) {
        auto values = rt.input(t.name);
        std::fill(values.begin(), values.end(), 0.0f);
    }
    rt.run();
    auto result = rt.output(rt.model().outputs.front().name);
}
```

Spans belong to the runtime. Each call to `run()` replaces the previous output.

## Scope

Supports M1A 4K graphs with a single command stream, separate weights, aligned FP32 I/O and no TEMP region. The metadata reader accepts plain strings, unsigned integers, booleans and null. It checks the header CRC and section bounds. The driver receives the compiled command and weight bytes unchanged.

MIT licensed. Device firmware and model files are supplied separately.
