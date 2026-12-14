"""Streaming-read bandwidth ceiling of GPU 0: reads an 8 GiB buffer with 16-byte
loads over a grid of launch shapes, with 1 or 4 loads in flight per thread, and
prints the best rate against the A100 80GB PCIe spec (1940 GB/s). Needs cupy.

    python benchmark/sm80/bench_bandwidth_ceiling.py
"""

import statistics

import cupy as cp
import numpy as np

SRC = r"""
extern "C" __global__ void stream_read(const uint4* buf, unsigned long long n, unsigned int* out) {
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#if UNROLL == 4
    for (; i + 3 * stride < n; i += 4 * stride) {
        uint4 v0 = buf[i], v1 = buf[i + stride], v2 = buf[i + 2 * stride], v3 = buf[i + 3 * stride];
        a0 += v0.x ^ v0.y ^ v0.z ^ v0.w; a1 += v1.x ^ v1.y ^ v1.z ^ v1.w;
        a2 += v2.x ^ v2.y ^ v2.z ^ v2.w; a3 += v3.x ^ v3.y ^ v3.z ^ v3.w;
    }
#endif
    for (; i < n; i += stride) { uint4 v = buf[i]; a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w; }
    if ((a0 + a1 + a2 + a3) == 0x12345677u) out[0] = a0;  // never taken: keeps the loads alive
}
"""
dev = cp.cuda.Device(0)
sms = dev.attributes["MultiProcessorCount"]
print("SMs", sms, "L2 bytes", dev.attributes.get("L2CacheSize"))
GB = 8 << 30
buf = cp.full(GB // 4, 0x01020304, dtype=cp.uint32)
n = GB // 16
out = cp.zeros(1, dtype=cp.uint32)
best = 0
for unroll in (1, 4):
    k = cp.RawKernel(SRC, "stream_read", options=(f"-DUNROLL={unroll}",))
    for threads in (128, 256, 512):
        for mult in (1, 2, 4, 8, 16):
            blocks = sms * mult
            for _ in range(10):
                k((blocks,), (threads,), (buf, np.uint64(n), out))
            ts = []
            for _ in range(5):
                e0, e1 = cp.cuda.Event(), cp.cuda.Event()
                e0.record()
                for _ in range(20):
                    k((blocks,), (threads,), (buf, np.uint64(n), out))
                e1.record()
                e1.synchronize()
                ts.append(cp.cuda.get_elapsed_time(e0, e1) / 20)
            med = statistics.median(ts)
            gbs = GB / 1e9 / (med / 1e3)
            best = max(best, gbs)
            print(
                f"unroll={unroll} threads={threads} blocks={blocks:5d}  {med:7.3f} ms  {gbs:7.1f} GB/s  sd {statistics.pstdev(ts):.3f}",
                flush=True,
            )
print(f"CEILING {best:.1f} GB/s = {best / 1940:.1%} of the 1940 GB/s spec")
