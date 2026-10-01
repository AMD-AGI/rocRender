/* SPDX-License-Identifier: MIT
 * Empirical resource baselines, never hardware-spec peaks. Inspect profiler
 * counters and generated ISA before attributing traffic to HBM/L2 or operations
 * to VALU/LDS. Device event cadence is not host API latency.
 */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void check(hipError_t result)
{
   if (result != hipSuccess) {
      std::fprintf(stderr, "%s\n", hipGetErrorString(result));
      std::exit(1);
   }
}

__global__ void empty_kernel() {}

__global__ void copy_kernel(const unsigned *source, unsigned *dest, size_t count)
{
   for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        i < count; i += gridDim.x * (size_t)blockDim.x)
      dest[i] = source[i];
}

__global__ void fill_kernel(unsigned *dest, size_t count)
{
   for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        i < count; i += gridDim.x * (size_t)blockDim.x)
      dest[i] = 0x12345678;
}

/* A caller-sized cache candidate: volatile prevents hoisting repeated reads.
 * It is L2 only when counter evidence establishes the actual hit hierarchy.
 */
__global__ void cache_read_kernel(const volatile unsigned *source,
                                  unsigned *dest, unsigned words, unsigned rounds)
{
   unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
   unsigned sum = 0;
   for (unsigned round = 0; round < rounds; round++)
      sum += source[(id + round * 256) % words];
   dest[id] = sum;
}

__global__ void lds_kernel(unsigned *dest, unsigned rounds)
{
   __shared__ volatile unsigned shared[256];
   unsigned lane = threadIdx.x;
   shared[lane] = lane;
   __syncthreads();
   unsigned sum = 0;
   for (unsigned round = 0; round < rounds; round++) {
      unsigned value = shared[lane];
      shared[lane] = value + 1;
      sum += value;
   }
   dest[blockIdx.x * 256 + lane] = sum;
}

__global__ void fp32_kernel(float *dest, unsigned rounds)
{
   unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
   float value[8];
   for (unsigned i = 0; i < 8; i++) value[i] = 1.f + (id & 15) * .001f + i * .01f;
   for (unsigned round = 0; round < rounds; round++) {
#pragma unroll
      for (unsigned i = 0; i < 8; i++) value[i] = fmaf(value[i], .9999f, .0001f);
   }
   float sum = 0;
   for (unsigned i = 0; i < 8; i++) sum += value[i];
   dest[id] = sum;
}

__global__ void atomic_kernel(unsigned *dest, unsigned rounds, bool contended)
{
   unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
   unsigned *target = dest + (contended ? blockIdx.x : id);
   for (unsigned round = 0; round < rounds; round++) atomicAdd(target, 1u);
}

__global__ void shuffle_kernel(unsigned *dest, unsigned rounds)
{
   unsigned value = threadIdx.x & 63;
   for (unsigned round = 0; round < rounds; round++)
      value = __shfl(value, ((threadIdx.x & 63) + 1) & 63, 64);
   dest[blockIdx.x * 256 + threadIdx.x] = value;
}

/* Nine samples after three warmups. Rates count explicit logical operations,
 * not measured physical memory traffic. No latency is added to these durations.
 */
template <typename Launch>
static void measure(const char *name, const char *unit, double demand,
                     unsigned repeats, hipStream_t stream, Launch launch)
{
   hipEvent_t begin, end;
   check(hipEventCreate(&begin));check(hipEventCreate(&end));
   std::vector<double> samples;
   for (unsigned sample = 0; sample < 12; sample++) {
      check(hipEventRecord(begin, stream));
      for (unsigned i = 0; i < repeats; i++) { launch(); check(hipGetLastError()); }
      check(hipEventRecord(end, stream));check(hipEventSynchronize(end));
      float ms;check(hipEventElapsedTime(&ms, begin, end));
      double duration = ms * 1e6 / repeats;
      if (!(duration > 0) || !std::isfinite(duration)) {
         std::fprintf(stderr, "invalid event duration for %s\n", name);
         std::exit(4);
      }
      if (sample >= 3) samples.push_back(duration);
   }
   std::sort(samples.begin(), samples.end());
   double median = samples[samples.size() / 2];
   if (!(median > 0) || !std::isfinite(median)) std::exit(4);
   std::printf("%s,%s,%.0f,%.3f,%.3f,%.3f,%.3f\n", name, unit, demand,
               median, samples.front(), samples.back(), demand * 1e9 / median);
   check(hipEventDestroy(begin));check(hipEventDestroy(end));
}

static bool parse_bytes(const char *text, unsigned long long maximum,
                         unsigned long long *value)
{
   if (!text || !*text)
      return false;
   for (const char *p = text; *p; p++)
      if (*p < '0' || *p > '9')
         return false;
   errno = 0;
   char *end = nullptr;
   unsigned long long parsed = std::strtoull(text, &end, 10);
   if (errno || !end || *end || !parsed || parsed > maximum)
      return false;
   *value = parsed;
   return true;
}

int main(int argc, char **argv)
{
   unsigned long long large_value = 268435456, cache_value = 1048576;
   if (argc > 4 ||
       (argc > 1 && !parse_bytes(argv[1], SIZE_MAX / 2, &large_value)) ||
       (argc > 2 && !parse_bytes(argv[2], UINT_MAX, &cache_value)) ||
       (argc > 3 && std::string(argv[3]) != "--smoke")) {
      std::fprintf(stderr, "invalid byte counts or mode\n");return 2;
   }
   size_t bytes = (size_t)large_value;
   unsigned cache_bytes = (unsigned)cache_value;
   bool smoke = argc > 3;
   if (bytes < 65536 || bytes % 4 || cache_bytes % 4)
      return 2;
   hipDeviceProp_t properties;
   check(hipGetDeviceProperties(&properties, 0));
   if (properties.warpSize != 64) {
      std::fprintf(stderr, "shuffle baseline requires wave64\n");return 2;
   }
   unsigned blocks = smoke ? 4 : properties.multiProcessorCount * 8;
   unsigned threads = blocks * 256, rounds = smoke ? 8 : 256;
   unsigned repeats = smoke ? 2 : 32;
   hipStream_t stream;check(hipStreamCreate(&stream));
   unsigned *source, *dest, *cache, *counters;
   float *fp;
   check(hipMalloc(&source, bytes));check(hipMalloc(&dest, bytes));
   check(hipMalloc(&cache, cache_bytes));check(hipMalloc(&counters, threads * 4));
   check(hipMalloc(&fp, threads * 4));
   check(hipMemset(source, 0x5a, bytes));check(hipMemset(cache, 0x5a, cache_bytes));
   std::printf("# device=%s architecture=%s wave=%d working_set_bytes=%zu cache_candidate_bytes=%u smoke=%u\n",
               properties.name, properties.gcnArchName, properties.warpSize, bytes, cache_bytes, smoke);
   std::puts("# HIP-event device-stream timing; logical demand, not physical counters; 9 samples after 3 warmups");
   std::puts("name,unit,demand_per_iteration,median_ns,min_ns,max_ns,units_per_second");
   measure("large_copy_candidate", "logical_read_write_bytes", 2.0 * bytes, repeats, stream, [&] {
      hipLaunchKernelGGL(copy_kernel, dim3(blocks), dim3(256), 0, stream, source, dest, bytes / 4);
   });
   unsigned value;
   for (size_t offset : {size_t(0), bytes / 8, bytes / 4 - 1}) {
      check(hipMemcpy(&value, dest + offset, 4, hipMemcpyDeviceToHost));
      if (value != 0x5a5a5a5a) return 3;
   }
   measure("large_fill_candidate", "logical_write_bytes", bytes, repeats, stream, [&] {
      hipLaunchKernelGGL(fill_kernel, dim3(blocks), dim3(256), 0, stream, dest, bytes / 4);
   });
   check(hipMemcpy(&value, dest, 4, hipMemcpyDeviceToHost));if (value != 0x12345678) return 3;
   measure("cache_read_candidate", "logical_read_bytes", (double)threads * rounds * 4, repeats, stream, [&] {
      hipLaunchKernelGGL(cache_read_kernel, dim3(blocks), dim3(256), 0, stream, cache, counters, cache_bytes / 4, rounds);
   });
   check(hipMemcpy(&value, counters, 4, hipMemcpyDeviceToHost));
   if (value != unsigned(0x5a5a5a5au * rounds)) return 3;
   measure("lds_read_write", "logical_lds_bytes", (double)threads * rounds * 8, repeats, stream, [&] {
      hipLaunchKernelGGL(lds_kernel, dim3(blocks), dim3(256), 0, stream, counters, rounds);
   });
   check(hipMemcpy(&value, counters, 4, hipMemcpyDeviceToHost));if (value != rounds * (rounds - 1) / 2) return 3;
   measure("fp32_eight_accumulator_fma", "fp32_ops", (double)threads * rounds * 16, repeats, stream, [&] {
      hipLaunchKernelGGL(fp32_kernel, dim3(blocks), dim3(256), 0, stream, fp, rounds);
   });
   float fp_value;check(hipMemcpy(&fp_value, fp, 4, hipMemcpyDeviceToHost));if (!std::isfinite(fp_value) || fp_value <= 0) return 3;
   for (bool contended : {false, true}) {
      check(hipMemsetAsync(counters, 0, threads * 4, stream));
      measure(contended ? "atomic_per_block_contended" : "atomic_per_lane", "atomic_add_ops",
              (double)threads * rounds, repeats, stream, [&] {
         hipLaunchKernelGGL(atomic_kernel, dim3(blocks), dim3(256), 0, stream, counters, rounds, contended);
      });
      check(hipMemcpy(&value, counters, 4, hipMemcpyDeviceToHost));
      unsigned expected = 12 * repeats * rounds * (contended ? 256 : 1);
      if (value != expected) return 3;
   }
   measure("shuffle_wave64", "lane_shuffle_ops", (double)threads * rounds, repeats, stream, [&] {
      hipLaunchKernelGGL(shuffle_kernel, dim3(blocks), dim3(256), 0, stream, counters, rounds);
   });
   check(hipMemcpy(&value, counters, 4, hipMemcpyDeviceToHost));if (value != (rounds & 63)) return 3;
   measure("empty_launch", "launches", 1, repeats, stream, [&] {
      hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(64), 0, stream);
   });
   hipGraph_t graph;hipGraphExec_t executable;
   check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
   hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(64), 0, stream);
   check(hipStreamEndCapture(stream, &graph));
   check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
   measure("single_empty_node_graph_replay", "graph_replays", 1, repeats, stream, [&] {
      check(hipGraphLaunch(executable, stream));
   });
   void *host;check(hipHostMalloc(&host, 65536));std::memset(host, 0x3c, 65536);
   for (unsigned small_bytes : {64u, 4096u, 65536u}) {
      char name[64];std::snprintf(name, sizeof(name), "pinned_h2d_%u", small_bytes);
      measure(name, "h2d_bytes", small_bytes, repeats, stream, [&] {
         check(hipMemcpyAsync(dest, host, small_bytes, hipMemcpyHostToDevice, stream));
      });
   }
   check(hipMemcpy(&value, dest, 4, hipMemcpyDeviceToHost));if (value != 0x3c3c3c3c) return 3;
   check(hipHostFree(host));check(hipGraphExecDestroy(executable));check(hipGraphDestroy(graph));
   check(hipFree(source));check(hipFree(dest));check(hipFree(cache));
   check(hipFree(counters));check(hipFree(fp));check(hipStreamDestroy(stream));
   std::puts("# PASS correctness checks; attribution to physical resources still requires profiler evidence");
}
