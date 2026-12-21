// Peak arithmetic and memory rates of the GB10 GPU, one JSON line per measurement.
//   nvcc -O3 -arch=sm_121 gb10_peaks.cu -o gb10_peaks && ./gb10_peaks
// Arithmetic kernels keep every operand in registers, so memory never limits them. Each block
// also reads its SM's cycle counter, which gives the clock and the rate per SM per cycle.
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

constexpr int SMS = 48, THREADS = 1024, BLOCKS = 2 * SMS, REPEATS = 10;
#define CK(x) do { cudaError_t e = (x); if (e) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

struct Add { using T = float; static constexpr int flops = 1; __device__ static float f(float x, float a, float b) { return x + b; } };
struct Fma { using T = float; static constexpr int flops = 2; __device__ static float f(float x, float a, float b) { return fmaf(x, a, b); } };
struct Exp { using T = float; static constexpr int flops = 1; __device__ static float f(float x, float a, float b) { return expf(x * a); } };
struct Rsqrt{ using T = float; static constexpr int flops = 1; __device__ static float f(float x, float a, float b) { return rsqrtf(x); } };
struct Div { using T = float; static constexpr int flops = 1; __device__ static float f(float x, float a, float b) { return a / x; } };

struct Fma64 { using T = double; static constexpr int flops = 2; __device__ static double f(double x, double a, double b) { return fma(x, a, b); } };
struct Mad32 { using T = int; static constexpr int flops = 2; __device__ static int f(int x, int a, int b) { return x * a + b; } };
// Two 16-bit numbers packed in one register.
struct Fma16 { using T = unsigned; static constexpr int flops = 4; __device__ static unsigned f(unsigned x, unsigned a, unsigned b) {
  asm volatile("fma.rn.f16x2 %0,%0,%1,%2;" : "+r"(x) : "r"(a), "r"(b)); return x; } };
struct FmaB16 { using T = unsigned; static constexpr int flops = 4; __device__ static unsigned f(unsigned x, unsigned a, unsigned b) {
  asm volatile("fma.rn.bf16x2 %0,%0,%1,%2;" : "+r"(x) : "r"(a), "r"(b)); return x; } };

template <class Op> __global__ void scalar(int iters, typename Op::T a, typename Op::T b, float* sink, long long* cyc) {
  typename Op::T x[8];
  for (int i = 0; i < 8; i++) x[i] = 1.0f + 0.001f * (threadIdx.x + i);
  long long t0 = clock64();
  for (int n = 0; n < iters; n++) {
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
      for (int i = 0; i < 8; i++) x[i] = Op::f(x[i], a, b);
  }
  long long t1 = clock64();
  float s = 0;
  for (int i = 0; i < 8; i++) s += x[i];
  if (s == 12345.678f) *sink = s;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

// One warp computes D += A @ B with fp32 accumulation. A is 16xK, B is Kx8 and D is 16x8,
// with K = 16 for bf16 and fp16 and K = 32 for fp8. Each thread holds 4 A, 2 B and 4 D registers.
enum Type { BF16, FP16, FP8 };
#define MMA(SHAPE, T) asm volatile("mma.sync.aligned." SHAPE ".row.col.f32." T "." T ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
  : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3]) \
  : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]))
template <Type TY> __global__ void tensor(int iters, unsigned a, unsigned b, float* sink, long long* cyc) {
  float d[4][4];
  for (auto& r : d) for (float& v : r) v = threadIdx.x;
  unsigned A[4] = {a, a ^ 0x80000000u, a ^ 0x8000u, a}, B[2] = {b, b ^ 0x80008000u};
  long long t0 = clock64();
  for (int n = 0; n < iters; n++) {
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        if constexpr (TY == BF16) MMA("m16n8k16", "bf16");
        else if constexpr (TY == FP16) MMA("m16n8k16", "f16");
        else MMA("m16n8k32", "e4m3");
      }
  }
  long long t1 = clock64();
  float s = 0;
  for (auto& r : d) for (float v : r) s += v;
  if (s == 12345.678f) *sink = s;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

// Every block sweeps the whole buffer `passes` times in 16-byte loads.
__global__ void read_buf(const float4* p, size_t n, int passes, float* sink) {
  float s = 0;
  size_t stride = (size_t)gridDim.x * blockDim.x, me = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < passes; k++)
    for (size_t i = (me + (size_t)k * 7919 * blockDim.x) % stride; i < n; i += stride) {
      float4 v = p[i];
      s += v.x + v.y + v.z + v.w;
    }
  if (s == 12345.678f) *sink = s;
}

template <class F> double median_ms(F launch) {
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  launch(); launch(); launch();
  std::vector<float> t;
  for (int i = 0; i < REPEATS; i++) {
    cudaEventRecord(a); launch(); cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  return (t[REPEATS / 2 - 1] + t[REPEATS / 2]) / 2;
}

float* sink; long long* cyc;

template <class F> void arith(const char* name, double ops, F launch) {
  double ms = median_ms(launch);
  std::vector<long long> c(BLOCKS);
  CK(cudaMemcpy(c.data(), cyc, BLOCKS * 8, cudaMemcpyDeviceToHost));
  double cycles = *std::max_element(c.begin(), c.end()), ghz = cycles / ms / 1e6;
  printf("{\"kind\":\"arith\",\"op\":\"%s\",\"ms\":%.3f,\"tera_per_s\":%.3f,\"sm_ghz\":%.3f,\"per_sm_per_cycle\":%.2f}\n",
         name, ms, ops / ms / 1e9, ghz, ops / cycles / SMS);
  fflush(stdout);
}

int main() {
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("{\"kind\":\"device\",\"name\":\"%s\",\"sms\":%d,\"l2_bytes\":%d,\"shared_bytes\":%zu,\"regs_per_sm\":%d}\n",
         p.name, p.multiProcessorCount, p.l2CacheSize, p.sharedMemPerMultiprocessor, p.regsPerMultiprocessor);
  CK(cudaMalloc(&sink, 4)); CK(cudaMalloc(&cyc, BLOCKS * 8));
  const double T = (double)BLOCKS * THREADS, W = T / 32;
  int n = 60000;
#define SCALAR(Op, N, a, b) arith(#Op, T * (N) * 64. * Op::flops, [&] { scalar<Op><<<BLOCKS, THREADS>>>(N, a, b, sink, cyc); })
  SCALAR(Add, n, 0.f, 1e-3f); SCALAR(Fma, n, 0.999f, 1e-3f);
  SCALAR(Exp, n / 8, -0.5f, 0.f); SCALAR(Rsqrt, n / 8, 0.f, 0.f); SCALAR(Div, n / 8, 1.7f, 0.f);
  SCALAR(Fma64, n / 40, 0.999, 1e-3); SCALAR(Mad32, n / 2, 3, 7);
  SCALAR(Fma16, n, 0x3bf83bf8u, 0x10001000u); SCALAR(FmaB16, n, 0x3f7f3f7fu, 0x3a803a80u);
  int m = 60000;
  arith("tensor bf16", W * m * 16. * 4096, [&] { tensor<BF16><<<BLOCKS, THREADS>>>(m, 0x3f9d3f51, 0x3f123fa3, sink, cyc); });
  arith("tensor fp16", W * m * 16. * 4096, [&] { tensor<FP16><<<BLOCKS, THREADS>>>(m, 0x3cea3a88, 0x38903d18, sink, cyc); });
  arith("tensor fp8", W * m * 16. * 8192, [&] { tensor<FP8><<<BLOCKS, THREADS>>>(m, 0x3a3b3935, 0x36393d38, sink, cyc); });
  size_t big = 2ull << 30; float4* buf; CK(cudaMalloc(&buf, big)); CK(cudaMemset(buf, 0, big));
  for (size_t mib : {1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128, 512, 2048}) {
    size_t bytes = mib << 20; int passes = std::max<size_t>(1, (4ull << 30) / bytes);
    double ms = median_ms([&] { read_buf<<<BLOCKS * 2, 512>>>(buf, bytes / 16, passes, sink); });
    printf("{\"kind\":\"read\",\"mib\":%zu,\"gb_per_s\":%.1f}\n", mib, (double)bytes * passes / ms / 1e6);
    fflush(stdout);
  }
}
