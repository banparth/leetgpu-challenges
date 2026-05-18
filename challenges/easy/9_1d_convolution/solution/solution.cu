#include <cuda_runtime.h>

// =============================================================================
// USER VERSION (commented out for comparison)
// =============================================================================
// __global__ void convolution_1d_kernel(const float* __restrict__ input, const float* __restrict__ kernel, float* __restrict__ output,
//                                       int input_size, int kernel_size) {
//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     __shared__ float shared_kernel[2048];
//     __shared__ float shared_input[2400];
//
    //
    // for (int j = 0; j < 8; j++) {
    //     if (threadIdx.x*8 + j < kernel_size) {
    //         shared_kernel[threadIdx.x*8 + j] = kernel[threadIdx.x*8 + j];
    //     }
    // }
    // // 256 + 2048 = 2304
    // for (int j = 0; j < 9; j++) {
    //     if (blockIdx.x * blockDim.x + threadIdx.x*9 + j < input_size) {
    //         shared_input[threadIdx.x*9 + j] = input[blockIdx.x * blockDim.x + threadIdx.x*9 + j];
    //     }
    // }
    // ------------------------------------------------------
//
//     __syncthreads();
//     if (i < input_size - kernel_size + 1) {
//         float sum = 0.0f;
//         #pragma unroll 8
//         for (int j = 0; j < kernel_size; j++) {
//             sum += shared_input[threadIdx.x + j] * shared_kernel[j];
//         }
//         output[i] = sum;
//     }
// }


// =============================================================================
// AI VERSION: thread coarsening (each thread produces COARSEN outputs)
// =============================================================================
// Key changes vs. user version:
//   1. Each thread produces COARSEN=4 outputs instead of 1, with COARSEN
//      independent accumulators (sum0..sum3). This breaks the read-after-write
//      dependency chain on a single `sum` -- the compiler/scheduler now has 4
//      independent FMA chains to interleave, hiding the ~4-cycle FMA latency
//      and saturating multiple FP32 pipelines per SM.
//   2. Each shared_kernel[j] load is reused 4 times (once per accumulator)
//      while held in a register -- 4x less shared-memory traffic for kernel.
//   3. Thread t in block b owns *interleaved* output positions
//          { b*OUTPUTS_PER_BLOCK + t + i*BLOCK_SIZE  for i in 0..COARSEN }
//      instead of 4 adjacent outputs. This makes the output writes coalesced
//      (warp writes 32 consecutive floats per group) and keeps shared-memory
//      reads conflict-free (stride 1 across the warp on each accumulator).

constexpr int BLOCK_SIZE = 256;
constexpr int COARSEN = 4;
constexpr int OUTPUTS_PER_BLOCK = BLOCK_SIZE * COARSEN;
constexpr int MAX_KERNEL_SIZE = 2048;
constexpr int SHARED_INPUT_SIZE = OUTPUTS_PER_BLOCK + MAX_KERNEL_SIZE;

__global__ void convolution_1d_kernel(const float* __restrict__ input,
                                      const float* __restrict__ kernel,
                                      float* __restrict__ output,
                                      int input_size, int kernel_size) {
    __shared__ float shared_kernel[MAX_KERNEL_SIZE];
    __shared__ float shared_input[SHARED_INPUT_SIZE];

    int block_start = blockIdx.x * OUTPUTS_PER_BLOCK;
    int shared_input_needed = OUTPUTS_PER_BLOCK + kernel_size - 1;

    for (int k = threadIdx.x; k < kernel_size; k += BLOCK_SIZE) {
        shared_kernel[k] = kernel[k];
    }
    for (int k = threadIdx.x; k < shared_input_needed; k += BLOCK_SIZE) {
        int idx = block_start + k;
        if (idx < input_size) {
            shared_input[k] = input[idx];
        }
    }
    __syncthreads();

    int output_size = input_size - kernel_size + 1;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int base = threadIdx.x;

    #pragma unroll 8
    for (int j = 0; j < kernel_size; j++) {
        float kv = shared_kernel[j];
        sum0 += shared_input[base + 0 * BLOCK_SIZE + j] * kv;
        sum1 += shared_input[base + 1 * BLOCK_SIZE + j] * kv;
        sum2 += shared_input[base + 2 * BLOCK_SIZE + j] * kv;
        sum3 += shared_input[base + 3 * BLOCK_SIZE + j] * kv;
    }

    int o0 = block_start + threadIdx.x + 0 * BLOCK_SIZE;
    int o1 = block_start + threadIdx.x + 1 * BLOCK_SIZE;
    int o2 = block_start + threadIdx.x + 2 * BLOCK_SIZE;
    int o3 = block_start + threadIdx.x + 3 * BLOCK_SIZE;
    if (o0 < output_size) output[o0] = sum0;
    if (o1 < output_size) output[o1] = sum1;
    if (o2 < output_size) output[o2] = sum2;
    if (o3 < output_size) output[o3] = sum3;
}

extern "C" void solve(const float* input, const float* kernel, float* output, int input_size,
                      int kernel_size) {
    int output_size = input_size - kernel_size + 1;
    int blocksPerGrid = (output_size + OUTPUTS_PER_BLOCK - 1) / OUTPUTS_PER_BLOCK;

    convolution_1d_kernel<<<blocksPerGrid, BLOCK_SIZE>>>(input, kernel, output, input_size,
                                                         kernel_size);
    cudaDeviceSynchronize();
}
