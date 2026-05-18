#include <cuda_runtime.h>

// =============================================================================
// USER VERSION (commented out for comparison)
// =============================================================================
// __global__ void reverse_array(float* input, int N) {
//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i < N/2) {
//         float a = input[i];
//         float b = input[N-i-1];
//         input[i] = b;
//         input[N-i-1] = a;
//     }
// }
//
// extern "C" void solve(float* input, int N) {
//     int threadsPerBlock = 256;
//     int blocksPerGrid = ((N+1)/2 + threadsPerBlock - 1) / threadsPerBlock;
//
//     reverse_array<<<blocksPerGrid, threadsPerBlock>>>(input, N);
//     cudaDeviceSynchronize();
// }


// =============================================================================
// AI VERSION: float2 vectorized reverse (4 elements per thread)
// =============================================================================
// Interpretation note:
//   "2 elements per thread" could mean (a) literally do 2 swap pairs per
//   thread, i.e. handle positions {2t, 2t+1} per thread — but this breaks
//   warp coalescing (the warp reads stride-2 addresses, splitting one
//   128-byte transaction into two), so it actually slows down.
//
//   The useful interpretation is (b) use float2 vector loads/stores — each
//   thread reads ONE float2 (= 2 floats) from the front and ONE float2 from
//   the back, touching 4 elements total per thread but using packed 8-byte
//   memory ops. The warp's 32 threads now issue 32 float2 loads = 256 bytes
//   contiguous per side, which still coalesces and halves total instruction
//   count.
//
// Reverse layout twist:
//   Treating the array as float2 pairs, reversing the array means we (1)
//   swap the float2 element at position i with the one at position
//   (num_pairs - 1 - i), AND (2) swap .x / .y within each float2 so the
//   inner ordering is also reversed.
//
//   Example: [a, b, c, d] as float2 pairs is [(a,b), (c,d)].
//   Reversed should be [d, c, b, a] = [(d,c), (b,a)].
//   So the float2 at index 0 becomes "(d,c)" = the float2 at index 1 with
//   .x and .y swapped. Symmetric for index 1.
//
// Edge cases:
//   - N == 0 or N == 1: nothing to do.
//   - N odd: there's an unpaired middle element. Fall back to the scalar
//     kernel for the whole array (only N=1 in the test suite, so this is
//     a trivial path).
//   - N even but num_pairs odd (e.g. N=30 → 15 pairs): the middle pair
//     (i == j) doesn't swap with anyone but still needs its internal
//     .x/.y reversed in place. Handled with an `else if (i == j)` branch.

constexpr int BLOCK_SIZE = 256;

__global__ void reverse_array_f2(float* __restrict__ input, int N) {
    int num_pairs = N / 2;                       // number of float2 elements
    int half_pairs = (num_pairs + 1) / 2;        // includes middle when num_pairs is odd
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half_pairs) return;

    int j = num_pairs - 1 - i;
    float2* pairs = reinterpret_cast<float2*>(input);

    if (i < j) {
        float2 a = pairs[i];
        float2 b = pairs[j];
        pairs[i] = make_float2(b.y, b.x);
        pairs[j] = make_float2(a.y, a.x);
    } else {
        // i == j: middle pair (only when num_pairs is odd). Internal swap only.
        float2 mid = pairs[i];
        pairs[i] = make_float2(mid.y, mid.x);
    }
}

__global__ void reverse_array_scalar(float* __restrict__ input, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N / 2) {
        float a = input[i];
        float b = input[N - 1 - i];
        input[i] = b;
        input[N - 1 - i] = a;
    }
}

extern "C" void solve(float* input, int N) {
    if (N <= 1) {
        return;
    }
    if (N % 2 == 0) {
        int num_pairs = N / 2;
        int half_pairs = (num_pairs + 1) / 2;
        int blocks = (half_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
        reverse_array_f2<<<blocks, BLOCK_SIZE>>>(input, N);
    } else {
        int blocks = (N / 2 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        reverse_array_scalar<<<blocks, BLOCK_SIZE>>>(input, N);
    }
    cudaDeviceSynchronize();
}
