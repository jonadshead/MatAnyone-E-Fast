#include "frame_entry_kernels.h"

#include "kernel_common.h"

namespace mae
{
namespace
{
// The twelve values of block (by, bx): its four pixels one after the other, normalised. Pixels
// outside the image are zeros of the frame, which normalise to the bias.
__device__ __forceinline__ void blockValues(unsigned char const* image, FrameEntryParams const& p, int by, int bx,
    float* v)
{
    float rgb[4][3];
#pragma unroll
    for (int q = 0; q < 4; ++q) ldFrame(image, p.frame, 2 * by + (q >> 1), 2 * bx + (q & 1), rgb[q]);
#pragma unroll
    for (int q = 0; q < 4; ++q)
    {
#pragma unroll
        for (int c = 0; c < 3; ++c) v[q * 3 + c] = fmaf(rgb[q][c], p.scale[c], p.bias[c]);
    }
}

// FP16, channels last (TensorRT's HWC8: the twelve channels padded to sixteen): one thread per
// block, whose 32 bytes are two 16-byte stores. The threads of a warp lie next to each other
// along a row, in the image and in the output.
__global__ void kFrameEntryPacked(unsigned char const* image, __half* out, FrameEntryParams p, Strides so)
{
    int bx = blockIdx.x * blockDim.x + threadIdx.x, by = blockIdx.y * blockDim.y + threadIdx.y;
    int w2 = p.w >> 1;
    if (bx >= w2 || by >= (p.h >> 1)) return;
    float v[16];
    blockValues(image, p, by, bx, v);
    v[12] = v[13] = v[14] = v[15] = 0.0f; // the padding channels
    __half* at = out + (static_cast<size_t>(by) * w2 + bx) * so.pixel;
    st16(at, pack8(v));
    st16(at + 8, pack8(v + 8));
}

// Any other layout or type: one thread per block, one value at a time.
template <typename T>
__global__ void kFrameEntry(unsigned char const* image, T* out, FrameEntryParams p, Strides so)
{
    int bx = blockIdx.x * blockDim.x + threadIdx.x, by = blockIdx.y * blockDim.y + threadIdx.y;
    int w2 = p.w >> 1;
    if (bx >= w2 || by >= (p.h >> 1)) return;
    float v[12];
    blockValues(image, p, by, bx, v);
    size_t at = (static_cast<size_t>(by) * w2 + bx) * so.pixel;
#pragma unroll
    for (int i = 0; i < 12; ++i) stT(out, at + i * so.channel, v[i]);
}
} // namespace

char const* frameEntryUnsupported(FrameEntryParams const& p)
{
    if (p.h < 2 || p.w < 2 || p.h % 2 || p.w % 2) return "the frame's size must be even";
    if (!frameFits(p.frame, p.h, p.w)) return "the image does not lie inside the frame";
    if (static_cast<long long>(p.h) * p.w * 4 > 0x7fffffffLL) return "the frame is too large";
    return nullptr;
}

int frameEntryEnqueue(FrameEntryParams const& p, void const* image, void* out, Strides outStrides,
    cudaStream_t stream)
{
    unsigned char const* bytes = static_cast<unsigned char const*>(image);
    int h2 = p.h / 2, w2 = p.w / 2;
    dim3 block(64, 4), grid((w2 + 63) / 64, (h2 + 3) / 4);
    if (p.half && packedLayout(outStrides) && outStrides.pixel == 16)
        kFrameEntryPacked<<<grid, block, 0, stream>>>(bytes, static_cast<__half*>(out), p, outStrides);
    else if (p.half)
        kFrameEntry<__half><<<grid, block, 0, stream>>>(bytes, static_cast<__half*>(out), p, outStrides);
    else
        kFrameEntry<float><<<grid, block, 0, stream>>>(bytes, static_cast<float*>(out), p, outStrides);
    return static_cast<int>(cudaGetLastError());
}
} // namespace mae
