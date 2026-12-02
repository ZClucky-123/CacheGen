#include "common.cuh"
#include "huffman_kernel.cuh"
#include <climits>

at::Tensor huffman_restore(const at::Tensor& body, const at::Tensor& lookup,
                           at::Tensor final, int start, int tokens,
                           int classes_at, int offsets_at, int data_at) {
    cuda_contiguous(body, at::kByte);
    cuda_contiguous(lookup, at::kShort);
    cuda_contiguous(final, at::kHalf);
    TORCH_CHECK(final.dim() == 5 && final.size(1) == 2 && tokens > 0 && start >= 0 &&
                tokens <= final.size(3) - start && final.device() == body.device() &&
                final.device() == lookup.device(), "invalid Huffman output");
    const int64_t layers = final.size(0), heads = final.size(2), dim = final.size(4);
    const int64_t channels = 2 * layers * heads * dim;
    const int64_t streams = channels * ((int64_t(tokens) + 127) / 128);
    TORCH_CHECK(channels > 0 && streams <= INT_MAX - 127 && body.numel() <= INT_MAX &&
                classes_at >= 4 + 4 * layers * tokens &&
                offsets_at >= classes_at + channels && offsets_at % 4 == 0 &&
                data_at == offsets_at + 4 * (streams + 1) && data_at < body.numel() &&
                lookup.numel() >= 1024 && lookup.numel() <= 45 * 1024 &&
                lookup.numel() % 1024 == 0, "invalid Huffman input sections");
    const c10::cuda::CUDAGuard guard(final.device());
    auto stream = c10::cuda::getCurrentCUDAStream(final.get_device()).stream();
    auto error = at::zeros({}, final.options().dtype(at::kInt));
    cachegen_huffman_q3<<<(streams + 127) / 128, 128, 0, stream>>>(
        body.data_ptr<uint8_t>(), reinterpret_cast<const unsigned short*>(lookup.data_ptr<int16_t>()),
        reinterpret_cast<unsigned short*>(final.data_ptr<at::Half>()), error.data_ptr<int>(),
        layers, heads, dim, final.size(3), start, tokens, classes_at, offsets_at, data_at,
        body.numel(), lookup.numel() / 1024);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return error;
}
