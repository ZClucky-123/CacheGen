// Header also compiled by the dependency-light GPU regression on Windows.
extern "C" __global__ void cachegen_huffman_q3(
    const unsigned char* body, const unsigned short* lookup, unsigned short* final,
    int* error, int layers, int heads, int dim, int total, int start, int tokens,
    int classes_at, int offsets_at, int data_at, int body_size, int books) {
    const int channels = heads * dim;
    const int streams = 2 * layers * channels;
    const int sid = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = streams * ((tokens + 127) / 128);
    if (sid >= count) return;
    const int plane_channel = sid % streams;
    const int plane = plane_channel / channels;
    const int channel = plane_channel % channels;
    const unsigned int begin_token = 128 * (sid / streams);
    const unsigned int end_token = min(begin_token + 128, (unsigned int)tokens);
    const unsigned int book = body[classes_at + plane_channel];
    const unsigned int* offsets = reinterpret_cast<const unsigned int*>(body + offsets_at);
    const unsigned int begin = offsets[sid];
    const unsigned int end = offsets[sid + 1];
    if (book >= books || begin >= end || end > (unsigned int)(body_size - data_at) ||
        end - begin > 160) {
        atomicExch(error, 1);
        return;
    }
    const unsigned char* data = body + data_at + begin;
    const unsigned short* scales = reinterpret_cast<const unsigned short*>(body + 4);
    const unsigned int size = end - begin;
    unsigned int bit = 0;
    for (unsigned int token = begin_token; token < end_token; ++token) {
        unsigned int offset = bit / 8;
        if (offset >= size) {
            atomicExch(error, 1);
            return;
        }
        unsigned int word = data[offset];
        if (offset + 1 < size) word |= (unsigned int)data[offset + 1] << 8;
        if (offset + 2 < size) word |= (unsigned int)data[offset + 2] << 16;
        const unsigned short entry = lookup[(book << 10) + ((word >> (bit % 8)) & 1023)];
        const unsigned int width = entry >> 5;
        const int symbol = entry & 31;
        bit += width;
        if (!width || width > 10 || symbol > 30 || bit > size * 8) {
            atomicExch(error, 1);
            return;
        }
        float scale;
        asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(scales[plane * tokens + token]));
        const float value = __fmul_rn(__fdiv_rn(float(symbol - 15), 15.f), scale);
        unsigned short half_bits;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(half_bits) : "f"(value));
        const int layer_kv = (plane % layers) * 2 + plane / layers;
        const long long row = (long long)layer_kv * heads + channel / dim;
        final[(row * total + start + token) * dim + channel % dim] = half_bits;
    }
    if ((bit + 7) / 8 != size || ((bit % 8) && (data[size - 1] >> (bit % 8)))) {
        atomicExch(error, 1);
    }
}
