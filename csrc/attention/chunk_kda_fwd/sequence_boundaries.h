#pragma once

#include <ATen/ATen.h>

namespace sgl_kda {

inline int64_t CountVarlenChunks(const at::Tensor &cuSeqlens, const c10::optional<at::Tensor> &cuSeqlensHost,
                                 int64_t seqlen, int64_t chunkSize)
{
    const bool hasHostCu = cuSeqlensHost.has_value() && cuSeqlensHost->defined();
    if (hasHostCu) {
        TORCH_CHECK(cuSeqlensHost->is_cpu() && cuSeqlensHost->scalar_type() == at::kLong,
                    "chunk_kda_fwd: cu_seqlens_host must be a CPU int64 tensor");
        TORCH_CHECK(cuSeqlensHost->numel() == cuSeqlens.numel(),
                    "chunk_kda_fwd: cu_seqlens_host must match cu_seqlens shape");
    }
    // Sizing and validation share the same snapshot, including for device-only callers.
    const at::Tensor bounds = (hasHostCu ? *cuSeqlensHost : cuSeqlens.cpu()).contiguous();
    const auto *offsets = bounds.data_ptr<int64_t>();
    TORCH_CHECK(offsets[0] == 0, "chunk_kda_fwd: cu_seqlens[0] must be 0");
    TORCH_CHECK(offsets[bounds.numel() - 1] == seqlen,
                "chunk_kda_fwd: cu_seqlens last element must equal the sequence length");
    int64_t chunks = 0;
    for (int64_t i = 1; i < bounds.numel(); ++i) {
        TORCH_CHECK(offsets[i] >= offsets[i - 1] && offsets[i] <= seqlen,
                    "chunk_kda_fwd: cu_seqlens must be nondecreasing");
        const int64_t length = offsets[i] - offsets[i - 1];
        chunks += length / chunkSize + (length % chunkSize != 0);
    }
    return chunks;
}

}  // namespace sgl_kda
