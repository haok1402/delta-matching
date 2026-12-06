#pragma once

#include "cuda_check.h"
#include "flash_bwd_postprocess_kernel.h"

namespace flash {

template <class Epilogue, class TiledMma>
__global__ void gqa_fold_float_output(float const* accum, float* output, int heads, int seq) {
    constexpr int N = Epilogue::kBlockN;
    constexpr int D = Epilogue::kHeadDim;
    int64_t offset = ((int64_t(blockIdx.z) * heads + blockIdx.y) * seq + blockIdx.x * N) * D;
    auto src = cute::make_tensor(cute::make_gmem_ptr(accum + offset), typename Epilogue::SmemLayoutdKVaccum{});
    auto tile = cute::Shape<cute::Int<D>, cute::Int<N>>{};
    TiledMma mma;
    auto thread_mma = mma.get_thread_slice(threadIdx.x);
    auto coord = thread_mma.partition_C(cute::make_identity_tensor(tile));
    auto values = cute::partition_fragment_C(mma, tile);
    auto copy = typename Epilogue::R2STiledCopydKVaccum{};
    auto thread_copy = copy.get_thread_slice(threadIdx.x);
    auto in = thread_copy.partition_S(src);
    auto regs = thread_copy.retile_D(values);
    cute::copy(copy, in, regs);
    #pragma unroll
    for (int i = 0; i < cute::size(values); ++i) {
        auto [col, row] = coord(i);
        output[offset + row * D + col] = values(i);
    }
}

template <class Epilogue, class TiledMma, class Element, class ArchTag>
void convert_gqa_fold(Flash_bwd_fp8_params const& params, cudaStream_t stream) {
    constexpr int N = Epilogue::kBlockN;
    constexpr int D = Epilogue::kHeadDim;
    int const seqlen = params.seqlen_k;
    int const head_stride = seqlen * D;
    int64_t const batch_stride = int64_t(params.h_k) * head_stride;
    // K and V are adjacent in the accumulator and output storage.
    int const batches = 2 * params.b;
    dim3 grid(seqlen / N, params.h_k, batches);
    if (params.gqa_fp32_output) {
        gqa_fold_float_output<Epilogue, TiledMma><<<grid, Epilogue::NumEpilogueThreads, 0, stream>>>(
            static_cast<float const*>(params.dk_accum_ptr), static_cast<float*>(params.dk_ptr),
            params.h_k, seqlen);
        CHECK_CUDA_KERNEL_LAUNCH();
        return;
    }

    using TileShape = cute::Shape<cute::Int<N>, cute::Int<D>>;
    using Convert = FlashAttnBwdPostprocessConvertdQ<TileShape, Element, float, ArchTag,
        Epilogue::NumEpilogueThreads, TiledMma, true /*swapAB*/>;
    typename Convert::Arguments args{
        static_cast<float const*>(params.dk_accum_ptr),
        {head_stride, params.h_k, batches},
        {cute::_1{}, head_stride, batch_stride},
        static_cast<Element*>(params.dk_ptr),
        {seqlen, D, params.h_k, batches},
        {D, cute::_1{}, head_stride, batch_stride},
        1.f, nullptr, nullptr,
    };
    auto epilogue_params = Convert::to_underlying_arguments(args);
    CHECK_CUDA(cudaFuncSetAttribute(cutlass::device_kernel<Convert>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, Convert::SharedStorageSize));
    CHECK_CUTLASS(cutlass::kernel_launch<Convert>(grid, Convert::MaxThreadsPerBlock,
                                                Convert::SharedStorageSize, stream, epilogue_params, false));
}

}  // namespace flash
