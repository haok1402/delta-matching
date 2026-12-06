#pragma once

#include "cuda_check.h"
#include "flash_bwd_postprocess_kernel.h"
#include "epilogue_bwd.hpp"
#include "copy_sm90_bulk_reduce.hpp"

namespace flash {

template <class TileShape, class ArchTag, int Threads>
struct GqaFoldFp32Epilogue : CollectiveEpilogueBwdGQA<TileShape, float, ArchTag, Threads, false, false> {
    using Base = CollectiveEpilogueBwdGQA<TileShape, float, ArchTag, Threads, false, false>;
    using typename Base::Params;
    static constexpr int kElements = Base::kBlockN * Base::kHeadDim;
    static constexpr int kBytes = kElements * sizeof(float);

    struct TensorStorage : cute::aligned_struct<1024> {
        cute::array_aligned<float, kElements, 1024> dk;
        cute::array_aligned<float, kElements, 1024> dv;
    };

    template <class Storage, class Fragment, class TiledMma>
    CUTLASS_DEVICE void store(Params const& params, Fragment const& dk, Fragment const& dv,
                              Storage& storage, TiledMma, int thread,
                              cute::tuple<int32_t, int32_t, int32_t> const& coord) {
        auto& tile = storage.tensors.epilogue;
        auto sk = cute::make_tensor(cute::make_smem_ptr(tile.dk.data()), typename Base::SmemLayoutdKVaccum{});
        auto sv = cute::make_tensor(cute::make_smem_ptr(tile.dv.data()), typename Base::SmemLayoutdKVaccum{});
        auto copy = typename Base::R2STiledCopydKVaccum{};
        auto slice = copy.get_thread_slice(thread);
        auto ks = slice.partition_D(sk);
        auto vs = slice.partition_D(sv);
        // Mainloop operands and reduction tiles reuse shared memory.
        flash::named_barrier_sync(Threads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        cute::copy(copy, slice.retile_S(dk), ks);
        cute::copy(copy, slice.retile_S(dv), vs);
        cutlass::arch::fence_view_async_shared();
        flash::named_barrier_sync(Threads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        if (thread == 0) {
            auto [n, h, b] = coord;
            int kh = params.qhead_per_khead_divmod.divide(h);
            int64_t idx = ((int64_t(b) * cute::get<1>(params.shape_dKaccum) + kh)
                           * cute::get<0>(params.shape_dKaccum)) + n * kElements;
            constexpr auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_LAST);
            cute::SM90_BULK_REDUCE_ADD::copy(tile.dk.data(), params.ptr_dKaccum + idx, kBytes, hint);
            cute::SM90_BULK_REDUCE_ADD::copy(tile.dv.data(), params.ptr_dVaccum + idx, kBytes, hint);
            cute::tma_store_arrive();
            cute::tma_store_wait<0>();
        }
    }
};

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
