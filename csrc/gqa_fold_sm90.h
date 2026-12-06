#pragma once

#include "cute/arch/cluster_sm90.hpp"
#include "epilogue_bwd.hpp"
#include "tile_scheduler.hpp"

namespace flash {

// One CTA per query head. Neighboring CTAs in x own the same key tile and KV head.
template <int BlockN>
struct GqaFoldScheduler : SingleTileScheduler<false, false, false, BlockN> {
    using Base = SingleTileScheduler<false, false, false, BlockN>;
    using typename Base::Params;
    using typename Base::WorkTileInfo;
    using Base::Base;

    static dim3 get_grid_shape(Params const& params, int) {
        return {uint32_t(params.num_head), uint32_t(params.num_blocks), uint32_t(params.num_batch)};
    }

    template <bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const&) const {
        return {int(blockIdx.y), int(blockIdx.x), int(blockIdx.z), 0};
    }
};

template <class Base>
struct GqaFoldEpilogueSm90 {
    using Element = typename Base::Element;
    using TensorStorage = typename Base::TensorStorage;
    using Arguments = typename Base::Arguments;
    static constexpr bool Varlen = false;
    static constexpr int kThreads = Base::NumEpilogueThreads;
    static constexpr int kD = Base::kHeadDim;
    static constexpr int kN = get<1>(typename Base::TileShape_MNK{});

    struct Params {
        Element* dk;
        Element* dv;
        int seqlen;
        int heads_kv;
    };

    static Params to_underlying_arguments(Arguments const& args) {
        return {args.ptr_dK, args.ptr_dV, get<0>(args.shape_dK), get<2>(args.shape_dK)};
    }

    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const&) {}

    template <class Storage, class Fragment, class TiledMma>
    CUTLASS_DEVICE static void stage(Fragment const& dk, Fragment const& dv, Storage& storage,
                                    TiledMma mma, int thread) {
        // Match the per-head epilogue's BF16 round and its matrix stores.
        auto& smem = storage.tensors.epilogue;
        auto sk = as_position_independent_swizzle_tensor(
            make_tensor(make_smem_ptr(smem.smem_dk.data()), typename Base::SmemLayoutdKVt{}));
        auto sv = as_position_independent_swizzle_tensor(
            make_tensor(make_smem_ptr(smem.smem_dv.data()), typename Base::SmemLayoutdKVt{}));
        auto tiled_copy = make_tiled_copy_C(typename Base::SmemCopyAtomdKV{}, mma);
        auto copy_thread = tiled_copy.get_thread_slice(thread);
        auto rk = make_tensor_like<Element>(dk);
        auto rv = make_tensor_like<Element>(dv);
        flash::convert_type_out(dk, rk);
        flash::convert_type_out(dv, rv);
        // The same shared storage held the mainloop operands.
        flash::named_barrier_sync(kThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        cute::copy(tiled_copy, copy_thread.retile_S(rv), copy_thread.partition_D(sv));
        cute::copy(tiled_copy, copy_thread.retile_S(rk), copy_thread.partition_D(sk));
    }

    CUTLASS_DEVICE static void add_head(float (&acc)[8], uint32_t smem_address, int head) {
        uint32_t packed[4];
        uint32_t remote = cute::set_block_rank(smem_address, head);
        asm volatile("ld.shared::cluster.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(packed[0]), "=r"(packed[1]), "=r"(packed[2]), "=r"(packed[3]) : "r"(remote));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            add(acc[2 * i], __uint_as_float(packed[i] << 16));
            add(acc[2 * i + 1], __uint_as_float(packed[i] & 0xffff0000u));
        }
    }

    CUTLASS_DEVICE static void add(float& sum, float value) {
        // Keep ATen's rounding, including subnormals, under --use_fast_math.
        asm("add.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(value));
    }

    template <class Storage>
    CUTLASS_DEVICE static void fold(Params const& params, Storage& storage, int thread,
                                   int n_block, int head, int batch) {
        constexpr int kPack = 8;
        constexpr int kPacksPerTile = kN * kD / kPack;
        int const rank = cute::block_rank_in_cluster();
        int const group = cute::cluster_shape().x;
        auto& smem = storage.tensors.epilogue;
        for (int pack = rank * kThreads + thread; pack < 2 * kPacksPerTile; pack += group * kThreads) {
            bool const is_v = pack >= kPacksPerTile;
            int const elem = (pack % kPacksPerTile) * kPack;
            int const row = elem / kD;
            int const col = elem % kD;
            auto* base = is_v ? smem.smem_dv.data() : smem.smem_dk.data();
            auto tile = as_position_independent_swizzle_tensor(
                make_tensor(make_smem_ptr(base), typename Base::SmemLayoutdKV{}));
            uint32_t addr = cute::cast_smem_ptr_to_uint(&tile(row, col));

            // ATen's strided BF16 sum has four FP32 accumulators. Heads
            // r, r+4, ... feed accumulator r before the final left fold.
            float sum[kPack] = {};
            add_head(sum, addr, 0);
            for (int h = 4; h < group; h += 4) { add_head(sum, addr, h); }
            #pragma unroll
            for (int r = 1; r < 4; ++r) {
                float lane[kPack] = {};
                add_head(lane, addr, r);
                for (int h = r + 4; h < group; h += 4) { add_head(lane, addr, h); }
                #pragma unroll
                for (int i = 0; i < kPack; ++i) { add(sum[i], lane[i]); }
            }

            uint32_t out[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
                    : "=r"(out[i]) : "f"(sum[2 * i + 1]), "f"(sum[2 * i]));
            }
            auto* dst = is_v ? params.dv : params.dk;
            int64_t offset = ((int64_t(batch) * params.heads_kv + head) * params.seqlen + n_block * kN + row) * kD + col;
            reinterpret_cast<uint4*>(dst + offset)[0] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
};

}  // namespace flash
