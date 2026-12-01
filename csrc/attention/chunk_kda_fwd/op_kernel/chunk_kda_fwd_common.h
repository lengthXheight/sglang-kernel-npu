/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_varlen.h"
#include "kda_gate_cumsum_kernel.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/chunk_kda_fwd_prepare_arch35.h"
#include "arch35/chunk_kda_fwd_post_wu_arch35.h"
#include "arch35/chunk_kda_fwd_finalize_arch35.h"
#else
#include "chunk_kda_fwd_prepare.h"
#include "chunk_kda_fwd_post_wu.h"
#include "chunk_kda_fwd_finalize.h"
#endif

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/fwd_h/gemm/kernel/kda_fwd_h_kernel_arch35.hpp"
#else
#include "arch22/fwd_h/gemm/kernel/kda_fwd_h_kernel_arch22.hpp"
#endif

namespace KdaForward {

using namespace AscendC;

struct GateRuntimeTiling {
    int64_t batch;
    int64_t t;
    int64_t hv;
    int64_t k;
    int64_t rank;
    int64_t chunkSize;
    int64_t seqNum;
    int64_t hasCuSeqlens;
    int64_t hasALog;
    int64_t hasDtBias;
    int64_t dataType;
    int64_t useGateInKernel;
    int64_t safeGate;
    int64_t inputSequenceMajor;
    float lowerBound;
    int64_t usedCoreNum;
};

struct ChunkKdaFwdAddresses {
    GM_ADDR gk;
    GM_ADDR finalState;
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR vNew;
    GM_ADDR h;
    GM_ADDR qgScaled;
    GM_ADDR uSeed;
};

struct FwdHTilingView {
    int64_t batch;
    int64_t seqlen;
    int64_t kNumHead;
    int64_t vNumHead;
    int64_t kHeadDim;
    int64_t vHeadDim;
    int64_t chunkSize;
    bool useInitialState;
    bool storeFinalState;
    int64_t isVariedLen;
    int64_t shapeBatch;
    int64_t tokenBatch;
    int64_t vWorkspaceOffset;
    int64_t vUpdateWorkspaceOffset;
    int64_t kDecayWorkspaceOffset;
    int64_t hWorkspaceOffset;
    int64_t numSeqWorkspaceOffset;
    int64_t numChunksWorkspaceOffset;
    GM_ADDR devicePlan;
};

template <typename TilingData>
__aicore__ inline FwdHTilingView MakeFwdHTiling(const TilingData &tiling, GM_ADDR userWorkspace)
{
    constexpr bool persistFwdHStateInFp32 = true;
    return {
        tiling.isVarLen ? tiling.seqNum : tiling.batch,
        tiling.seqlen,
        tiling.vHeadNum,
        tiling.vHeadNum,
        tiling.kHeadDim,
        tiling.vHeadDim,
        tiling.chunkSize,
        tiling.hasInitialState,
        persistFwdHStateInFp32,
        tiling.isVarLen ? 1 : 0,
        tiling.isVarLen ? 1 : tiling.batch,
        tiling.isVarLen ? tiling.seqNum : 1,
        tiling.vWorkspaceOffset,
        tiling.vUpdateWorkspaceOffset,
        tiling.kDecayWorkspaceOffset,
        tiling.hWorkspaceOffset,
        tiling.numSeqWorkspaceOffset,
        tiling.numChunksWorkspaceOffset,
        tiling.boundaryMode == optiling::ChunkKdaBoundaryMode::DeviceVarlen ? userWorkspace + tiling.planWorkspaceOffset
                                                                          : nullptr,
    };
}

__aicore__ inline GM_ADDR ResolveStorage(GM_ADDR output, GM_ADDR userWorkspace, int64_t offset, bool storeOutput)
{
    return storeOutput ? output : userWorkspace + offset;
}

template <typename TilingData>
__aicore__ inline void WriteEmptySequenceStates(GM_ADDR initialState, GM_ADDR finalState,
                                                const __gm__ int64_t *prefix, const TilingData &tiling)
{
    constexpr uint32_t TILE_ELEMENTS = 1024;
    const uint32_t workers = GetBlockNum() * GetSubBlockNum();
    const int64_t elements = tiling.vHeadNum * tiling.kHeadDim * tiling.vHeadDim;
    GlobalTensor<float> input, output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(finalState));
    if (tiling.hasInitialState) {
        input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState));
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, TILE_ELEMENTS * sizeof(float));
    auto local = buffer.Get<float>();
    for (int64_t seq = GetBlockIdx(); seq < tiling.seqNum; seq += workers) {
        if (prefix[seq] != prefix[seq + 1]) {
            continue;
        }
        for (int64_t offset = 0; offset < elements; offset += TILE_ELEMENTS) {
            const uint32_t count = static_cast<uint32_t>(
                elements - offset < TILE_ELEMENTS ? elements - offset : TILE_ELEMENTS);
            const int64_t base = seq * elements + offset;
            if (tiling.hasInitialState) {
                DataCopy(local, input[base], count);
            } else {
                Duplicate(local, 0.0f, count);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(output[base], local, count);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

template <typename TilingData>
__aicore__ inline bool ResolveDeviceBounds(GM_ADDR &cuSeqlens, GM_ADDR &chunkIndices, GM_ADDR initialState,
                                           GM_ADDR finalState, GM_ADDR userWorkspace, TilingData &tiling)
{
    using optiling::ChunkKdaBoundaryMode;
    using namespace optiling::kda_plan;
    if (tiling.boundaryMode == ChunkKdaBoundaryMode::HostExact) {
        return true;
    }
    const bool isDense = tiling.boundaryMode == ChunkKdaBoundaryMode::DeviceDense;
    auto planAddress = userWorkspace + tiling.planWorkspaceOffset;
    auto planValues = reinterpret_cast<__gm__ int64_t *>(planAddress);
    GlobalTensor<int64_t> plan;
    plan.SetGlobalBuffer(planValues);
    bool isPlanner = false;
    if ASCEND_IS_AIV {
        isPlanner = GetBlockIdx() == 0 && GetSubBlockIdx() == 0;
        if (isPlanner) {
            GlobalTensor<int64_t> bounds;
            bounds.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cuSeqlens));
            DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(bounds);
            PipeBarrier<PIPE_ALL>();
            int64_t chunks = -1;
            if (bounds.GetValue(0) == 0) {
                if (isDense) {
                    chunks = bounds.GetValue(1) == tiling.seqlen ? tiling.totalChunks : -1;
                } else {
                    chunks = KdaVarlen::BuildChunkPlan(bounds, plan, tiling.seqNum, tiling.seqlen,
                                                      tiling.chunkSize, tiling.totalChunks);
                }
            }
            plan.SetValue(CHUNK_COUNT, chunks);
            PipeBarrier<PIPE_ALL>();
            DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(plan);
            PipeBarrier<PIPE_ALL>();
        }
    }
    SyncAll<false>();
    DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(plan);
    PipeBarrier<PIPE_ALL>();
    const int64_t chunks = plan.GetValue(CHUNK_COUNT);
    if (chunks <= 0) {
        // All cores have passed the barrier and will skip the compute pipeline.
        if (isPlanner) {
            Trap();
        }
        return false;
    }
    tiling.totalChunks = chunks;
    if (isDense) {
        cuSeqlens = nullptr;
        return true;
    }
    // The device path passes chunk triples in place of the optional index pairs.
    chunkIndices = planAddress + KdaVarlen::ChunkEntryOffset(tiling.seqNum) * sizeof(int64_t);
    if ASCEND_IS_AIV {
        if (tiling.storeFinalState && plan.GetValue(ACTIVE_COUNT) < tiling.seqNum) {
            WriteEmptySequenceStates(initialState, finalState, KdaVarlen::SequenceChunkPrefix(planValues), tiling);
        }
    }
    return true;
}

template <typename TilingData>
__aicore__ inline ChunkKdaFwdAddresses ResolveAddresses(GM_ADDR finalState, GM_ADDR gk, GM_ADDR w, GM_ADDR u,
                                                        GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
                                                        GM_ADDR userWorkspace, const TilingData &tiling)
{
    return {
        ResolveStorage(gk, userWorkspace, tiling.gkStorageOffset, tiling.storeGk),
        ResolveStorage(finalState, userWorkspace, tiling.finalStateStorageOffset, tiling.storeFinalState),
        ResolveStorage(w, userWorkspace, tiling.wStorageOffset, tiling.storeW),
        ResolveStorage(u, userWorkspace, tiling.uStorageOffset, tiling.storeU),
        ResolveStorage(qg, userWorkspace, tiling.qgStorageOffset, tiling.storeQG),
        ResolveStorage(kg, userWorkspace, tiling.kgStorageOffset, tiling.storeKg),
        ResolveStorage(vNew, userWorkspace, tiling.vNewStorageOffset, tiling.storeVNew),
        ResolveStorage(h, userWorkspace, tiling.hStorageOffset, tiling.storeH),
        userWorkspace + tiling.qgScaledOffset,
        userWorkspace + tiling.outputScratchOffset,
    };
}

template <typename TilingData>
__aicore__ inline GateRuntimeTiling MakeGateTiling(const TilingData &tiling)
{
    return {
        tiling.batch,
        tiling.seqlen,
        tiling.vHeadNum,
        tiling.kHeadDim,
        tiling.inputRank,
        tiling.chunkSize,
        tiling.seqNum,
        tiling.isVarLen ? 1 : 0,
        tiling.hasALog ? 1 : 0,
        tiling.hasDtBias ? 1 : 0,
        tiling.gateDataType,
        tiling.useGateInKernel ? 1 : 0,
        tiling.safeGate ? 1 : 0,
        tiling.inputSequenceMajor ? 1 : 0,
        tiling.lowerBound,
        tiling.gateUsedCoreNum,
    };
}

template <typename TilingData>
__aicore__ inline void RunGateCumsum(GM_ADDR g, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens, GM_ADDR gk,
                                     const TilingData &tiling)
{
    if (tiling.computeGateInPrepare) {
        return;
    }
    if ASCEND_IS_AIV {
        GateRuntimeTiling gateTiling = MakeGateTiling(tiling);
        TPipe gatePipe;
        if (gateTiling.dataType == 2) {
            KdaGateCumsum::DispatchKdaGateCumsum<float>(g, aLog, dtBias, cuSeqlens, gk, gateTiling, &gatePipe);
        } else if (gateTiling.dataType == 1) {
            KdaGateCumsum::DispatchKdaGateCumsum<bfloat16_t>(g, aLog, dtBias, cuSeqlens, gk, gateTiling, &gatePipe);
        } else {
            KdaGateCumsum::DispatchKdaGateCumsum<half>(g, aLog, dtBias, cuSeqlens, gk, gateTiling, &gatePipe);
        }
    }
}

template <bool SAFE_GATE, typename T, typename GK_T, typename TilingData, uint32_t COMPILE_BT, uint32_t COMPILE_K,
          uint32_t COMPILE_V>
__aicore__ inline void RunFrontEnd(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR aLog,
                                   GM_ADDR dtBias, GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
                                   GM_ADDR aqk, GM_ADDR akk, const ChunkKdaFwdAddresses &addresses,
                                   GM_ADDR userWorkspace, const TilingData &tiling, TPipe &pipe)
{
    RunGateCumsum(g, aLog, dtBias, cuSeqlens, addresses.gk, tiling);
    if (!tiling.computeGateInPrepare) {
        SyncAll<false>();
    }
    GM_ADDR uSeed = (tiling.fusePostWu || tiling.fusePostWuIntoFwdH) ? addresses.u : addresses.uSeed;
    GM_ADDR wSeed = addresses.w;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    if (!tiling.fusePostWu && !tiling.fusePostWuIntoFwdH) {
        // Arch35 PostWU reads the prepared W seed while producing W. Keep the
        // seed in the already-reserved PostWU workspace so output stores can
        // never overwrite seed rows that have not been consumed yet.
        wSeed = userWorkspace + tiling.postWuScratchOffset;
    }
#endif

    KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, GK_T, TilingData, COMPILE_BT, COMPILE_K, COMPILE_V>(
        q, k, v, addresses.gk, g, aLog, dtBias, beta, initialState, cuSeqlens, chunkIndices, aqk, akk, addresses.qg,
        addresses.qgScaled, wSeed, uSeed, addresses.kg, userWorkspace, tiling, pipe, tiling.storeQG);
    SyncAll<false>();
    pipe.Reset();

    if (!tiling.fusePostWu && !tiling.fusePostWuIntoFwdH) {
        KdaPostWu::RunChunkKdaPostWu<T, GK_T>(q, k, v, addresses.gk, beta, initialState, cuSeqlens, chunkIndices, wSeed,
                                              akk, uSeed, addresses.w, addresses.u, addresses.kg, addresses.vNew,
                                              userWorkspace, tiling, pipe);
        SyncAll<false>();
        pipe.Reset();
    }
}

template <typename T, typename TileShapes, typename TilingData>
__aicore__ inline void RunFwdH(GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
                               const ChunkKdaFwdAddresses &addresses, GM_ADDR userWorkspace, const TilingData &tiling)
{
    using FwdHKernel = Catlass::Gemm::Kernel::KdaFwdHKernel<T, float, float, float, TileShapes, true, false, true>;
    const auto fwdHTiling = MakeFwdHTiling(tiling, userWorkspace);
    FwdHKernel stateOp;
    stateOp.InitFromData(addresses.kg, addresses.w, addresses.u, addresses.gk, addresses.gk, initialState, cuSeqlens,
                         chunkIndices, addresses.h, addresses.vNew, addresses.finalState, fwdHTiling,
                         userWorkspace + tiling.fwdHWorkspaceBaseOffset);
    stateOp.Process();
}

template <typename T, typename TilingData>
__aicore__ inline void RunGenericBackEnd(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR initialState,
                                         GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR aqk, GM_ADDR attnOut,
                                         const ChunkKdaFwdAddresses &addresses, GM_ADDR userWorkspace,
                                         const TilingData &tiling)
{
    if (tiling.vHeadDim > 128) {
        RunFwdH<T, Catlass::Gemm::Kernel::KdaFwdHTileShapes256>(initialState, cuSeqlens, chunkIndices, addresses,
                                                                userWorkspace, tiling);
    } else {
        RunFwdH<T, Catlass::Gemm::Kernel::KdaFwdHTileShapes128>(initialState, cuSeqlens, chunkIndices, addresses,
                                                                userWorkspace, tiling);
    }
    SyncAll<false>();
    TPipe pipe;
    KdaFinalize::RunChunkKdaOutput<T, float>(q, k, v, addresses.gk, beta, initialState, cuSeqlens, chunkIndices,
                                             addresses.qgScaled, aqk, addresses.vNew, addresses.h, attnOut,
                                             userWorkspace, tiling, pipe);
}

template <typename T, typename TilingData>
__aicore__ inline void RunGenericBackEnd(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR initialState,
                                         GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR aqk, GM_ADDR attnOut,
                                         const ChunkKdaFwdAddresses &addresses, GM_ADDR userWorkspace,
                                         const TilingData &tiling, TPipe &pipe)
{
    if (tiling.vHeadDim > 128) {
        RunFwdH<T, Catlass::Gemm::Kernel::KdaFwdHTileShapes256>(initialState, cuSeqlens, chunkIndices, addresses,
                                                                userWorkspace, tiling);
    } else {
        RunFwdH<T, Catlass::Gemm::Kernel::KdaFwdHTileShapes128>(initialState, cuSeqlens, chunkIndices, addresses,
                                                                userWorkspace, tiling);
    }
    SyncAll<false>();
    KdaFinalize::RunChunkKdaOutput<T, float>(q, k, v, addresses.gk, beta, initialState, cuSeqlens, chunkIndices,
                                             addresses.qgScaled, aqk, addresses.vNew, addresses.h, attnOut,
                                             userWorkspace, tiling, pipe);
}

template <bool SAFE_GATE, typename T, typename TilingData, uint32_t COMPILE_BT, uint32_t COMPILE_K, uint32_t COMPILE_V>
__aicore__ inline void RunGeneric(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR aLog,
                                  GM_ADDR dtBias, GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
                                  GM_ADDR attnOut, GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w,
                                  GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h, GM_ADDR userWorkspace,
                                  const TilingData &tiling)
{
    const auto addresses = ResolveAddresses(finalState, gk, w, u, qg, kg, vNew, h, userWorkspace, tiling);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    TPipe pipe;
    RunFrontEnd<SAFE_GATE, T, float, TilingData, COMPILE_BT, COMPILE_K, COMPILE_V>(
        q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens, chunkIndices, aqk, akk, addresses, userWorkspace,
        tiling, pipe);
    if (!tiling.isVarLen && tiling.seqlen % tiling.chunkSize == 0) {
        pipe.Destroy();
        RunGenericBackEnd<T, TilingData>(q, k, v, beta, initialState, cuSeqlens, chunkIndices, aqk, attnOut, addresses,
                                         userWorkspace, tiling);
    } else {
        RunGenericBackEnd<T, TilingData>(q, k, v, beta, initialState, cuSeqlens, chunkIndices, aqk, attnOut, addresses,
                                         userWorkspace, tiling, pipe);
    }
#else
    {
        TPipe pipe;
        RunFrontEnd<SAFE_GATE, T, float, TilingData, COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens, chunkIndices, aqk, akk, addresses, userWorkspace,
            tiling, pipe);
    }
    RunGenericBackEnd<T, TilingData>(q, k, v, beta, initialState, cuSeqlens, chunkIndices, aqk, attnOut, addresses,
                                     userWorkspace, tiling);
#endif
}

}  // namespace KdaForward
