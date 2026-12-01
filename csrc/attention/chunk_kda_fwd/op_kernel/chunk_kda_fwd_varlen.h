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

#include "chunk_kda_fwd_tiling_data.h"
#include "kernel_operator.h"

namespace KdaVarlen {

__aicore__ inline int64_t ActiveSequenceOffset(int64_t sequences)
{
    return optiling::kda_plan::HEADER_WORDS + sequences + 1;
}

__aicore__ inline int64_t ChunkEntryOffset(int64_t sequences)
{
    return ActiveSequenceOffset(sequences) + sequences;
}

__aicore__ inline const __gm__ int64_t *SequenceChunkPrefix(const __gm__ int64_t *plan)
{
    return plan + optiling::kda_plan::HEADER_WORDS;
}

__aicore__ inline const __gm__ int64_t *ActiveSequences(const __gm__ int64_t *plan, int64_t sequences)
{
    return plan + ActiveSequenceOffset(sequences);
}

__aicore__ inline int64_t BuildChunkPlan(const AscendC::GlobalTensor<int64_t> &bounds,
                                        AscendC::GlobalTensor<int64_t> &plan,
                                        int64_t sequences, int64_t tokens, int64_t chunkSize, int64_t capacity)
{
    using namespace optiling::kda_plan;
    const int64_t prefix = HEADER_WORDS;
    const int64_t active = ActiveSequenceOffset(sequences);
    const int64_t entries = ChunkEntryOffset(sequences);
    int64_t chunks = 0;
    int64_t activeCount = 0;
    int64_t begin = 0;
    plan.SetValue(prefix, 0);
    for (int64_t seq = 0; seq < sequences; ++seq) {
        const int64_t end = bounds.GetValue(seq + 1);
        if (end < begin || end > tokens) {
            return -1;
        }
        if (begin < end) {
            plan.SetValue(active + activeCount, seq);
            ++activeCount;
        }
        for (int64_t token = begin; token < end;) {
            if (chunks == capacity) {
                return -1;
            }
            const int64_t remaining = end - token;
            const int64_t count = remaining < chunkSize ? remaining : chunkSize;
            const int64_t entry = entries + chunks * CHUNK_WORDS;
            plan.SetValue(entry, seq);
            plan.SetValue(entry + 1, token);
            plan.SetValue(entry + 2, count);
            ++chunks;
            token += count;
        }
        plan.SetValue(prefix + seq + 1, chunks);
        begin = end;
    }
    if (begin != tokens) {
        return -1;
    }
    plan.SetValue(ACTIVE_COUNT, activeCount);
    return chunks;
}

__aicore__ inline bool ResolveChunkRange(const __gm__ int64_t *cuSeqlens, const __gm__ int64_t *chunkIndices,
                                         uint64_t seqNum, uint64_t totalTokens, uint64_t chunkSize, uint64_t flatChunk,
                                         uint64_t &seq, uint64_t &start, uint64_t &end, bool hasDevicePlan)
{
    if (hasDevicePlan) {
        const uint64_t entry = flatChunk * optiling::kda_plan::CHUNK_WORDS;
        seq = static_cast<uint64_t>(chunkIndices[entry]);
        start = static_cast<uint64_t>(chunkIndices[entry + 1]);
        end = start + static_cast<uint64_t>(chunkIndices[entry + 2]);
        return true;
    }
    if (cuSeqlens == nullptr || chunkSize == 0) {
        return false;
    }

    int64_t seqValue = -1;
    int64_t localChunkValue = -1;
    if (chunkIndices != nullptr) {
        const uint64_t metadataOffset = flatChunk * 2;
        seqValue = chunkIndices[metadataOffset];
        localChunkValue = chunkIndices[metadataOffset + 1];
    } else {
        uint64_t chunkPrefix = 0;
        for (uint64_t seqIdx = 0; seqIdx < seqNum; ++seqIdx) {
            const int64_t seqStart = cuSeqlens[seqIdx];
            const int64_t seqEnd = cuSeqlens[seqIdx + 1];
            if (seqStart < 0 || seqEnd < seqStart) {
                return false;
            }
            const uint64_t seqLength = static_cast<uint64_t>(seqEnd - seqStart);
            const uint64_t seqChunks = (seqLength + chunkSize - 1) / chunkSize;
            if (flatChunk < chunkPrefix + seqChunks) {
                seqValue = static_cast<int64_t>(seqIdx);
                localChunkValue = static_cast<int64_t>(flatChunk - chunkPrefix);
                break;
            }
            chunkPrefix += seqChunks;
        }
    }

    if (seqValue < 0 || localChunkValue < 0 || static_cast<uint64_t>(seqValue) >= seqNum) {
        return false;
    }
    const int64_t seqStartValue = cuSeqlens[seqValue];
    const int64_t seqEndValue = cuSeqlens[seqValue + 1];
    if (seqStartValue < 0 || seqEndValue < seqStartValue) {
        return false;
    }
    const uint64_t seqStart = static_cast<uint64_t>(seqStartValue);
    const uint64_t seqEnd = static_cast<uint64_t>(seqEndValue);
    const uint64_t localChunk = static_cast<uint64_t>(localChunkValue);
    start = seqStart + localChunk * chunkSize;
    if (start >= seqEnd || start >= totalTokens) {
        return false;
    }
    end = start + chunkSize;
    if (end > seqEnd) {
        end = seqEnd;
    }
    if (end > totalTokens) {
        return false;
    }
    seq = static_cast<uint64_t>(seqValue);
    return start < end;
}

}  // namespace KdaVarlen
