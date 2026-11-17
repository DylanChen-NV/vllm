// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Experimental same-node8-rank AG and BF16 RS using NCCL2.29 device LL.
// RS preserves an explicitly supplied Ring order with BF16 rounding per add.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>
#include <nccl_device.h>
#include <cstdint>
#include <cstdio>

namespace {
struct Context {
  ncclComm_t host;
  ncclDevComm device;
  ncclLLA2AHandle handle;
  int kind, blocks, threads, words, words_per_block;
  uint64_t ring_order;
};

__device__ __forceinline__ uint64_t add_bf16x4(uint64_t a, uint64_t b) {
  union Pack {
    uint64_t bits;
    __nv_bfloat162 pair[2];
  } x, y, z;
  x.bits = a;
  y.bits = b;
  z.pair[0] = __hadd2(x.pair[0], y.pair[0]);
  z.pair[1] = __hadd2(x.pair[1], y.pair[1]);
  return z.bits;
}

__global__ void dcp_direct_ll_ag(ncclDevComm comm, ncclLLA2AHandle handle,
                                 const uint64_t* input, uint64_t* output,
                                 int words, int words_per_block) {
  ncclCoopCta coop;
  ncclTeam team = ncclTeamLsa(comm);
  ncclLLA2ASession<ncclCoopCta> session(coop, comm, team, handle, blockIdx.x,
                                        words_per_block * team.nRanks);
  int begin = blockIdx.x * words_per_block;
  for (int i = threadIdx.x; i < words_per_block; i += blockDim.x) {
    int index = begin + i;
    session.bcast(team.rank * words_per_block + i,
                  index < words ? input[index] : 0);
  }
  coop.sync();
  for (int peer = 0; peer < team.nRanks; ++peer) {
    for (int i = threadIdx.x; i < words_per_block; i += blockDim.x) {
      uint64_t value =
          session.template recv<uint64_t>(peer * words_per_block + i);
      int index = begin + i;
      if (index < words) output[peer * words + index] = value;
    }
  }
  session.endEpoch(coop);
}

__global__ void dcp_direct_ll_rs(ncclDevComm comm, ncclLLA2AHandle handle,
                                 const uint64_t* input, uint64_t* output,
                                 int words, int words_per_block,
                                 uint64_t ring_order) {
  ncclCoopCta coop;
  ncclTeam team = ncclTeamLsa(comm);
  ncclLLA2ASession<ncclCoopCta> session(coop, comm, team, handle, blockIdx.x,
                                        words_per_block * team.nRanks);
  int begin = blockIdx.x * words_per_block;
  // Each source sends only the output shard owned by the target rank.
  // A self send makes the session's all-peer epoch/reuse contract explicit.
  for (int target = 0; target < team.nRanks; ++target) {
    for (int i = threadIdx.x; i < words_per_block; i += blockDim.x) {
      int index = begin + i;
      uint64_t value = index < words ? input[target * words + index] : 0;
      session.send(target, team.rank * words_per_block + i, value);
    }
  }
  coop.sync();
  int own_position = 0;
#pragma unroll
  for (int position = 0; position < 8; ++position)
    if (int((ring_order >> (8 * position)) & 255) == team.rank)
      own_position = position;
  for (int i = threadIdx.x; i < words_per_block; i += blockDim.x) {
    uint64_t accumulator = 0;
#pragma unroll
    for (int step = 1; step <= 8; ++step) {
      int source = int((ring_order >> (8 * ((own_position + step) % 8))) & 255);
      uint64_t value =
          session.template recv<uint64_t>(source * words_per_block + i);
      // NCCL Ring starts at the successor of the destination, ends at self.
      accumulator = step == 1 ? value : add_bf16x4(accumulator, value);
    }
    int index = begin + i;
    if (index < words) output[index] = accumulator;
  }
  session.endEpoch(coop);
}

int check_nccl(ncclResult_t result, const char* action) {
  if (result != ncclSuccess)
    fprintf(stderr, "DCP_DIRECT_LL %s: %s\n", action,
            ncclGetErrorString(result));
  return int(result);
}
}  // namespace

extern "C" int dcl_create(uint64_t* opaque, ncclComm_t host, size_t input_bytes,
                          int kind, int blocks, int threads,
                          uint64_t ring_order) {
  if (!opaque || !host || !input_bytes || (kind != 0 && kind != 1) ||
      blocks < 1 || blocks > 32 ||
      (threads != 32 && threads != 64 && threads != 128 && threads != 256))
    return -1;
  int output_words = int(input_bytes / (kind == 1 ? 64 : 8));
  if (input_bytes % (kind == 1 ? 64 : 8) || output_words < 1) return -1;
  unsigned seen = 0;
  for (int position = 0; position < 8; ++position) {
    unsigned rank = unsigned((ring_order >> (8 * position)) & 255);
    if (rank >= 8 || (seen & (1u << rank))) return -1;
    seen |= 1u << rank;
  }
  auto* context = new Context;
  context->host = host;
  context->kind = kind;
  context->blocks = blocks;
  context->threads = threads;
  context->words = output_words;
  context->ring_order = ring_order;
  context->words_per_block = (output_words + blocks - 1) / blocks;
  int slots =
      ncclLLA2ACalcSlots(context->words_per_block * 8, sizeof(uint64_t));
  ncclDevResourceRequirements resource{};
  int result = check_nccl(
      ncclLLA2ACreateRequirement(blocks, slots, &context->handle, &resource),
      "requirement");
  if (result) {
    delete context;
    return result;
  }
  ncclDevCommRequirements requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.resourceRequirementsList = &resource;
  result = check_nccl(ncclDevCommCreate(host, &requirements, &context->device),
                      "create");
  if (result) {
    delete context;
    return result;
  }
  if (context->device.lsaSize != 8 || context->device.nRanks != 8 ||
      context->device.lsaRank != context->device.rank) {
    check_nccl(ncclDevCommDestroy(host, &context->device),
               "unsupported topology cleanup");
    delete context;
    return -2;
  }
  *opaque = reinterpret_cast<uint64_t>(context);
  return 0;
}

extern "C" int dcl_launch(uint64_t opaque, uint64_t input, uint64_t output,
                          uint64_t stream) {
  auto* context = reinterpret_cast<Context*>(opaque);
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  if (context->kind == 0)
    dcp_direct_ll_ag<<<context->blocks, context->threads, 0, cuda_stream>>>(
        context->device, context->handle,
        reinterpret_cast<const uint64_t*>(input),
        reinterpret_cast<uint64_t*>(output), context->words,
        context->words_per_block);
  else
    dcp_direct_ll_rs<<<context->blocks, context->threads, 0, cuda_stream>>>(
        context->device, context->handle,
        reinterpret_cast<const uint64_t*>(input),
        reinterpret_cast<uint64_t*>(output), context->words,
        context->words_per_block, context->ring_order);
  cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess)
    fprintf(stderr, "DCP_DIRECT_LL launch: %s\n", cudaGetErrorString(error));
  return int(error);
}

extern "C" int dcl_destroy(uint64_t opaque) {
  auto* context = reinterpret_cast<Context*>(opaque);
  cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) return int(error);
  int result = check_nccl(ncclDevCommDestroy(context->host, &context->device),
                          "destroy");
  delete context;
  return result;
}
