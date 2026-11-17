// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Experimental TP8 BF16 SUM: direct RS with owner-independent Tree-chain
// arithmetic, followed by direct AG. No model hooks or production replacement.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>
#include <nccl_device.h>
#include <cstdint>
#include <cstdio>

namespace {
struct SharedAR {
  ncclComm_t host;
  ncclDevComm device;
  ncclLLA2AHandle rs, ag;
  int blocks, threads, words, pitch;
};

__device__ __forceinline__ uint64_t tree_add(uint64_t local, uint64_t child) {
  union Pack {
    uint64_t bits;
    __nv_bfloat162 pair[2];
  } a, b, c;
  a.bits = local;
  b.bits = child;
  // NCCL reduce-copy starts with the local source, then its child source.
  // Each addition rounds to BF16, with no FP32 accumulation/reassociation.
  c.pair[0] = __hadd2(a.pair[0], b.pair[0]);
  c.pair[1] = __hadd2(a.pair[1], b.pair[1]);
  return c.bits;
}

__device__ __forceinline__ void send_shards(ncclLLA2ASession<ncclCoopCta>& rs,
                                            ncclTeam team,
                                            const uint64_t* input, int words,
                                            int pitch) {
  int begin = blockIdx.x * pitch;
  for (int target = 0; target < 8; ++target)
    for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
      int index = begin + i;
      uint64_t value = index < words ? input[target * words + index] : 0;
      // Self traffic also makes the LL endEpoch all-peer contract explicit.
      rs.send(target, team.rank * pitch + i, value);
    }
}

__device__ __forceinline__ uint64_t
reduce_word(ncclLLA2ASession<ncclCoopCta>& rs, int i, int pitch) {
  uint64_t sum = rs.template recv<uint64_t>(7 * pitch + i);
#pragma unroll
  for (int source = 6; source >= 0; --source) {
    uint64_t value = rs.template recv<uint64_t>(source * pitch + i);
    sum = tree_add(value, sum);
  }
  return sum;
}

__global__ void shared_ar_direct_rs_tree_order(ncclDevComm comm,
                                               ncclLLA2AHandle handle,
                                               const uint64_t* input,
                                               uint64_t* shard, int words,
                                               int pitch) {
  ncclCoopCta coop;
  ncclTeam team = ncclTeamLsa(comm);
  ncclLLA2ASession<ncclCoopCta> rs(coop, comm, team, handle, blockIdx.x,
                                   pitch * 8);
  send_shards(rs, team, input, words, pitch);
  coop.sync();
  for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
    uint64_t sum = reduce_word(rs, i, pitch);
    int index = blockIdx.x * pitch + i;
    if (index < words) shard[index] = sum;
  }
  rs.endEpoch(coop);
}

__global__ void shared_ar_direct_ag(ncclDevComm comm, ncclLLA2AHandle handle,
                                    const uint64_t* shard, uint64_t* output,
                                    int words, int pitch) {
  ncclCoopCta coop;
  ncclTeam team = ncclTeamLsa(comm);
  ncclLLA2ASession<ncclCoopCta> ag(coop, comm, team, handle, blockIdx.x,
                                   pitch * 8);
  for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
    int index = blockIdx.x * pitch + i;
    ag.bcast(team.rank * pitch + i, index < words ? shard[index] : 0);
  }
  coop.sync();
  for (int peer = 0; peer < 8; ++peer)
    for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
      uint64_t sum = ag.template recv<uint64_t>(peer * pitch + i);
      int index = blockIdx.x * pitch + i;
      if (index < words) output[peer * words + index] = sum;
    }
  ag.endEpoch(coop);
}

__global__ void shared_ar_direct_fused_tree_order(
    ncclDevComm comm, ncclLLA2AHandle rs_handle, ncclLLA2AHandle ag_handle,
    const uint64_t* input, uint64_t* output, int words, int pitch) {
  ncclCoopCta coop;
  ncclTeam team = ncclTeamLsa(comm);
  ncclLLA2ASession<ncclCoopCta> ag(coop, comm, team, ag_handle, blockIdx.x,
                                   pitch * 8);
  {
    ncclLLA2ASession<ncclCoopCta> rs(coop, comm, team, rs_handle, blockIdx.x,
                                     pitch * 8);
    send_shards(rs, team, input, words, pitch);
    coop.sync();
    for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
      uint64_t sum = reduce_word(rs, i, pitch);
      // Each CTA forwards only the same slice it just reduced. No cross-CTA
      // barrier, intermediate global shard, or global phase barrier is needed.
      ag.bcast(team.rank * pitch + i, sum);
    }
    rs.endEpoch(coop);
  }
  coop.sync();
  for (int peer = 0; peer < 8; ++peer)
    for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
      uint64_t sum = ag.template recv<uint64_t>(peer * pitch + i);
      int index = blockIdx.x * pitch + i;
      if (index < words) output[peer * words + index] = sum;
    }
  ag.endEpoch(coop);
}

int check(ncclResult_t code, const char* what) {
  if (code != ncclSuccess)
    fprintf(stderr, "SHARED_AR %s: %s\n", what, ncclGetErrorString(code));
  return int(code);
}
}  // namespace

extern "C" int sar_create(uint64_t* opaque, ncclComm_t host, size_t bytes,
                          int blocks, int threads) {
  if (!opaque || !host || !bytes || bytes % 64 || blocks < 1 || blocks > 32 ||
      (threads != 32 && threads != 64 && threads != 128 && threads != 256))
    return -1;
  auto* ctx = new SharedAR;
  ctx->host = host;
  ctx->blocks = blocks;
  ctx->threads = threads;
  ctx->words = int(bytes / 64);
  ctx->pitch = (ctx->words + blocks - 1) / blocks;
  int slots = ncclLLA2ACalcSlots(ctx->pitch * 8, sizeof(uint64_t));
  ncclDevResourceRequirements rs_req{}, ag_req{};
  int result =
      check(ncclLLA2ACreateRequirement(blocks, slots, &ctx->rs, &rs_req),
            "RS requirement");
  if (!result)
    result = check(ncclLLA2ACreateRequirement(blocks, slots, &ctx->ag, &ag_req),
                   "AG requirement");
  if (result) {
    delete ctx;
    return result;
  }
  rs_req.next = &ag_req;
  ncclDevCommRequirements req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.resourceRequirementsList = &rs_req;
  result = check(ncclDevCommCreate(host, &req, &ctx->device), "create");
  if (result) {
    delete ctx;
    return result;
  }
  if (ctx->device.nRanks != 8 || ctx->device.lsaSize != 8 ||
      ctx->device.rank != ctx->device.lsaRank) {
    check(ncclDevCommDestroy(host, &ctx->device), "topology cleanup");
    delete ctx;
    return -2;
  }
  *opaque = reinterpret_cast<uint64_t>(ctx);
  return 0;
}

// Communicator handles must never cross two independently loaded NCCL copies.
extern "C" uint64_t sar_nccl_allreduce_symbol() {
  return reinterpret_cast<uint64_t>(&ncclAllReduce);
}

extern "C" int sar_launch(uint64_t opaque, uint64_t input, uint64_t output,
                          uint64_t shard, uint64_t stream, int fused) {
  if (!opaque || !input || !output || (!fused && !shard)) return -1;
  auto* ctx = reinterpret_cast<SharedAR*>(opaque);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  if (fused)
    shared_ar_direct_fused_tree_order<<<ctx->blocks, ctx->threads, 0, s>>>(
        ctx->device, ctx->rs, ctx->ag, reinterpret_cast<const uint64_t*>(input),
        reinterpret_cast<uint64_t*>(output), ctx->words, ctx->pitch);
  else {
    shared_ar_direct_rs_tree_order<<<ctx->blocks, ctx->threads, 0, s>>>(
        ctx->device, ctx->rs, reinterpret_cast<const uint64_t*>(input),
        reinterpret_cast<uint64_t*>(shard), ctx->words, ctx->pitch);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return int(error);
    shared_ar_direct_ag<<<ctx->blocks, ctx->threads, 0, s>>>(
        ctx->device, ctx->ag, reinterpret_cast<const uint64_t*>(shard),
        reinterpret_cast<uint64_t*>(output), ctx->words, ctx->pitch);
  }
  return int(cudaGetLastError());
}

extern "C" int sar_destroy(uint64_t opaque) {
  if (!opaque) return -1;
  auto* ctx = reinterpret_cast<SharedAR*>(opaque);
  cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) return int(error);
  int result = check(ncclDevCommDestroy(ctx->host, &ctx->device), "destroy");
  delete ctx;
  return result;
}
