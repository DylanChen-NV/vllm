// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Experimental per-communicator CTA configuration, using the public NCCL API.
#include <nccl.h>
#include <cstring>

extern "C" int dcc_create(void** output, int ranks, const void* id_bytes,
                          int rank, int ctas) {
  if (!output || !id_bytes || ranks != 8 || rank < 0 || rank >= 8 ||
      (ctas != 1 && ctas != 8))
    return -1;
  ncclUniqueId id;
  std::memcpy(&id, id_bytes, sizeof(id));
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 1;
  config.minCTAs = config.maxCTAs = ctas;
  config.commName =
      ctas == 8 ? "DCP_LL8_EXPERIMENT" : "SHARED_NATIVE1_EXPERIMENT";
  return int(ncclCommInitRankConfig(reinterpret_cast<ncclComm_t*>(output),
                                    ranks, id, rank, &config));
}
