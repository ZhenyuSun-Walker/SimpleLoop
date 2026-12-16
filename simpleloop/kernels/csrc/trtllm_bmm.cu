// TRT-LLM-gen batched expert GEMMs (FlashInfer cubins) for checkpoint-precision MoE:
// block-scaled NVFP4 / MXFP8 expert weights x expert-sorted, tile-padded activations ->
// bf16, with an optional fp32 scale per output row:
//   out[r] = bf16((act[r] . weight[e(r)]) * row_scale[r] * expert_scale[e(r)])
// Built by FlashInfer's JIT against its TRT-LLM-gen MoE module (which holds the runner).
// The runner API usage follows vLLM's Inkling2 launcher (Apache-2.0), the reference for
// driving FlashInfer's batched GEMM with per-row scales.
#include <tvm/ffi/container/array.h>
#include <tvm_ffi_utils.h>

#include <map>
#include <memory>

#include "flashinfer/trtllm/batched_gemm/KernelRunner.h"

namespace simpleloop {

using tensorrt_llm::kernels::TrtllmGenBatchedGemmRunner;
using tensorrt_llm::kernels::TrtllmGenBatchedGemmRunnerOptions;
using tvm::ffi::Array;
using tvm::ffi::Optional;
namespace btg = batchedGemm::trtllm::gen;

namespace {

// One runner per (format, token tile): the weights are the transposed MMA's M operand
// (rows shuffled for its epilogue), the routed activation rows its N tiles.
TrtllmGenBatchedGemmRunner& runner(bool nvfp4, int64_t tile) {
  static std::map<std::pair<bool, int64_t>, std::unique_ptr<TrtllmGenBatchedGemmRunner>> runners;
  auto& r = runners[{nvfp4, tile}];
  if (!r) {
    TrtllmGenBatchedGemmRunnerOptions o{};
    o.dtypeA = o.dtypeB = nvfp4 ? btg::Dtype::E2m1 : btg::Dtype::MxE4m3;
    o.dtypeC = btg::Dtype::Bfloat16;
    o.transposeMmaOutput = true;
    o.tileSize = static_cast<int32_t>(tile);
    o.epilogueTileM = 128;
    o.useShuffledMatrix = true;
    o.usePerTokenScaling = nvfp4;  // NVFP4: the per-row fp32 output scale
    o.perTokenSfDtype = nvfp4 ? btg::Dtype::Fp32 : btg::Dtype::Void;
    r = std::make_unique<TrtllmGenBatchedGemmRunner>(o);
  }
  return *r;
}

}  // namespace

// [config index, activation scale layout] pairs of the configs that pass for this runner.
Array<int64_t> bmm_configs(bool nvfp4, int64_t tile) {
  auto& r = runner(nvfp4, tile);
  Array<int64_t> out;
  for (int64_t index : r.getPassingConfigIndices()) {
    out.push_back(index);
    out.push_back(static_cast<int64_t>(r.getSfLayoutB(index)));
  }
  return out;
}

// Workspace bytes config ``index`` needs for [num_experts, n, k] weights and up to
// ``max_ctas`` tiles; -1 if it cannot run them.
int64_t bmm_workspace_size(bool nvfp4, int64_t tile, int64_t index, int64_t n, int64_t k, int64_t num_experts,
                           int64_t max_ctas) {
  auto& r = runner(nvfp4, tile);
  auto const rows = static_cast<int32_t>(max_ctas * tile);
  if (!r.isValidConfigIndex(index, rows, n, k, {}, rows, num_experts, max_ctas)) return -1;
  return r.getWorkspaceSizeInBytes(rows, n, k, {}, rows, num_experts, max_ctas, index);
}

// Tile i of the padded activations belongs to expert cta_to_expert[i] and its rows end at
// cta_row_limit[i]; num_ctas / num_padded_rows (device scalars) bound the launched tiles.
void bmm_run(bool nvfp4, int64_t tile, int64_t index, TensorView weight, TensorView weight_scale, TensorView act,
             TensorView act_scale, Optional<TensorView> row_scale, TensorView expert_scale, TensorView out,
             TensorView cta_to_expert, TensorView cta_row_limit, TensorView num_ctas, TensorView num_padded_rows,
             int64_t max_ctas) {
  auto const num_experts = static_cast<int32_t>(weight.size(0));
  auto const n = static_cast<int32_t>(weight.size(1));
  auto const k = static_cast<int32_t>(act.size(1) * (nvfp4 ? 2 : 1));
  auto const rows = static_cast<int32_t>(max_ctas * tile);
  TVM_FFI_ICHECK(act.size(0) >= rows && out.size(0) >= rows && out.size(1) == n);
  runner(nvfp4, tile).run(
      rows, n, k, {}, rows, num_experts, static_cast<int32_t>(max_ctas), act.data_ptr(), act_scale.data_ptr(),
      weight.data_ptr(), weight_scale.data_ptr(), row_scale.has_value() ? row_scale.value().data_ptr() : nullptr,
      /*perTokensSfB=*/nullptr, static_cast<float const*>(expert_scale.data_ptr()), /*scaleGateC=*/nullptr,
      /*bias=*/nullptr, /*alpha=*/nullptr, /*beta=*/nullptr, /*clampLimit=*/nullptr, out.data_ptr(),
      /*outSfC=*/nullptr, /*routeMap=*/nullptr, static_cast<int32_t const*>(num_padded_rows.data_ptr()),
      static_cast<int32_t const*>(cta_to_expert.data_ptr()), static_cast<int32_t const*>(cta_row_limit.data_ptr()),
      static_cast<int32_t const*>(num_ctas.data_ptr()), /*permutedIdxToBiasRowIdx=*/nullptr, /*workspace=*/nullptr,
      get_stream(act.device()), act.device().device_id, index, /*enable_pdl=*/true);
}

}  // namespace simpleloop

TVM_FFI_DLL_EXPORT_TYPED_FUNC(bmm_configs, simpleloop::bmm_configs);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(bmm_workspace_size, simpleloop::bmm_workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(bmm_run, simpleloop::bmm_run);
