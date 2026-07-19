// Copyright (c) EfficientMoE.
// SPDX-License-Identifier: Apache-2.0

// EfficientMoE Team

#include "expert_module.h"
// #include "memory/caching_allocator.h"
#include "utils/cuda_utils.h"
#include "utils/logger.h"
#include "kernel/fused_moe_mlp.h"

// Staging-buffer row capacity per MoEMLP instance. Instances exist per
// (device x dispatcher thread), not per expert (see ExpertDispatcher's
// modules_), so raising this is cheap: ~13MB per instance at 1024 rows
// for Qwen3-30B shapes. Batches larger than this are handled by the
// slice loop in forward(), so this is a performance knob, not a limit.
static const int64_t kMaxTokens = 1024;

void ExpertNode::SetTensorsFromBlob(const torch::Device& device) {
  auto expert_type = static_cast<ExpertType>(this->expert_type);
  switch (expert_type) {
    case ExpertType::NllbMoeDenseActDense:
      reinterpret_cast<NllbMoeDenseActDense*>(module)->SetTensorsFromBlob(
          node->device_memory_ptr, node->tensor_ids, device);
      break;
    case ExpertType::FSGPTMoeDenseActDense:
      reinterpret_cast<FSGPTMoEDenseActDense*>(module)->SetTensorsFromBlob(
          node->device_memory_ptr, node->tensor_ids, device);
      break;
    case ExpertType::MixtralMoeDenseActDense:
      reinterpret_cast<MixtralMoEDenseActDense*>(module)->SetTensorsFromBlob(
          node->device_memory_ptr, node->tensor_ids, device);
      break;
    case ExpertType::DeepSeekMoeDenseActDense:
      reinterpret_cast<DeepSeekMoEDenseActDense*>(module)->SetTensorsFromBlob(
          node->device_memory_ptr, node->tensor_ids, device);
      break;
    default:
      assert(false);
  }
}

MoEMLP::MoEMLP(int dtype, int expert_type) {
  auto tensor_dtype = dtype_to_torch(dtype);
  auto options = torch::TensorOptions().dtype(tensor_dtype).device(torch::kCPU);

  expert_type_ = expert_type;
  dtype_ = dtype;

  for (int i = 0; i < 8; i++) {
    buffer_.push_back(torch::zeros({1}, options));
  }
  for (int i = 0; i < 4; i++) {
    param_.push_back(torch::zeros({1}, options));
  }
}

void MoEMLP::SetTensorsFromIds(const std::vector<std::uint32_t>& tensor_ids) {
  int device = at::cuda::current_device();
  auto options = torch::TensorOptions()
                     .dtype(dtype_to_torch(dtype_))
                     .device(CUDA_DEVICE(device));

  // Safety: exec_state is FETCHING/EXECUTING throughout forward(), so the
  // expert's GPU memory cannot be evicted until OutputFunc resets to IDLE.
  std::vector<std::vector<int64_t>> tensor_shapes;
  for (size_t i = 0; i < tensor_ids.size(); i++) {
    auto& tensor = kTensorIndex->find(tensor_ids[i])->second.tensor;
    tensor_shapes.push_back(tensor.sizes().vec());
    param_[i].set_data(tensor);
  }

  if (!param_init_) {
    auto allocator = c10::DeviceCachingAllocator::get(device);

    int64_t hdim = tensor_shapes[0][1];
    int64_t idim = tensor_shapes[0][0];

    std::vector<std::vector<int64_t>> data_shapes;
    data_shapes.push_back({kMaxTokens, hdim});
    data_shapes.push_back({kMaxTokens, hdim});

    for (size_t i = 0; i < tensor_shapes.size(); i++) {
      data_shapes.push_back({kMaxTokens, idim});
    }

    for (size_t i = 0; i < data_shapes.size(); i++) {
      auto data_shape = data_shapes[i];
      auto data_size = torch_shape_size(data_shape, dtype_);
      void* buffer_ptr = allocator->allocate(data_size);
      buffer_[i].set_data(torch::from_blob(buffer_ptr, data_shape,
                                           DoNothingDeleter<void>{}, options));
      DLOG_TRACE("MoEMLP::SetTensorsFromIds: buffer_ tensor", i, "data_shape",
                 data_shape, "data_size", data_size, "device",
                 buffer_[i].device().str());
    }
    param_init_ = true;
  }

  assert(param_init_ == true);
  assert(param_set_ == false);
  param_set_ = true;
}

torch::Tensor MoEMLP::forward(torch::Tensor hidden_states,
                              cudaStream_t stream) {
  DLOG_FATAL_IF(param_set_ == false, "param_set_ should be true");
  DLOG_FATAL_IF(param_init_ == false, "param_init_ should be true");

  auto& input_ = buffer_[0];
  auto& output_ = buffer_[1];

  int64_t batch_size = hidden_states.size(0);
  int64_t hdim = hidden_states.size(1);

  DLOG_FATAL_IF(batch_size <= 0, "batch_size should be > 0, but got",
                batch_size);

  // Dynamically reshape all 2-D staging buffers to the given row count,
  // avoiding computation on padded rows. Underlying memory is unchanged.
  auto reshape_rows = [](std::vector<torch::Tensor>& buffers, int64_t rows) {
    for (auto& buffer : buffers) {
      if (buffer.sizes().vec().size() != 2) continue;
      if (buffer.size(0) == rows) continue;
      buffer.set_data(torch::from_blob(
          buffer.data_ptr(), {rows, buffer.size(1)}, DoNothingDeleter<void>{},
          torch::TensorOptions().dtype(buffer.dtype()).device(
              CUDA_DEVICE(at::cuda::current_device()))));
    }
  };

  // Batches larger than the staging buffers (big prefill chunks whose
  // tokens route heavily to one expert) are processed in kMaxTokens-row
  // slices reusing the same buffers, so arbitrary chunk sizes are safe.
  auto output = torch::empty({batch_size, hdim}, output_.options());
  auto elem_size = hidden_states.element_size();
  const char* src_base = static_cast<const char*>(hidden_states.data_ptr());
  char* dst_base = static_cast<char*>(output.data_ptr());

  for (int64_t offset = 0; offset < batch_size; offset += kMaxTokens) {
    int64_t rows = std::min(kMaxTokens, batch_size - offset);
    cudaMemcpyAsync(input_.data_ptr(), src_base + offset * hdim * elem_size,
                    rows * hdim * elem_size, cudaMemcpyDeviceToDevice, stream);
    reshape_rows(buffer_, rows);
    cudaStreamSynchronize(stream);

    ForwardHelper(stream);

    // Guard: the fused CUTLASS MoE GEMMs very rarely emit a non-finite
    // element from finite inputs+weights — a nondeterministic,
    // timing-dependent miscomputation (CUDA launch-blocking masks it
    // entirely, pointing at a race/uninitialized-read rather than the
    // GEMM's numerics). NOT caused by the arch tag: ArchTag=Sm80 is the
    // correct, standard choice on Sm86 hardware (e.g. A40) too — Sm80,
    // Sm86, and Sm89 share the same Ampere tensor-op kernel, and nvcc's
    // -gencode=arch=compute_86,code=sm_86 already produces native Sm86
    // codegen (confirmed by CUTLASS maintainers,
    // github.com/NVIDIA/cutlass/issues/1181). The true root cause is still
    // open; likely suspects are a stale/uninitialized read of the
    // intermediate gate_buf/fused_out staging buffers or a stream-ordering
    // gap between the three chained GEMMs at small M. Even a single nan
    // here enters the residual stream, poisons that token's KV for all
    // later layers, and ultimately crashes the sampler's multinomial.
    // nan_to_num_ is a cheap unconditional elementwise pass that
    // neutralizes it (dropping one rare token's expert contribution)
    // instead of letting it propagate — keep this guard regardless of
    // whether the root cause above is ever pinned down.
    output_.nan_to_num_(0.0, 0.0, 0.0);
    cudaStreamSynchronize(stream);

    cudaMemcpyAsync(dst_base + offset * hdim * elem_size, output_.data_ptr(),
                    rows * hdim * elem_size, cudaMemcpyDeviceToDevice, stream);
  }
  cudaStreamSynchronize(stream);
  param_set_ = false;

  // Restore buffers to kMaxTokens shape for the next invocation.
  reshape_rows(buffer_, kMaxTokens);

  return output;
}

void MoEMLP::ForwardHelper(cudaStream_t stream) {
  torch::NoGradGuard no_grad;
  auto& input = buffer_[0];
  auto& output = buffer_[1];

  if (expert_type_ == NLLB_MOE_DENSE_ACT_DENSE) {
    auto& fc1 = param_[0];
    auto& fc2 = param_[1];
    output.copy_(
        torch::matmul(torch::relu(torch::matmul(input, fc1.transpose(0, 1))),
                      fc2.transpose(0, 1)));
    return;
  }

  if (expert_type_ == DEEPSEEK_MOE_DENSE_ACT_DENSE ||
      expert_type_ == MIXTRAL_MOE_DENSE_ACT_DENSE) {
    auto& gate_proj = param_[0];
    auto& up_proj =
        (expert_type_ == DEEPSEEK_MOE_DENSE_ACT_DENSE) ? param_[1] : param_[2];
    auto& down_proj =
        (expert_type_ == DEEPSEEK_MOE_DENSE_ACT_DENSE) ? param_[2] : param_[1];

    auto& gate_out = buffer_[2];
    auto& fused_out = buffer_[3];

    fused_moe_ffn_into(input, gate_proj, up_proj, down_proj, gate_out,
                       fused_out, output, stream);
    return;
  }
  DLOG_FATAL("MoEMLP::forward: expert_type not supported", expert_type_);
}
