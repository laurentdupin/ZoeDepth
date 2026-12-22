#include "gpu_model.h"
#include "inferbridge/native_harness_precision.h"
#include "inferbridge/native_harness_vulkan_initialization.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace zoe_native {
namespace {

bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() &&
        value.substr(value.size() - suffix.size()) == suffix;
}

bool use_half_precision(std::string_view name) {
    return ends_with(name, ".attn.qkv.weight") ||
        ends_with(name, ".attn.proj.weight") ||
        ends_with(name, ".mlp.fc1.weight") ||
        ends_with(name, ".mlp.fc2.weight");
}

}  // namespace

GpuModel::GpuModel(const ModelFile& model, VulkanContext& context) {
    variant_ = model.derivation().variant;
    tensors_.reserve(model.tensor_count());
    constexpr std::uint64_t compact_weight_memory_limit =
        13ull * 1024ull * 1024ull * 1024ull;
    const bool automatic_half = context.supports_float16() &&
        context.device_local_bytes() <= compact_weight_memory_limit;
    precision_ = inferbridge::native::require_supported_precision(
        inferbridge::native::requested_precision(),
        {true, context.supports_packed_int8_dot()},
        automatic_half ? inferbridge::native::Precision::fp16
                       : inferbridge::native::Precision::fp32);
    const bool compact_weights =
        inferbridge::native::uses_half_weights(precision_, context);
    const std::vector<std::string_view> tensor_names = model.tensor_names();
    inferbridge::native_harness::batch_vulkan_initialization_uploads(
        context, tensor_names,
        [&](std::string_view name) {
            const TensorView& source = model.tensor(name);
            return source.elements * sizeof(float);
        },
        [&](std::string_view name) {
        const TensorView& source = model.tensor(name);
        if (source.elements >
            std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::runtime_error(
                "model tensor is too large: " + std::string(name));
        }
        const bool int8_weight =
            precision_ == inferbridge::native::Precision::int8 &&
            ends_with(name, ".weight") && source.rank == 2 && source.dimensions[1] % 4u == 0u;
        const bool half_precision = compact_weights && !int8_weight &&
            (use_half_precision(name) || (source.rank == 4 &&
                name.find("patch_embed") == std::string_view::npos));
        const std::size_t bytes =
            static_cast<std::size_t>(source.elements) * sizeof(float);
        GpuTensor destination{
            int8_weight ? VulkanBuffer{}
                : half_precision
                ? inferbridge::native::create_half_weight_buffer(
                      context, source.data,
                      static_cast<std::size_t>(source.elements))
                : context.create_device_buffer(bytes),
            {},
            {},
            source.dimensions,
            source.rank,
            source.elements,
            half_precision,
        };
        if (!half_precision && !int8_weight) {
            context.upload(destination.buffer, source.data, bytes);
        }
        if (int8_weight) {
            inferbridge::native::create_int8_weight_buffers(
                context, source.data,
                static_cast<std::size_t>(source.dimensions[0]),
                static_cast<std::size_t>(source.dimensions[1]),
                destination.int8_buffer, destination.int8_scales);
        }
        if (!tensors_.emplace(name, std::move(destination)).second) {
            throw std::runtime_error(
                "duplicate GPU tensor name: " + std::string(name));
        }
        });
}

const GpuTensor& GpuModel::tensor(std::string_view name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) {
        throw std::runtime_error(
            "GPU model is missing tensor: " + std::string(name));
    }
    return found->second;
}

}  // namespace zoe_native
