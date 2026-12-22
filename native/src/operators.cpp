#include "operators.h"

#include "inferbridge/native_harness_environment.h"

#include <inferbridge/vulkan/operators/convolution_shaders.h>
#include <inferbridge/vulkan/operators/attention_shaders.h>
#include <inferbridge/vulkan/operators/linear_shaders.h>
#include "add_scaled_spv.h"
#include "add_spv.h"
#include "add_position_spv.h"
#include "bilinear_align_true_spv.h"
#include "bilinear_align_true_image_spv.h"
#include "gelu_spv.h"
#include "layer_norm_spv.h"
#include "layer_norm_parallel_spv.h"
#include "linear_spv.h"
#include "linear16_spv.h"
#include "linear_vec8_spv.h"
#include "linear_vec8_rows24_spv.h"
#include "inferbridge/native_harness_precision.h"
#include "prepare_tokens_spv.h"
#include "position_bicubic_spv.h"
#include "project_tokens_spv.h"
#include "project_tokens_half_spv.h"
#include "relu_spv.h"
#include "silu_spv.h"
#include "nearest_spv.h"
#include "concatenate_spv.h"
#include "add_channel_spv.h"
#include "nchw_tokens_spv.h"
#include "geglu_spv.h"
#include "preprocess_rgb_spv.h"
#include "posterior_sample_spv.h"
#include "scale_values_spv.h"
#include "depth_output_spv.h"
#include "qv_bias_spv.h"
#include "relative_bias_half_spv.h"
#include "relative_bias_spv.h"
#include "relative_table_spv.h"
#include "readout_concat_spv.h"
#include "tokens_to_nchw_plain_spv.h"
#include "softplus_spv.h"
#include "router_tokens_spv.h"
#include "qkv_split_spv.h"
#include "seed_centers_spv.h"
#include "attractor_activate_spv.h"
#include "attractor_update_spv.h"
#include "distribution_depth_spv.h"
#include "select_depth_spv.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace zoe_native {
#include <inferbridge/vulkan/operators/patch_embedding.h>
namespace {

std::uint32_t divide_up(std::uint32_t value, std::uint32_t divisor) {
    return (value + divisor - 1) / divisor;
}


void require_bytes(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float) ||
        buffer.size() < elements * sizeof(float)) {
        throw std::invalid_argument(
            std::string(name) + " Vulkan buffer is too small");
    }
}

void require_half_elements(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    const std::uint64_t words = (elements + 1) / 2;
    if (words > std::numeric_limits<std::uint64_t>::max() /
            sizeof(std::uint32_t) ||
        buffer.size() < words * sizeof(std::uint32_t)) {
        throw std::invalid_argument(
            std::string(name) + " packed-half Vulkan buffer is too small");
    }
}

}  // namespace

VulkanOperators::VulkanOperators(VulkanContext& context)
    : context_(context),
      convolution_(context, INFERBRIDGE_CONVOLUTION_SHADERS(zoe)),
      linear_kernels_(context, INFERBRIDGE_LINEAR_SHADERS(zoe)),
      attention_kernels_(context, INFERBRIDGE_ATTENTION_SHADERS(zoe)),
      linear_(context.create_pipeline(
          zoe_linear_spv, zoe_linear_spv_size, 4, 16)),
      linear16_(context.create_pipeline(
          zoe_linear16_spv, zoe_linear16_spv_size, 4, 16)),
      linear_vec8_(context.create_pipeline(
          zoe_linear_vec8_spv,
          zoe_linear_vec8_spv_size,
          4,
          16)),
      linear_vec8_rows24_(context.create_pipeline(
          zoe_linear_vec8_rows24_spv,
          zoe_linear_vec8_rows24_spv_size,
          4,
          16)),
      gelu_(context.create_pipeline(
          zoe_gelu_spv, zoe_gelu_spv_size, 2, 4)),
      layer_norm_(context.create_pipeline(
          zoe_layer_norm_spv, zoe_layer_norm_spv_size, 4, 12)),
      layer_norm_parallel_(context.create_pipeline(
          zoe_layer_norm_parallel_spv,
          zoe_layer_norm_parallel_spv_size, 4, 12)),
      add_scaled_(context.create_pipeline(
          zoe_add_scaled_spv, zoe_add_scaled_spv_size, 4, 8)),
      prepare_tokens_(context.create_pipeline(
          zoe_prepare_tokens_spv,
          zoe_prepare_tokens_spv_size,
          2,
          sizeof(PatchRowsParameters))),
      position_bicubic_(context.create_pipeline(
          zoe_position_bicubic_spv,
          zoe_position_bicubic_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          },
          0)),
      add_position_(context.create_pipeline(
          zoe_add_position_spv,
          zoe_add_position_spv_size,
          4,
          20)),
      add_(context.create_pipeline(
          zoe_add_spv, zoe_add_spv_size, 3, 4)),
      project_tokens_(context.create_pipeline(
          zoe_project_tokens_spv,
          zoe_project_tokens_spv_size,
          4,
          20)),
      project_tokens_half_(context.create_pipeline(
          zoe_project_tokens_half_spv,
          zoe_project_tokens_half_spv_size,
          4,
          20)),
      bilinear_align_true_(context.create_pipeline(
          zoe_bilinear_align_true_spv,
          zoe_bilinear_align_true_spv_size,
          2,
          24)),
      bilinear_align_true_image_(context.create_pipeline(
          zoe_bilinear_align_true_image_spv,
          zoe_bilinear_align_true_image_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          },
          16)),
      relu_(context.create_pipeline(
          zoe_relu_spv, zoe_relu_spv_size, 2, 4)),
      silu_(context.create_pipeline(
          zoe_silu_spv, zoe_silu_spv_size, 1, 4)),
      nearest_(context.create_pipeline(
          zoe_nearest_spv, zoe_nearest_spv_size, 2, 20)),
      concatenate_(context.create_pipeline(
          zoe_concatenate_spv, zoe_concatenate_spv_size, 3, 8)),
      add_channel_(context.create_pipeline(
          zoe_add_channel_spv, zoe_add_channel_spv_size, 2, 8)),
      nchw_tokens_(context.create_pipeline(
          zoe_nchw_tokens_spv, zoe_nchw_tokens_spv_size, 2, 12)),
      geglu_(context.create_pipeline(
          zoe_geglu_spv, zoe_geglu_spv_size, 2, 8)),
      preprocess_rgb_(context.create_pipeline(
          zoe_preprocess_rgb_spv, zoe_preprocess_rgb_spv_size, 2, 8)),
      posterior_sample_(context.create_pipeline(
          zoe_posterior_sample_spv,
          zoe_posterior_sample_spv_size, 3, 4)),
      scale_values_(context.create_pipeline(
          zoe_scale_values_spv, zoe_scale_values_spv_size, 1, 8)),
      depth_output_(context.create_pipeline(
          zoe_depth_output_spv, zoe_depth_output_spv_size, 2, 16)),
      qv_bias_(context.create_pipeline(
          zoe_qv_bias_spv, zoe_qv_bias_spv_size, 3, 8)),
      relative_bias_(
          attention_kernels_.half_scores()
          ? context.create_pipeline(
              zoe_relative_bias_half_spv, zoe_relative_bias_half_spv_size,
              3, 16)
          : context.create_pipeline(
              zoe_relative_bias_spv, zoe_relative_bias_spv_size, 3, 16)),
      relative_table_(context.create_pipeline(
          zoe_relative_table_spv, zoe_relative_table_spv_size, 2, 16)),
      readout_concat_(context.create_pipeline(
          zoe_readout_concat_spv, zoe_readout_concat_spv_size, 2, 8)),
      tokens_to_nchw_plain_(context.create_pipeline(
          zoe_tokens_to_nchw_plain_spv,
          zoe_tokens_to_nchw_plain_spv_size, 2, 8)),
      softplus_(context.create_pipeline(
          zoe_softplus_spv, zoe_softplus_spv_size, 1, 4)),
      router_tokens_(context.create_pipeline(
          zoe_router_tokens_spv, zoe_router_tokens_spv_size, 2, 8)),
      qkv_split_(context.create_pipeline(
          zoe_qkv_split_spv, zoe_qkv_split_spv_size, 4, 8)),
      seed_centers_(context.create_pipeline(
          zoe_seed_centers_spv, zoe_seed_centers_spv_size, 2, 8)),
      attractor_activate_(context.create_pipeline(
          zoe_attractor_activate_spv,
          zoe_attractor_activate_spv_size, 1, 4)),
      attractor_update_(context.create_pipeline(
          zoe_attractor_update_spv,
          zoe_attractor_update_spv_size, 4, 16)),
      distribution_depth_(context.create_pipeline(
          zoe_distribution_depth_spv,
          zoe_distribution_depth_spv_size, 3, 4)),
      select_depth_(context.create_pipeline(
          zoe_select_depth_spv,
          zoe_select_depth_spv_size, 4, 4)) {
    linear_.set_debug_name("linear");
    linear16_.set_debug_name("linear16");
    linear_vec8_.set_debug_name("linear_vec8");
    linear_vec8_rows24_.set_debug_name("linear_vec8_rows24");
    gelu_.set_debug_name("gelu");
    layer_norm_.set_debug_name("layer_norm");
    layer_norm_parallel_.set_debug_name("layer_norm_parallel");
    add_scaled_.set_debug_name("add_scaled");
    prepare_tokens_.set_debug_name("prepare_tokens");
    position_bicubic_.set_debug_name("position_bicubic");
    add_position_.set_debug_name("add_position");
    add_.set_debug_name("add");
    project_tokens_.set_debug_name("project_tokens");
    project_tokens_half_.set_debug_name(
        "project_tokens_half");
    bilinear_align_true_.set_debug_name(
        "bilinear_align_true");
    bilinear_align_true_image_.set_debug_name(
        "bilinear_align_true_image");
    relu_.set_debug_name("relu");
    silu_.set_debug_name("silu");
    nearest_.set_debug_name("nearest");
    concatenate_.set_debug_name("concatenate");
    add_channel_.set_debug_name("add_channel");
    nchw_tokens_.set_debug_name("nchw_tokens");
    geglu_.set_debug_name("geglu");
    preprocess_rgb_.set_debug_name("preprocess_rgb");
    posterior_sample_.set_debug_name("posterior_sample");
    scale_values_.set_debug_name("scale_values");
    depth_output_.set_debug_name("depth_output");
    qv_bias_.set_debug_name("qv_bias");
    relative_table_.set_debug_name("relative_table");
    relative_bias_.set_debug_name("relative_bias");
    readout_concat_.set_debug_name("readout_concat");
    tokens_to_nchw_plain_.set_debug_name("tokens_to_nchw_plain");
    softplus_.set_debug_name("softplus");
    router_tokens_.set_debug_name("router_tokens");
    qkv_split_.set_debug_name("qkv_split");
    seed_centers_.set_debug_name("seed_centers");
    attractor_activate_.set_debug_name("attractor_activate");
    attractor_update_.set_debug_name("attractor_update");
    distribution_depth_.set_debug_name("distribution_depth");
    select_depth_.set_debug_name("select_depth");
}

#include <inferbridge/vulkan/operators/vulkan_operators_linear_int8.h>

void VulkanOperators::linear(
    VulkanBuffer& output,
    const VulkanBuffer& input,
    const VulkanBuffer& weight,
    const VulkanBuffer& bias,
    std::uint32_t rows,
    std::uint32_t input_columns,
    std::uint32_t output_columns,
    bool gelu,
    bool block16,
    bool half_weight) {
    if (rows == 0 || input_columns == 0 || output_columns == 0) {
        throw std::invalid_argument("linear dimensions cannot be zero");
    }
    require_bytes(input, std::uint64_t(rows) * input_columns, "input");
    const std::uint64_t weight_elements =
        std::uint64_t(output_columns) * input_columns;
    if (half_weight) {
        require_half_elements(weight, weight_elements, "weight");
    } else {
        require_bytes(weight, weight_elements, "weight");
    }
    require_bytes(bias, output_columns, "bias");
    require_bytes(
        output, std::uint64_t(rows) * output_columns, "output");
    if (half_weight) {
        linear_kernels_.multiply_half(
            output, input, weight, bias, rows, input_columns, output_columns,
            gelu);
        return;
    }
    struct Parameters {
        std::uint32_t rows;
        std::uint32_t input_columns;
        std::uint32_t output_columns;
        std::uint32_t gelu;
    } parameters{rows, input_columns, output_columns, gelu ? 1u : 0u};
    context_.dispatch(
        context_.subgroup_size() == 32
            ? (rows <= 32 ? linear_vec8_rows24_ : linear_vec8_)
            : (block16 ? linear16_ : linear_),
        {&output, &input, &weight, &bias},
        &parameters,
        sizeof(parameters),
        context_.subgroup_size() == 32
            ? divide_up(output_columns, 64)
            : divide_up(divide_up(output_columns, 4), 8),
        context_.subgroup_size() == 32
            ? divide_up(rows, rows <= 32 ? 24 : 40)
            : divide_up(divide_up(rows, 4), 8));
}

#include <inferbridge/vulkan/operators/vulkan_operators_layer_norm_variant_2.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add_scaled.h>

#include <inferbridge/vulkan/operators/vulkan_operators_attention_head64.h>

#include <inferbridge/vulkan/operators/vulkan_operators_prepare_tokens.h>

#include <inferbridge/vulkan/operators/vulkan_operators_project_tokens_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv2d.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv_transpose_nonoverlap.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_image.h>

#include <inferbridge/vulkan/operators/vulkan_operators_relu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add.h>

#include <inferbridge/vulkan/operators/vulkan_operators_silu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_nearest.h>

#include <inferbridge/vulkan/operators/vulkan_operators_concatenate.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add_channel.h>

#include <inferbridge/vulkan/operators/vulkan_operators_nchw_tokens.h>

#include <inferbridge/vulkan/operators/vulkan_operators_geglu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_attention_separate.h>

#include <inferbridge/vulkan/operators/vulkan_operators_preprocess_rgb.h>

#include <inferbridge/vulkan/operators/vulkan_operators_posterior_sample.h>

#include <inferbridge/vulkan/operators/vulkan_operators_scale_values.h>

#include <inferbridge/vulkan/operators/vulkan_operators_depth_output.h>

void VulkanOperators::prepare_beit(
    VulkanBuffer& output, const VulkanBuffer& image,
    const VulkanBuffer& weight, const VulkanBuffer& bias,
    const VulkanBuffer& class_token,
    std::uint32_t width, std::uint32_t height) {
    if (width == 0 || height == 0 ||
        width % 16 != 0 || height % 16 != 0) {
        throw std::invalid_argument("invalid BEiT image dimensions");
    }
    const std::uint32_t patch_width = width / 16;
    const std::uint32_t patch_height = height / 16;
    const std::uint32_t tokens = patch_width * patch_height + 1;
    require_bytes(image, std::uint64_t(3) * width * height, "BEiT image");
    require_bytes(weight, std::uint64_t(1024) * 3 * 16 * 16, "BEiT weight");
    require_bytes(bias, 1024, "BEiT bias");
    require_bytes(class_token, 1024, "BEiT class token");
    require_bytes(output, std::uint64_t(tokens) * 1024, "BEiT output");
    embed_patches(
        context_, prepare_tokens_, output, image, class_token, width, height,
        16, 1024, 1,
        [&](VulkanBuffer& result, const VulkanBuffer& rows,
            std::uint32_t count, std::uint32_t columns) {
            multiply_wide(
                *this, result, rows, weight, bias, count, columns, 1024, 0);
        });
}

void VulkanOperators::qv_bias(
    VulkanBuffer& qkv, const VulkanBuffer& q_bias,
    const VulkanBuffer& v_bias,
    std::uint32_t tokens, std::uint32_t embedding) {
    require_bytes(qkv, std::uint64_t(tokens) * embedding * 3, "QKV");
    require_bytes(q_bias, embedding, "query bias");
    require_bytes(v_bias, embedding, "value bias");
    const std::uint32_t parameters[2] = {tokens, embedding};
    context_.dispatch(
        qv_bias_, {&qkv, &q_bias, &v_bias},
        parameters, sizeof(parameters),
        divide_up(tokens * embedding, 256));
}

void VulkanOperators::attention_head64_relative(
    VulkanBuffer& output, const VulkanBuffer& qkv,
    const VulkanBuffer& table,
    std::uint32_t patch_width, std::uint32_t patch_height,
    std::uint32_t heads) {
    const std::uint32_t tokens =
        patch_width * patch_height + 1;
    require_bytes(output, std::uint64_t(tokens) * heads * 64, "attention");
    require_bytes(qkv, std::uint64_t(tokens) * heads * 64 * 3, "QKV");
    require_bytes(table, std::uint64_t(2212) * heads, "relative table");
    attention_kernels_.attend_joint(
        output, qkv, tokens, heads, 64u, 1u, [&](VulkanBuffer& scores) {
            // The bias depends on the distance of two patches only.
            const std::uint32_t parameters[4] = {
                patch_width, patch_height, tokens, heads};
            const std::uint32_t distances =
                (2 * patch_width - 1) * (2 * patch_height - 1);
            VulkanBuffer biases = context_.create_device_buffer(
                std::uint64_t(distances) * heads * sizeof(float));
            context_.dispatch(
                relative_table_, {&biases, &table},
                parameters, sizeof(parameters),
                divide_up(distances * heads, 256));
            context_.dispatch(
                relative_bias_, {&scores, &biases, &table},
                parameters, sizeof(parameters),
                divide_up(heads * tokens * divide_up(tokens, 4), 256));
        });
}

void VulkanOperators::readout_concat(
    VulkanBuffer& output, const VulkanBuffer& tokens,
    std::uint32_t patches, std::uint32_t embedding) {
    require_bytes(tokens, std::uint64_t(patches + 1) * embedding, "tokens");
    require_bytes(output, std::uint64_t(patches) * embedding * 2, "readout");
    const std::uint32_t parameters[2] = {patches, embedding};
    context_.dispatch(
        readout_concat_, {&output, &tokens},
        parameters, sizeof(parameters),
        divide_up(patches * embedding * 2, 256));
}

void VulkanOperators::tokens_to_nchw_plain(
    VulkanBuffer& output, const VulkanBuffer& tokens,
    std::uint32_t token_count, std::uint32_t channels) {
    require_bytes(tokens, std::uint64_t(token_count) * channels, "tokens");
    require_bytes(output, std::uint64_t(token_count) * channels, "NCHW");
    const std::uint32_t parameters[2] = {token_count, channels};
    context_.dispatch(
        tokens_to_nchw_plain_, {&output, &tokens},
        parameters, sizeof(parameters),
        divide_up(token_count * channels, 256));
}

void VulkanOperators::softplus(
    VulkanBuffer& values, std::uint32_t count) {
    require_bytes(values, count, "softplus");
    context_.dispatch(
        softplus_, {&values}, &count, sizeof(count), divide_up(count, 256));
}

void VulkanOperators::gelu_values(
    VulkanBuffer& values, std::uint32_t count) {
    require_bytes(values, count, "GELU");
    context_.dispatch(
        gelu_, {&values, &values}, &count, sizeof(count),
        divide_up(count, 256));
}

void VulkanOperators::router_tokens(
    VulkanBuffer& output, const VulkanBuffer& embedded,
    std::uint32_t spatial, std::uint32_t features) {
    require_bytes(embedded, std::uint64_t(spatial) * features, "router image");
    require_bytes(output, std::uint64_t(spatial + 1) * features, "router tokens");
    const std::uint32_t parameters[2] = {spatial, features};
    context_.dispatch(
        router_tokens_, {&output, &embedded},
        parameters, sizeof(parameters),
        divide_up((spatial + 1) * features, 256));
}

void VulkanOperators::qkv_split(
    VulkanBuffer& query, VulkanBuffer& key, VulkanBuffer& value_buffer,
    const VulkanBuffer& qkv,
    std::uint32_t tokens, std::uint32_t dimensions) {
    const std::uint64_t count = std::uint64_t(tokens) * dimensions;
    require_bytes(qkv, count * 3, "QKV");
    require_bytes(query, count, "query");
    require_bytes(key, count, "key");
    require_bytes(value_buffer, count, "value");
    const std::uint32_t parameters[2] = {tokens, dimensions};
    context_.dispatch(
        qkv_split_, {&query, &key, &value_buffer, &qkv},
        parameters, sizeof(parameters),
        divide_up(static_cast<std::uint32_t>(count), 256));
}

void VulkanOperators::seed_centers(
    VulkanBuffer& output, const VulkanBuffer& input,
    std::uint32_t pixels, std::uint32_t bins) {
    require_bytes(input, std::uint64_t(pixels) * bins, "seed input");
    require_bytes(output, std::uint64_t(pixels) * bins, "seed centers");
    const std::uint32_t parameters[2] = {pixels, bins};
    context_.dispatch(
        seed_centers_, {&output, &input},
        parameters, sizeof(parameters), divide_up(pixels, 256));
}

void VulkanOperators::attractor_activate(
    VulkanBuffer& values, std::uint32_t count) {
    require_bytes(values, count, "attractors");
    context_.dispatch(
        attractor_activate_, {&values},
        &count, sizeof(count), divide_up(count, 256));
}

void VulkanOperators::attractor_update(
    VulkanBuffer& next, VulkanBuffer& centers,
    const VulkanBuffer& previous, const VulkanBuffer& attractors,
    std::uint32_t pixels, std::uint32_t bins,
    std::uint32_t attractor_count, bool normed) {
    require_bytes(previous, std::uint64_t(pixels) * bins, "previous centers");
    require_bytes(next, std::uint64_t(pixels) * bins, "next centers");
    require_bytes(centers, std::uint64_t(pixels) * bins, "output centers");
    require_bytes(
        attractors,
        std::uint64_t(pixels) * attractor_count * (normed ? 2 : 1),
        "attractors");
    const std::uint32_t parameters[4] = {
        pixels, bins, attractor_count, normed ? 1u : 0u};
    context_.dispatch(
        attractor_update_,
        {&next, &centers, &previous, &attractors},
        parameters, sizeof(parameters), divide_up(pixels, 64));
}

void VulkanOperators::distribution_depth(
    VulkanBuffer& depth, const VulkanBuffer& parameters_buffer,
    const VulkanBuffer& centers, std::uint32_t pixels) {
    require_bytes(parameters_buffer, std::uint64_t(pixels) * 4, "distribution");
    require_bytes(centers, std::uint64_t(pixels) * 64, "centers");
    require_bytes(depth, pixels, "depth");
    context_.dispatch(
        distribution_depth_, {&depth, &parameters_buffer, &centers},
        &pixels, sizeof(pixels), divide_up(pixels, 64));
}

void VulkanOperators::select_depth(
    VulkanBuffer& output, const VulkanBuffer& nyu,
    const VulkanBuffer& kitti, const VulkanBuffer& logits,
    std::uint32_t pixels) {
    require_bytes(output, pixels, "selected depth");
    require_bytes(nyu, pixels, "NYU depth");
    require_bytes(kitti, pixels, "KITTI depth");
    require_bytes(logits, 2, "routing logits");
    context_.dispatch(
        select_depth_, {&output, &nyu, &kitti, &logits},
        &pixels, sizeof(pixels), divide_up(pixels, 256));
}

}  // namespace zoe_native
