#pragma once

#include <functional>
#include <inferbridge/native_harness_int8_workspace.h>
#include <inferbridge/native_harness_precision.h>
#include "vulkan.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace zoe_native {

#include <inferbridge/vulkan/operators/convolution_kernels.h>
#include <inferbridge/vulkan/operators/attention_kernels.h>
#include <inferbridge/vulkan/operators/linear_kernels.h>

class VulkanOperators {
public:
    explicit VulkanOperators(VulkanContext& context);

    void linear(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t rows,
        std::uint32_t input_columns,
        std::uint32_t output_columns,
        bool gelu,
        bool block16 = false,
        bool half_weight = false);
    void linear_int8(
        VulkanBuffer& output, const VulkanBuffer& input,
        const VulkanBuffer& packed_weight,
        const VulkanBuffer& weight_scales, const VulkanBuffer& bias,
        std::uint32_t rows, std::uint32_t input_columns,
        std::uint32_t output_columns, bool gelu = false);

    void layer_norm(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t rows,
        std::uint32_t columns,
        float epsilon);

    void add_scaled(
        VulkanBuffer& output,
        const VulkanBuffer& residual,
        const VulkanBuffer& addend,
        const VulkanBuffer& scale,
        std::uint32_t count,
        std::uint32_t columns);

    void attention_head64(
        VulkanBuffer& output,
        const VulkanBuffer& qkv,
        std::uint32_t tokens,
        std::uint32_t heads,
        std::uint32_t batches = 1);

    void prepare_tokens(
        VulkanBuffer& output,
        const VulkanBuffer& image,
        const VulkanBuffer& patch_weight,
        const VulkanBuffer& patch_bias,
        const VulkanBuffer& class_token,
        const VulkanBuffer& position,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t embedding,
        std::uint32_t batches = 1);

    void project_tokens(
        VulkanBuffer& output,
        const VulkanBuffer& tokens,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t width,
        std::uint32_t height,
        std::uint32_t embedding,
        std::uint32_t output_channels,
        bool half_weight = false,
        std::uint32_t batches = 1);

    void conv2d(
        VulkanBuffer& output, const VulkanBuffer& input,
        const VulkanBuffer& weight, const VulkanBuffer& bias,
        std::uint32_t input_width, std::uint32_t input_height,
        std::uint32_t input_channels, std::uint32_t output_channels,
        std::uint32_t kernel, std::uint32_t stride,
        std::uint32_t padding, bool has_bias, bool half_weight = false,
        std::uint32_t batches = 1,
        std::uint32_t activation = 0u,
        const VulkanBuffer* residual = nullptr);

    void conv_transpose_nonoverlap(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        const VulkanBuffer& weight,
        const VulkanBuffer& bias,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t input_channels,
        std::uint32_t output_channels,
        std::uint32_t kernel,
        bool half_weight = false,
        std::uint32_t batches = 1);

    void bilinear_align_true(
        VulkanBuffer& output,
        const VulkanBuffer& input,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t output_width,
        std::uint32_t output_height,
        std::uint32_t channels,
        std::uint32_t batches = 1);
    void bilinear_align_true_image(
        VulkanImage& output,
        const VulkanBuffer& input,
        std::uint32_t input_width,
        std::uint32_t input_height,
        std::uint32_t output_width,
        std::uint32_t output_height);

    void relu(VulkanBuffer& output, const VulkanBuffer& input, std::uint32_t count);

    void add(
        VulkanBuffer& output,
        const VulkanBuffer& left,
        const VulkanBuffer& right,
        std::uint32_t count);
    void silu(VulkanBuffer& values, std::uint32_t count);
    void nearest(
        VulkanBuffer& output, const VulkanBuffer& input,
        std::uint32_t input_width, std::uint32_t input_height,
        std::uint32_t output_width, std::uint32_t output_height,
        std::uint32_t channels);
    void concatenate(
        VulkanBuffer& output, const VulkanBuffer& left,
        const VulkanBuffer& right, std::uint32_t left_count,
        std::uint32_t right_count);
    void add_channel(
        VulkanBuffer& values, const VulkanBuffer& channel,
        std::uint32_t channels, std::uint32_t spatial);
    void nchw_tokens(
        VulkanBuffer& output, const VulkanBuffer& input,
        std::uint32_t tokens, std::uint32_t channels, bool reverse);
    void geglu(
        VulkanBuffer& output, const VulkanBuffer& input,
        std::uint32_t rows, std::uint32_t dimensions);
    void attention_separate(
        VulkanBuffer& output, const VulkanBuffer& query,
        const VulkanBuffer& key, const VulkanBuffer& value,
        std::uint32_t queries, std::uint32_t keys,
        std::uint32_t heads, std::uint32_t head_dimensions = 64);
    void preprocess_rgb(
        VulkanBuffer& output, const VulkanBuffer& input,
        std::uint32_t width, std::uint32_t height);
    void posterior_sample(
        VulkanBuffer& output, const VulkanBuffer& posterior,
        const VulkanBuffer& noise, std::uint32_t count);
    void scale_values(
        VulkanBuffer& values, std::uint32_t count, float scale);
    void depth_output(
        VulkanBuffer& output, const VulkanBuffer& decoded,
        std::uint32_t source_width, std::uint32_t source_height,
        std::uint32_t target_width, std::uint32_t target_height);
    void prepare_beit(
        VulkanBuffer& output, const VulkanBuffer& image,
        const VulkanBuffer& weight, const VulkanBuffer& bias,
        const VulkanBuffer& class_token,
        std::uint32_t width, std::uint32_t height);
    void qv_bias(
        VulkanBuffer& qkv, const VulkanBuffer& q_bias,
        const VulkanBuffer& v_bias,
        std::uint32_t tokens, std::uint32_t embedding);
    void attention_head64_relative(
        VulkanBuffer& output, const VulkanBuffer& qkv,
        const VulkanBuffer& table,
        std::uint32_t patch_width, std::uint32_t patch_height,
        std::uint32_t heads);
    void readout_concat(
        VulkanBuffer& output, const VulkanBuffer& tokens,
        std::uint32_t patches, std::uint32_t embedding);
    void tokens_to_nchw_plain(
        VulkanBuffer& output, const VulkanBuffer& tokens,
        std::uint32_t token_count, std::uint32_t channels);
    void softplus(VulkanBuffer& values, std::uint32_t count);
    void gelu_values(VulkanBuffer& values, std::uint32_t count);
    void router_tokens(
        VulkanBuffer& output, const VulkanBuffer& embedded,
        std::uint32_t spatial, std::uint32_t features);
    void qkv_split(
        VulkanBuffer& query, VulkanBuffer& key, VulkanBuffer& value,
        const VulkanBuffer& qkv,
        std::uint32_t tokens, std::uint32_t dimensions);
    void seed_centers(
        VulkanBuffer& output, const VulkanBuffer& input,
        std::uint32_t pixels, std::uint32_t bins);
    void attractor_activate(
        VulkanBuffer& values, std::uint32_t count);
    void attractor_update(
        VulkanBuffer& next, VulkanBuffer& centers,
        const VulkanBuffer& previous, const VulkanBuffer& attractors,
        std::uint32_t pixels, std::uint32_t bins,
        std::uint32_t attractor_count, bool normed);
    void distribution_depth(
        VulkanBuffer& depth, const VulkanBuffer& parameters,
        const VulkanBuffer& centers, std::uint32_t pixels);
    void select_depth(
        VulkanBuffer& output, const VulkanBuffer& nyu,
        const VulkanBuffer& kitti, const VulkanBuffer& logits,
        std::uint32_t pixels);

private:
    VulkanContext& context_;
    ConvolutionKernels convolution_;
    LinearKernels linear_kernels_;
    AttentionKernels attention_kernels_;
    VulkanPipeline linear_;
    VulkanPipeline linear16_;
    VulkanPipeline linear_vec8_;
    VulkanPipeline linear_vec8_rows24_;
    VulkanPipeline gelu_;
    VulkanPipeline layer_norm_;
    VulkanPipeline layer_norm_parallel_;
    VulkanPipeline add_scaled_;
    VulkanPipeline prepare_tokens_;
    VulkanPipeline position_bicubic_;
    VulkanPipeline add_position_;
    VulkanPipeline add_;
    VulkanPipeline project_tokens_;
    VulkanPipeline project_tokens_half_;
    VulkanPipeline bilinear_align_true_;
    VulkanPipeline bilinear_align_true_image_;
    VulkanPipeline relu_;
    VulkanPipeline silu_;
    VulkanPipeline nearest_;
    VulkanPipeline concatenate_;
    VulkanPipeline add_channel_;
    VulkanPipeline nchw_tokens_;
    VulkanPipeline geglu_;
    VulkanPipeline preprocess_rgb_;
    VulkanPipeline posterior_sample_;
    VulkanPipeline scale_values_;
    VulkanPipeline depth_output_;
    VulkanPipeline qv_bias_;
    VulkanPipeline relative_bias_;
    VulkanPipeline relative_table_;
    VulkanPipeline readout_concat_;
    VulkanPipeline tokens_to_nchw_plain_;
    VulkanPipeline softplus_;
    VulkanPipeline router_tokens_;
    VulkanPipeline qkv_split_;
    VulkanPipeline seed_centers_;
    VulkanPipeline attractor_activate_;
    VulkanPipeline attractor_update_;
    VulkanPipeline distribution_depth_;
    VulkanPipeline select_depth_;
};

}  // namespace zoe_native
