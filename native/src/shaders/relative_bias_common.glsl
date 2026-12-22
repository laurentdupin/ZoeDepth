// Adds the BEiT relative position bias to the attention scores. Rows of
// scores are padded to whole vec4s; HALF_SCORES packs them to 16 bits.
layout(local_size_x = 256) in;
layout(set = 0, binding = 0, std430) buffer Scores {
#if defined(HALF_SCORES)
    uvec2 data[];
#else
    vec4 data[];
#endif
} scores;
// One row of distances per head; see relative_table.glsl.
layout(set = 0, binding = 1, std430) readonly buffer Biases {
    float data[];
} biases;
layout(set = 0, binding = 2, std430) readonly buffer Table {
    float data[];
} table;
layout(push_constant) uniform Parameters {
    uint patch_width;
    uint patch_height;
    uint tokens;
    uint heads;
} parameters;

float bias_at(uint query, uint key, uint head) {
    if (key >= parameters.tokens) return 0.0;
    if (query == 0 || key == 0) {
        const uint special = query != 0 ? 1 : (key != 0 ? 0 : 2);
        return table.data[(2209 + special) * parameters.heads + head];
    }
    const uint width = parameters.patch_width;
    const uint height = parameters.patch_height;
    const uint relative_width = 2 * width - 1;
    const uint row = (query - 1) / width + height - 1 - (key - 1) / width;
    const uint column = (query - 1) % width + width - 1 - (key - 1) % width;
    return biases.data[
        (head * (2 * height - 1) + row) * relative_width + column];
}

void main() {
    const uint index = gl_GlobalInvocationID.x;
    const uint vectors = (parameters.tokens + 3) / 4;
    if (index >= parameters.heads * parameters.tokens * vectors) return;
    const uint key = index % vectors * 4;
    const uint query = index / vectors % parameters.tokens;
    const uint head = index / (vectors * parameters.tokens);
    const vec4 bias = vec4(
        bias_at(query, key, head), bias_at(query, key + 1, head),
        bias_at(query, key + 2, head), bias_at(query, key + 3, head));
#if defined(HALF_SCORES)
    const uvec2 packed = scores.data[index];
    const vec4 value =
        vec4(unpackHalf2x16(packed.x), unpackHalf2x16(packed.y)) + bias;
    scores.data[index] =
        uvec2(packHalf2x16(value.xy), packHalf2x16(value.zw));
#else
    scores.data[index] += bias;
#endif
}
