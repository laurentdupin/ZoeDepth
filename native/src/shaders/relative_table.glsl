#version 450 core
// Resamples the BEiT relative position bias table to the distances between the
// patches of this image size. Every head has its own row.
layout(local_size_x = 256) in;
layout(set = 0, binding = 0, std430) writeonly buffer Biases {
    float data[];
} biases;
layout(set = 0, binding = 1, std430) readonly buffer Table {
    float data[];
} table;
layout(push_constant) uniform Parameters {
    uint patch_width;
    uint patch_height;
    uint tokens;
    uint heads;
} parameters;

float table_at(uint x, uint y, uint head) {
    return table.data[(x * 47 + y) * parameters.heads + head];
}

float interpolate(uint x, uint y, uint width, uint height, uint head) {
    const float source_x =
        clamp((float(x) + 0.5) * 47.0 / float(width) - 0.5, 0.0, 46.0);
    const float source_y =
        clamp((float(y) + 0.5) * 47.0 / float(height) - 0.5, 0.0, 46.0);
    const uint x0 = uint(floor(source_x)), y0 = uint(floor(source_y));
    const uint x1 = min(x0 + 1, 46u), y1 = min(y0 + 1, 46u);
    return mix(
        mix(table_at(x0, y0, head), table_at(x1, y0, head),
            source_x - float(x0)),
        mix(table_at(x0, y1, head), table_at(x1, y1, head),
            source_x - float(x0)),
        source_y - float(y0));
}

void main() {
    const uint relative_width = 2 * parameters.patch_width - 1;
    const uint relative_height = 2 * parameters.patch_height - 1;
    const uint distances = relative_width * relative_height;
    const uint output_index = gl_GlobalInvocationID.x;
    if (output_index >= distances * parameters.heads) return;
    const uint index = output_index % distances;
    biases.data[output_index] = interpolate(
        index / relative_height, index % relative_height,
        relative_width, relative_height, output_index / distances);
}
