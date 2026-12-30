#version 450

// A representative raster fragment cost, not a pure ALU spin.
//
// This matters for what the benchmark can measure. A fragment shader that
// only does integer MADs competes for exactly the SM issue slots a CUDA GEMM
// wants, so graphics and compute contend head-on and no amount of
// co-scheduling can help. A real frame spends much of its time in texture
// units, the rasterizer and ROPs -- hardware CUDA cannot use at all -- which
// is where the opportunity to overlap actually comes from.
//
// So the cost here is three things a real shader also has:
//   1. texture sampling from a working set far larger than L2 (TEX + DRAM)
//   2. some ALU, for lighting-shaped math
//   3. blending and depth traffic, arranged by the caller (ROPs)

layout(early_fragment_tests) in;

layout(set = 0, binding = 0) uniform sampler2D texs[4];

layout(push_constant) uniform PC {
    uint  frag_iters;
    uint  pass;
    uint  grid_n;
    uint  tex_samples;
    uint  layer_count;
    float t;
} pc;

layout(location = 0) in vec3 v_color;
layout(location = 1) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    // Scatter the sample points so the working set does not collapse into
    // L2. Each sample walks a different scale and offset, which is what a
    // material with several maps at different densities does.
    vec3 acc = vec3(0.0);
    for (uint i = 0u; i < pc.tex_samples; ++i) {
        float fi = float(i);
        vec2  uv = v_uv * (1.0 + fi * 0.37) + vec2(fi * 0.131 + pc.t, fi * 0.271);
        acc += texture(texs[i & 3u], uv).rgb;
    }
    acc *= 1.0 / max(1.0, float(pc.tex_samples));

    // Lighting-shaped ALU: a normalize, a couple of dots and a pow, looped.
    // Cheaper per iteration than the old integer LCG and much closer to what
    // a PBR shader actually issues.
    vec3  n = normalize(vec3(acc.xy * 2.0 - 1.0, 1.0));
    vec3  l = normalize(vec3(0.4, 0.6, 0.7));
    float lit = 0.0;
    for (uint i = 0u; i < pc.frag_iters; ++i) {
        vec3 h = normalize(l + vec3(0.0, 0.0, 1.0) + vec3(float(i) * 1e-4));
        lit += pow(max(dot(n, h), 0.0), 16.0);
    }
    lit *= 1.0 / max(1.0, float(pc.frag_iters));

    out_color = vec4(v_color * acc * (0.2 + lit), 0.85);
}
