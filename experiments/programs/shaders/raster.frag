#version 450

#ifdef COUNT_SMS // for culkan_where, which counts how often this runs on each SM
#extension GL_NV_shader_sm_builtins : require
layout(set = 0, binding = 0) buffer Counter { uint on_sm[]; };
#endif

// early_fragment_tests forces the depth test to run BEFORE this shader
// executes, rather than leaving that to compiler heuristics. This is
// load-bearing for what the benchmark measures: a depth-rejected fragment
// must never pay the loop below, or the occluder buys nothing and there is
// no hierarchical-Z signal for rule (9)'s zcull-mode rewrite to affect.
layout(early_fragment_tests) in;

layout(push_constant) uniform PC {
    uint iters;   // tunable fragment cost -- see RASTER_FRAG_ITERS
    uint pass;    // unused here; kept so both stages agree on one layout
} pc;

layout(location = 0) in vec3 v_color;
layout(location = 0) out vec4 out_color;

void main() {
#ifdef COUNT_SMS
    atomicAdd(on_sm[gl_SMIDNV], 1u);
#endif
    // Same dependent-multiply LCG as shaders/spin.comp and
    // vkcuda_bench.c's PTX_SPIN kernel -- the tunable fragment cost.
    uint acc = uint(gl_FragCoord.x) * 1973u + uint(gl_FragCoord.y) * 9277u + 1u;
    for (uint i = 0u; i < pc.iters; ++i)
        acc = acc * 1664525u + 1013904223u;

    // Fold acc into the output so the loop cannot be dead-code-eliminated.
    out_color = vec4(v_color + float(acc & 0xFFu) * (1.0 / 255.0 / 4096.0), 1.0);
}
