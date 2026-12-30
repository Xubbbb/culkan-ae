#version 450

#ifdef COUNT_SMS // for culkan_where, which counts how often this runs on each SM
#extension GL_NV_shader_sm_builtins : require
layout(set = 0, binding = 0) buffer Counter { uint on_sm[]; };
#endif

// The vertex-bound scene's whole cost. Everything else in this pipeline is
// deliberately as close to free as a real draw can be, because the scene
// exists to answer one question -- what does the TPC partition cost a render
// whose bottleneck is GEOMETRY rather than fragments -- and a scene that is
// secretly fragment-bound would invert that answer.
//
// Geometry is procedural from gl_VertexIndex; there is no vertex buffer. The
// screen is a VTX_GRID_N x VTX_GRID_N grid of cells, one triangle per cell
// (three vertices, filling the cell's lower-left half). VTX_GRID_N is supplied
// by the build (glslangValidator --define-macro) from the same CMake variable
// that defines VERTEX_GRID_N for vkcuda_bench.c, which derives the draw's
// vertexCount from it -- the identical anti-drift arrangement raster.vert uses
// for GRID_N, and for the identical reason: a mismatch would silently change
// how much geometry is submitted with no build error and no symptom beyond a
// published number that means something other than its label.
//
// WHY THE FRAGMENT SIDE IS NEGLIGIBLE, and why that survives a resolution
// sweep. At the shipped grid the triangles are at or below one pixel, so the
// fragment work this draw generates is bounded by the TRIANGLE count, not by
// the pixel count: raising the resolution 16x cannot produce 16x the fragment
// invocations because there were never more than a few per triangle. The
// fragment shader itself (vertex_heavy.frag) writes one constant and reads
// nothing, there is no depth attachment, and no varyings are interpolated.
// That bound is what the second validation sweep measures rather than assumes.

layout(push_constant) uniform PC {
    uint iters;   // per-VERTEX loop iterations -- the runtime knob (--vtx-iters)
} pc;

#ifndef VTX_GRID_N
#error "VTX_GRID_N must be defined by the build (see CULKAN_VERTEX_GRID_N in CMakeLists.txt)"
#endif

// One triangle per cell: the cell's lower-left half.
const vec2 TRI[3] = vec2[3](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0));

void main() {
#ifdef COUNT_SMS
    atomicAdd(on_sm[gl_SMIDNV], 1u);
#endif
    uint vidx   = uint(gl_VertexIndex);
    uint cell   = vidx / 3u;
    uint corner = vidx % 3u;
    uint cx = cell % VTX_GRID_N;
    uint cy = cell / VTX_GRID_N;

    // The same dependent-multiply LCG as shaders/raster.frag, shaders/spin.comp
    // and vkcuda_bench.c's PTX_SPIN kernel, so a vertex iteration, a fragment
    // iteration and a tenant iteration all cost the same and the three scenes'
    // sizes can be reasoned about against each other. Seeded from vidx so the
    // chain is per-vertex and cannot be hoisted out of the shader.
    uint acc = vidx * 1973u + 1u;
    for (uint i = 0u; i < pc.iters; ++i)
        acc = acc * 1664525u + 1013904223u;

    vec2 cellSize = vec2(2.0 / float(VTX_GRID_N));
    vec2 base = vec2(-1.0) + vec2(float(cx), float(cy)) * cellSize;
    vec2 p = base + TRI[corner] * cellSize;

    // Fold acc into the position so the loop cannot be dead-code-eliminated --
    // this is the only consumer of acc, and gl_Position is the only output the
    // rest of the pipeline needs. The perturbation is at most 1e-6 NDC, which
    // is under 1% of a pixel even at --width 16384 (one pixel = 1.2e-4 NDC), so
    // it cannot change which samples are covered.
    p += vec2(float(acc & 0xFFu) * (1.0 / 255.0 / 1000000.0));

    gl_Position = vec4(p, 0.5, 1.0);
}
