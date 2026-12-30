#version 450

// Procedurally generates all geometry from gl_VertexIndex -- there is no
// vertex buffer anywhere in this shader or its caller. pc.pass selects the
// shape:
//   0 = the near occluder: one NDC quad (2 triangles, 6 verts), drawn with
//       vkCmdDraw.
//   1 = the far background: a GRID_N x GRID_N grid of quads (2*GRID_N^2
//       triangles) covering the full screen, drawn with vkCmdDrawIndirect.
// GRID_N is supplied by the build (glslangValidator --define-macro), from the
// same CMake variable that defines RASTER_GRID_N for vkcuda_bench.c, which
// derives the indirect draw's vertexCount from it. There is deliberately no
// literal here to drift from that one.
//
// Depths are chosen so a meaningful fraction of the background depth-rejects
// behind the occluder while the rest survives to be shaded -- see that
// file's header comment for the full reasoning (why this needs to be
// neither "everything visible" nor "everything culled").

layout(push_constant) uniform PC {
    uint iters;   // fragment-shader loop iterations; unused here, kept so
                  // both stages agree on one push-constant layout
    uint pass;
} pc;

layout(location = 0) out vec3 v_color;

#ifndef GRID_N
#error "GRID_N must be defined by the build (see CULKAN_RASTER_GRID_N in CMakeLists.txt)"
#endif

// Two triangles per quad, corner offsets in [0,1]^2.
const vec2 QUAD[6] = vec2[6](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main() {
    if (pc.pass == 0u) {
        // Occluder: fixed quad spanning NDC [-0.8,0.8]^2 (64% of the
        // screen's area) at near depth.
        vec2 p = vec2(-0.8) + QUAD[gl_VertexIndex] * vec2(1.6);
        gl_Position = vec4(p, 0.1, 1.0);
        v_color = vec3(1.0, 0.35, 0.2);
    } else {
        // Background: GRID_N x GRID_N grid over the full screen [-1,1]^2 at
        // far depth -- the fraction of it under the occluder depth-rejects.
        uint vidx    = uint(gl_VertexIndex);
        uint cellIdx = vidx / 6u;
        uint corner  = vidx % 6u;
        uint cx = cellIdx % GRID_N;
        uint cy = cellIdx / GRID_N;

        vec2 cellSize = vec2(2.0 / float(GRID_N));
        vec2 base = vec2(-1.0) + vec2(float(cx), float(cy)) * cellSize;
        vec2 p = base + QUAD[corner] * cellSize;
        gl_Position = vec4(p, 0.9, 1.0);
        v_color = vec3(0.2, 0.35, 1.0);
    }
}
