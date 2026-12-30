#version 450

// Procedural geometry from gl_VertexIndex; no vertex buffers. pc.pass selects
// the shape, and the caller draws the background grid several times at
// different depths to produce real depth/ROP traffic rather than one flat
// pass.

layout(push_constant) uniform PC {
    uint  frag_iters;
    uint  pass;      // 0 = near occluder, >=1 = background layer (pass-1)
    uint  grid_n;
    uint  tex_samples;
    uint  layer_count;
    float t;
} pc;

layout(location = 0) out vec3 v_color;
layout(location = 1) out vec2 v_uv;

const vec2 QUAD[6] = vec2[6](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main() {
    uint corner = uint(gl_VertexIndex) % 6u;

    if (pc.pass == 0u) {
        vec2 p = vec2(-0.8) + QUAD[corner] * vec2(1.6);
        gl_Position = vec4(p, 0.1, 1.0);
        v_color = vec3(1.0, 0.55, 0.35);
        v_uv    = QUAD[corner] * 3.0 + vec2(pc.t * 0.05);
    } else {
        uint cellIdx = uint(gl_VertexIndex) / 6u;
        uint cx = cellIdx % pc.grid_n;
        uint cy = cellIdx / pc.grid_n;

        vec2 cellSize = vec2(2.0 / float(pc.grid_n));
        vec2 base = vec2(-1.0) + vec2(float(cx), float(cy)) * cellSize;
        vec2 p = base + QUAD[corner] * cellSize;

        // Back to front: layer 0 is farthest, each later layer nearer, so
        // every layer passes the depth test and blends over the previous one.
        // That is real overdraw and real ROP traffic. The near occluder still
        // rejects all of them across the 64% of the screen it covers, so
        // hierarchical-Z is still doing work too.
        // Space the layers across the usable depth range no matter how many
        // there are. A fixed step silently clipped every layer past ~10 out
        // of [0,1], which made a pass-count sweep quietly also a
        // geometry-count sweep.
        float layer = float(pc.pass - 1u);
        float span  = float(max(pc.layer_count - 1u, 1u));
        gl_Position = vec4(p, 0.95 - 0.90 * (layer / span), 1.0);
        v_color = vec3(0.35 + layer * 0.1, 0.45, 0.9 - layer * 0.1);
        v_uv    = vec2(float(cx), float(cy)) * 0.25 + QUAD[corner] * 0.25
                  + vec2(layer * 0.7, pc.t * 0.03);
    }
}
