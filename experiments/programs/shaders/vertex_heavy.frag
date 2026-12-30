#version 450

// Deliberately the cheapest legal fragment shader: one constant store, no
// interpolated inputs, no push constants, no loop. The vertex-bound scene's
// second validation sweep (flat across a 16x pixel-count change) rests on the
// fragment side costing nothing that scales, so there is nothing here to
// scale. If a future reader adds work to this file, that sweep must be re-run
// -- it is the only thing standing between this scene and the
// fragment-bound scene it is supposed to be the opposite of.

layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(0.2, 0.6, 0.9, 1.0);
}
