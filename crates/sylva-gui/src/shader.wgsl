// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//
// Points as screen-aligned squares or discs, overlay lines, and eye-dome
// lighting. The scene pass writes each pixel's position along the view to a
// second target, which the lighting pass reads: sampling the depth buffer
// itself is not possible on every backend (OpenGL). Colours are display (gamma) values
// throughout: the target is a plain 8-bit texture that egui shows as is.

struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>,
    point_size: f32,
    edl_strength: f32,
    near: f32,
    far: f32,
    ortho: u32,
    edl_radius: f32,
    background: vec4<f32>,
    // The section, a vertical slab outside which nothing is drawn: across
    // it and along it, a unit direction with the centre's place along that
    // direction; then half the thickness, half the length, and 1 if it is on.
    section_across: vec4<f32>,
    section_along: vec4<f32>,
    section_half: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;

// Where the cloud being drawn lies in the scene. The points alone take it,
// in pipelines of their own, so the group is free for the lighting pass.
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

struct PointOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) corner: vec2<f32>,
    @location(2) depth: f32,
}

struct SceneOut {
    @location(0) color: vec4<f32>,
    // Where the pixel lies along the view, packed into the colour channels
    // of an 8-bit target (float targets cannot be drawn to on every
    // backend); alpha 0, the cleared value, marks the background.
    @location(1) depth: vec4<f32>,
}

// Position along the view direction in 0..1: log distance between the near
// and far planes in perspective, the plain depth in orthographic.
fn view_depth(clip: vec4<f32>) -> f32 {
    var t = clip.z;
    if u.ortho == 0u {
        t = log2(max(clip.w, u.near) / u.near) / log2(u.far / u.near);
    }
    return clamp(t, 0.0, 0.999999);
}

// 1 for a position outside the section, 0 inside it or when there is none.
fn outside_section(pos: vec3<f32>) -> f32 {
    if u.section_half.z < 0.5 {
        return 0.0;
    }
    let across = abs(dot(u.section_across.xyz, pos) - u.section_across.w);
    let along = abs(dot(u.section_along.xyz, pos) - u.section_along.w);
    return select(0.0, 1.0, across > u.section_half.x || along > u.section_half.y);
}

fn pack_depth(t: f32) -> vec4<f32> {
    var enc = fract(t * vec3<f32>(1.0, 255.0, 65025.0));
    enc -= enc.yzz * vec3<f32>(1.0 / 255.0, 1.0 / 255.0, 0.0);
    return vec4<f32>(enc, 1.0);
}

@vertex
fn vs_point(@builtin(vertex_index) vi: u32, @location(0) place: vec3<f32>, @location(1) color: vec4<f32>) -> PointOut {
    let pos = (model * vec4<f32>(place, 1.0)).xyz;
    let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32((vi >> 1u) & 1u) * 2.0 - 1.0);
    var out: PointOut;
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.position = vec4<f32>(clip.xy + corner * u.point_size / u.viewport * clip.w, clip.z, clip.w);
    out.color = color;
    out.corner = corner;
    out.depth = view_depth(clip);
    if outside_section(pos) > 0.5 {
        // Out of the view altogether: nothing is drawn of it.
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

// A point as a single pixel: one vertex a point, where the square takes four.
@vertex
fn vs_dot(@location(0) place: vec3<f32>, @location(1) color: vec4<f32>) -> PointOut {
    let pos = (model * vec4<f32>(place, 1.0)).xyz;
    var out: PointOut;
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.position = clip;
    out.color = color;
    out.corner = vec2<f32>(0.0, 0.0);
    out.depth = view_depth(clip);
    if outside_section(pos) > 0.5 {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

@fragment
fn fs_point(in: PointOut) -> SceneOut {
    // A transparent colour marks a point as hidden.
    if in.color.a < 0.5 || (u.point_size >= 3.0 && dot(in.corner, in.corner) > 1.0) {
        discard;
    }
    return SceneOut(vec4<f32>(in.color.rgb, 1.0), pack_depth(in.depth));
}

struct LineOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) depth: f32,
    // How far outside the section, from 0 (inside) to 1.
    @location(2) outside: f32,
}

@vertex
fn vs_line(@location(0) pos: vec3<f32>, @location(1) color: vec4<f32>) -> LineOut {
    var out: LineOut;
    out.position = u.view_proj * vec4<f32>(pos, 1.0);
    out.depth = view_depth(out.position);
    // Pulled a little towards the viewer so that a line lying on a surface is not buried in it.
    out.position.z -= 0.00002 * out.position.w;
    out.color = color;
    out.outside = outside_section(pos);
    return out;
}

@fragment
fn fs_line(in: LineOut) -> SceneOut {
    // A line or a face that crosses the edge of the section is cut about half way across it.
    if in.outside > 0.5 {
        discard;
    }
    return SceneOut(vec4<f32>(in.color.rgb, 1.0), pack_depth(in.depth));
}

@group(1) @binding(0) var scene_color: texture_2d<f32>;
@group(1) @binding(1) var scene_depth: texture_2d<f32>;

@vertex
fn vs_screen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

// Depth of a pixel as the shading compares it, or -1 for the background:
// log2 of the distance in perspective, so that the result does not depend on
// the distance to the scene; in orthographic, where there is no such
// scaling, metres as a fraction of the height of the view.
fn shading_depth(px: vec2<i32>) -> f32 {
    let enc = textureLoad(scene_depth, px, 0);
    if enc.a < 0.5 {
        return -1.0;
    }
    let t = dot(enc.rgb, vec3<f32>(1.0, 1.0 / 255.0, 1.0 / 65025.0));
    if u.ortho != 0u {
        return t * (u.far - u.near) / max(u.background.w, 1e-6);
    }
    return t * log2(u.far / u.near);
}

@fragment
fn fs_edl(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(frag.xy);
    let size = vec2<i32>(textureDimensions(scene_depth));
    let z = shading_depth(px);
    if z < 0.0 {
        return vec4<f32>(u.background.rgb, 1.0);
    }
    let color = textureLoad(scene_color, px, 0).rgb;
    if u.edl_strength <= 0.0 {
        return vec4<f32>(color, 1.0);
    }
    // Eye-dome lighting (Boucheny 2009): a pixel is darkened by how far it
    // lies behind its neighbours.
    var offsets = array<vec2<f32>, 8>(
        vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
        vec2<f32>(0.7071, 0.7071), vec2<f32>(-0.7071, 0.7071), vec2<f32>(0.7071, -0.7071), vec2<f32>(-0.7071, -0.7071),
    );
    var response = 0.0;
    for (var i = 0; i < 8; i++) {
        let q = clamp(px + vec2<i32>(round(offsets[i] * u.edl_radius)), vec2<i32>(0, 0), size - vec2<i32>(1, 1));
        let zn = shading_depth(q);
        if zn >= 0.0 {
            response += max(0.0, z - zn);
        }
    }
    let shade = exp(-response / 8.0 * 300.0 * u.edl_strength);
    return vec4<f32>(color * shade, 1.0);
}
