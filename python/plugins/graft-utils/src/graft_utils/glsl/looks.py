"""Bundled looks: GLSL bodies written for this pack, using the uniforms of render.UNIFORMS (p1..p4 in 0..1).

Every look leaves the picture unchanged with all four parameters at 0, and 0.5 is a moderate setting.
"""

from __future__ import annotations

# pcg3d (Jarzynski and Olano, "Hash Functions for GPU Rendering", 2020): stable integer noise on every driver.
NOISE = """\
uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
vec3 rnd3(vec2 cell, int k) {
    return vec3(pcg3d(uvec3(ivec3(ivec2(floor(cell)), k)))) * (1.0 / 4294967295.0);
}
float rnd(vec2 cell, int k) { return rnd3(cell, k).x; }
int clock_seed() { return seed * 7919 + frame + int(floor(time * 1000.0)); }
"""

VHS = NOISE + """\
// p1 scanlines and softness, p2 tape noise, p3 colour bleed, p4 tracking wobble.
vec3 to_yiq(vec3 c) { return mat3(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312) * c; }
vec3 to_rgb(vec3 c) { return mat3(1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703) * c; }

void main() {
    int k = clock_seed();
    float line = floor(uv.y * resolution.y);
    // Wobble: every line slides a little; the bottom band (head switching) slides more.
    float band = 1.0 - smoothstep(0.0, 0.08, uv.y);
    float wobble = (rnd(vec2(line, 0.0), k) - 0.5) * 0.004 * p4 + band * (rnd(vec2(0.0, 1.0), k) - 0.3) * 0.06 * p4;
    vec2 st = vec2(uv.x + wobble, uv.y);
    // Softness: luma is a short horizontal blur; chroma a wider one, shifted right.
    float px = 1.0 / resolution.x;
    float soft = 1.5 * p1 * px;
    float y = 0.0;
    for (int i = -2; i <= 2; i++) y += to_yiq(texture(image, st + vec2(float(i) * soft, 0.0)).rgb).x;
    y /= 5.0;
    float bleed = p3 * 0.012;
    vec2 iq = vec2(0.0);
    for (int i = 0; i < 8; i++) iq += to_yiq(texture(image, st + vec2((float(i) / 7.0 - 0.3) * bleed, 0.0)).rgb).yz;
    iq /= 8.0;
    // Tape noise: fine luma noise plus a few bright streaks.
    float n = rnd(gl_FragCoord.xy, k) - 0.5;
    float streak = step(1.0 - 0.002 * p2, rnd(vec2(floor(gl_FragCoord.x / 24.0), line), k + 1));
    y += n * 0.16 * p2 + streak * 0.5 * p2;
    // Scanlines.
    y *= 1.0 - 0.35 * p1 * (0.5 + 0.5 * cos(gl_FragCoord.y * 3.14159265));
    vec3 c = to_rgb(vec3(y, iq * (1.0 - 0.25 * p1)));
    fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

GRAIN = NOISE + """\
// p1 amount, p2 grain size, p3 colour grain (0 mono, 1 per channel), p4 keep shadows and highlights clean.
vec3 grain_at(vec2 p, int k) {
    // Bilinear value noise; the sum of three uniforms is close to a Gaussian.
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    vec3 a = rnd3(i, k), b = rnd3(i + vec2(1, 0), k), c = rnd3(i + vec2(0, 1), k), d = rnd3(i + vec2(1, 1), k);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    vec3 src = texture(image, uv).rgb;
    int k = clock_seed();
    float size = 1.0 + 3.0 * p2;
    vec2 p = gl_FragCoord.xy / size;
    vec3 g = (grain_at(p, k) + grain_at(p + 17.3, k + 1) + grain_at(p + 41.7, k + 2)) / 3.0 - 0.5;
    g = mix(vec3(g.x), g, p3) * 2.0;
    float luma = dot(src, vec3(0.2126, 0.7152, 0.0722));
    float response = mix(1.0, 4.0 * luma * (1.0 - luma), p4);
    fragColor = vec4(clamp(src + g * 0.25 * p1 * response, 0.0, 1.0), 1.0);
}
"""

CHROMATIC_ABERRATION = """\
// p1 strength (radial, strongest at the corners), p2 spectral smear, p3 lateral shift to the right, p4 vignette.
void main() {
    vec2 d = uv - 0.5;
    vec2 shift = d * 0.03 * p1 + vec2(0.006 * p3, 0.0);
    vec3 sharp = vec3(texture(image, uv + shift).r, texture(image, uv).g, texture(image, uv - shift).b);
    // Smear: nine taps from -shift to +shift, red weighted to the + side, blue to the - side.
    vec3 acc = vec3(0.0), wsum = vec3(0.0);
    for (int i = 0; i < 9; i++) {
        float t = float(i) / 4.0 - 1.0;
        vec3 w = max(vec3(t, 1.0 - abs(t), -t), 0.0) + 0.05;
        acc += texture(image, uv + shift * t).rgb * w;
        wsum += w;
    }
    vec3 c = mix(sharp, acc / wsum, p2);
    c *= 1.0 - p4 * 0.6 * smoothstep(0.2, 0.75, length(d));
    fragColor = vec4(c, 1.0);
}
"""

CUSTOM = """\
// GLSL 3.30 fragment shader, run once per pixel of every frame. Write the colour to fragColor (alpha goes to the mask
// output). Ready to use: image, image_2 (sampler2D), uv (0..1, bottom-left origin), resolution, input_resolution,
// time, frame, frame_count, fps, seed, p1..p4. Shadertoy names work too (iChannel0, iResolution, iTime, mainImage).
void main() {
    vec4 c = texture(image, uv);
    fragColor = vec4(c.rgb, 1.0);
}
"""

LOOKS = {"vhs": VHS, "film_grain": GRAIN, "chromatic_aberration": CHROMATIC_ABERRATION}
CHOICES = ["custom", *LOOKS]
