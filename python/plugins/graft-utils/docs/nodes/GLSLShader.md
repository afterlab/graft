# GLSL shader

Run a GLSL fragment shader over every image of the batch: a bundled look (VHS, film grain, chromatic aberration) or your own code, with time, frame, resolution and four parameters as uniforms. Runs headless on OpenGL 3.3; a shader that does not compile passes the image through and shows the compile log on the node. The alpha the shader writes comes out as the mask.

## Inputs

- **image** (`Image`)
- **look** (`String`, default custom): custom runs the code below. vhs: p1 scanlines and softness, p2 tape noise, p3 colour bleed, p4 tracking wobble. film_grain: p1 amount, p2 grain size, p3 colour grain, p4 keep shadows and highlights clean. chromatic_aberration: p1 radial strength, p2 spectral smear, p3 lateral shift, p4 vignette. With p1..p4 at 0 a look leaves the picture as it is.
- **code** (`String`, default // GLSL 3.30 fragment shader, run once per pixel of every frame. Write the colour to fragColor (alpha goes to the mask
// output). Ready to use: image, image_2 (sampler2D), uv (0..1, bottom-left origin), resolution, input_resolution,
// time, frame, frame_count, fps, seed, p1..p4. Shadertoy names work too (iChannel0, iResolution, iTime, mainImage).
void main() {
    vec4 c = texture(image, uv);
    fragColor = vec4(c.rgb, 1.0);
}
): GLSL 3.30 fragment shader body: write fragColor. Uniforms image, image_2, uv, resolution, input_resolution, time, frame, frame_count, fps, seed and p1..p4 are declared for you, and the Shadertoy names (iChannel0, iChannel1, iResolution, iTime, iFrame, mainImage) work too. uv and gl_FragCoord start at the bottom-left. Code that starts with its own #version line is compiled as it is. Used when look is custom.
- **p1** (`Float`, default 0.5): Shader parameter p1 (uniform float p1); what it does depends on the look.
- **p2** (`Float`, default 0.5): Shader parameter p2 (uniform float p2); what it does depends on the look.
- **p3** (`Float`, default 0.5): Shader parameter p3 (uniform float p3); what it does depends on the look.
- **p4** (`Float`, default 0.5): Shader parameter p4 (uniform float p4); what it does depends on the look.
- **second image** (`Image`, optional): Bound to image_2 (iChannel1); frame i uses its frame i, or its last one. Without it image_2 is the input.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}): uniform int seed (the value modulo 2^31); the bundled noise changes with it and with the frame.
- **width** (`Int`, default 0, advanced): Output width; 0 = the input's.
- **height** (`Int`, default 0, advanced): Output height; 0 = the input's.
- **time** (`Float`, default 0.0, advanced): time (seconds) of the first image.
- **fps** (`Float`, default 24.0, advanced): Each next image of the batch is 1/fps seconds later.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.utils@1.1/GLSLShader`, category `image/effects`.
