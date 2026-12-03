// Cinematic HDR Bloom + Filmic ACES Color Grading Post-Process Pipeline
// Turns linear HDR sunset sky, golden Pacific glitter, & emissive car LEDs into crisp AAA visuals!

struct PostParams {
  invTexSize: vec2<f32>,
  bloomThreshold: f32,
  bloomIntensity: f32,
  exposure: f32,
  visMode: f32, // 0.0 = HDR Filmic + Bloom, > 0.5 = Passthrough X-Ray Diagnostic!
  dirX: f32,
  dirY: f32,
};

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var bloomTex: texture_2d<f32>;
@group(0) @binding(3) var linSampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) vid: u32) -> VsOut {
  var out: VsOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

// 1. Soft-knee HDR bright-pass extraction (4-tap box downsample)
@fragment
fn fs_bloom_extract(in: VsOut) -> @location(0) vec4<f32> {
  let d = params.invTexSize;
  let c0 = textureSample(srcTex, linSampler, in.uv + vec2<f32>(-d.x, -d.y)).rgb;
  let c1 = textureSample(srcTex, linSampler, in.uv + vec2<f32>( d.x, -d.y)).rgb;
  let c2 = textureSample(srcTex, linSampler, in.uv + vec2<f32>(-d.x,  d.y)).rgb;
  let c3 = textureSample(srcTex, linSampler, in.uv + vec2<f32>( d.x,  d.y)).rgb;
  // Clamp extreme fireflies so bloom stays silky smooth
  let avg = min((c0 + c1 + c2 + c3) * 0.25, vec3<f32>(12.0));

  let luma = max(avg.r, max(avg.g, avg.b));
  let thresh = params.bloomThreshold;
  let knee = 0.52;
  let soft = clamp(luma - thresh + knee, 0.0, 2.0 * knee);
  let softContrib = (soft * soft) / (4.0 * knee + 1e-5);
  let contrib = max(luma - thresh, softContrib) / max(luma, 1e-5);
  return vec4<f32>(avg * max(contrib, 0.0), 1.0);
}

// 2. Separable wide 9-tap Gaussian blur (runs H then V at quarter resolution!)
@fragment
fn fs_bloom_blur(in: VsOut) -> @location(0) vec4<f32> {
  let stepUv = vec2<f32>(params.dirX, params.dirY) * params.invTexSize;
  let w0 = 0.227027;
  let w1 = 0.1945946;
  let w2 = 0.1216216;
  let w3 = 0.054054;
  let w4 = 0.016216;

  var sum = textureSample(srcTex, linSampler, in.uv).rgb * w0;
  sum += (textureSample(srcTex, linSampler, in.uv + stepUv * 1.4).rgb +
          textureSample(srcTex, linSampler, in.uv - stepUv * 1.4).rgb) * w1;
  sum += (textureSample(srcTex, linSampler, in.uv + stepUv * 3.1).rgb +
          textureSample(srcTex, linSampler, in.uv - stepUv * 3.1).rgb) * w2;
  sum += (textureSample(srcTex, linSampler, in.uv + stepUv * 5.0).rgb +
          textureSample(srcTex, linSampler, in.uv - stepUv * 5.0).rgb) * w3;
  sum += (textureSample(srcTex, linSampler, in.uv + stepUv * 7.0).rgb +
          textureSample(srcTex, linSampler, in.uv - stepUv * 7.0).rgb) * w4;
  return vec4<f32>(sum, 1.0);
}

fn acesFilmic(x: vec3<f32>) -> vec3<f32> {
  // Rich ACES filmic approximation preserving golden-hour warmth & deep shadow saturation
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// 3. Final HDR Composite + Filmic ACES Tone Map + Subtle Cinematic Contrast & Vignette
@fragment
fn fs_tonemap_composite(in: VsOut) -> @location(0) vec4<f32> {
  let hdr = textureSample(srcTex, linSampler, in.uv);

  // Bypass tone mapping & bloom completely in X-Ray diagnostic modes (visMode > 0) so colors stay exact!
  if (params.visMode > 0.5) {
    return vec4<f32>(clamp(hdr.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  let bloom = textureSample(bloomTex, linSampler, in.uv).rgb;
  var col = max(hdr.rgb, vec3<f32>(0.0)) + bloom * params.bloomIntensity;

  // Exposure + Filmic ACES tone curve
  col *= params.exposure;
  var mapped = acesFilmic(col);

  // Subtle California golden-hour cinematic grade:
  //   - Gentle S-curve micro-contrast so cliffs & shadows have rich depth (zero milky washout!)
  //   - Subtle cool-teal depth in lowest shadows, warm sunlit lift in highlights
  let lum = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
  let satBoost = mix(vec3<f32>(lum), mapped, 1.12);
  mapped = clamp(satBoost, vec3<f32>(0.0), vec3<f32>(1.0));
  mapped = mix(mapped, mapped * mapped * (3.0 - 2.0 * mapped), 0.12);

  // Very subtle photographic lens vignette (draws eye straight down the highway / Bixby Bridge!)
  let d = in.uv - vec2<f32>(0.5, 0.5);
  let vig = 1.0 - dot(d, d) * 0.24;
  mapped *= clamp(vig, 0.78, 1.0);

  return vec4<f32>(pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
