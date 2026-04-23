#pragma once
#include "core/vec3.cuh"

// ACES Filmic Tone Mapping
__device__ inline vec3 aces_tonemap(const vec3& x) {
    float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    vec3 num = x * (a * x + vec3(b));
    vec3 den = x * (c * x + vec3(d)) + vec3(e);
    return vec3(clampf(num.x / den.x, 0, 1),
                clampf(num.y / den.y, 0, 1),
                clampf(num.z / den.z, 0, 1));
}

// Gamma correction
__device__ inline vec3 gamma_correct(const vec3& c, float gamma = 2.2f) {
    float inv = 1.0f / gamma;
    return vec3(powf(fmaxf(c.x, 0.0f), inv),
                powf(fmaxf(c.y, 0.0f), inv),
                powf(fmaxf(c.z, 0.0f), inv));
}

// Vignette effect: darken corners
__device__ inline float vignette(float u, float v, float strength = 0.4f) {
    float dx = u - 0.5f, dy = v - 0.5f;
    float d2 = dx * dx + dy * dy;
    return 1.0f - strength * d2 * 4.0f;
}

// ---- Bloom (GPU kernels) ----

// Extract bright pixels above threshold
__global__ void bloom_extract_kernel(const vec3* input, vec3* bright, int w, int h, float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * w + x;
    float lum = luminance(input[idx]);
    bright[idx] = lum > threshold ? input[idx] * ((lum - threshold) / lum) : vec3(0);
}

// Simple separable Gaussian blur (horizontal pass)
__global__ void blur_h_kernel(const vec3* input, vec3* output, int w, int h, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    vec3 sum(0);
    float wt = 0;
    for (int dx = -radius; dx <= radius; dx++) {
        int sx = x + dx;
        if (sx < 0 || sx >= w) continue;
        float g = expf(-0.5f * (float)(dx * dx) / (float)(radius * radius / 4 + 1));
        sum += g * input[y * w + sx];
        wt += g;
    }
    output[y * w + x] = sum / wt;
}

// Gaussian blur (vertical pass)
__global__ void blur_v_kernel(const vec3* input, vec3* output, int w, int h, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    vec3 sum(0);
    float wt = 0;
    for (int dy = -radius; dy <= radius; dy++) {
        int sy = y + dy;
        if (sy < 0 || sy >= h) continue;
        float g = expf(-0.5f * (float)(dy * dy) / (float)(radius * radius / 4 + 1));
        sum += g * input[sy * w + x];
        wt += g;
    }
    output[y * w + x] = sum / wt;
}

// Combine original + bloom
__global__ void bloom_combine_kernel(vec3* output, const vec3* bloom, int w, int h, float bloom_strength) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * w + x;
    output[idx] = output[idx] + bloom_strength * bloom[idx];
}

// Full bloom post-process on device buffers
inline void apply_bloom_gpu(vec3* d_framebuffer, int w, int h,
                             float threshold = 1.0f, float strength = 0.3f, int radius = 20) {
    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);

    vec3 *d_bright, *d_temp;
    cudaMalloc(&d_bright, w * h * sizeof(vec3));
    cudaMalloc(&d_temp, w * h * sizeof(vec3));

    bloom_extract_kernel<<<grid, block>>>(d_framebuffer, d_bright, w, h, threshold);

    // Multi-pass blur for wider bloom
    for (int pass = 0; pass < 3; pass++) {
        blur_h_kernel<<<grid, block>>>(d_bright, d_temp, w, h, radius);
        blur_v_kernel<<<grid, block>>>(d_temp, d_bright, w, h, radius);
    }

    bloom_combine_kernel<<<grid, block>>>(d_framebuffer, d_bright, w, h, strength);

    cudaFree(d_bright);
    cudaFree(d_temp);
}

// Tone mapping + gamma correction kernel
__global__ void tonemap_kernel(vec3* fb, int w, int h, float exposure, int apply_vignette) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * w + x;

    vec3 c = fb[idx] * exposure;
    c = aces_tonemap(c);

    if (apply_vignette) {
        float u = (float)x / (float)w;
        float v = (float)y / (float)h;
        c = c * vignette(u, v, 0.4f);
    }

    c = gamma_correct(c);
    fb[idx] = c;
}
