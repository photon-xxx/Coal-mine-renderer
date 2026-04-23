#pragma once
#include "core/vec3.cuh"
#include "core/camera.cuh"
#include "scene/scene_data.cuh"

struct RenderConfig {
    int width = 800;
    int height = 600;
    int spp = 64;
    int max_depth = 8;
    float exposure = 1.0f;
    int apply_bloom = 0;
    int apply_vignette = 0;
    float bloom_threshold = 1.0f;
    float bloom_strength = 0.3f;
};

// M0: gradient test kernel
void render_gradient(float* d_framebuffer, int width, int height);

// M1+: full path tracing render
void render_scene(float* d_framebuffer, const RenderConfig& config,
                  const Camera& camera, const DeviceScene& scene);

// Fast geometry preview: single ray cast, normal-shaded, no PT/fog
void render_preview(float* d_framebuffer, int width, int height,
                    const Camera& camera, const DeviceScene& scene);
