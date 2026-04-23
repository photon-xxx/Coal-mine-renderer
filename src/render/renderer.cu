#include "render/renderer.cuh"
#include "render/postprocess.cuh"
#include "geometry/sphere.cuh"

static_assert(sizeof(vec3) == sizeof(float) * 3, "vec3 must be tightly packed");
#include "geometry/plane.cuh"
#include "geometry/cylinder.cuh"
#include "geometry/box.cuh"
#include "geometry/triangle.cuh"
#include "texture/texture.cuh"
#include "texture/coal_texture.cuh"
#include "util/random.cuh"
#include <cstdio>

// ============================================================
// M0: Gradient kernel
// ============================================================
__global__ void gradient_kernel(float* fb, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v = (float)y / (float)(h - 1);
    (void)x; // u not needed, v drives the vertical gradient
    v = 1.0f - v; // flip Y so top is sky

    vec3 color = lerp(vec3(1.0f), vec3(0.5f, 0.7f, 1.0f), v);

    int idx = (y * w + x) * 3;
    fb[idx + 0] = color.x;
    fb[idx + 1] = color.y;
    fb[idx + 2] = color.z;
}

void render_gradient(float* d_framebuffer, int width, int height) {
    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    gradient_kernel<<<grid, block>>>(d_framebuffer, width, height);
    cudaDeviceSynchronize();
}

// ============================================================
// Hit testing
// ============================================================
__device__ bool hit_object(const SceneObject& obj, const Ray& r,
                            float t_min, float t_max, HitRecord& rec,
                            const vec3* mesh_verts = nullptr,
                            const vec3* mesh_norms = nullptr) {
    switch (obj.type) {
        case GeomType::SPHERE:   return hit_sphere(obj.sphere, r, t_min, t_max, rec);
        case GeomType::PLANE:    return hit_plane(obj.plane, r, t_min, t_max, rec);
        case GeomType::CYLINDER: return hit_cylinder(obj.cylinder, r, t_min, t_max, rec);
        case GeomType::BOX:      return hit_box(obj.box, r, t_min, t_max, rec);
        case GeomType::TRIANGLE:
            if (mesh_verts && mesh_norms)
                return hit_triangle(obj.triangle, mesh_verts, mesh_norms, r, t_min, t_max, rec);
            return false;
    }
    return false;
}

// BVH traversal (iterative with stack)
__device__ bool hit_scene_bvh(const DeviceScene& scene, const Ray& r,
                               float t_min, float t_max, HitRecord& rec) {
    if (scene.num_bvh_nodes == 0) return false;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0; // root

    bool any_hit = false;
    float closest = t_max;

    while (sp > 0) {
        int node_idx = stack[--sp];
        const BVHNode& node = scene.bvh_nodes[node_idx];

        if (!node.bbox.hit(r, t_min, closest)) continue;

        if (node.is_leaf) {
            int start = node.left;
            int count = node.right;
            for (int i = 0; i < count; i++) {
                int obj_idx = scene.object_indices[start + i];
                HitRecord temp;
                if (hit_object(scene.objects[obj_idx], r, t_min, closest, temp,
                               scene.mesh_vertices, scene.mesh_normals)) {
                    closest = temp.t;
                    rec = temp;
                    rec.material_id = scene.objects[obj_idx].material_id;
                    any_hit = true;
                }
            }
        } else {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return any_hit;
}

// ============================================================
// BRDF evaluation & sampling
// ============================================================

// GGX Normal Distribution Function
__device__ inline float ggx_D(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    return a2 / (3.14159265f * d * d + 1e-7f);
}

// Schlick Fresnel approximation
__device__ inline float schlick_fresnel(float cos_theta, float f0) {
    float t = 1.0f - cos_theta;
    float t2 = t * t;
    return f0 + (1.0f - f0) * t2 * t2 * t;
}

__device__ inline vec3 schlick_fresnel_v(float cos_theta, const vec3& f0) {
    float t = 1.0f - cos_theta;
    float t2 = t * t;
    float t5 = t2 * t2 * t;
    return f0 + (vec3(1) - f0) * t5;
}

// Smith-GGX Geometry function (single direction)
__device__ inline float smith_G1(float NdotV, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = NdotV + sqrtf(a2 + (1.0f - a2) * NdotV * NdotV);
    return 2.0f * NdotV / (denom + 1e-7f);
}

__device__ inline float smith_G(float NdotV, float NdotL, float roughness) {
    return smith_G1(NdotV, roughness) * smith_G1(NdotL, roughness);
}

// GGX importance sampling: sample a microfacet normal
__device__ inline vec3 sample_ggx(curandState* rng, const vec3& N, float roughness) {
    float a = roughness * roughness;
    float r1 = random_float(rng);
    float r2 = random_float(rng);

    float phi = 2.0f * 3.14159265f * r1;
    float cos_theta = sqrtf((1.0f - r2) / (1.0f + (a * a - 1.0f) * r2));
    float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);

    vec3 tangent, bitangent;
    build_onb(N, tangent, bitangent);

    vec3 H = sin_theta * cosf(phi) * tangent +
             sin_theta * sinf(phi) * bitangent +
             cos_theta * N;
    return normalize(H);
}

// ============================================================
// Volumetric Tyndall estimator — equi-angular single-scattering with
// stratified multi-sample per primary ray
// ------------------------------------------------------------
// For each primary ray we draw N_TYNDALL_TAPS scatter samples, each
// choosing ONE light uniformly and doing equi-angular sampling toward
// that light. Multi-tap within one pixel sample smooths Tyndall beams
// at fixed SPP; the cost is O(N_taps) shadow rays (much cheaper than
// increasing SPP since we skip the per-pixel camera+primary BVH work).
//
// Per tap:
//   1. Choose light l uniformly, weight by num_lights.
//   2. Equi-angular-sample a distance t in [0, t_max) such that
//      pdf(t) ∝ 1/(distance(ray.at(t), L)^2) — concentrated near L.
//   3. Compute Tr(O,P) via ratio tracking (unbiased in heterogeneous media).
//   4. Trace shadow ray; compute Tr(P,L) via ratio tracking.
//   5. Contribution += num_lights * Tr_in * Tr_sh * L_i(P) * phase
//                        * sigma_s(P) * scatter_color / pdf(t) / N_taps
// ============================================================

#define N_TYNDALL_TAPS 4  // samples per primary ray (trade quality vs speed)

__device__ vec3 estimate_single_scatter_equiangular(const DeviceScene& scene,
                                                     const Ray& ray,
                                                     float surface_t,
                                                     curandState* rng) {
    if (!scene.has_volume || scene.num_lights <= 0) return vec3(0);

    const VolumeMedium& vol = scene.volume;
    const float t_near = 1e-3f;
    const float t_far  = fminf(surface_t, 80.0f);
    if (t_far <= t_near) return vec3(0);
    const int Nl = scene.num_lights;
    const float inv_taps = 1.0f / (float)N_TYNDALL_TAPS;

    vec3 accum(0);

    #pragma unroll
    for (int tap = 0; tap < N_TYNDALL_TAPS; ++tap) {
        // Pick a light uniformly
        int li = (int)(random_float(rng) * (float)Nl);
        if (li >= Nl) li = Nl - 1;
        const SpotLight& L = scene.lights[li];

        // Equi-angular distance sample w/ stratified jitter
        //   ξ is offset into the ith stratum of [0,1] so each tap samples a
        //   different portion of the angular range — dramatic variance drop.
        float xi = ((float)tap + random_float(rng)) * inv_taps;
        float pdf_t;
        float t_s = equi_angular_sample(ray.origin, ray.direction, L.position,
                                         t_near, t_far, xi, pdf_t);
        if (!(t_s > t_near && t_s < t_far) || !(pdf_t > 1e-20f)) continue;

        vec3 P = ray.at(t_s);
        float density_P = get_density(vol, scene.perlin, P);
        if (density_P < 1e-8f) continue;

        // Direct light at P
        vec3 wi; float light_dist;
        vec3 Li = eval_spotlight(L, P, wi, light_dist);
        if (Li.length_squared() < 1e-10f) continue;

        // Geometric visibility (surface blockers only)
        Ray shadow_ray(P, wi);
        HitRecord shadow_rec;
        if (hit_scene_bvh(scene, shadow_ray, 0.001f, light_dist - 0.001f, shadow_rec)) continue;

        // Volume transmittance along both legs (ratio tracking, unbiased)
        float Tr_in = volume_transmittance(vol, scene.perlin, ray, t_s, rng);
        if (Tr_in < 1e-6f) continue;
        float Tr_sh = volume_transmittance(vol, scene.perlin, shadow_ray, light_dist, rng);
        if (Tr_sh < 1e-6f) continue;

        // HG phase function
        float phase = hg_phase(dot(normalize(ray.direction), wi), vol.hg_g);

        // sigma_s = density * albedo; color tint from scatter_color
        vec3 sigma_s = vol.scatter_color * (density_P * vol.scatter_albedo);

        // MC estimator weighted by 1/N_TAPS (mean) and Nl (uniform light selection).
        accum += ((float)Nl * inv_taps) * Tr_in * Tr_sh * Li * phase * sigma_s / pdf_t;
    }
    return accum;
}

// ============================================================
// Path tracing kernel
// ============================================================
// launch_bounds(256, 4): declare max 256 threads/block and hint at 4 resident blocks/SM.
// Allows nvcc to cap per-thread register allocation so the SM can actually host those
// 1024 concurrent threads — key for latency hiding in this BVH/volume-heavy kernel.
__global__ __launch_bounds__(256, 4)
void pathtrace_kernel(vec3* fb, int w, int h, int spp, int max_depth,
                                  Camera camera, DeviceScene scene, unsigned long long seed) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int pixel_idx = y * w + x;
    curandState rng;
    curand_init(seed + pixel_idx, 0, 0, &rng);

    vec3 color(0);

    for (int s = 0; s < spp; s++) {
        float u = ((float)x + random_float(&rng)) / (float)w;
        float v = ((float)(h - 1 - y) + random_float(&rng)) / (float)h;

        Ray ray = camera.get_ray(u, v);
        vec3 throughput(1.0f);
        vec3 sample_color(0);

        for (int depth = 0; depth < max_depth; depth++) {
            // Find surface intersection (single BVH traversal)
            HitRecord rec;
            bool has_surface = hit_scene_bvh(scene, ray, 0.001f, 1e30f, rec);
            float surface_t = has_surface ? rec.t : 1e30f;

            // ==============================================
            // Volume interaction
            //   depth 0  -> Equi-angular single-scatter + ratio-tracked transmittance
            //               (high-quality Tyndall, low variance)
            //   depth >0 -> Delta tracking (stochastic multiple scattering)
            // ==============================================
            if (scene.has_volume) {
                if (depth == 0) {
                    // (a) Add equi-angular single-scatter contribution to the pixel
                    vec3 Ls = estimate_single_scatter_equiangular(scene, ray, surface_t, &rng);
                    sample_color += throughput * Ls;

                    // (b) Attenuate path throughput by transmittance from camera to surface
                    float Tr_surf = volume_transmittance(scene.volume, scene.perlin,
                                                          ray, surface_t, &rng);
                    throughput *= Tr_surf;
                    // Fall through to surface shading (no delta-tracking scatter event
                    // on the primary ray; multiple scattering picks up on bounces)
                } else {
                    float vol_t;
                    if (sample_volume(scene.volume, scene.perlin, ray, surface_t, &rng, vol_t)) {
                        vec3 scatter_point = ray.at(vol_t);

                        // Stochastic light selection: pick 1 light, scale by num_lights.
                        //   Iterating all 40+ lights per scatter event is the #1 cost driver.
                        //   With N_light=40, this is ~40x faster shading. Slight variance
                        //   increase absorbed by SPP (equi-angular on primary dominates anyway).
                        if (scene.num_lights > 0) {
                            int lid = (int)(random_float(&rng) * (float)scene.num_lights);
                            if (lid >= scene.num_lights) lid = scene.num_lights - 1;
                            vec3 wi; float light_dist;
                            vec3 Li = eval_spotlight(scene.lights[lid], scatter_point, wi, light_dist);
                            if (Li.length_squared() > 0) {
                                Ray shadow_ray(scatter_point, wi);
                                HitRecord shadow_rec;
                                bool blocked = hit_scene_bvh(scene, shadow_ray, 0.001f, light_dist - 0.001f, shadow_rec);
                                if (!blocked) {
                                    float phase = hg_phase(dot(normalize(ray.direction), wi), scene.volume.hg_g);
                                    sample_color += throughput * scene.volume.scatter_color * Li * phase * (float)scene.num_lights;
                                }
                            }
                        }

                        throughput *= scene.volume.scatter_color * scene.volume.scatter_albedo;
                        vec3 new_dir = sample_hg(&rng, normalize(ray.direction), scene.volume.hg_g);
                        ray = Ray(scatter_point, new_dir);

                        if (depth > 3) {
                            float p = fminf(throughput.max_component(), 0.95f);
                            if (random_float(&rng) > p) break;
                            throughput = throughput / p;
                        }
                        continue;
                    }
                    // No scatter on this bounce: ratio-track transmittance (unbiased)
                    if (has_surface) {
                        float Tr = volume_transmittance(scene.volume, scene.perlin,
                                                        ray, surface_t, &rng);
                        throughput *= Tr;
                    }
                }
            }

            if (!has_surface) {
                // Miss: very dark ambient (underground)
                vec3 ambient(0.001f);
                // If no lights defined, use sky gradient (for M1-M2 test scenes)
                if (scene.num_lights == 0) {
                    float t = 0.5f * (normalize(ray.direction).y + 1.0f);
                    ambient = lerp(vec3(1.0f), vec3(0.5f, 0.7f, 1.0f), t) * 0.8f;
                }
                sample_color += throughput * ambient;
                break;
            }

            const Material& mat = scene.materials[rec.material_id];

            // Get surface color from texture or albedo
            vec3 surface_color = mat.albedo;
            if (mat.texture_id >= 0 && mat.texture_id < scene.num_textures) {
                surface_color = eval_texture(scene.textures[mat.texture_id], scene.perlin,
                                              rec.point, rec.normal, scene.image_tex_objects);
            }

            // Normal perturbation from texture (coal procedural or image normal map)
            vec3 shading_normal = rec.normal;
            if (mat.texture_id >= 0 && mat.texture_id < scene.num_textures) {
                const Texture& surf_tex = scene.textures[mat.texture_id];
                if (surf_tex.type == TexType::COAL && scene.perlin) {
                    shading_normal = coal_bump_normal(scene.perlin, rec.normal, rec.point, 1.5f);
                } else if (surf_tex.type == TexType::IMAGE &&
                           surf_tex.normal_tex_id >= 0 && scene.image_tex_objects) {
                    float u, v;
                    world_to_uv(rec.point, rec.normal, surf_tex.tiling, u, v);
                    shading_normal = sample_normal_map(
                        scene.image_tex_objects[surf_tex.normal_tex_id],
                        u, v, rec.normal, surf_tex.normal_strength);
                }
            }

            // Emissive
            if (mat.type == MatType::EMISSIVE) {
                sample_color += throughput * mat.emission * mat.emission_strength;
                break;
            }

            // NEE: direct light sampling (stochastic single-light selection).
            //   Pick 1 of num_lights uniformly; scale the contribution by num_lights
            //   to keep the estimator unbiased. This is O(1) per hit instead of
            //   O(N_lights) — ~40x faster surface shading when we have many lamps.
            if (scene.num_lights > 0) {
                int li = (int)(random_float(&rng) * (float)scene.num_lights);
                if (li >= scene.num_lights) li = scene.num_lights - 1;
                float light_weight = (float)scene.num_lights;

                vec3 wi; float light_dist;
                vec3 Li = eval_spotlight(scene.lights[li], rec.point, wi, light_dist);
                float NdotL = fmaxf(dot(shading_normal, wi), 0.0f);
                if (Li.length_squared() > 0 && NdotL > 0) {
                    Ray shadow_ray(rec.point + 0.001f * shading_normal, wi);
                    HitRecord shadow_rec;
                    bool blocked = hit_scene_bvh(scene, shadow_ray, 0.001f, light_dist - 0.001f, shadow_rec);
                    if (!blocked) {
                        if (mat.type == MatType::LAMBERTIAN) {
                            vec3 brdf = surface_color / 3.14159265f;
                            sample_color += throughput * brdf * Li * NdotL * light_weight;
                        } else if (mat.type == MatType::METAL) {
                            vec3 V = -normalize(ray.direction);
                            vec3 H = normalize(V + wi);
                            float NdotH = fmaxf(dot(shading_normal, H), 0.0f);
                            float NdotV = fmaxf(dot(shading_normal, V), 0.001f);
                            float VdotH = fmaxf(dot(V, H), 0.0f);

                            float D = ggx_D(NdotH, mat.roughness);
                            vec3 F = schlick_fresnel_v(VdotH, surface_color * mat.metallic_f0);
                            float G = smith_G(NdotV, NdotL, mat.roughness);

                            vec3 spec = F * D * G / (4.0f * NdotV * NdotL + 0.001f);
                            sample_color += throughput * spec * Li * NdotL * light_weight;
                        }
                    }
                }
            }

            // Indirect bounce
            if (mat.type == MatType::LAMBERTIAN) {
                vec3 new_dir = cosine_sample_hemisphere(&rng, shading_normal);
                throughput *= surface_color;
                ray = Ray(rec.point + 0.001f * shading_normal, new_dir);
            } else if (mat.type == MatType::METAL) {
                vec3 V = -normalize(ray.direction);
                vec3 H = sample_ggx(&rng, shading_normal, mat.roughness);
                vec3 new_dir = reflect(-V, H);

                if (dot(new_dir, shading_normal) <= 0.0f) break;

                float NdotL = fmaxf(dot(shading_normal, new_dir), 0.0f);
                float NdotV = fmaxf(dot(shading_normal, V), 0.001f);
                float NdotH = fmaxf(dot(shading_normal, H), 0.0f);
                float VdotH = fmaxf(dot(V, H), 0.0f);

                vec3 F = schlick_fresnel_v(VdotH, surface_color * mat.metallic_f0);
                float G = smith_G(NdotV, NdotL, mat.roughness);

                // Importance sampling weight for GGX
                vec3 weight = F * G * VdotH / (NdotH * NdotV + 0.001f);
                throughput *= weight;
                ray = Ray(rec.point + 0.001f * shading_normal, new_dir);
            }

            // Russian roulette
            if (depth > 3) {
                float p = fminf(throughput.max_component(), 0.95f);
                if (random_float(&rng) > p) break;
                throughput = throughput / p;
            }
        }

        // Firefly clamp: cap sample luminance to prevent extreme outliers
        float lum = luminance(sample_color);
        if (lum > 10.0f)
            sample_color *= 10.0f / lum;

        color += sample_color;
    }

    fb[pixel_idx] = color / (float)spp;
}

// ============================================================
// Preview kernel — single ray, normal + headlight shading
// ============================================================
__global__ void preview_kernel(float* fb, int w, int h,
                                Camera cam, DeviceScene scene) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float u = ((float)x + 0.5f) / (float)w;
    float v = ((float)(h - 1 - y) + 0.5f) / (float)h;
    Ray r = cam.get_ray(u, v);

    int idx = (y * w + x) * 3;
    HitRecord rec;
    if (hit_scene_bvh(scene, r, 0.001f, 1e20f, rec)) {
        vec3 n = rec.normal;
        // Headlight: light comes from camera direction
        float ndotl = fmaxf(dot(n, -r.direction), 0.0f);
        // Base color by geometry type
        int mat_id = rec.material_id;
        vec3 base(0.65f);
        if (mat_id >= 0 && mat_id < scene.num_materials) {
            Material& m = scene.materials[mat_id];
            if (m.type == MatType::METAL)
                base = vec3(0.75f, 0.72f, 0.68f);
            else if (m.type == MatType::EMISSIVE)
                base = vec3(1.0f, 0.95f, 0.8f);
        }
        vec3 color = base * (0.15f + 0.85f * ndotl);
        // Depth fog for spatial sense
        float dist = rec.t;
        float fog = expf(-dist * 0.08f);
        color = color * fog;
        fb[idx + 0] = color.x;
        fb[idx + 1] = color.y;
        fb[idx + 2] = color.z;
    } else {
        fb[idx + 0] = 0.02f;
        fb[idx + 1] = 0.02f;
        fb[idx + 2] = 0.03f;
    }
}

void render_preview(float* d_framebuffer, int width, int height,
                    const Camera& camera, const DeviceScene& scene) {
    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    fprintf(stderr, "Preview %dx%d (geometry only) ...\n", width, height);
    preview_kernel<<<grid, block>>>(d_framebuffer, width, height, camera, scene);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
}

// ============================================================
// Render dispatch
// ============================================================
void render_scene(float* d_framebuffer, const RenderConfig& config,
                  const Camera& camera, const DeviceScene& scene) {
    int w = config.width, h = config.height;

    // Allocate vec3 framebuffer for HDR rendering
    vec3* d_hdr;
    cudaMalloc(&d_hdr, w * h * sizeof(vec3));

    // Block 16x16 = 256 threads: good occupancy on modern GPUs (8-16 blocks/SM).
    // 8x8 = 64 threads was severely under-utilizing warp schedulers.
    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);

    fprintf(stderr, "Rendering %dx%d, SPP=%d, max_depth=%d ...\n", w, h, config.spp, config.max_depth);

    pathtrace_kernel<<<grid, block>>>(d_hdr, w, h, config.spp, config.max_depth,
                                       camera, scene, 42ULL);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    }

    // Post-processing
    if (config.apply_bloom) {
        apply_bloom_gpu(d_hdr, w, h, config.bloom_threshold, config.bloom_strength);
    }

    // Tone mapping + gamma
    dim3 pp_grid((w + 15) / 16, (h + 15) / 16);
    dim3 pp_block(16, 16);
    tonemap_kernel<<<pp_grid, pp_block>>>(d_hdr, w, h, config.exposure, config.apply_vignette);
    cudaDeviceSynchronize();

    // Convert vec3 to float*3 interleaved
    // d_framebuffer is float[w*h*3], d_hdr is vec3[w*h]
    cudaMemcpy(d_framebuffer, d_hdr, w * h * sizeof(float) * 3, cudaMemcpyDeviceToDevice);

    cudaFree(d_hdr);
}
