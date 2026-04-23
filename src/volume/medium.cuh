#pragma once
#include "core/vec3.cuh"
#include "texture/perlin.cuh"
#include "util/random.cuh"

struct VolumeMedium {
    float base_density;     // base extinction coefficient
    float scatter_albedo;   // probability of scattering vs absorption (0-1)
    float hg_g;             // Henyey-Greenstein asymmetry parameter (-1..1)
    vec3  scatter_color;    // color of scattered light
    int   use_noise;        // 1 = modulate density with Perlin noise
    float noise_scale;      // spatial frequency of noise
    float noise_strength;   // how much noise affects density (0-1)
};

// Henyey-Greenstein phase function: probability of scattering at angle cos_theta
__device__ inline float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = 1.0f + g2 - 2.0f * g * cos_theta;
    return (1.0f - g2) / (4.0f * 3.14159265f * denom * sqrtf(denom));
}

// Sample a direction from the HG phase function
__device__ inline vec3 sample_hg(curandState* rng, const vec3& wi, float g) {
    float r1 = random_float(rng);
    float r2 = random_float(rng);

    float cos_theta;
    if (fabsf(g) < 1e-3f) {
        cos_theta = 1.0f - 2.0f * r1;
    } else {
        float sqr = (1.0f - g * g) / (1.0f - g + 2.0f * g * r1);
        cos_theta = (1.0f + g * g - sqr * sqr) / (2.0f * g);
    }

    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    float phi = 2.0f * 3.14159265f * r2;

    vec3 tangent, bitangent;
    build_onb(wi, tangent, bitangent);

    return normalize(sin_theta * cosf(phi) * tangent +
                     sin_theta * sinf(phi) * bitangent +
                     cos_theta * wi);
}

// Density field — "cloud + haze" model (非均匀体积云).
//   The old model did ±amplitude around base which can't produce dramatic
//   contrast. For realistic mine-dust look we want:
//     • a thin, always-present baseline haze (continuous light attenuation)
//     • sparse, thick clouds where Perlin noise crosses a threshold
//
//   d(p) = base * ( 0.25                                     // thin baseline
//                  + noise_strength * smoothstep(0.35, 0.70, turbulence(p)) )
//                                                           // cloud puffs
//
//   With base=0.06 and noise_strength=4.5:
//     baseline:   0.06 * 0.25                        = 0.015  (very clear)
//     cloud peak: 0.06 * (0.25 + 4.5)                = 0.285  (~19x denser)
//
//   A beam passing a cloud puff is scattered dramatically; thin regions
//   let light through to distant surfaces. This is the Tyndall "god-ray"
//   look: sharp beams silhouetted against darker haze.
__device__ inline float get_density(const VolumeMedium& vol, const PerlinData* pd, const vec3& p) {
    if (!vol.use_noise || !pd) return vol.base_density;

    float n = turbulence(pd, p * vol.noise_scale, 4);   // ~[0, 1]
    float cloud = smoothstep(0.35f, 0.70f, n);           // 0..1 with thresholded rise
    float d = vol.base_density * (0.25f + vol.noise_strength * cloud);
    return fmaxf(d, 0.0f);
}

// Majorant for delta/ratio tracking: must be >= max possible density.
//   Matches the formula in get_density:  base * (0.25 + noise_strength) when
//   cloud=1 is peak. When noise is disabled, it's just base.
__device__ inline float compute_majorant(const VolumeMedium& vol) {
    if (!vol.use_noise) return vol.base_density;
    return vol.base_density * (0.25f + vol.noise_strength);
}

// Delta tracking: sample a free-flight distance in heterogeneous media.
// Returns true if scattering occurs within [0, max_t], sets t_scatter.
__device__ inline bool sample_volume(const VolumeMedium& vol, const PerlinData* pd,
                                      const Ray& r, float max_t,
                                      curandState* rng, float& t_scatter) {
    // Woodcock/delta tracking: majorant must upper-bound density field
    float majorant = compute_majorant(vol);
    if (majorant < 1e-6f) return false;

    float t = 0.0f;
    // Bound iterations to avoid runaway in very dense media
    for (int it = 0; it < 256; ++it) {
        t -= logf(fmaxf(random_float(rng), 1e-10f)) / majorant;
        if (t >= max_t) return false;

        vec3 p = r.at(t);
        float local_density = get_density(vol, pd, p);
        if (random_float(rng) < local_density / majorant) {
            t_scatter = t;
            return true;
        }
    }
    return false;
}

// -------------------------------------------------------------
// Ratio tracking (Novák et al. 2014): unbiased transmittance estimator
// for heterogeneous media. Used instead of the biased mid-point
// exp(-density * t) in Beer-Lambert when the density is spatially varying.
// -------------------------------------------------------------
__device__ inline float volume_transmittance(const VolumeMedium& vol, const PerlinData* pd,
                                              const Ray& r, float max_t, curandState* rng) {
    float majorant = compute_majorant(vol);
    if (majorant < 1e-6f) return 1.0f;

    // Analytic fast path: homogeneous (no noise) media — closed-form transmittance.
    if (!vol.use_noise) {
        return expf(-vol.base_density * max_t);
    }

    // Ratio tracking: step through null-collision free flights, multiply by (1 - sigma_t/σ_majorant)
    float Tr = 1.0f;
    float t = 0.0f;
    // Safety cap — majorant is now larger (up to ~5x base) so we may step
    // more. 256 covers typical ray lengths even in dense clouds.
    for (int it = 0; it < 256; ++it) {
        t -= logf(fmaxf(random_float(rng), 1e-10f)) / majorant;
        if (t >= max_t) break;
        float d = get_density(vol, pd, r.at(t));
        Tr *= (1.0f - d / majorant);
        // Russian-roulette termination once Tr is tiny (avoids needless work)
        if (Tr < 1e-4f) {
            float p = Tr / 1e-4f;
            if (random_float(rng) > p) { Tr = 0.0f; break; }
            Tr = 1e-4f;
        }
    }
    return Tr;
}

// -------------------------------------------------------------
// Equi-angular sampling (Kulla & Fajardo, SIGGRAPH 2012):
//   Sample a scatter distance t along a ray so that the sampling PDF is
//   proportional to 1/|R(t) - L|^2, i.e. concentrated near the light.
//   This reduces variance of single-scattering estimates by orders of
//   magnitude when light contribution is peaked near the beam.
//
//   Given ray R(t) = O + t D, light position L, and integration interval
//   [t_near, t_far]:
//       tc   = (L - O) · D                 // light's foot-of-perpendicular on ray
//       Dp   = |L - (O + tc D)|            // perpendicular distance to ray
//       θ_a  = atan2(t_near - tc, Dp)
//       θ_b  = atan2(t_far  - tc, Dp)
//       θ    = lerp(θ_a, θ_b, ξ),  ξ ∈ [0,1]
//       t    = tc + Dp · tan(θ)
//       pdf  = Dp / ((θ_b - θ_a)(Dp² + (t - tc)²))
//
//   Notes:
//   * When Dp → 0 (ray passes through the light), pdf → ∞. We clamp Dp
//     to a small floor to avoid division by zero and infinite phase values.
//   * t may fall outside [t_near, t_far] due to float error; caller must
//     check and reject.
// -------------------------------------------------------------
__device__ inline float equi_angular_sample(const vec3& ray_o, const vec3& ray_d,
                                             const vec3& light_pos,
                                             float t_near, float t_far,
                                             float xi, float& pdf_out) {
    vec3 to_L = light_pos - ray_o;
    float tc = dot(to_L, ray_d);
    vec3 closest_on_ray = ray_o + ray_d * tc;
    vec3 perp = light_pos - closest_on_ray;
    float Dp = sqrtf(dot(perp, perp));
    Dp = fmaxf(Dp, 1e-3f);

    float theta_a = atan2f(t_near - tc, Dp);
    float theta_b = atan2f(t_far  - tc, Dp);
    float theta = theta_a + xi * (theta_b - theta_a);

    float t = tc + Dp * tanf(theta);
    float dt = t - tc;
    pdf_out = Dp / ((theta_b - theta_a) * (Dp * Dp + dt * dt));
    return t;
}
