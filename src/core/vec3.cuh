#pragma once
#include <cmath>
#include <cuda_runtime.h>

struct vec3 {
    float x, y, z;

    __host__ __device__ vec3() : x(0), y(0), z(0) {}
    __host__ __device__ vec3(float v) : x(v), y(v), z(v) {}
    __host__ __device__ vec3(float x, float y, float z) : x(x), y(y), z(z) {}

    __host__ __device__ vec3  operator+(const vec3& b) const { return {x + b.x, y + b.y, z + b.z}; }
    __host__ __device__ vec3  operator-(const vec3& b) const { return {x - b.x, y - b.y, z - b.z}; }
    __host__ __device__ vec3  operator*(float t)       const { return {x * t, y * t, z * t}; }
    __host__ __device__ vec3  operator*(const vec3& b) const { return {x * b.x, y * b.y, z * b.z}; }
    __host__ __device__ vec3  operator/(float t)       const { float inv = 1.0f / t; return {x * inv, y * inv, z * inv}; }
    __host__ __device__ vec3  operator/(const vec3& b) const { return {x / b.x, y / b.y, z / b.z}; }
    __host__ __device__ vec3  operator-()              const { return {-x, -y, -z}; }
    __host__ __device__ vec3& operator+=(const vec3& b) { x += b.x; y += b.y; z += b.z; return *this; }
    __host__ __device__ vec3& operator-=(const vec3& b) { x -= b.x; y -= b.y; z -= b.z; return *this; }
    __host__ __device__ vec3& operator*=(float t)       { x *= t; y *= t; z *= t; return *this; }
    __host__ __device__ vec3& operator*=(const vec3& b) { x *= b.x; y *= b.y; z *= b.z; return *this; }

    __host__ __device__ float  length()         const { return sqrtf(x * x + y * y + z * z); }
    __host__ __device__ float  length_squared() const { return x * x + y * y + z * z; }
    __host__ __device__ bool   near_zero()      const { float s = 1e-8f; return fabsf(x) < s && fabsf(y) < s && fabsf(z) < s; }
    __host__ __device__ float  max_component()  const { return fmaxf(x, fmaxf(y, z)); }
    __host__ __device__ float  min_component()  const { return fminf(x, fminf(y, z)); }
};

__host__ __device__ inline vec3  operator*(float t, const vec3& v) { return v * t; }
__host__ __device__ inline float dot(const vec3& a, const vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline vec3  cross(const vec3& a, const vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__host__ __device__ inline vec3  normalize(const vec3& v) {
    float len = v.length();
    return len > 1e-8f ? v / len : vec3(0);
}
__host__ __device__ inline vec3  reflect(const vec3& v, const vec3& n) { return v - 2.0f * dot(v, n) * n; }
__host__ __device__ inline vec3  vmin(const vec3& a, const vec3& b) { return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)}; }
__host__ __device__ inline vec3  vmax(const vec3& a, const vec3& b) { return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)}; }
__host__ __device__ inline vec3  vabs(const vec3& v) { return {fabsf(v.x), fabsf(v.y), fabsf(v.z)}; }

__host__ __device__ inline float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__host__ __device__ inline vec3  clampv(const vec3& v, float lo, float hi) {
    return {clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi)};
}
__host__ __device__ inline vec3  lerp(const vec3& a, const vec3& b, float t) { return a * (1.0f - t) + b * t; }
__host__ __device__ inline float smoothstep(float edge0, float edge1, float x) {
    float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
__host__ __device__ inline float luminance(const vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
