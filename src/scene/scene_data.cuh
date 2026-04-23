#pragma once
#include "core/camera.cuh"
#include "geometry/hittable.cuh"
#include "geometry/bvh.cuh"
#include "material/material.cuh"
#include "light/spotlight.cuh"
#include "volume/medium.cuh"
#include "texture/perlin.cuh"
#include "util/obj_loader.h"
#include <vector>
#include <cstdio>

struct ImageTextureHost {
    std::vector<float> rgba;
    int width = 0, height = 0;
};

struct HostScene {
    std::vector<SceneObject> objects;
    std::vector<Material> materials;
    std::vector<Texture> textures;
    std::vector<SpotLight> lights;
    std::vector<ImageTextureHost> image_textures;
    std::vector<vec3> mesh_vertices;
    std::vector<vec3> mesh_normals;
    Camera camera;

    bool has_volume = false;
    VolumeMedium volume{};

    bool use_perlin = false;

    int add_material(const Material& m) {
        materials.push_back(m);
        return (int)materials.size() - 1;
    }
    int add_texture(const Texture& t) {
        textures.push_back(t);
        return (int)textures.size() - 1;
    }
    int add_image_texture(const std::vector<float>& rgba, int w, int h) {
        ImageTextureHost itex;
        itex.rgba = rgba;
        itex.width = w;
        itex.height = h;
        image_textures.push_back(std::move(itex));
        return (int)image_textures.size() - 1;
    }

    void add_sphere(vec3 center, float radius, int mat_id) {
        SceneObject obj{};
        obj.type = GeomType::SPHERE;
        obj.material_id = mat_id;
        obj.sphere = {center, radius};
        objects.push_back(obj);
    }
    void add_plane(vec3 point, vec3 normal, int mat_id) {
        SceneObject obj{};
        obj.type = GeomType::PLANE;
        obj.material_id = mat_id;
        obj.plane = {point, normalize(normal)};
        objects.push_back(obj);
    }
    void add_cylinder(vec3 center, vec3 axis, float radius, float half_height, int mat_id) {
        SceneObject obj{};
        obj.type = GeomType::CYLINDER;
        obj.material_id = mat_id;
        obj.cylinder = {center, normalize(axis), radius, half_height};
        objects.push_back(obj);
    }
    void add_box(vec3 center, vec3 half_size, int mat_id) {
        SceneObject obj{};
        obj.type = GeomType::BOX;
        obj.material_id = mat_id;
        obj.box = {center, half_size};
        objects.push_back(obj);
    }

    // Add a single flat-shaded triangle. Vertices and a face normal are
    // appended to the mesh buffers; winding (a, b, c) CCW sets the outward
    // normal to `normalize(cross(b - a, c - a))`.
    void add_triangle(vec3 a, vec3 b, vec3 c, int mat_id) {
        vec3 n = normalize(cross(b - a, c - a));
        int v_base = (int)mesh_vertices.size();
        mesh_vertices.push_back(a);
        mesh_vertices.push_back(b);
        mesh_vertices.push_back(c);
        int n_base = (int)mesh_normals.size();
        mesh_normals.push_back(n);
        SceneObject obj{};
        obj.type = GeomType::TRIANGLE;
        obj.material_id = mat_id;
        obj.triangle.v0 = v_base;
        obj.triangle.v1 = v_base + 1;
        obj.triangle.v2 = v_base + 2;
        obj.triangle.n0 = n_base;
        obj.triangle.n1 = n_base;
        obj.triangle.n2 = n_base;
        objects.push_back(obj);
    }

    // Convenience: flat-shaded quad as two triangles (a->b->c->d CCW).
    void add_quad(vec3 a, vec3 b, vec3 c, vec3 d, int mat_id) {
        add_triangle(a, b, c, mat_id);
        add_triangle(a, c, d, mat_id);
    }

    // Load an OBJ file and add all its triangles as SceneObjects.
    // offset: translation applied to all vertices.
    // scale: uniform scale factor.
    // mat_id: material assigned to all faces (use -1 to skip per-face override).
    int add_obj_mesh(const char* filepath, vec3 offset = vec3(0),
                     float scale = 1.0f, int mat_id = -1) {
        ObjMesh obj = load_obj(filepath);
        if (!obj.valid) return -1;

        int vert_base = (int)mesh_vertices.size();
        int norm_base = (int)mesh_normals.size();

        int nv = obj.num_vertices();
        for (int i = 0; i < nv; i++) {
            vec3 v(obj.vertices[3*i], obj.vertices[3*i+1], obj.vertices[3*i+2]);
            mesh_vertices.push_back(v * scale + offset);
        }
        int nn = obj.num_normals();
        for (int i = 0; i < nn; i++)
            mesh_normals.push_back(vec3(obj.normals[3*i], obj.normals[3*i+1], obj.normals[3*i+2]));

        int count = 0;
        for (auto& f : obj.faces) {
            SceneObject so{};
            so.type = GeomType::TRIANGLE;
            so.material_id = (mat_id >= 0) ? mat_id : 0;
            so.triangle.v0 = f.v0 + vert_base;
            so.triangle.v1 = f.v1 + vert_base;
            so.triangle.v2 = f.v2 + vert_base;
            so.triangle.n0 = f.n0 + norm_base;
            so.triangle.n1 = f.n1 + norm_base;
            so.triangle.n2 = f.n2 + norm_base;
            objects.push_back(so);
            count++;
        }
        printf("Added %d triangles from %s\n", count, filepath);
        return count;
    }
};

struct DeviceScene {
    SceneObject* objects;
    int num_objects;

    int* object_indices;
    BVHNode* bvh_nodes;
    int num_bvh_nodes;

    Material* materials;
    int num_materials;

    Texture* textures;
    int num_textures;

    SpotLight* lights;
    int num_lights;

    PerlinData* perlin;

    int has_volume;
    VolumeMedium volume;

    cudaTextureObject_t* image_tex_objects;
    int num_image_tex_objects;

    vec3* mesh_vertices;
    int num_mesh_vertices;
    vec3* mesh_normals;
    int num_mesh_normals;
};

struct SceneGPU {
    DeviceScene scene;
    std::vector<cudaTextureObject_t> tex_objects_to_destroy;
    std::vector<cudaArray_t> cuda_arrays_to_free;
};

inline cudaTextureObject_t create_cuda_texture(const float* rgba, int w, int h) {
    cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
    cudaArray_t cuArr;
    cudaMallocArray(&cuArr, &desc, w, h);
    cudaMemcpy2DToArray(cuArr, 0, 0, rgba,
                        w * 4 * sizeof(float),
                        w * 4 * sizeof(float), h,
                        cudaMemcpyHostToDevice);

    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = cuArr;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0] = cudaAddressModeWrap;
    texDesc.addressMode[1] = cudaAddressModeWrap;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    return texObj;
}

inline SceneGPU upload_scene(const HostScene& host) {
    SceneGPU gpu{};
    DeviceScene& dev = gpu.scene;

    // Objects
    dev.num_objects = (int)host.objects.size();
    if (dev.num_objects > 0) {
        cudaMalloc(&dev.objects, dev.num_objects * sizeof(SceneObject));
        cudaMemcpy(dev.objects, host.objects.data(), dev.num_objects * sizeof(SceneObject), cudaMemcpyHostToDevice);
    }

    // BVH
    if (dev.num_objects > 0) {
        std::vector<int> indices;
        const vec3* vptr = host.mesh_vertices.empty() ? nullptr : host.mesh_vertices.data();
        auto nodes = build_bvh(host.objects, indices, vptr);
        dev.num_bvh_nodes = (int)nodes.size();

        cudaMalloc(&dev.bvh_nodes, dev.num_bvh_nodes * sizeof(BVHNode));
        cudaMemcpy(dev.bvh_nodes, nodes.data(), dev.num_bvh_nodes * sizeof(BVHNode), cudaMemcpyHostToDevice);

        cudaMalloc(&dev.object_indices, dev.num_objects * sizeof(int));
        cudaMemcpy(dev.object_indices, indices.data(), dev.num_objects * sizeof(int), cudaMemcpyHostToDevice);
    }

    // Materials
    dev.num_materials = (int)host.materials.size();
    if (dev.num_materials > 0) {
        cudaMalloc(&dev.materials, dev.num_materials * sizeof(Material));
        cudaMemcpy(dev.materials, host.materials.data(), dev.num_materials * sizeof(Material), cudaMemcpyHostToDevice);
    }

    // Textures
    dev.num_textures = (int)host.textures.size();
    if (dev.num_textures > 0) {
        cudaMalloc(&dev.textures, dev.num_textures * sizeof(Texture));
        cudaMemcpy(dev.textures, host.textures.data(), dev.num_textures * sizeof(Texture), cudaMemcpyHostToDevice);
    }

    // Lights
    dev.num_lights = (int)host.lights.size();
    if (dev.num_lights > 0) {
        cudaMalloc(&dev.lights, dev.num_lights * sizeof(SpotLight));
        cudaMemcpy(dev.lights, host.lights.data(), dev.num_lights * sizeof(SpotLight), cudaMemcpyHostToDevice);
    }

    // Perlin noise
    if (host.use_perlin) {
        PerlinData pd;
        init_perlin_host(pd);
        cudaMalloc(&dev.perlin, sizeof(PerlinData));
        cudaMemcpy(dev.perlin, &pd, sizeof(PerlinData), cudaMemcpyHostToDevice);
    } else {
        dev.perlin = nullptr;
    }

    // Volume
    dev.has_volume = host.has_volume ? 1 : 0;
    dev.volume = host.volume;

    // Mesh vertex/normal buffers
    dev.num_mesh_vertices = (int)host.mesh_vertices.size();
    dev.mesh_vertices = nullptr;
    if (dev.num_mesh_vertices > 0) {
        cudaMalloc(&dev.mesh_vertices, dev.num_mesh_vertices * sizeof(vec3));
        cudaMemcpy(dev.mesh_vertices, host.mesh_vertices.data(),
                    dev.num_mesh_vertices * sizeof(vec3), cudaMemcpyHostToDevice);
    }
    dev.num_mesh_normals = (int)host.mesh_normals.size();
    dev.mesh_normals = nullptr;
    if (dev.num_mesh_normals > 0) {
        cudaMalloc(&dev.mesh_normals, dev.num_mesh_normals * sizeof(vec3));
        cudaMemcpy(dev.mesh_normals, host.mesh_normals.data(),
                    dev.num_mesh_normals * sizeof(vec3), cudaMemcpyHostToDevice);
    }

    // Image textures -> CUDA texture objects
    dev.num_image_tex_objects = (int)host.image_textures.size();
    dev.image_tex_objects = nullptr;
    if (dev.num_image_tex_objects > 0) {
        std::vector<cudaTextureObject_t> h_tex_objs(dev.num_image_tex_objects);
        for (int i = 0; i < dev.num_image_tex_objects; i++) {
            const auto& itex = host.image_textures[i];
            h_tex_objs[i] = create_cuda_texture(itex.rgba.data(), itex.width, itex.height);
            gpu.tex_objects_to_destroy.push_back(h_tex_objs[i]);
        }

        cudaMalloc(&dev.image_tex_objects,
                    dev.num_image_tex_objects * sizeof(cudaTextureObject_t));
        cudaMemcpy(dev.image_tex_objects, h_tex_objs.data(),
                    dev.num_image_tex_objects * sizeof(cudaTextureObject_t),
                    cudaMemcpyHostToDevice);
    }

    return gpu;
}

inline void free_scene_gpu(SceneGPU& gpu) {
    DeviceScene& dev = gpu.scene;
    if (dev.objects) cudaFree(dev.objects);
    if (dev.bvh_nodes) cudaFree(dev.bvh_nodes);
    if (dev.object_indices) cudaFree(dev.object_indices);
    if (dev.materials) cudaFree(dev.materials);
    if (dev.textures) cudaFree(dev.textures);
    if (dev.lights) cudaFree(dev.lights);
    if (dev.perlin) cudaFree(dev.perlin);
    if (dev.image_tex_objects) cudaFree(dev.image_tex_objects);
    if (dev.mesh_vertices) cudaFree(dev.mesh_vertices);
    if (dev.mesh_normals) cudaFree(dev.mesh_normals);

    for (auto& tex : gpu.tex_objects_to_destroy)
        cudaDestroyTextureObject(tex);
    for (auto& arr : gpu.cuda_arrays_to_free)
        cudaFreeArray(arr);
}
