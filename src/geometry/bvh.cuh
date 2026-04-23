#pragma once
#include "geometry/hittable.cuh"
#include <vector>
#include <algorithm>
#include <cstring>

struct BVHNode {
    AABB bbox;
    int left;       // child index or first_object_index (leaf)
    int right;      // child index or object_count (leaf)
    int is_leaf;    // 1 = leaf, 0 = interior
    int pad;
};

// Compute AABB for a scene object (host-side).
// mesh_verts is required for TRIANGLE type; may be null otherwise.
inline AABB compute_aabb(const SceneObject& obj, const vec3* mesh_verts = nullptr) {
    switch (obj.type) {
        case GeomType::SPHERE: {
            vec3 r(obj.sphere.radius);
            return AABB(obj.sphere.center - r, obj.sphere.center + r);
        }
        case GeomType::PLANE: {
            return AABB(vec3(-1e4f), vec3(1e4f));
        }
        case GeomType::CYLINDER: {
            vec3 axis = normalize(obj.cylinder.axis);
            vec3 top = obj.cylinder.center + obj.cylinder.half_height * axis;
            vec3 bot = obj.cylinder.center - obj.cylinder.half_height * axis;
            vec3 r_vec = vec3(obj.cylinder.radius);
            return AABB(vmin(top, bot) - r_vec, vmax(top, bot) + r_vec);
        }
        case GeomType::BOX: {
            return AABB(obj.box.center - obj.box.half_size,
                        obj.box.center + obj.box.half_size);
        }
        case GeomType::TRIANGLE: {
            if (!mesh_verts) return AABB();
            vec3 v0 = mesh_verts[obj.triangle.v0];
            vec3 v1 = mesh_verts[obj.triangle.v1];
            vec3 v2 = mesh_verts[obj.triangle.v2];
            vec3 eps(1e-4f);
            return AABB(vmin(v0, vmin(v1, v2)) - eps,
                        vmax(v0, vmax(v1, v2)) + eps);
        }
    }
    return AABB();
}

// Build BVH on CPU, store as flat array. Returns nodes array.
// object_indices: reordered index mapping so BVH leaf ranges reference sorted objects.
inline std::vector<BVHNode> build_bvh(const std::vector<SceneObject>& objects,
                                       std::vector<int>& object_indices,
                                       const vec3* mesh_verts = nullptr) {
    int n = (int)objects.size();
    object_indices.resize(n);
    for (int i = 0; i < n; i++) object_indices[i] = i;

    std::vector<AABB> aabbs(n);
    std::vector<vec3> centroids(n);
    for (int i = 0; i < n; i++) {
        aabbs[i] = compute_aabb(objects[i], mesh_verts);
        centroids[i] = (aabbs[i].lo + aabbs[i].hi) * 0.5f;
    }

    std::vector<BVHNode> nodes;
    nodes.reserve(2 * n);

    struct BuildTask { int node_idx; int start; int end; };
    std::vector<BuildTask> stack;

    // Reserve root
    nodes.push_back({});
    stack.push_back({0, 0, n});

    while (!stack.empty()) {
        BuildTask task = stack.back(); stack.pop_back();
        int idx = task.node_idx;
        int start = task.start;
        int end = task.end;
        int count = end - start;

        // Compute bounding box
        AABB bbox;
        for (int i = start; i < end; i++)
            bbox = bbox.merge(aabbs[object_indices[i]]);

        if (count <= 4) {
            // Leaf
            nodes[idx].bbox = bbox;
            nodes[idx].left = start;
            nodes[idx].right = count;
            nodes[idx].is_leaf = 1;
            continue;
        }

        // Find best split axis using SAH
        int best_axis = 0;
        int best_split = start + count / 2;
        float best_cost = 1e30f;

        for (int axis = 0; axis < 3; axis++) {
            // Sort indices along axis
            std::sort(object_indices.begin() + start, object_indices.begin() + end,
                      [&](int a, int b) {
                          return (&centroids[a].x)[axis] < (&centroids[b].x)[axis];
                      });

            // Evaluate SAH at several split positions
            for (int mid = start + 1; mid < end; mid++) {
                AABB left_box, right_box;
                for (int i = start; i < mid; i++) left_box = left_box.merge(aabbs[object_indices[i]]);
                for (int i = mid; i < end; i++) right_box = right_box.merge(aabbs[object_indices[i]]);
                float cost = (mid - start) * left_box.surface_area()
                           + (end - mid) * right_box.surface_area();
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = mid;
                }
            }
        }

        // Sort along best axis
        std::sort(object_indices.begin() + start, object_indices.begin() + end,
                  [&](int a, int b) {
                      return (&centroids[a].x)[best_axis] < (&centroids[b].x)[best_axis];
                  });

        int left_idx = (int)nodes.size();
        nodes.push_back({});
        int right_idx = (int)nodes.size();
        nodes.push_back({});

        nodes[idx].bbox = bbox;
        nodes[idx].left = left_idx;
        nodes[idx].right = right_idx;
        nodes[idx].is_leaf = 0;

        stack.push_back({left_idx, start, best_split});
        stack.push_back({right_idx, best_split, end});
    }

    return nodes;
}
