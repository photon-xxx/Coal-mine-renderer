#pragma once
#include "scene/scene_data.cuh"
#include "render/renderer.cuh"
#include <string>

// M1: Colored spheres on a ground plane with sky light
HostScene build_m1_scene(int width, int height);

// M2: Many geometry types to test cylinder/box + BVH
HostScene build_m2_scene(int width, int height);

// M3: Dark room with spotlight
HostScene build_m3_scene(int width, int height);

// M4: Coal wall closeup with image-based PBR texture
HostScene build_m4_scene(int width, int height, const std::string& texdir = "textures/");

// M5: Metal balls with varying roughness
HostScene build_m5_scene(int width, int height);

// OBJ mesh test: loads an OBJ file and renders it
HostScene build_obj_test_scene(int width, int height,
                               const std::string& obj_path = "models/test_cube.obj");
