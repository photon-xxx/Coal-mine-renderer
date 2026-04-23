#pragma once
#include "scene/scene_data.cuh"
#include "util/scene_config.h"

HostScene build_m6_scene(int width, int height, const SceneParams& cfg = SceneParams{});
HostScene build_m7_scene(int width, int height, const SceneParams& cfg = SceneParams{});
HostScene build_m8_scene(int width, int height, const SceneParams& cfg = SceneParams{});
HostScene build_m9_scene(int width, int height, const SceneParams& cfg = SceneParams{});
