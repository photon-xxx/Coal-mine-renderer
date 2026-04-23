#include "scene/test_scenes.cuh"
#include "util/texture_loader.h"
#include "util/texture_loader.h"

// ============================================================
// M1: Three colored spheres on gray ground
// ============================================================
HostScene build_m1_scene(int width, int height) {
    HostScene s;
    float aspect = (float)width / (float)height;
    s.camera.init(vec3(0, 1, 4), vec3(0, 0.5f, 0), vec3(0, 1, 0), 60.0f, aspect);

    int gray   = s.add_material(make_lambertian(vec3(0.5f)));
    int red    = s.add_material(make_lambertian(vec3(0.8f, 0.2f, 0.2f)));
    int green  = s.add_material(make_lambertian(vec3(0.2f, 0.8f, 0.2f)));
    int blue   = s.add_material(make_lambertian(vec3(0.2f, 0.2f, 0.8f)));

    s.add_plane(vec3(0, 0, 0), vec3(0, 1, 0), gray);
    s.add_sphere(vec3(-1.2f, 0.5f, 0), 0.5f, red);
    s.add_sphere(vec3(0, 0.5f, 0), 0.5f, green);
    s.add_sphere(vec3(1.2f, 0.5f, 0), 0.5f, blue);

    return s;
}

// ============================================================
// M2: Mixed geometry: spheres, cylinders, boxes
// ============================================================
HostScene build_m2_scene(int width, int height) {
    HostScene s;
    float aspect = (float)width / (float)height;
    s.camera.init(vec3(0, 4, 10), vec3(0, 0.5f, 0), vec3(0, 1, 0), 50.0f, aspect);

    int ground = s.add_material(make_lambertian(vec3(0.4f, 0.4f, 0.35f)));
    s.add_plane(vec3(0, 0, 0), vec3(0, 1, 0), ground);

    // Spheres in a line
    for (int i = 0; i < 5; i++) {
        float hue = (float)i / 5.0f;
        vec3 col(0.5f + 0.5f * cosf(hue * 6.28f),
                 0.5f + 0.5f * cosf(hue * 6.28f + 2.09f),
                 0.5f + 0.5f * cosf(hue * 6.28f + 4.19f));
        int m = s.add_material(make_lambertian(col));
        s.add_sphere(vec3(-4.0f + i * 2.0f, 0.5f, -2), 0.5f, m);
    }

    // Cylinders
    for (int i = 0; i < 4; i++) {
        vec3 col(0.6f + 0.1f * i, 0.4f, 0.3f);
        int m = s.add_material(make_lambertian(col));
        s.add_cylinder(vec3(-3.0f + i * 2.0f, 0.75f, 0), vec3(0, 1, 0), 0.3f, 0.75f, m);
    }

    // Boxes
    for (int i = 0; i < 3; i++) {
        vec3 col(0.3f, 0.5f + 0.1f * i, 0.7f);
        int m = s.add_material(make_lambertian(col));
        s.add_box(vec3(-2.0f + i * 2.0f, 0.4f, 2), vec3(0.4f, 0.4f, 0.4f), m);
    }

    return s;
}

// ============================================================
// M3: Dark room with spotlight
// ============================================================
HostScene build_m3_scene(int width, int height) {
    HostScene s;
    float aspect = (float)width / (float)height;
    s.camera.init(vec3(0, 2, 6), vec3(0, 1, 0), vec3(0, 1, 0), 55.0f, aspect);

    int wall_mat = s.add_material(make_lambertian(vec3(0.3f, 0.28f, 0.25f)));
    int floor_mat = s.add_material(make_lambertian(vec3(0.25f, 0.25f, 0.22f)));

    // Room: floor, ceiling, back wall, left wall, right wall
    s.add_plane(vec3(0, 0, 0), vec3(0, 1, 0), floor_mat);    // floor
    s.add_plane(vec3(0, 5, 0), vec3(0, -1, 0), wall_mat);    // ceiling
    s.add_plane(vec3(0, 0, -5), vec3(0, 0, 1), wall_mat);    // back
    s.add_plane(vec3(-5, 0, 0), vec3(1, 0, 0), wall_mat);    // left
    s.add_plane(vec3(5, 0, 0), vec3(-1, 0, 0), wall_mat);    // right

    // Objects in the room
    int red = s.add_material(make_lambertian(vec3(0.7f, 0.2f, 0.15f)));
    int white = s.add_material(make_lambertian(vec3(0.8f)));
    int cyan = s.add_material(make_lambertian(vec3(0.15f, 0.6f, 0.6f)));

    s.add_sphere(vec3(-1.5f, 0.6f, 1), 0.6f, red);
    s.add_sphere(vec3(1.0f, 0.4f, 0), 0.4f, white);
    s.add_box(vec3(0, 0.5f, -2), vec3(0.5f, 0.5f, 0.5f), cyan);

    // Spotlight: mine lamp from upper-left, pointing at center of floor
    s.lights.push_back(make_mine_lamp(vec3(-2, 4, 3), vec3(0, 0, 0), 100.0f));

    return s;
}

// ============================================================
// M4: Coal wall closeup with image-based PBR texture
// ============================================================
HostScene build_m4_scene(int width, int height, const std::string& texdir) {
    HostScene s;
    float aspect = (float)width / (float)height;

    // Low-angle camera similar to the reference photo:
    // looking across from equipment area toward coal face, ceiling visible
    s.camera.init(
        vec3(1.5f, 1.0f, 3.0f),     // low position, slightly off-center
        vec3(-0.5f, 1.5f, -2.0f),   // looking toward coal wall, tilted up to see ceiling
        vec3(0, 1, 0), 75.0f, aspect // wide FOV to capture more of the tunnel
    );

    // Load Rock050 PBR textures
    std::string color_path  = texdir + "Rock050_1K-JPG_Color.jpg";
    std::string normal_path = texdir + "Rock050_1K-JPG_NormalGL.jpg";

    LoadedImage color_img  = load_texture_image(color_path.c_str());
    LoadedImage normal_img = load_texture_image(normal_path.c_str());

    int color_id  = -1;
    int normal_id = -1;

    if (color_img.valid())
        color_id = s.add_image_texture(color_img.rgba, color_img.width, color_img.height);
    if (normal_img.valid())
        normal_id = s.add_image_texture(normal_img.rgba, normal_img.width, normal_img.height);

    // Coal-black tint with subtle cool undertone
    vec3 coal_tint(0.025f, 0.025f, 0.03f);
    vec3 floor_tint(0.022f, 0.022f, 0.027f);
    vec3 ceil_tint(0.018f, 0.018f, 0.023f);

    int coal_tid, floor_tid, ceil_tid;

    if (color_id >= 0) {
        Texture coal_tex = make_image_texture(color_id, normal_id, 0.5f, coal_tint);
        coal_tid = s.add_texture(coal_tex);

        Texture floor_tex = make_image_texture(color_id, normal_id, 0.35f, floor_tint);
        floor_tid = s.add_texture(floor_tex);

        Texture ceil_tex = make_image_texture(color_id, normal_id, 0.4f, ceil_tint);
        ceil_tid = s.add_texture(ceil_tex);
    } else {
        printf("WARNING: Rock050 textures not found, falling back to procedural coal.\n");
        s.use_perlin = true;
        Texture pt{}; pt.type = TexType::COAL;
        coal_tid = s.add_texture(pt);
        floor_tid = coal_tid;
        ceil_tid = coal_tid;
    }

    int coal_mat  = s.add_material(make_lambertian(vec3(0.02f), coal_tid));
    int floor_mat = s.add_material(make_lambertian(vec3(0.03f), floor_tid));
    int ceil_mat  = s.add_material(make_lambertian(vec3(0.02f), ceil_tid));

    // Tunnel: back wall (coal seam), left/right walls, floor, ceiling
    s.add_plane(vec3(0, 0, -3.0f), vec3(0, 0, 1), coal_mat);    // coal face
    s.add_plane(vec3(-4, 0, 0),    vec3(1, 0, 0), coal_mat);     // left wall
    s.add_plane(vec3(4, 0, 0),     vec3(-1, 0, 0), coal_mat);    // right wall
    s.add_plane(vec3(0, 0, 0),     vec3(0, 1, 0), floor_mat);    // floor
    s.add_plane(vec3(0, 2.8f, 0),  vec3(0, -1, 0), ceil_mat);    // ceiling (low, like real mine)

    // Main ceiling lamp: wide-angle, bright, warm -- simulates tube light
    SpotLight main_lamp = make_mine_lamp(
        vec3(0.0f, 2.7f, 0.5f),     // mounted on ceiling
        vec3(0.0f, 0.0f, -2.0f),    // pointing down and toward coal face
        200.0f
    );
    main_lamp.inner_cos = cosf(35.0f * 3.14159265f / 180.0f);
    main_lamp.outer_cos = cosf(65.0f * 3.14159265f / 180.0f);
    s.lights.push_back(main_lamp);

    // Second ceiling lamp further back -- wide fill
    SpotLight lamp2 = make_mine_lamp(
        vec3(-0.5f, 2.7f, -1.5f),
        vec3(0.2f, 0.0f, -1.5f),
        120.0f
    );
    lamp2.inner_cos = cosf(30.0f * 3.14159265f / 180.0f);
    lamp2.outer_cos = cosf(60.0f * 3.14159265f / 180.0f);
    s.lights.push_back(lamp2);

    // Weak ambient fill from behind camera (bounce light from tunnel)
    SpotLight back_fill = make_mine_lamp(
        vec3(0.0f, 2.5f, 4.0f),
        vec3(0.0f, 1.0f, -3.0f),
        30.0f
    );
    back_fill.inner_cos = cosf(40.0f * 3.14159265f / 180.0f);
    back_fill.outer_cos = cosf(70.0f * 3.14159265f / 180.0f);
    s.lights.push_back(back_fill);

    return s;
}

// ============================================================
// M5: Metal balls with varying roughness
// ============================================================
HostScene build_m5_scene(int width, int height) {
    HostScene s;
    float aspect = (float)width / (float)height;
    s.camera.init(vec3(0, 2, 6), vec3(0, 1, 0), vec3(0, 1, 0), 50.0f, aspect);
    s.use_perlin = true;

    // Coal wall background
    Texture coal_tex{};
    coal_tex.type = TexType::COAL;
    int coal_tid = s.add_texture(coal_tex);
    int coal_mat = s.add_material(make_lambertian(vec3(0.03f), coal_tid));
    int floor_mat = s.add_material(make_lambertian(vec3(0.1f)));

    s.add_plane(vec3(0, 0, -2), vec3(0, 0, 1), coal_mat);   // back wall
    s.add_plane(vec3(0, 0, 0), vec3(0, 1, 0), floor_mat);    // floor

    // 5 metal balls with roughness 0.1, 0.3, 0.5, 0.7, 0.9
    float roughnesses[] = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};
    for (int i = 0; i < 5; i++) {
        int m = s.add_material(make_metal(vec3(0.8f, 0.75f, 0.7f), roughnesses[i], 0.56f));
        s.add_sphere(vec3(-3.0f + i * 1.5f, 0.6f, 0), 0.6f, m);
    }

    // Spotlight
    s.lights.push_back(make_mine_lamp(vec3(-1, 4, 5), vec3(0, 0.5f, 0), 120.0f));

    return s;
}

// ============================================================
// OBJ Test: load an OBJ mesh and render it
// ============================================================
HostScene build_obj_test_scene(int width, int height, const std::string& obj_path) {
    HostScene s;
    float aspect = (float)width / (float)height;
    s.camera.init(vec3(0, 1.5f, 3.5f), vec3(0, 0.5f, 0), vec3(0, 1, 0), 50.0f, aspect);

    int floor_mat = s.add_material(make_lambertian(vec3(0.4f, 0.4f, 0.35f)));
    s.add_plane(vec3(0, 0, 0), vec3(0, 1, 0), floor_mat);

    int mesh_mat = s.add_material(make_lambertian(vec3(0.7f, 0.3f, 0.2f)));
    int loaded = s.add_obj_mesh(obj_path.c_str(), vec3(0, 0.5f, 0), 1.0f, mesh_mat);
    if (loaded < 0) {
        printf("WARNING: Could not load OBJ file: %s\n", obj_path.c_str());
    }

    s.lights.push_back(make_mine_lamp(vec3(-2, 4, 3), vec3(0, 0.5f, 0), 80.0f));
    s.lights.push_back(make_mine_lamp(vec3(2, 3, 2), vec3(0, 0.5f, 0), 40.0f));

    return s;
}
