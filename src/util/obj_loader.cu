#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"
#include "util/obj_loader.h"
#include <cstdio>
#include <cmath>

ObjMesh load_obj(const char* filepath) {
    ObjMesh mesh;

    tinyobj::ObjReaderConfig reader_config;
    reader_config.triangulate = true;

    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(filepath, reader_config)) {
        if (!reader.Error().empty())
            printf("OBJ error: %s\n", reader.Error().c_str());
        printf("ERROR: Failed to load OBJ: %s\n", filepath);
        return mesh;
    }
    if (!reader.Warning().empty())
        printf("OBJ warning: %s\n", reader.Warning().c_str());

    const auto& attrib = reader.GetAttrib();
    const auto& shapes = reader.GetShapes();
    const auto& materials = reader.GetMaterials();

    mesh.vertices = attrib.vertices;

    bool has_normals = !attrib.normals.empty();
    if (has_normals)
        mesh.normals = attrib.normals;

    for (const auto& mat : materials)
        mesh.material_names.push_back(mat.name);

    for (const auto& shape : shapes) {
        size_t idx_offset = 0;
        for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); f++) {
            int fv = shape.mesh.num_face_vertices[f];
            if (fv != 3) { idx_offset += fv; continue; }

            tinyobj::index_t i0 = shape.mesh.indices[idx_offset + 0];
            tinyobj::index_t i1 = shape.mesh.indices[idx_offset + 1];
            tinyobj::index_t i2 = shape.mesh.indices[idx_offset + 2];

            ObjMesh::Face face;
            face.v0 = i0.vertex_index;
            face.v1 = i1.vertex_index;
            face.v2 = i2.vertex_index;

            if (has_normals && i0.normal_index >= 0) {
                face.n0 = i0.normal_index;
                face.n1 = i1.normal_index;
                face.n2 = i2.normal_index;
            } else {
                float* va = &mesh.vertices[face.v0 * 3];
                float* vb = &mesh.vertices[face.v1 * 3];
                float* vc = &mesh.vertices[face.v2 * 3];
                float e1x = vb[0] - va[0], e1y = vb[1] - va[1], e1z = vb[2] - va[2];
                float e2x = vc[0] - va[0], e2y = vc[1] - va[1], e2z = vc[2] - va[2];
                float nx = e1y * e2z - e1z * e2y;
                float ny = e1z * e2x - e1x * e2z;
                float nz = e1x * e2y - e1y * e2x;
                float len = sqrtf(nx * nx + ny * ny + nz * nz);
                if (len > 1e-12f) { nx /= len; ny /= len; nz /= len; }
                int ni = (int)mesh.normals.size() / 3;
                mesh.normals.push_back(nx);
                mesh.normals.push_back(ny);
                mesh.normals.push_back(nz);
                face.n0 = face.n1 = face.n2 = ni;
            }

            face.material_group = (f < shape.mesh.material_ids.size())
                                  ? shape.mesh.material_ids[f] : -1;
            mesh.faces.push_back(face);
            idx_offset += 3;
        }
    }

    mesh.valid = !mesh.faces.empty();
    printf("Loaded OBJ: %s (%d vertices, %d normals, %d triangles)\n",
           filepath, mesh.num_vertices(), mesh.num_normals(),
           (int)mesh.faces.size());
    return mesh;
}
