#pragma once
#include <vector>
#include <string>

struct ObjMesh {
    std::vector<float> vertices;   // packed x,y,z triples
    std::vector<float> normals;    // packed x,y,z triples
    int num_vertices() const { return (int)vertices.size() / 3; }
    int num_normals()  const { return (int)normals.size() / 3; }

    struct Face {
        int v0, v1, v2;
        int n0, n1, n2;
        int material_group;
    };
    std::vector<Face> faces;
    std::vector<std::string> material_names;
    bool valid = false;
};

ObjMesh load_obj(const char* filepath);
