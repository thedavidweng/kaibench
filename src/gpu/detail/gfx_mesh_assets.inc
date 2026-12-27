struct GfxMeshData {
    std::vector<GfxVertex> verts{};
    std::vector<std::uint32_t> idxs{};
};

GfxMeshData build_grid_mesh() {
    constexpr std::uint32_t kN = 32U;
    GfxMeshData mesh;
    mesh.verts.resize((kN + 1U) * (kN + 1U));
    mesh.idxs.resize(kN * kN * 6U);
    std::size_t vi = 0U;
    for (std::uint32_t y = 0U; y <= kN; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(kN);
        const float ny = v * 2.0f - 1.0f;
        for (std::uint32_t x = 0U; x <= kN; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(kN);
            const float nx = u * 2.0f - 1.0f;
            mesh.verts[vi++] = GfxVertex{nx, ny, 0.0f, 0.0f, 0.0f, 1.0f, u, v};
        }
    }
    std::size_t ii = 0U;
    for (std::uint32_t y = 0U; y < kN; ++y) {
        for (std::uint32_t x = 0U; x < kN; ++x) {
            const std::uint32_t i0 = y * (kN + 1U) + x;
            const std::uint32_t i1 = i0 + 1U;
            const std::uint32_t i2 = i0 + (kN + 1U);
            const std::uint32_t i3 = i2 + 1U;
            mesh.idxs[ii++] = i0;
            mesh.idxs[ii++] = i1;
            mesh.idxs[ii++] = i3;
            mesh.idxs[ii++] = i0;
            mesh.idxs[ii++] = i3;
            mesh.idxs[ii++] = i2;
        }
    }
    return mesh;
}

GfxMeshData build_fullscreen_quad_mesh() {
    GfxMeshData mesh;
    mesh.verts = {
        {-1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        { 1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f},
        { 1.0f,  1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f},
        {-1.0f,  1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    mesh.idxs = {0U, 1U, 2U, 0U, 2U, 3U};
    return mesh;
}

GfxMeshData build_uv_sphere_mesh() {
    constexpr std::uint32_t kLon = 64U;
    constexpr std::uint32_t kLat = 32U;
    constexpr float kPi = 3.14159265358979f;
    float cos_phi[kLon + 1U]{};
    float sin_phi[kLon + 1U]{};
    for (std::uint32_t lo = 0U; lo <= kLon; ++lo) {
        const float u = static_cast<float>(lo) / static_cast<float>(kLon);
        const float phi = u * 2.0f * kPi;
        cos_phi[lo] = std::cos(phi);
        sin_phi[lo] = std::sin(phi);
    }

    GfxMeshData mesh;
    mesh.verts.resize((kLon + 1U) * (kLat + 1U));
    mesh.idxs.resize(kLon * kLat * 6U);
    std::size_t vi = 0U;
    for (std::uint32_t la = 0U; la <= kLat; ++la) {
        const float v = static_cast<float>(la) / static_cast<float>(kLat);
        const float theta = v * kPi;
        const float st = std::sin(theta);
        const float ct = std::cos(theta);
        for (std::uint32_t lo = 0U; lo <= kLon; ++lo) {
            const float u = static_cast<float>(lo) / static_cast<float>(kLon);
            const float x = st * cos_phi[lo];
            const float y = st * sin_phi[lo];
            const float z = ct;
            mesh.verts[vi++] = GfxVertex{x, y, z, x, y, z, u, v};
        }
    }
    std::size_t ii = 0U;
    for (std::uint32_t la = 0U; la < kLat; ++la) {
        for (std::uint32_t lo = 0U; lo < kLon; ++lo) {
            const std::uint32_t i0 = la * (kLon + 1U) + lo;
            const std::uint32_t i1 = i0 + 1U;
            const std::uint32_t i2 = i0 + (kLon + 1U);
            const std::uint32_t i3 = i2 + 1U;
            mesh.idxs[ii++] = i0;
            mesh.idxs[ii++] = i1;
            mesh.idxs[ii++] = i3;
            mesh.idxs[ii++] = i0;
            mesh.idxs[ii++] = i3;
            mesh.idxs[ii++] = i2;
        }
    }
    return mesh;
}

const GfxMeshData& cached_grid_mesh() {
    static const GfxMeshData mesh = build_grid_mesh();
    return mesh;
}

const GfxMeshData& cached_fullscreen_quad_mesh() {
    static const GfxMeshData mesh = build_fullscreen_quad_mesh();
    return mesh;
}

const GfxMeshData& cached_uv_sphere_mesh() {
    static const GfxMeshData mesh = build_uv_sphere_mesh();
    return mesh;
}
