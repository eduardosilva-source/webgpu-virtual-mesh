#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace vgm {

constexpr uint32_t VGM_MAGIC = 0x314D4756u; // "VGM1" little-endian
constexpr uint32_t VGM_VERSION = 1u;
constexpr uint32_t INVALID_PAGE = 0xFFFFFFFFu;
constexpr uint32_t MAX_CLUSTER_TRIS = 128u;
constexpr uint32_t MAX_CLUSTER_VERTS = 256u;
constexpr uint32_t DEFAULT_MAX_PAGE_BYTES = 32768u; // 32 KB fixed GPU pool slot stride

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float lengthSq(const Vec3& v) { return dot(v, v); }
inline float length(const Vec3& v) { return std::sqrt(lengthSq(v)); }
inline Vec3 normalize(const Vec3& v) {
    float len = length(v);
    if (len > 1e-12f) return v / len;
    return {0.0f, 1.0f, 0.0f};
}

struct Sphere {
    Vec3 center;
    float radius = 0.0f;
};

// Binary on-disk structs (100% matched in TypeScript & WGSL)
#pragma pack(push, 1)

struct FileHeader {
    uint32_t magic = VGM_MAGIC;
    uint32_t version = VGM_VERSION;
    uint32_t flags = 0;
    uint32_t totalClusters = 0;

    uint32_t totalPages = 0;
    uint32_t rootPageCount = 1;
    uint32_t maxLodLevel = 0;
    uint32_t sourceTriangleCount = 0;

    uint32_t sourceVertexCount = 0;
    uint32_t totalDagTriangles = 0;
    uint32_t maxPageBytes = DEFAULT_MAX_PAGE_BYTES;
    uint32_t totalPageDeps = 0;

    float aabbMin[4] = {0, 0, 0, 0};
    float aabbMax[4] = {0, 0, 0, 0};

    uint64_t clusterMetaOffset = 0;
    uint64_t pageTableOffset = 0;
    uint64_t pageDepsOffset = 0;
    uint64_t pageDataOffset = 0;

    uint32_t reserved[4] = {0, 0, 0, 0};
};
static_assert(sizeof(FileHeader) == 128, "FileHeader must be 128 bytes");

// 80 bytes per cluster (5 x vec4 alignment in WGSL)
struct ClusterMeta {
    float cullSphere[4];       // xyz center, w radius
    float ownSphere[4];        // xyz center, w radius (monotonic own error sphere)
    float parentSphere[4];     // xyz center, w radius (monotonic parent error sphere)
    float ownError;            // -1.0 for leaf LOD 0
    float parentError;         // +1e30 for root clusters
    uint32_t normalConePacked; // snorm8 x,y,z + snorm8 cutoff (byte 3)
    uint32_t pageId;           // page owning this cluster
    uint32_t childPageId;      // page owning child group clusters (INVALID_PAGE for leaves)
    uint32_t clusterDataOff;   // u32 word offset inside owning page payload
    uint32_t vertCountTriCnt;  // low 16: vertCount (<=256), high 16: triCount (<=128)
    uint32_t lodAndGroup;      // low 8: lodLevel, high 24: groupId
};
static_assert(sizeof(ClusterMeta) == 80, "ClusterMeta must be 80 bytes");

// 32 bytes per page
struct PageDirEntry {
    uint64_t byteOffset;
    uint32_t byteSize;
    uint32_t clusterStart;
    uint32_t clusterCount;
    uint32_t depOffset;
    uint32_t depCount;
    uint32_t lodLevel;
};
static_assert(sizeof(PageDirEntry) == 32, "PageDirEntry must be 32 bytes");

#pragma pack(pop)

// Global 21-bit fixed-point quantization helpers (guaranteed bit-exact across LOD boundaries)
constexpr uint32_t POS_QUANT_MAX = (1u << 21) - 1u; // 2,097,151

struct QuantGrid {
    Vec3 minB;
    Vec3 extent;
    Vec3 invExtent;

    void init(const Vec3& aabbMin, const Vec3& aabbMax) {
        minB = aabbMin;
        extent = {
            std::max(aabbMax.x - aabbMin.x, 1e-5f),
            std::max(aabbMax.y - aabbMin.y, 1e-5f),
            std::max(aabbMax.z - aabbMin.z, 1e-5f)
        };
        invExtent = {1.0f / extent.x, 1.0f / extent.y, 1.0f / extent.z};
    }

    inline void quantize(const Vec3& p, uint32_t& gx, uint32_t& gy, uint32_t& gz) const {
        auto q = [](float t) -> uint32_t {
            float c = std::clamp(t, 0.0f, 1.0f);
            return static_cast<uint32_t>(std::lround(c * static_cast<double>(POS_QUANT_MAX)));
        };
        gx = q((p.x - minB.x) * invExtent.x);
        gy = q((p.y - minB.y) * invExtent.y);
        gz = q((p.z - minB.z) * invExtent.z);
    }

    inline Vec3 dequantize(uint32_t gx, uint32_t gy, uint32_t gz) const {
        constexpr float invMax = 1.0f / static_cast<float>(POS_QUANT_MAX);
        return {
            minB.x + (static_cast<float>(gx) * invMax) * extent.x,
            minB.y + (static_cast<float>(gy) * invMax) * extent.y,
            minB.z + (static_cast<float>(gz) * invMax) * extent.z
        };
    }

    inline Vec3 snap(const Vec3& p) const {
        uint32_t gx, gy, gz;
        quantize(p, gx, gy, gz);
        return dequantize(gx, gy, gz);
    }
};

// Pack 3x21-bit integer coords into 2 u32 words:
// w0 = gx[0..20] | (gy[0..10] << 21)
// w1 = gy[11..20] | (gz[0..20] << 10)
inline void packPos21(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t& w0, uint32_t& w1) {
    gx &= POS_QUANT_MAX;
    gy &= POS_QUANT_MAX;
    gz &= POS_QUANT_MAX;
    w0 = gx | ((gy & 0x7FFu) << 21);
    w1 = (gy >> 11) | (gz << 10);
}

// Pack unit normal (12-bit octahedral x, 12-bit octahedral y) + 8-bit unorm attr (cavity/AO)
inline uint32_t packNormalOct12AndAttr8(const Vec3& nIn, float attr01) {
    Vec3 n = normalize(nIn);
    float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    float ox = (l1 > 1e-12f) ? (n.x / l1) : 0.0f;
    float oy = (l1 > 1e-12f) ? (n.y / l1) : 0.0f;
    if (n.z < 0.0f) {
        float tmpX = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float tmpY = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tmpX;
        oy = tmpY;
    }
    int32_t ix = std::clamp(static_cast<int32_t>(std::lround(ox * 2047.0f)), -2047, 2047);
    int32_t iy = std::clamp(static_cast<int32_t>(std::lround(oy * 2047.0f)), -2047, 2047);
    uint32_t ux = static_cast<uint32_t>(ix + 2048) & 0xFFFu; // biased 12-bit [1..4095], center 2048
    uint32_t uy = static_cast<uint32_t>(iy + 2048) & 0xFFFu;
    uint32_t ua = static_cast<uint32_t>(std::clamp(std::lround(attr01 * 255.0f), 0l, 255l)) & 0xFFu;
    return ux | (uy << 12) | (ua << 24);
}

// Pack normal cone (axis XYZ as snorm8, cutoff as snorm8 where 127 disables culling)
inline uint32_t packNormalCone(const Vec3& axis, float cutoff, bool valid) {
    auto s8 = [](float v) -> uint32_t {
        int32_t q = std::clamp(static_cast<int32_t>(std::lround(v * 127.0f)), -127, 127);
        return static_cast<uint32_t>(q & 0xFF);
    };
    if (!valid || cutoff >= 0.96f) {
        // Cutoff = 127 (decoded ~1.0 -> shader checks cutoff >= 0.98 to skip culling)
        return s8(0.0f) | (s8(1.0f) << 8) | (s8(0.0f) << 16) | (127u << 24);
    }
    Vec3 a = normalize(axis);
    // Conservative bias (+0.025) to account for 8-bit quantization of axis and cutoff
    float safeCutoff = std::min(0.99f, cutoff + 0.025f);
    return s8(a.x) | (s8(a.y) << 8) | (s8(a.z) << 16) | (s8(safeCutoff) << 24);
}

// 30-bit 3D Morton code (10 bits per axis) for spatial sorting
inline uint32_t expandBits10(uint32_t v) {
    v &= 0x3FFu;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8)) & 0x0300F00Fu;
    v = (v | (v << 4)) & 0x030C30C3u;
    v = (v | (v << 2)) & 0x09249249u;
    return v;
}

inline uint32_t morton3D(const Vec3& p, const Vec3& minB, const Vec3& invExt) {
    auto q = [](float t) -> uint32_t {
        float c = std::clamp(t, 0.0f, 1.0f);
        return static_cast<uint32_t>(c * 1023.0f);
    };
    uint32_t x = q((p.x - minB.x) * invExt.x);
    uint32_t y = q((p.y - minB.y) * invExt.y);
    uint32_t z = q((p.z - minB.z) * invExt.z);
    return expandBits10(x) | (expandBits10(y) << 1) | (expandBits10(z) << 2);
}

} // namespace vgm
