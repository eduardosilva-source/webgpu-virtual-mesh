#pragma once

#include "mesh_gen.hpp"
#include "meshlet_partition.hpp"
#include "vgm_format.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

namespace vgm {

// Symmetric 4x4 error quadric stored in 10 doubles + area weight & plane count for exact world-unit error
struct Quadric {
    double q[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    double weight = 0.0;
    double planeCount = 0.0;

    // Plane ax + by + cz + d = 0 with unit normal (a, b, c)
    void addPlane(double a, double b, double c, double d, double w) {
        q[0] += w * a * a;
        q[1] += w * a * b;
        q[2] += w * a * c;
        q[3] += w * a * d;
        q[4] += w * b * b;
        q[5] += w * b * c;
        q[6] += w * b * d;
        q[7] += w * c * c;
        q[8] += w * c * d;
        q[9] += w * d * d;
        weight += w;
        planeCount += 1.0;
    }

    Quadric operator+(const Quadric& o) const {
        Quadric r;
        for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
        r.weight = weight + o.weight;
        r.planeCount = planeCount + o.planeCount;
        return r;
    }

    Quadric& operator+=(const Quadric& o) {
        for (int i = 0; i < 10; ++i) q[i] += o.q[i];
        weight += o.weight;
        planeCount += o.planeCount;
        return *this;
    }

    // Raw weighted squared distance sum
    double evaluateRaw(const Vec3& p) const {
        double x = p.x, y = p.y, z = p.z;
        double val = q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x
                   + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y
                   + q[7] * z * z + 2.0 * q[8] * z
                   + q[9];
        return val > 0.0 ? val : 0.0;
    }

    // Non-diluted L2 plane displacement in exact world-space units (normalized by average face weight,
    // NOT total weight across all 12 incident faces which artificially dilutes peak displacement!)
    double evaluateWorldError(const Vec3& p) const {
        if (weight <= 1e-12 || planeCount <= 0.5) return 0.0;
        double avgFaceW = weight / planeCount;
        return std::sqrt(evaluateRaw(p) / std::max(avgFaceW, 1e-12));
    }

    // Solve 3x3 symmetric system for optimal vertex position; returns false if singular/ill-conditioned
    bool solveOptimal(Vec3& outPos) const {
        double a00 = q[0], a01 = q[1], a02 = q[2];
        double a11 = q[4], a12 = q[5];
        double a22 = q[7];
        double b0 = -q[3], b1 = -q[6], b2 = -q[8];

        double c00 = a11 * a22 - a12 * a12;
        double c01 = a02 * a12 - a01 * a22;
        double c02 = a01 * a12 - a02 * a11;
        double c11 = a00 * a22 - a02 * a02;
        double c12 = a01 * a02 - a00 * a12;
        double c22 = a00 * a11 - a01 * a01;

        double det = a00 * c00 + a01 * c01 + a02 * c02;
        double scale = (a00 + a11 + a22);
        if (std::abs(det) <= 1e-12 * std::max(1.0, scale * scale * scale)) {
            return false;
        }
        double invDet = 1.0 / det;
        outPos.x = static_cast<float>((c00 * b0 + c01 * b1 + c02 * b2) * invDet);
        outPos.y = static_cast<float>((c01 * b0 + c11 * b1 + c12 * b2) * invDet);
        outPos.z = static_cast<float>((c02 * b0 + c12 * b1 + c22 * b2) * invDet);
        return std::isfinite(outPos.x) && std::isfinite(outPos.y) && std::isfinite(outPos.z);
    }
};

struct SimplifiedGroupOutput {
    struct NewVert {
        Vec3 pos;
        Vec3 normal;
        Vec2 uv;
        float cavity;
    };
    // Triangles referencing either existing global verts (id < 0x80000000) or newVerts (id & 0x7FFFFFFF)
    std::vector<uint32_t> triVerts; // 3 * outTriCount
    std::vector<NewVert> newVerts;
    float localError = 0.0f;
};

constexpr uint32_t NEW_VERT_FLAG = 0x80000000u;

// Boundary-locked QEM edge-collapse simplifier operating on a single cluster group (~512 tris)
inline SimplifiedGroupOutput simplifyGroupBoundaryLocked(
    const std::vector<Vec3>& globalPositions,
    const std::vector<Vec3>& globalNormals,
    const std::vector<Vec2>& globalUvs,
    bool hasUvs,
    const std::vector<float>& globalCavity,
    const std::vector<uint32_t>& groupTris, // 3 * inTris global vertex indices
    const std::vector<uint8_t>& globalVertexLocked,
    const QuantGrid& quantGrid,
    uint32_t targetTris
) {
    SimplifiedGroupOutput out;
    const uint32_t inTris = static_cast<uint32_t>(groupTris.size() / 3);
    if (inTris == 0) return out;

    // 1. Compact unique global vertices into local IDs [0..nv-1]
    std::vector<uint32_t> localToGlobal;
    localToGlobal.reserve(inTris * 2);
    for (uint32_t gv : groupTris) localToGlobal.push_back(gv);
    std::sort(localToGlobal.begin(), localToGlobal.end());
    localToGlobal.erase(std::unique(localToGlobal.begin(), localToGlobal.end()), localToGlobal.end());
    const uint32_t nv = static_cast<uint32_t>(localToGlobal.size());

    struct LocalVert {
        Vec3 pos;
        Vec3 normal;
        Vec2 uv;
        float cavity;
        uint32_t globalId; // original globalId or INVALID_IDX if moved/newly created
        bool locked;
        bool alive;
        Quadric Q;
        std::vector<uint32_t> tris;
    };

    struct LocalTri {
        uint32_t v[3];
        Vec3 normal;
        bool alive;
    };

    std::vector<LocalVert> verts(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        uint32_t gv = localToGlobal[i];
        verts[i].pos = globalPositions[gv];
        verts[i].normal = globalNormals[gv];
        verts[i].uv = hasUvs ? globalUvs[gv] : Vec2{0.0f, 0.0f};
        verts[i].cavity = globalCavity[gv];
        verts[i].globalId = gv;
        verts[i].locked = (globalVertexLocked[gv] != 0);
        verts[i].alive = true;
    }

    std::vector<LocalTri> tris(inTris);
    for (uint32_t t = 0; t < inTris; ++t) {
        tris[t].alive = true;
        for (int k = 0; k < 3; ++k) {
            uint32_t gv = groupTris[t * 3 + k];
            auto it = std::lower_bound(localToGlobal.begin(), localToGlobal.end(), gv);
            uint32_t lv = static_cast<uint32_t>(it - localToGlobal.begin());
            tris[t].v[k] = lv;
            verts[lv].tris.push_back(t);
        }
    }

    // 2. Compute face planes & vertex error quadrics (area + small floor weighting)
    auto edgeKey = [](uint32_t a, uint32_t b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    };

    std::unordered_map<uint64_t, uint32_t> edgeTriCounts;
    edgeTriCounts.reserve(inTris * 3);

    for (uint32_t t = 0; t < inTris; ++t) {
        const Vec3& p0 = verts[tris[t].v[0]].pos;
        const Vec3& p1 = verts[tris[t].v[1]].pos;
        const Vec3& p2 = verts[tris[t].v[2]].pos;
        Vec3 cr = cross(p1 - p0, p2 - p0);
        float len = length(cr);
        float area = 0.5f * len;
        if (len > 1e-12f) {
            Vec3 n = cr / len;
            tris[t].normal = n;
            double d = -static_cast<double>(dot(n, p0));
            double w = static_cast<double>(area) + 1e-7;
            for (int k = 0; k < 3; ++k) {
                verts[tris[t].v[k]].Q.addPlane(n.x, n.y, n.z, d, w);
            }
        } else {
            tris[t].normal = {0, 1, 0};
            tris[t].alive = false;
        }
        for (int e = 0; e < 3; ++e) {
            edgeTriCounts[edgeKey(tris[t].v[e], tris[t].v[(e + 1) % 3])]++;
        }
    }

    // Detect local boundary edges:
    // - Inter-group seam vertices ALREADY have `verts[v].locked == true` from `globalVertexLocked`.
    // - Open global outer-perimeter vertices (e.g., ocean border of an open-world terrain) are NOT locked,
    //   allowing the outer perimeter to coarsen all the way to root while preserving 100% bit-exact inter-group seams!
    std::vector<uint8_t> isOpenBorder(nv, 0u);
    for (uint32_t t = 0; t < inTris; ++t) {
        if (!tris[t].alive) continue;
        for (int e = 0; e < 3; ++e) {
            uint32_t a = tris[t].v[e];
            uint32_t b = tris[t].v[(e + 1) % 3];
            if (edgeTriCounts[edgeKey(a, b)] == 1) {
                if (!verts[a].locked) isOpenBorder[a] = 1u;
                if (!verts[b].locked) isOpenBorder[b] = 1u;
                Vec3 edgeDir = verts[b].pos - verts[a].pos;
                float edgeLen = length(edgeDir);
                Vec3 perp = cross(edgeDir, tris[t].normal);
                float pLen = length(perp);
                if (pLen > 1e-12f) {
                    Vec3 bn = perp / pLen;
                    double d = -static_cast<double>(dot(bn, verts[a].pos));
                    double bw = static_cast<double>(edgeLen * edgeLen) * 6.0 + 1e-6;
                    verts[a].Q.addPlane(bn.x, bn.y, bn.z, d, bw);
                    verts[b].Q.addPlane(bn.x, bn.y, bn.z, d, bw);
                }
            }
        }
    }

    // 3. Priority queue of candidate edge collapses
    struct CollapseCand {
        double cost;       // priority metric (raw quadric + normal/shape penalty)
        double worldErr;   // true world-space error estimate
        uint32_t u;        // vertex removed (unlocked)
        uint32_t v;        // vertex kept (may be locked)
        Vec3 targetPos;
        uint32_t versionU;
        uint32_t versionV;
        bool operator>(const CollapseCand& o) const { return cost > o.cost; }
    };

    std::vector<uint32_t> vertVersion(nv, 0u);
    std::priority_queue<CollapseCand, std::vector<CollapseCand>, std::greater<CollapseCand>> pq;

    auto evaluateEdge = [&](uint32_t a, uint32_t b, CollapseCand& cand) -> bool {
        if (!verts[a].alive || !verts[b].alive || a == b) return false;
        bool lockA = verts[a].locked;
        bool lockB = verts[b].locked;
        if (lockA && lockB) return false; // NEVER collapse two locked vertices!

        // Ensure u is the unlocked vertex being collapsed into v
        uint32_t u = a, v = b;
        if (lockA && !lockB) {
            u = b;
            v = a;
        } else if (!lockA && !lockB) {
            // Never pull an open outer-perimeter vertex inward into the interior!
            if (isOpenBorder[a] && !isOpenBorder[b]) {
                u = b;
                v = a;
            }
        }

        Quadric Qsum = verts[u].Q + verts[v].Q;
        Vec3 pOpt;
        if (verts[v].locked || (isOpenBorder[v] && !isOpenBorder[u])) {
            // Must land EXACTLY on locked seam vertex (or outer perimeter vertex)
            pOpt = verts[v].pos;
        } else {
            // Try optimal QEM position; clamp/fallback if outside reasonable edge neighborhood
            Vec3 mid = (verts[u].pos + verts[v].pos) * 0.5f;
            float edgeLen = length(verts[v].pos - verts[u].pos);
            Vec3 solved;
            bool ok = Qsum.solveOptimal(solved);
            if (ok && length(solved - mid) <= edgeLen * 1.25f + 1e-5f) {
                pOpt = solved;
            } else {
                // Pick best of u, v, mid
                double eu = Qsum.evaluateRaw(verts[u].pos);
                double ev = Qsum.evaluateRaw(verts[v].pos);
                double em = Qsum.evaluateRaw(mid);
                if (em <= eu && em <= ev) pOpt = mid;
                else if (eu <= ev) pOpt = verts[u].pos;
                else pOpt = verts[v].pos;
            }
            // Snap candidate onto global 21-bit quantization lattice immediately
            pOpt = quantGrid.snap(pOpt);
        }

        double rawQ = Qsum.evaluateRaw(pOpt);
        double qemWorldErr = Qsum.evaluateWorldError(pOpt);

        // True perpendicular surface pull & curvature/normal/cavity shading error
        float edgeLen = length(verts[v].pos - verts[u].pos);
        double perpPullU = std::abs(static_cast<double>(dot(pOpt - verts[u].pos, verts[u].normal)));
        double perpPullV = std::abs(static_cast<double>(dot(pOpt - verts[v].pos, verts[v].normal)));
        double perpPull = std::max(perpPullU, perpPullV);

        float nDot = std::clamp(dot(verts[u].normal, verts[v].normal), -1.0f, 1.0f);
        float sinHalfAngle = std::sqrt(std::max(0.0f, (1.0f - nDot) * 0.5f));
        double creaseSagErr = static_cast<double>(edgeLen * sinHalfAngle) * 0.44;

        float cavDiff = std::abs(verts[u].cavity - verts[v].cavity);
        double cavityWorldErr = static_cast<double>(edgeLen * cavDiff) * 0.28;

        double uvSeamPen = 0.0;
        if (hasUvs) {
            float du = verts[u].uv.u - verts[v].uv.u;
            float dv = verts[u].uv.v - verts[v].uv.v;
            float uvD2 = du * du + dv * dv;
            if (uvD2 > 0.02f) {
                uvSeamPen = static_cast<double>(uvD2 * edgeLen * edgeLen) * 50.0;
            }
        }

        // Perceptually calibrated world-space error capturing geometry, normal creases & cavity contrast
        double combinedWorldErr = std::max({qemWorldErr * 0.68, perpPull * 0.72, creaseSagErr, cavityWorldErr});

        // Strong attribute-aware priority ordering: collapse flat smooth interiors first, preserve sharp ridges!
        double avgW = (Qsum.planeCount > 0.5) ? (Qsum.weight / Qsum.planeCount) : 1e-6;
        double attrPenalty =
            (creaseSagErr * creaseSagErr * 5.0 + cavityWorldErr * cavityWorldErr * 2.5 + uvSeamPen) *
            std::max(avgW, 1e-6);
        double cost = rawQ + attrPenalty;

        cand.cost = cost;
        cand.worldErr = combinedWorldErr;
        cand.u = u;
        cand.v = v;
        cand.targetPos = pOpt;
        cand.versionU = vertVersion[u];
        cand.versionV = vertVersion[v];
        return true;
    };

    // Push all initial unique edges
    for (const auto& kv : edgeTriCounts) {
        uint32_t a = static_cast<uint32_t>(kv.first >> 32);
        uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
        CollapseCand c;
        if (evaluateEdge(a, b, c)) {
            pq.push(c);
        }
    }

    // Helper: check topological Link Condition + normal flip guard before collapsing u -> v
    std::vector<uint32_t> nbrU, nbrV;
    nbrU.reserve(16);
    nbrV.reserve(16);

    auto canCollapse = [&](uint32_t u, uint32_t v, const Vec3& targetPos) -> bool {
        nbrU.clear();
        nbrV.clear();
        uint32_t sharedEdgeTris = 0;

        for (uint32_t t : verts[u].tris) {
            if (!tris[t].alive) continue;
            bool hasV = false;
            for (int k = 0; k < 3; ++k) {
                uint32_t w = tris[t].v[k];
                if (w == v) hasV = true;
                else if (w != u) nbrU.push_back(w);
            }
            if (hasV) sharedEdgeTris++;
        }
        if (sharedEdgeTris == 0) return false;

        for (uint32_t t : verts[v].tris) {
            if (!tris[t].alive) continue;
            for (int k = 0; k < 3; ++k) {
                uint32_t w = tris[t].v[k];
                if (w != v && w != u) nbrV.push_back(w);
            }
        }

        std::sort(nbrU.begin(), nbrU.end());
        nbrU.erase(std::unique(nbrU.begin(), nbrU.end()), nbrU.end());
        std::sort(nbrV.begin(), nbrV.end());
        nbrV.erase(std::unique(nbrV.begin(), nbrV.end()), nbrV.end());

        // Count common neighbors |N(u) ∩ N(v)|
        uint32_t common = 0;
        size_t i = 0, j = 0;
        while (i < nbrU.size() && j < nbrV.size()) {
            if (nbrU[i] == nbrV[j]) { common++; i++; j++; }
            else if (nbrU[i] < nbrV[j]) i++;
            else j++;
        }
        // Strict Link Condition: prevents non-manifold folds & preserves boundary edge loops
        if (common != sharedEdgeTris) return false;

        // Check normal inversion and degenerate slivers on all surviving incident triangles
        auto checkTriList = [&](uint32_t vertId) -> bool {
            for (uint32_t t : verts[vertId].tris) {
                if (!tris[t].alive) continue;
                uint32_t v0 = tris[t].v[0], v1 = tris[t].v[1], v2 = tris[t].v[2];
                // Skip triangles that contain BOTH u and v (they will be removed)
                bool hasU = (v0 == u || v1 == u || v2 == u);
                bool hasV = (v0 == v || v1 == v || v2 == v);
                if (hasU && hasV) continue;

                Vec3 p0 = (v0 == u || v0 == v) ? targetPos : verts[v0].pos;
                Vec3 p1 = (v1 == u || v1 == v) ? targetPos : verts[v1].pos;
                Vec3 p2 = (v2 == u || v2 == v) ? targetPos : verts[v2].pos;
                Vec3 cr = cross(p1 - p0, p2 - p0);
                float len = length(cr);
                if (len <= 1e-11f) return false;
                Vec3 newN = cr / len;
                if (dot(newN, tris[t].normal) < 0.25f) return false;
            }
            return true;
        };

        return checkTriList(u) && checkTriList(v);
    };

    uint32_t aliveTris = 0;
    for (const auto& t : tris) if (t.alive) aliveTris++;

    double maxCollapseWorldErr = 0.0;
    std::vector<uint32_t> affectedNbrs;
    affectedNbrs.reserve(24);

    while (aliveTris > targetTris && !pq.empty()) {
        CollapseCand c = pq.top();
        pq.pop();

        if (!verts[c.u].alive || !verts[c.v].alive) continue;
        if (vertVersion[c.u] != c.versionU || vertVersion[c.v] != c.versionV) continue;
        if (verts[c.u].locked) continue;

        if (!canCollapse(c.u, c.v, c.targetPos)) continue;

        // Execute collapse: remove u, merge into v
        maxCollapseWorldErr = std::max(maxCollapseWorldErr, c.worldErr);

        uint32_t u = c.u;
        uint32_t v = c.v;
        verts[u].alive = false;

        if (!verts[v].locked) {
            float dU = length(c.targetPos - verts[u].pos);
            float dV = length(c.targetPos - verts[v].pos);
            float tBlend = (dU + dV > 1e-8f) ? (dV / (dU + dV)) : 0.5f;
            verts[v].pos = c.targetPos;
            verts[v].normal = normalize(verts[v].normal * (1.0f - tBlend) + verts[u].normal * tBlend);
            if (hasUvs) {
                verts[v].uv = verts[v].uv * (1.0f - tBlend) + verts[u].uv * tBlend;
            }
            verts[v].cavity = verts[v].cavity * (1.0f - tBlend) + verts[u].cavity * tBlend;
            verts[v].globalId = INVALID_IDX; // mark as newly created unlocked vertex
        }
        verts[v].Q += verts[u].Q;
        vertVersion[v]++;

        // Rewire triangles incident to u
        for (uint32_t t : verts[u].tris) {
            if (!tris[t].alive) continue;
            bool hasV = false;
            for (int k = 0; k < 3; ++k) {
                if (tris[t].v[k] == v) hasV = true;
            }
            if (hasV) {
                tris[t].alive = false;
                aliveTris--;
            } else {
                for (int k = 0; k < 3; ++k) {
                    if (tris[t].v[k] == u) tris[t].v[k] = v;
                }
                verts[v].tris.push_back(t);
            }
        }
        verts[u].tris.clear();

        // Compact v.tris & recompute incident face normals + gather unique neighbors to re-evaluate
        affectedNbrs.clear();
        size_t writeIdx = 0;
        for (size_t i = 0; i < verts[v].tris.size(); ++i) {
            uint32_t t = verts[v].tris[i];
            if (!tris[t].alive) continue;
            verts[v].tris[writeIdx++] = t;
            const Vec3& p0 = verts[tris[t].v[0]].pos;
            const Vec3& p1 = verts[tris[t].v[1]].pos;
            const Vec3& p2 = verts[tris[t].v[2]].pos;
            tris[t].normal = normalize(cross(p1 - p0, p2 - p0));
            for (int k = 0; k < 3; ++k) {
                uint32_t w = tris[t].v[k];
                if (w != v && verts[w].alive) affectedNbrs.push_back(w);
            }
        }
        verts[v].tris.resize(writeIdx);

        std::sort(affectedNbrs.begin(), affectedNbrs.end());
        affectedNbrs.erase(std::unique(affectedNbrs.begin(), affectedNbrs.end()), affectedNbrs.end());

        for (uint32_t w : affectedNbrs) {
            CollapseCand nextC;
            if (evaluateEdge(v, w, nextC)) {
                pq.push(nextC);
            }
        }
    }

    // 4. Recompute smooth area-weighted normals on unlocked moved vertices (blended with QEM-preserved normals)
    //    Locked exterior vertices keep their bit-for-bit original normals so seams stay invisible!
    std::vector<Vec3> geomNormalSum(nv, {0.0f, 0.0f, 0.0f});
    for (uint32_t t = 0; t < inTris; ++t) {
        if (!tris[t].alive) continue;
        uint32_t a = tris[t].v[0], b = tris[t].v[1], c = tris[t].v[2];
        if (a == b || b == c || c == a) continue;
        Vec3 fn = cross(verts[b].pos - verts[a].pos, verts[c].pos - verts[a].pos);
        geomNormalSum[a] += fn;
        geomNormalSum[b] += fn;
        geomNormalSum[c] += fn;
    }
    for (uint32_t i = 0; i < nv; ++i) {
        if (!verts[i].alive || verts[i].locked || verts[i].globalId != INVALID_IDX) continue;
        float gLen = length(geomNormalSum[i]);
        if (gLen > 1e-12f) {
            Vec3 gn = geomNormalSum[i] / gLen;
            verts[i].normal = normalize(verts[i].normal * 0.55f + gn * 0.45f);
        }
    }

    // 5. Emit surviving triangles & newly created vertices
    std::vector<uint32_t> outVertHandle(nv, INVALID_IDX);
    out.triVerts.reserve(aliveTris * 3);

    for (uint32_t t = 0; t < inTris; ++t) {
        if (!tris[t].alive) continue;
        uint32_t a = tris[t].v[0], b = tris[t].v[1], c = tris[t].v[2];
        if (a == b || b == c || c == a) continue;
        uint32_t idx[3] = {a, b, c};
        for (int k = 0; k < 3; ++k) {
            uint32_t lv = idx[k];
            if (outVertHandle[lv] == INVALID_IDX) {
                if (verts[lv].globalId != INVALID_IDX) {
                    outVertHandle[lv] = verts[lv].globalId;
                } else {
                    uint32_t newIdx = static_cast<uint32_t>(out.newVerts.size());
                    out.newVerts.push_back({verts[lv].pos, verts[lv].normal, verts[lv].uv, verts[lv].cavity});
                    outVertHandle[lv] = NEW_VERT_FLAG | newIdx;
                }
            }
            out.triVerts.push_back(outVertHandle[lv]);
        }
    }

    out.localError = static_cast<float>(maxCollapseWorldErr);
    return out;
}

// Group adjacent clusters at level L into balanced Cluster Groups targeting ~512 triangles/group
// (max 8 clusters/group) maximizing shared internal edges so QEM unlocks maximum boundary edges.
inline std::vector<std::vector<uint32_t>> groupLevelClusters(
    const std::vector<ClusterBuild>& clusters,
    const Vec3& aabbMin,
    const Vec3& invExtent,
    uint32_t targetGroupSize = 4
) {
    const uint32_t nc = static_cast<uint32_t>(clusters.size());
    if (nc == 0) return {};

    uint32_t totalLevelTris = 0;
    for (const auto& c : clusters) totalLevelTris += static_cast<uint32_t>(c.localIndices.size() / 3);
    if (nc <= targetGroupSize + 2 || totalLevelTris <= MAX_CLUSTER_TRIS * 14u) {
        std::vector<uint32_t> all(nc);
        for (uint32_t i = 0; i < nc; ++i) all[i] = i;
        return {std::move(all)};
    }

    const uint32_t targetGroupTris = MAX_CLUSTER_TRIS * targetGroupSize;
    const uint32_t maxGroupClusters = std::max(targetGroupSize + 2u, 6u);

    // Build cluster adjacency via shared global vertices
    // Map globalVert -> clusters containing it
    std::unordered_map<uint32_t, std::vector<uint32_t>> vertClusters;
    vertClusters.reserve(nc * 64);
    for (uint32_t c = 0; c < nc; ++c) {
        for (uint32_t gv : clusters[c].globalVerts) {
            vertClusters[gv].push_back(c);
        }
    }

    std::vector<std::unordered_map<uint32_t, uint32_t>> adjMap(nc);
    for (const auto& kv : vertClusters) {
        const auto& clist = kv.second;
        if (clist.size() < 2 || clist.size() > 16) continue;
        for (size_t i = 0; i < clist.size(); ++i) {
            for (size_t j = i + 1; j < clist.size(); ++j) {
                adjMap[clist[i]][clist[j]]++;
                adjMap[clist[j]][clist[i]]++;
            }
        }
    }

    struct AdjEdge { uint32_t nbr; uint32_t weight; };
    std::vector<std::vector<AdjEdge>> adj(nc);
    for (uint32_t c = 0; c < nc; ++c) {
        adj[c].reserve(adjMap[c].size());
        for (const auto& kv : adjMap[c]) {
            adj[c].push_back({kv.first, kv.second});
        }
    }

    // Order seeds by Morton code for strong spatial coherence across groups
    std::vector<std::pair<uint32_t, uint32_t>> order(nc);
    for (uint32_t c = 0; c < nc; ++c) {
        order[c] = {morton3D(clusters[c].cullSphere.center, aabbMin, invExtent), c};
    }
    std::sort(order.begin(), order.end());

    std::vector<uint32_t> groupOf(nc, INVALID_IDX);
    std::vector<std::vector<uint32_t>> groups;
    groups.reserve((nc + targetGroupSize - 1) / targetGroupSize);

    for (const auto& item : order) {
        uint32_t seed = item.second;
        if (groupOf[seed] != INVALID_IDX) continue;

        uint32_t gid = static_cast<uint32_t>(groups.size());
        std::vector<uint32_t> g = {seed};
        groupOf[seed] = gid;
        uint32_t gTris = static_cast<uint32_t>(clusters[seed].localIndices.size() / 3);

        while (g.size() < maxGroupClusters && gTris < targetGroupTris) {
            // Find ungrouped neighbor maximizing shared vertices with current group
            std::unordered_map<uint32_t, uint32_t> candWeight;
            Vec3 groupCenter{0, 0, 0};
            for (uint32_t m : g) {
                groupCenter += clusters[m].cullSphere.center;
                for (const auto& e : adj[m]) {
                    if (groupOf[e.nbr] == INVALID_IDX) {
                        candWeight[e.nbr] += e.weight;
                    }
                }
            }
            if (candWeight.empty()) break;
            groupCenter = groupCenter / static_cast<float>(g.size());

            uint32_t bestNbr = INVALID_IDX;
            float bestScore = -1e30f;
            for (const auto& kv : candWeight) {
                uint32_t cand = kv.first;
                float dist = length(clusters[cand].cullSphere.center - groupCenter);
                float score = static_cast<float>(kv.second) * 4.0f - dist * 0.5f;
                if (score > bestScore) {
                    bestScore = score;
                    bestNbr = cand;
                }
            }
            if (bestNbr == INVALID_IDX) break;
            groupOf[bestNbr] = gid;
            g.push_back(bestNbr);
            gTris += static_cast<uint32_t>(clusters[bestNbr].localIndices.size() / 3);
        }

        groups.push_back(std::move(g));
    }

    // Absorb stranded singleton groups into best adjacent group (up to size maxGroupClusters + 2)
    for (uint32_t gid = 0; gid < groups.size(); ++gid) {
        if (groups[gid].size() != 1) continue;
        uint32_t c = groups[gid][0];
        uint32_t bestDst = INVALID_IDX;
        uint32_t bestW = 0;
        for (const auto& e : adj[c]) {
            uint32_t dstG = groupOf[e.nbr];
            if (dstG == gid || dstG == INVALID_IDX) continue;
            if (groups[dstG].size() >= maxGroupClusters + 2) continue;
            if (e.weight > bestW) {
                bestW = e.weight;
                bestDst = dstG;
            }
        }
        if (bestDst != INVALID_IDX) {
            groups[bestDst].push_back(c);
            groupOf[c] = bestDst;
            groups[gid].clear();
        }
    }

    // Remove emptied groups
    std::vector<std::vector<uint32_t>> compactGroups;
    compactGroups.reserve(groups.size());
    for (auto& g : groups) {
        if (!g.empty()) compactGroups.push_back(std::move(g));
    }
    return compactGroups;
}

struct DagBuildStats {
    uint32_t sourceTris = 0;
    uint32_t sourceVerts = 0;
    uint32_t totalDagClusters = 0;
    uint32_t totalDagTris = 0;
    uint32_t totalPages = 0;
    uint32_t rootPageCount = 1;
    uint32_t maxLodLevel = 0;
    uint64_t fileBytes = 0;
};

// Build full watertight Cluster DAG from SourceMesh and write `.vgm` binary file
inline DagBuildStats buildAndWriteVgm(
    SourceMesh mesh,
    const std::string& outPath,
    uint32_t maxPageBytes = DEFAULT_MAX_PAGE_BYTES,
    uint32_t headerFlags = 0u
) {
    const bool hasUvs = mesh.hasUvs && (mesh.uvs.size() == mesh.positions.size());
    if (hasUvs) {
        headerFlags |= VGM_FLAG_HAS_UVS;
    }

    DagBuildStats stats;
    stats.sourceTris = static_cast<uint32_t>(mesh.indices.size() / 3);
    stats.sourceVerts = static_cast<uint32_t>(mesh.positions.size());

    // 1. Compute global AABB & snap ALL source positions onto the 21-bit global quantization grid
    //    right at the start so every LOD-0 vertex and every ancestor boundary vertex match bit-for-bit!
    Vec3 aabbMin{1e30f, 1e30f, 1e30f}, aabbMax{-1e30f, -1e30f, -1e30f};
    for (const Vec3& p : mesh.positions) {
        aabbMin.x = std::min(aabbMin.x, p.x); aabbMin.y = std::min(aabbMin.y, p.y); aabbMin.z = std::min(aabbMin.z, p.z);
        aabbMax.x = std::max(aabbMax.x, p.x); aabbMax.y = std::max(aabbMax.y, p.y); aabbMax.z = std::max(aabbMax.z, p.z);
    }
    // Slight 0.1% AABB padding prevents any boundary clamping
    Vec3 pad = (aabbMax - aabbMin) * 0.001f + Vec3{1e-4f, 1e-4f, 1e-4f};
    aabbMin -= pad;
    aabbMax += pad;

    QuantGrid quantGrid;
    quantGrid.init(aabbMin, aabbMax);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        mesh.positions[i] = quantGrid.snap(mesh.positions[i]);
    }

    // 2. Partition LOD 0 into compact meshlet clusters
    std::cout << "  [1/4] Partitioning " << stats.sourceTris << " triangles into LOD-0 clusters..." << std::flush;
    std::vector<std::vector<ClusterBuild>> levels;
    auto lod0 = partitionIntoClusters(mesh.positions, mesh.indices, MAX_CLUSTER_TRIS, MAX_CLUSTER_VERTS, 0);
    for (auto& cl : lod0) {
        cl.ownError = -1.0f;
        cl.ownSphere = cl.cullSphere;
        cl.childGroupId = INVALID_IDX;
    }
    std::cout << " " << lod0.size() << " clusters.\n";
    levels.push_back(std::move(lod0));

    // Track global group IDs across all levels (group g maps C(g) at level L -> P(g) at level L+1)
    struct GroupRecord {
        uint32_t childLevel;
        std::vector<uint32_t> childLocalIds;
        Sphere groupSphere;
        float groupError;
    };
    std::vector<GroupRecord> allGroups;

    // 3. Bottom-up alternating-boundary Cluster DAG construction
    std::cout << "  [2/4] Building watertight Cluster DAG levels...\n";
    uint32_t curLod = 0;
    while (levels[curLod].size() > 1) {
        auto& curClusters = levels[curLod];
        const uint32_t nc = static_cast<uint32_t>(curClusters.size());

        // Partition clusters at curLod into groups of ~4 (or 1 final root group when <= 6)
        uint32_t targetG = (nc <= 6) ? nc : 4u;
        auto localGroups = groupLevelClusters(curClusters, quantGrid.minB, quantGrid.invExtent, targetG);
        const uint32_t ng = static_cast<uint32_t>(localGroups.size());

        // Assign groupId to each cluster in curClusters and detect ALL exterior boundary vertices
        std::vector<uint32_t> vertFirstGroup(mesh.positions.size(), INVALID_IDX);
        std::vector<uint8_t> vertLocked(mesh.positions.size(), 0u);

        for (uint32_t lg = 0; lg < ng; ++lg) {
            for (uint32_t cid : localGroups[lg]) {
                for (uint32_t gv : curClusters[cid].globalVerts) {
                    if (vertFirstGroup[gv] == INVALID_IDX) {
                        vertFirstGroup[gv] = lg;
                    } else if (vertFirstGroup[gv] != lg) {
                        vertLocked[gv] = 1u; // shared across two distinct groups -> LOCKED!
                    }
                }
            }
        }

        // Parallel boundary-locked QEM simplification across all groups at this level
        std::vector<SimplifiedGroupOutput> groupOuts(ng);
        const bool isFinalRootMerge = (ng == 1);

        #pragma omp parallel for schedule(dynamic, 4)
        for (uint32_t lg = 0; lg < ng; ++lg) {
            std::vector<uint32_t> mergedTris;
            uint32_t totalInTris = 0;
            for (uint32_t cid : localGroups[lg]) {
                totalInTris += static_cast<uint32_t>(curClusters[cid].localIndices.size() / 3);
            }
            mergedTris.reserve(totalInTris * 3);
            for (uint32_t cid : localGroups[lg]) {
                const auto& cl = curClusters[cid];
                for (uint8_t li : cl.localIndices) {
                    mergedTris.push_back(cl.globalVerts[li]);
                }
            }
            uint32_t targetTris = isFinalRootMerge
                ? std::min(MAX_CLUSTER_TRIS, std::max(64u, totalInTris / 2))
                : std::max(32u, totalInTris / 2);

            groupOuts[lg] = simplifyGroupBoundaryLocked(
                mesh.positions, mesh.normals, mesh.uvs, hasUvs, mesh.cavity,
                mergedTris, vertLocked, quantGrid, targetTris
            );
        }

        // Merge newly created vertices deterministically into global mesh vertex arrays
        std::vector<uint32_t> newVertBaseOffset(ng, 0u);
        uint32_t totalNewVerts = 0;
        for (uint32_t lg = 0; lg < ng; ++lg) {
            newVertBaseOffset[lg] = static_cast<uint32_t>(mesh.positions.size()) + totalNewVerts;
            totalNewVerts += static_cast<uint32_t>(groupOuts[lg].newVerts.size());
        }
        mesh.positions.reserve(mesh.positions.size() + totalNewVerts);
        mesh.normals.reserve(mesh.normals.size() + totalNewVerts);
        if (hasUvs) mesh.uvs.reserve(mesh.uvs.size() + totalNewVerts);
        mesh.cavity.reserve(mesh.cavity.size() + totalNewVerts);
        for (uint32_t lg = 0; lg < ng; ++lg) {
            for (const auto& nv : groupOuts[lg].newVerts) {
                mesh.positions.push_back(nv.pos);
                mesh.normals.push_back(nv.normal);
                if (hasUvs) mesh.uvs.push_back(nv.uv);
                mesh.cavity.push_back(nv.cavity);
            }
        }

        // Remap NEW_VERT_FLAG indices to real global vertex IDs and re-partition each group into parent clusters
        std::vector<std::vector<ClusterBuild>> perGroupParents(ng);
        std::vector<Sphere> perGroupSphere(ng);
        std::vector<float> perGroupError(ng, 0.0f);

        #pragma omp parallel for schedule(dynamic, 4)
        for (uint32_t lg = 0; lg < ng; ++lg) {
            auto& tris = groupOuts[lg].triVerts;
            uint32_t baseOff = newVertBaseOffset[lg];
            for (uint32_t& id : tris) {
                if (id & NEW_VERT_FLAG) {
                    id = baseOff + (id & ~NEW_VERT_FLAG);
                }
            }

            auto parents = partitionIntoClusters(
                mesh.positions, tris, MAX_CLUSTER_TRIS, MAX_CLUSTER_VERTS, curLod + 1
            );

            // Compute monotonic group error & enclosing sphere over ALL children and parents
            float maxChildOwnErr = 0.0f;
            std::vector<Sphere> toEnclose;
            toEnclose.reserve(localGroups[lg].size() + parents.size());
            for (uint32_t cid : localGroups[lg]) {
                maxChildOwnErr = std::max(maxChildOwnErr, std::max(0.0f, curClusters[cid].ownError));
                toEnclose.push_back(curClusters[cid].ownSphere);
            }
            for (const auto& p : parents) {
                toEnclose.push_back(p.cullSphere);
            }

            float gErr = std::max(
                maxChildOwnErr + groupOuts[lg].localError,
                maxChildOwnErr * 1.005f + 1e-5f
            );
            perGroupError[lg] = gErr;
            perGroupSphere[lg] = mergeSpheres(toEnclose);
            perGroupParents[lg] = std::move(parents);
        }

        // Record groups & build next level
        std::vector<ClusterBuild> nextLevel;
        nextLevel.reserve(nc / 2 + 16);
        uint32_t nextTris = 0;

        for (uint32_t lg = 0; lg < ng; ++lg) {
            uint32_t globalGid = static_cast<uint32_t>(allGroups.size());
            allGroups.push_back({curLod, localGroups[lg], perGroupSphere[lg], perGroupError[lg]});

            for (uint32_t cid : localGroups[lg]) {
                curClusters[cid].groupId = globalGid;
                curClusters[cid].parentError = perGroupError[lg];
                curClusters[cid].parentSphere = perGroupSphere[lg];
            }
            for (auto& p : perGroupParents[lg]) {
                p.ownError = perGroupError[lg];
                p.ownSphere = perGroupSphere[lg];
                p.childGroupId = globalGid;
                nextTris += static_cast<uint32_t>(p.localIndices.size() / 3);
                nextLevel.push_back(std::move(p));
            }
        }

        std::cout << "        LOD " << std::setw(2) << (curLod + 1)
                  << ": " << std::setw(6) << nextLevel.size() << " clusters, "
                  << std::setw(8) << nextTris << " tris (from " << ng << " groups)\n";

        // Safety stop if simplification stalled completely
        if (nextLevel.size() >= curClusters.size()) {
            std::cout << "        Stopping DAG growth (convergence reached at " << nextLevel.size() << " clusters).\n";
            // Undo parent assignments on curClusters so curClusters becomes root
            for (auto& cl : curClusters) {
                cl.parentError = 1e30f;
                cl.parentSphere = cl.cullSphere;
            }
            break;
        }

        levels.push_back(std::move(nextLevel));
        curLod++;
    }

    // Mark top-level clusters as roots (never merge further)
    const uint32_t maxLod = static_cast<uint32_t>(levels.size() - 1);
    const uint32_t rootGroupId = static_cast<uint32_t>(allGroups.size());
    const uint32_t totalGroups = rootGroupId + 1u;
    for (auto& cl : levels[maxLod]) {
        cl.parentError = 1e30f;
        cl.parentSphere = cl.cullSphere;
        cl.groupId = rootGroupId;
    }

    // Helper: check if a cluster fits in 8-byte compact local-lattice encoding (span <= 4095 grid steps)
    auto clusterNeedsWideVert = [&](const ClusterBuild& cl) -> bool {
        uint32_t minX = POS_QUANT_MAX, minY = POS_QUANT_MAX, minZ = POS_QUANT_MAX;
        uint32_t maxX = 0, maxY = 0, maxZ = 0;
        for (uint32_t gv : cl.globalVerts) {
            uint32_t gx, gy, gz;
            quantGrid.quantize(mesh.positions[gv], gx, gy, gz);
            minX = std::min(minX, gx); maxX = std::max(maxX, gx);
            minY = std::min(minY, gy); maxY = std::max(maxY, gy);
            minZ = std::min(minZ, gz); maxZ = std::max(maxZ, gz);
        }
        return (maxX - minX > LOCAL_DELTA_MAX) ||
               (maxY - minY > LOCAL_DELTA_MAX) ||
               (maxZ - minZ > LOCAL_DELTA_MAX);
    };

    // Helper: exact encoded byte size of a cluster inside a page payload (4-byte aligned)
    const uint32_t uvWordsPerVert = hasUvs ? 1u : 0u;
    auto clusterEncodedBytes = [&](const ClusterBuild& cl) -> uint32_t {
        uint32_t nv = static_cast<uint32_t>(cl.globalVerts.size());
        uint32_t nIdx = static_cast<uint32_t>(cl.localIndices.size());
        bool wide = clusterNeedsWideVert(cl);
        // Compact: 2-word origin header + (2 + uv) words/vert; Wide: (3 + uv) words/vert
        uint32_t vertWords = wide ? (nv * (3u + uvWordsPerVert)) : (2u + nv * (2u + uvWordsPerVert));
        uint32_t idxWords = (nIdx + 3u) / 4u;
        return (vertWords + idxWords) * 4u;
    };

    // 4. Top-Down Spatial Parent-Affinity Page Packing + Per-Group Watertight Dependency DAG (.vgm v2)
    std::cout << "  [3/4] Packing spatial pages & per-group DAG (maxPageBytes=" << maxPageBytes << ")...\n";

    struct PageBuild {
        uint32_t lodLevel = 0;
        std::vector<std::pair<uint32_t, uint32_t>> clusterRefs; // (lod, localClusterIdx)
        std::vector<uint32_t> groups;
        std::vector<uint32_t> payloadWords;
        uint32_t clusterStart = 0;
    };

    std::vector<PageBuild> pages;
    std::vector<uint32_t> pageOfGroup(totalGroups, INVALID_PAGE);

    // Pack as many coarse top levels as fit into Root Page 0 (always resident on client!)
    PageBuild rootPage;
    rootPage.lodLevel = maxLod;
    uint32_t rootBytes = 0;
    int32_t lowestRootLod = static_cast<int32_t>(maxLod);

    for (int32_t lod = static_cast<int32_t>(maxLod); lod >= 0; --lod) {
        uint32_t levelBytes = 0;
        for (const auto& cl : levels[lod]) levelBytes += clusterEncodedBytes(cl);
        if (lod == static_cast<int32_t>(maxLod) || rootBytes + levelBytes <= maxPageBytes) {
            if (rootBytes + levelBytes > maxPageBytes) {
                maxPageBytes = ((rootBytes + levelBytes + 4095u) / 4096u) * 4096u;
            }
            for (uint32_t ci = 0; ci < levels[lod].size(); ++ci) {
                rootPage.clusterRefs.push_back({static_cast<uint32_t>(lod), ci});
                levels[lod][ci].pageId = 0;
                uint32_t gid = levels[lod][ci].groupId;
                if (pageOfGroup[gid] == INVALID_PAGE) {
                    pageOfGroup[gid] = 0;
                    rootPage.groups.push_back(gid);
                }
            }
            rootBytes += levelBytes;
            lowestRootLod = lod;
        } else {
            break;
        }
    }
    pages.push_back(std::move(rootPage));

    // Precompute each group's parent cluster indices at level (childLevel + 1)
    std::vector<std::vector<uint32_t>> groupParentClusters(allGroups.size());
    for (uint32_t lod = 1; lod <= maxLod; ++lod) {
        for (uint32_t ci = 0; ci < levels[lod].size(); ++ci) {
            uint32_t cg = levels[lod][ci].childGroupId;
            if (cg != INVALID_IDX) {
                groupParentClusters[cg].push_back(ci);
            }
        }
    }

    // Pack all remaining finer levels top-down by parent-page affinity + 3D Morton code
    for (int32_t lod = lowestRootLod - 1; lod >= 0; --lod) {
        struct GroupSortKey {
            uint32_t minParentPage;
            uint32_t maxParentPage;
            uint32_t morton;
            uint32_t gid;
            uint32_t byteSize;
        };

        std::vector<GroupSortKey> sortedGroups;
        for (uint32_t gid = 0; gid < allGroups.size(); ++gid) {
            if (allGroups[gid].childLevel != static_cast<uint32_t>(lod)) continue;
            uint32_t minP = 0xFFFFFFFFu, maxP = 0;
            for (uint32_t pci : groupParentClusters[gid]) {
                uint32_t pp = levels[lod + 1][pci].pageId;
                minP = std::min(minP, pp);
                maxP = std::max(maxP, pp);
            }
            if (minP == 0xFFFFFFFFu) minP = 0;

            uint32_t gb = 0;
            for (uint32_t cid : allGroups[gid].childLocalIds) {
                gb += clusterEncodedBytes(levels[lod][cid]);
            }
            if (gb > maxPageBytes) {
                maxPageBytes = ((gb + 4095u) / 4096u) * 4096u;
            }
            uint32_t m = morton3D(allGroups[gid].groupSphere.center, quantGrid.minB, quantGrid.invExtent);
            sortedGroups.push_back({minP, maxP, m, gid, gb});
        }

        std::sort(sortedGroups.begin(), sortedGroups.end(), [](const GroupSortKey& a, const GroupSortKey& b) {
            if (a.minParentPage != b.minParentPage) return a.minParentPage < b.minParentPage;
            if (a.maxParentPage != b.maxParentPage) return a.maxParentPage < b.maxParentPage;
            return a.morton < b.morton;
        });

        PageBuild curPage;
        curPage.lodLevel = static_cast<uint32_t>(lod);
        uint32_t curBytes = 0;

        auto flushPage = [&]() {
            if (curPage.clusterRefs.empty()) return;
            uint32_t pid = static_cast<uint32_t>(pages.size());
            for (const auto& ref : curPage.clusterRefs) {
                levels[ref.first][ref.second].pageId = pid;
            }
            pages.push_back(std::move(curPage));
            curPage = PageBuild{};
            curPage.lodLevel = static_cast<uint32_t>(lod);
            curBytes = 0;
        };

        std::vector<uint8_t> packed(sortedGroups.size(), 0u);
        size_t head = 0;
        while (head < sortedGroups.size()) {
            if (packed[head]) { head++; continue; }
            uint32_t targetPid = static_cast<uint32_t>(pages.size());
            uint32_t anchorParent = sortedGroups[head].minParentPage;

            auto addGroup = [&](size_t idx) {
                packed[idx] = 1u;
                uint32_t gid = sortedGroups[idx].gid;
                pageOfGroup[gid] = targetPid;
                curPage.groups.push_back(gid);
                for (uint32_t cid : allGroups[gid].childLocalIds) {
                    curPage.clusterRefs.push_back({static_cast<uint32_t>(lod), cid});
                }
                curBytes += sortedGroups[idx].byteSize;
            };

            addGroup(head);
            while (true) {
                size_t bestIdx = sortedGroups.size();
                uint32_t bestBytes = 0;
                size_t limit = std::min(sortedGroups.size(), head + 8);
                for (size_t j = head + 1; j < limit; ++j) {
                    if (packed[j]) continue;
                    if (sortedGroups[j].minParentPage != anchorParent && curBytes >= (maxPageBytes * 3u) / 4u) {
                        continue;
                    }
                    uint32_t gb = sortedGroups[j].byteSize;
                    if (curBytes + gb <= maxPageBytes && gb > bestBytes) {
                        bestBytes = gb;
                        bestIdx = j;
                    }
                }
                if (bestIdx == sortedGroups.size()) break;
                addGroup(bestIdx);
            }
            flushPage();
            head++;
        }
    }

    if (pages.size() >= INVALID_PAGE) {
        throw std::runtime_error("Page count exceeded 16-bit pageId limit (65535)");
    }

    // Resolve childPageId on every cluster AND build ultra-lean per-group ParentGroup DAG!
    for (uint32_t lod = 0; lod <= maxLod; ++lod) {
        for (auto& cl : levels[lod]) {
            if (cl.childGroupId != INVALID_IDX) {
                uint32_t childPid = pageOfGroup[cl.childGroupId];
                assert(childPid != INVALID_PAGE);
                cl.childPageId = childPid;
            } else {
                cl.childPageId = INVALID_PAGE;
            }
        }
    }

    std::vector<GroupDirEntry> groupDir(totalGroups);
    std::vector<uint32_t> flatGroupDeps;
    flatGroupDeps.reserve(totalGroups * 2);

    for (uint32_t gid = 0; gid < allGroups.size(); ++gid) {
        uint32_t lod = allGroups[gid].childLevel;
        std::vector<uint32_t> pGroups;
        for (uint32_t pci : groupParentClusters[gid]) {
            pGroups.push_back(levels[lod + 1][pci].groupId);
        }
        std::sort(pGroups.begin(), pGroups.end());
        pGroups.erase(std::unique(pGroups.begin(), pGroups.end()), pGroups.end());

        groupDir[gid].pageId = pageOfGroup[gid];
        groupDir[gid].parentGroupOffset = static_cast<uint32_t>(flatGroupDeps.size());
        groupDir[gid].parentGroupCount = static_cast<uint32_t>(pGroups.size());
        groupDir[gid].lodLevel = lod;
        for (uint32_t pg : pGroups) flatGroupDeps.push_back(pg);
    }
    // Synthetic root group (always ready in Root Page 0)
    groupDir[rootGroupId].pageId = 0;
    groupDir[rootGroupId].parentGroupOffset = static_cast<uint32_t>(flatGroupDeps.size());
    groupDir[rootGroupId].parentGroupCount = 0;
    groupDir[rootGroupId].lodLevel = maxLod;

    // 5. Encode page binary payloads and flatten ClusterMeta ordered by pageId
    std::vector<ClusterMeta> flatClusterMeta;
    uint32_t totalClusters = 0;
    for (const auto& p : pages) totalClusters += static_cast<uint32_t>(p.clusterRefs.size());
    flatClusterMeta.reserve(totalClusters);

    uint32_t totalDagTris = 0;
    uint32_t totalCompactClusters = 0;
    for (uint32_t pid = 0; pid < pages.size(); ++pid) {
        auto& page = pages[pid];
        page.clusterStart = static_cast<uint32_t>(flatClusterMeta.size());
        page.payloadWords.reserve(maxPageBytes / 4);

        for (const auto& ref : page.clusterRefs) {
            ClusterBuild& cl = levels[ref.first][ref.second];
            cl.clusterDataOff = static_cast<uint32_t>(page.payloadWords.size());

            uint32_t minX = POS_QUANT_MAX, minY = POS_QUANT_MAX, minZ = POS_QUANT_MAX;
            uint32_t maxX = 0, maxY = 0, maxZ = 0;
            for (uint32_t gv : cl.globalVerts) {
                uint32_t gx, gy, gz;
                quantGrid.quantize(mesh.positions[gv], gx, gy, gz);
                minX = std::min(minX, gx); maxX = std::max(maxX, gx);
                minY = std::min(minY, gy); maxY = std::max(maxY, gy);
                minZ = std::min(minZ, gz); maxZ = std::max(maxZ, gz);
            }
            const bool isWide = (maxX - minX > LOCAL_DELTA_MAX) ||
                                (maxY - minY > LOCAL_DELTA_MAX) ||
                                (maxZ - minZ > LOCAL_DELTA_MAX);

            if (isWide) {
                // Wide format: 3 (+1 if UVs) x u32 per vert on exact 16-bit global lattice
                for (uint32_t gv : cl.globalVerts) {
                    uint32_t gx, gy, gz;
                    quantGrid.quantize(mesh.positions[gv], gx, gy, gz);
                    uint32_t w0, w1;
                    packPos18Wide(gx, gy, gz, w0, w1);
                    uint32_t w2 = packNormalOct12AndAttr8(mesh.normals[gv], mesh.cavity[gv]);
                    page.payloadWords.push_back(w0);
                    page.payloadWords.push_back(w1);
                    page.payloadWords.push_back(w2);
                    if (hasUvs) {
                        page.payloadWords.push_back(packHalf2x16(mesh.uvs[gv]));
                    }
                }
            } else {
                totalCompactClusters++;
                // Compact format: 2-word cluster grid origin + 2 (+1 if UVs) x u32 per vert!
                uint32_t h0, h1;
                packClusterOrigin18(minX, minY, minZ, h0, h1);
                page.payloadWords.push_back(h0);
                page.payloadWords.push_back(h1);
                for (uint32_t gv : cl.globalVerts) {
                    uint32_t gx, gy, gz;
                    quantGrid.quantize(mesh.positions[gv], gx, gy, gz);
                    uint32_t w0, w1;
                    packVertCompact8(gx - minX, gy - minY, gz - minZ,
                                     mesh.normals[gv], mesh.cavity[gv], w0, w1);
                    page.payloadWords.push_back(w0);
                    page.payloadWords.push_back(w1);
                    if (hasUvs) {
                        page.payloadWords.push_back(packHalf2x16(mesh.uvs[gv]));
                    }
                }
            }

            // Encode packed u8 triangle indices (4 indices per u32 word)
            const size_t nIdx = cl.localIndices.size();
            for (size_t i = 0; i < nIdx; i += 4) {
                uint32_t word = 0;
                for (size_t b = 0; b < 4 && (i + b) < nIdx; ++b) {
                    word |= static_cast<uint32_t>(cl.localIndices[i + b]) << (b * 8);
                }
                page.payloadWords.push_back(word);
            }

            uint32_t nv = static_cast<uint32_t>(cl.globalVerts.size());
            uint32_t nt = static_cast<uint32_t>(nIdx / 3);
            totalDagTris += nt;

            ClusterMeta meta{};
            meta.cullSphere[0] = cl.cullSphere.center.x;
            meta.cullSphere[1] = cl.cullSphere.center.y;
            meta.cullSphere[2] = cl.cullSphere.center.z;
            meta.cullSphere[3] = cl.cullSphere.radius;

            meta.ownSphere[0] = cl.ownSphere.center.x;
            meta.ownSphere[1] = cl.ownSphere.center.y;
            meta.ownSphere[2] = cl.ownSphere.center.z;
            meta.ownSphere[3] = cl.ownSphere.radius;

            meta.parentSphere[0] = cl.parentSphere.center.x;
            meta.parentSphere[1] = cl.parentSphere.center.y;
            meta.parentSphere[2] = cl.parentSphere.center.z;
            meta.parentSphere[3] = cl.parentSphere.radius;

            meta.ownError = cl.ownError;
            meta.parentError = cl.parentError;
            meta.normalConePacked = packNormalCone(cl.coneAxis, cl.coneCutoff, cl.coneValid);
            meta.pageAndChildPage = (pid & 0xFFFFu) | ((cl.childPageId & 0xFFFFu) << 16);
            meta.childGroupId = (cl.childGroupId == INVALID_IDX) ? INVALID_GROUP : cl.childGroupId;
            meta.clusterDataOff = cl.clusterDataOff;
            // Bit 31 marks wide (12B/vert) vs compact (8B/vert); triCount is <= 128 (fits easily in bits 16..30)
            meta.vertCountTriCnt = (nv & 0xFFFFu) | ((nt & 0x7FFFu) << 16) | (isWide ? CLUSTER_FLAG_WIDE_VERT : 0u);
            meta.lodAndGroup = (cl.lodLevel & 0xFFu) | ((cl.groupId & 0xFFFFFFu) << 8);

            assert(meta.parentError >= meta.ownError);
            flatClusterMeta.push_back(meta);
        }

        if (page.payloadWords.size() * 4 > maxPageBytes) {
            throw std::runtime_error("Internal error: page payload exceeded maxPageBytes!");
        }
    }

    // 6. Write `.vgm` v2 file
    std::cout << "  [4/4] Writing binary `.vgm` v2 to " << outPath << "...\n";

    FileHeader hdr{};
    hdr.magic = VGM_MAGIC;
    hdr.version = VGM_VERSION;
    hdr.flags = headerFlags;
    hdr.totalClusters = totalClusters;
    hdr.totalPages = static_cast<uint32_t>(pages.size());
    hdr.rootPageCount = 1;
    hdr.maxLodLevel = maxLod;
    hdr.sourceTriangleCount = stats.sourceTris;
    hdr.sourceVertexCount = stats.sourceVerts;
    hdr.totalDagTriangles = totalDagTris;
    hdr.maxPageBytes = maxPageBytes;
    hdr.totalGroups = totalGroups;
    hdr.aabbMin[0] = quantGrid.minB.x; hdr.aabbMin[1] = quantGrid.minB.y; hdr.aabbMin[2] = quantGrid.minB.z;
    hdr.aabbMax[0] = aabbMax.x;        hdr.aabbMax[1] = aabbMax.y;        hdr.aabbMax[2] = aabbMax.z;

    hdr.clusterMetaOffset = sizeof(FileHeader);
    hdr.pageTableOffset = hdr.clusterMetaOffset + static_cast<uint64_t>(flatClusterMeta.size()) * sizeof(ClusterMeta);
    hdr.groupDirOffset = hdr.pageTableOffset + static_cast<uint64_t>(pages.size()) * sizeof(PageDirEntry);
    hdr.groupDepsOffset = hdr.groupDirOffset + static_cast<uint64_t>(groupDir.size()) * sizeof(GroupDirEntry);
    hdr.pageDataOffset = hdr.groupDepsOffset + static_cast<uint64_t>(flatGroupDeps.size()) * sizeof(uint32_t);
    hdr.pageDataOffset = (hdr.pageDataOffset + 15ull) & ~15ull;
    hdr.totalGroupDeps = static_cast<uint32_t>(flatGroupDeps.size());
    hdr.rootGroupId = rootGroupId;

    std::vector<PageDirEntry> pageDir(pages.size());
    uint64_t cursor = hdr.pageDataOffset;
    uint32_t grpRun = 0;
    for (uint32_t pid = 0; pid < pages.size(); ++pid) {
        uint32_t byteSize = static_cast<uint32_t>(pages[pid].payloadWords.size() * 4);
        pageDir[pid].byteOffset = cursor;
        pageDir[pid].byteSize = byteSize;
        pageDir[pid].clusterStart = pages[pid].clusterStart;
        pageDir[pid].clusterCount = static_cast<uint32_t>(pages[pid].clusterRefs.size());
        pageDir[pid].groupStart = grpRun;
        pageDir[pid].groupCount = static_cast<uint32_t>(pages[pid].groups.size());
        pageDir[pid].lodLevel = pages[pid].lodLevel;
        grpRun += pageDir[pid].groupCount;
        cursor += byteSize;
    }

    std::ofstream out(outPath, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + outPath);
    }

    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(flatClusterMeta.data()),
              static_cast<std::streamsize>(flatClusterMeta.size() * sizeof(ClusterMeta)));
    out.write(reinterpret_cast<const char*>(pageDir.data()),
              static_cast<std::streamsize>(pageDir.size() * sizeof(PageDirEntry)));
    out.write(reinterpret_cast<const char*>(groupDir.data()),
              static_cast<std::streamsize>(groupDir.size() * sizeof(GroupDirEntry)));
    if (!flatGroupDeps.empty()) {
        out.write(reinterpret_cast<const char*>(flatGroupDeps.data()),
                  static_cast<std::streamsize>(flatGroupDeps.size() * sizeof(uint32_t)));
    }
    uint64_t curPos = static_cast<uint64_t>(out.tellp());
    if (curPos < hdr.pageDataOffset) {
        std::vector<char> zeros(hdr.pageDataOffset - curPos, 0);
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    for (const auto& p : pages) {
        out.write(reinterpret_cast<const char*>(p.payloadWords.data()),
                  static_cast<std::streamsize>(p.payloadWords.size() * sizeof(uint32_t)));
    }
    out.close();

    double avgGDeps = static_cast<double>(flatGroupDeps.size()) / std::max(1u, totalGroups);
    double compactPct = 100.0 * static_cast<double>(totalCompactClusters) / std::max(1u, totalClusters);
    std::cout << "  Per-group DAG:   " << totalGroups << " groups, avg "
              << std::fixed << std::setprecision(2) << avgGDeps << " parent groups/group | "
              << compactPct << "% compact 8B/vert clusters (" << totalCompactClusters << "/" << totalClusters << ")\n";

    stats.totalDagClusters = totalClusters;
    stats.totalDagTris = totalDagTris;
    stats.totalPages = static_cast<uint32_t>(pages.size());
    stats.rootPageCount = 1;
    stats.maxLodLevel = maxLod;
    stats.fileBytes = cursor;
    return stats;
}

} // namespace vgm
