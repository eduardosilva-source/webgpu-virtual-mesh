#pragma once

#include "mesh_gen.hpp"
#include "vgm_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vgm {

namespace solaris {

constexpr float WORLD_HALF = 700.0f;       // 1,400 m x 1,400 m eroded alpine-coastal island
constexpr float ROAD_HALF_WIDTH = 7.4f;    // 14.8 m wide grand-touring circuit highway
constexpr float CURB_OUTER_DIST = 8.5f;    // 3D beveled apex racing curbs
constexpr float PARAPET_OUTER_DIST = 9.8f; // 3D carved stone cliffside retaining parapet
constexpr float BLEND_OUTER_DIST = 34.0f;  // Wide natural hillside embankment blend (zero trenches!)
constexpr uint32_t TRACK_SAMPLES = 2048u;

struct TrackSample {
    float x, y, z;
    float tx, ty, tz;
    float rx, rz;
    float s;
    float turnRight;
    float bankSlope;
};

inline void evalTrackRaw(double t, double& x, double& y, double& z) {
    double r = 392.0
             + 92.0 * std::cos(2.0 * t - 0.30)
             + 70.0 * std::sin(3.0 * t + 0.50)
             - 46.0 * std::cos(4.0 * t - 0.15)
             + 30.0 * std::sin(5.0 * t + 0.70);
    x = r * std::cos(t) + 14.0 * std::sin(2.0 * t);
    z = r * std::sin(t) - 14.0 * std::cos(3.0 * t);
    y = 36.5
      - 24.5 * std::cos(t - 0.25)
      + 5.5 * std::sin(2.0 * t - 0.50)
      + 2.2 * std::cos(3.0 * t + 0.35);
}

inline std::vector<TrackSample> buildTrackTable() {
    constexpr double TWO_PI = 6.28318530717958647692;
    std::vector<TrackSample> samples(TRACK_SAMPLES);

    for (uint32_t i = 0; i < TRACK_SAMPLES; ++i) {
        double t = TWO_PI * static_cast<double>(i) / static_cast<double>(TRACK_SAMPLES);
        double x, y, z;
        evalTrackRaw(t, x, y, z);
        samples[i].x = static_cast<float>(x);
        samples[i].y = static_cast<float>(y);
        samples[i].z = static_cast<float>(z);
    }

    double cumS = 0.0;
    for (uint32_t i = 0; i < TRACK_SAMPLES; ++i) {
        uint32_t prev = (i + TRACK_SAMPLES - 1u) % TRACK_SAMPLES;
        uint32_t next = (i + 1u) % TRACK_SAMPLES;
        if (i > 0) {
            double dx = samples[i].x - samples[prev].x;
            double dy = samples[i].y - samples[prev].y;
            double dz = samples[i].z - samples[prev].z;
            cumS += std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        samples[i].s = static_cast<float>(cumS);

        double dx = samples[next].x - samples[prev].x;
        double dy = samples[next].y - samples[prev].y;
        double dz = samples[next].z - samples[prev].z;
        double len3 = std::sqrt(dx * dx + dy * dy + dz * dz);
        double len2 = std::sqrt(dx * dx + dz * dz);
        samples[i].tx = static_cast<float>(dx / std::max(len3, 1e-9));
        samples[i].ty = static_cast<float>(dy / std::max(len3, 1e-9));
        samples[i].tz = static_cast<float>(dz / std::max(len3, 1e-9));

        double hx = dx / std::max(len2, 1e-9);
        double hz = dz / std::max(len2, 1e-9);
        samples[i].rx = static_cast<float>(-hz);
        samples[i].rz = static_cast<float>(hx);
    }

    std::vector<float> rawTurn(TRACK_SAMPLES, 0.0f);
    for (uint32_t i = 0; i < TRACK_SAMPLES; ++i) {
        uint32_t prev = (i + TRACK_SAMPLES - 4u) % TRACK_SAMPLES;
        uint32_t next = (i + 4u) % TRACK_SAMPLES;
        float hPrevX = samples[prev].rz, hPrevZ = -samples[prev].rx;
        float hNextX = samples[next].rz, hNextZ = -samples[next].rx;
        float dtx = hNextX - hPrevX;
        float dtz = hNextZ - hPrevZ;
        float ds = std::hypot(samples[next].x - samples[prev].x, samples[next].z - samples[prev].z);
        rawTurn[i] = (dtx * samples[i].rx + dtz * samples[i].rz) / std::max(ds, 1e-4f);
    }

    for (uint32_t i = 0; i < TRACK_SAMPLES; ++i) {
        float sum = 0.0f;
        for (int k = -8; k <= 8; ++k) {
            uint32_t idx = (i + TRACK_SAMPLES + static_cast<uint32_t>(k)) % TRACK_SAMPLES;
            sum += rawTurn[idx];
        }
        float avgTurn = sum / 17.0f;
        samples[i].turnRight = avgTurn;
        samples[i].bankSlope = std::clamp(-avgTurn * 8.5f, -0.095f, 0.095f);
    }

    return samples;
}

struct TrackGrid {
    static constexpr int GRID_N = 128;
    std::vector<TrackSample> samples;
    std::vector<std::vector<uint16_t>> cells;
    float cellSize;

    void build(std::vector<TrackSample>&& s) {
        samples = std::move(s);
        cells.resize(GRID_N * GRID_N);
        cellSize = (2.0f * WORLD_HALF) / static_cast<float>(GRID_N);
        const int padCells = 6; // covers > 65m radius cleanly

        for (uint32_t i = 0; i < samples.size(); ++i) {
            int cx = std::clamp(static_cast<int>((samples[i].x + WORLD_HALF) / cellSize), 0, GRID_N - 1);
            int cz = std::clamp(static_cast<int>((samples[i].z + WORLD_HALF) / cellSize), 0, GRID_N - 1);
            for (int dz = -padCells; dz <= padCells; ++dz) {
                int gz = cz + dz;
                if (gz < 0 || gz >= GRID_N) continue;
                for (int dx = -padCells; dx <= padCells; ++dx) {
                    int gx = cx + dx;
                    if (gx < 0 || gx >= GRID_N) continue;
                    cells[gz * GRID_N + gx].push_back(static_cast<uint16_t>(i));
                }
            }
        }
    }

    struct QueryResult {
        bool nearTrack = false;
        float absDist = 1e6f;
        float signedOff = 0.0f;
        float roadCenterY = 0.0f;
        float bankSlope = 0.0f;
        float turnRight = 0.0f;
        float arcS = 0.0f;
    };

    inline QueryResult query(float x, float z) const {
        QueryResult res;
        int gx = std::clamp(static_cast<int>((x + WORLD_HALF) / cellSize), 0, GRID_N - 1);
        int gz = std::clamp(static_cast<int>((z + WORLD_HALF) / cellSize), 0, GRID_N - 1);
        const auto& bucket = cells[gz * GRID_N + gx];
        if (bucket.empty()) return res;

        float bestD2 = 1e18f;
        uint32_t bestIdx = 0;
        for (uint16_t idx : bucket) {
            const auto& sp = samples[idx];
            float dx = x - sp.x;
            float dz = z - sp.z;
            float d2 = dx * dx + dz * dz;
            if (d2 < bestD2) {
                bestD2 = d2;
                bestIdx = idx;
            }
        }
        if (bestD2 > 68.0f * 68.0f) return res;

        const uint32_t n = static_cast<uint32_t>(samples.size());
        uint32_t segStarts[2] = { (bestIdx + n - 1u) % n, bestIdx };
        float minD2 = 1e18f;
        uint32_t bestA = bestIdx;
        float bestT = 0.0f;

        for (int k = 0; k < 2; ++k) {
            uint32_t ia = segStarts[k];
            uint32_t ib = (ia + 1u) % n;
            const auto& a = samples[ia];
            const auto& b = samples[ib];
            float vx = b.x - a.x;
            float vz = b.z - a.z;
            float len2 = vx * vx + vz * vz;
            float u = (len2 > 1e-8f) ? std::clamp(((x - a.x) * vx + (z - a.z) * vz) / len2, 0.0f, 1.0f) : 0.0f;
            float px = a.x + vx * u;
            float pz = a.z + vz * u;
            float d2 = (x - px) * (x - px) + (z - pz) * (z - pz);
            if (d2 < minD2) {
                minD2 = d2;
                bestA = ia;
                bestT = u;
            }
        }

        uint32_t bestB = (bestA + 1u) % n;
        const auto& a = samples[bestA];
        const auto& b = samples[bestB];
        float cx = a.x + (b.x - a.x) * bestT;
        float cy = a.y + (b.y - a.y) * bestT;
        float cz = a.z + (b.z - a.z) * bestT;
        float rx = a.rx + (b.rx - a.rx) * bestT;
        float rz = a.rz + (b.rz - a.rz) * bestT;
        float rLen = std::hypot(rx, rz);
        if (rLen > 1e-6f) { rx /= rLen; rz /= rLen; }

        res.nearTrack = true;
        res.absDist = std::sqrt(minD2);
        res.signedOff = (x - cx) * rx + (z - cz) * rz;
        res.roadCenterY = cy;
        res.bankSlope = a.bankSlope + (b.bankSlope - a.bankSlope) * bestT;
        res.turnRight = a.turnRight + (b.turnRight - a.turnRight) * bestT;
        res.arcS = a.s + (b.s - a.s) * bestT;
        return res;
    }
};

inline float gaussian2D(float x, float z, float cx, float cz, float rx, float rz) {
    float dx = (x - cx) / rx;
    float dz = (z - cz) / rz;
    return std::exp(-0.5f * (dx * dx + dz * dz));
}

// Self-contained C++ Particle-Based Hydraulic + Thermal Erosion Solver!
// Carves authentic branching dendritic canyons, knife-edge alpine arêtes, and natural talus scree fans.
inline void runHydraulicAndThermalErosion(
    std::vector<float>& H,
    std::vector<float>& erosionMap,
    uint32_t M,
    uint32_t numDroplets = 320000u
) {
    erosionMap.assign(static_cast<size_t>(M) * M, 0.0f);

    // Precompute circular erosion brush (radius 3 cells)
    constexpr int R = 3;
    std::vector<int> bDx, bDz;
    std::vector<float> bW;
    float wSum = 0.0f;
    for (int dz = -R; dz <= R; ++dz) {
        for (int dx = -R; dx <= R; ++dx) {
            float d = std::hypot(static_cast<float>(dx), static_cast<float>(dz));
            if (d <= static_cast<float>(R)) {
                float w = std::max(0.0f, 1.0f - d / static_cast<float>(R + 0.5f));
                bDx.push_back(dx);
                bDz.push_back(dz);
                bW.push_back(w);
                wSum += w;
            }
        }
    }
    for (float& w : bW) w /= wSum;

    // Fast deterministic xorshift32 RNG
    uint32_t rng = 0x51A7C0DEu;
    auto rand01 = [&rng]() -> float {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return static_cast<float>(rng & 0x00FFFFFFu) / 16777216.0f;
    };

    const float inertia = 0.08f;
    const float sedimentCapacityFactor = 4.5f;
    const float minSedimentCapacity = 0.015f;
    const float erodeSpeed = 0.34f;
    const float depositSpeed = 0.28f;
    const float evaporateSpeed = 0.018f;
    const float gravity = 4.0f;
    const int maxSteps = 44;

    for (uint32_t drop = 0; drop < numDroplets; ++drop) {
        float px = 4.0f + rand01() * static_cast<float>(M - 9);
        float pz = 4.0f + rand01() * static_cast<float>(M - 9);
        float dirX = 0.0f, dirZ = 0.0f;
        float speed = 1.0f;
        float water = 1.0f;
        float sediment = 0.0f;

        for (int step = 0; step < maxSteps; ++step) {
            int ix = static_cast<int>(px);
            int iz = static_cast<int>(pz);
            if (ix < R + 1 || ix >= static_cast<int>(M) - R - 2 ||
                iz < R + 1 || iz >= static_cast<int>(M) - R - 2) {
                break;
            }
            float fx = px - static_cast<float>(ix);
            float fz = pz - static_cast<float>(iz);

            size_t i00 = static_cast<size_t>(iz) * M + ix;
            float h00 = H[i00];
            float h10 = H[i00 + 1];
            float h01 = H[i00 + M];
            float h11 = H[i00 + M + 1];

            // Stop droplets once they reach ocean sea level
            float height = (h00 * (1 - fx) + h10 * fx) * (1 - fz) + (h01 * (1 - fx) + h11 * fx) * fz;
            if (height < 0.2f) break;

            float gradX = (h10 - h00) * (1 - fz) + (h11 - h01) * fz;
            float gradZ = (h01 - h00) * (1 - fx) + (h11 - h10) * fx;

            dirX = dirX * inertia - gradX * (1.0f - inertia);
            dirZ = dirZ * inertia - gradZ * (1.0f - inertia);
            float len = std::hypot(dirX, dirZ);
            if (len < 1e-6f) break;
            dirX /= len;
            dirZ /= len;

            px += dirX;
            pz += dirZ;

            int nix = static_cast<int>(px);
            int niz = static_cast<int>(pz);
            if (nix < 1 || nix >= static_cast<int>(M) - 2 || niz < 1 || niz >= static_cast<int>(M) - 2) break;
            float nfx = px - static_cast<float>(nix);
            float nfz = pz - static_cast<float>(niz);
            size_t ni00 = static_cast<size_t>(niz) * M + nix;
            float newH = (H[ni00] * (1 - nfx) + H[ni00 + 1] * nfx) * (1 - nfz) +
                         (H[ni00 + M] * (1 - nfx) + H[ni00 + M + 1] * nfx) * nfz;

            float deltaH = newH - height;
            float cap = std::max(-deltaH * speed * water * sedimentCapacityFactor, minSedimentCapacity);

            if (sediment > cap || deltaH > 0.0f) {
                float deposit = (deltaH > 0.0f)
                    ? std::min(deltaH, sediment)
                    : (sediment - cap) * depositSpeed;
                sediment -= deposit;
                H[i00]         += deposit * (1 - fx) * (1 - fz);
                H[i00 + 1]     += deposit * fx       * (1 - fz);
                H[i00 + M]     += deposit * (1 - fx) * fz;
                H[i00 + M + 1] += deposit * fx       * fz;
            } else {
                float erode = std::min((cap - sediment) * erodeSpeed, -deltaH);
                erode = std::min(erode, 2.5f);
                for (size_t k = 0; k < bW.size(); ++k) {
                    size_t idx = static_cast<size_t>(iz + bDz[k]) * M + (ix + bDx[k]);
                    float delta = erode * bW[k];
                    H[idx] -= delta;
                    erosionMap[idx] += delta;
                }
                sediment += erode;
            }

            speed = std::sqrt(std::max(0.01f, speed * speed + std::max(0.0f, -deltaH) * gravity));
            water *= (1.0f - evaporateSpeed);
            if (water < 0.02f) break;
        }
    }

    // 4 passes of Thermal Talus Erosion (keeps sheer cliffs crisp while softening over-steep spikes into scree!)
    std::vector<float> tmp(H.size());
    const float cellM = (2.0f * WORLD_HALF) / static_cast<float>(M - 1);
    const float talus = cellM * 1.15f; // ~49 deg rocky alpine repose angle
    for (int pass = 0; pass < 4; ++pass) {
        tmp = H;
        #pragma omp parallel for schedule(static)
        for (uint32_t z = 1; z < M - 1; ++z) {
            for (uint32_t x = 1; x < M - 1; ++x) {
                size_t i = static_cast<size_t>(z) * M + x;
                float hc = H[i];
                if (hc < 1.0f) continue;
                float dMax = 0.0f;
                float diffSum = 0.0f;
                const size_t nIdx[4] = {i - 1, i + 1, i - M, i + M};
                for (int k = 0; k < 4; ++k) {
                    float d = hc - H[nIdx[k]];
                    if (d > talus) {
                        dMax = std::max(dMax, d);
                        diffSum += (d - talus);
                    }
                }
                if (diffSum > 0.0f) {
                    tmp[i] -= 0.22f * (dMax - talus);
                }
            }
        }
        H.swap(tmp);
    }
}

inline void evalBaseIslandTectonic(float x, float z, float& outY) {
    const float r = std::hypot(x, z);
    const float ang = std::atan2(z, x);

    float wx = noise::fbm3(x * 0.0026f + 4.1f, 0.3f, z * 0.0026f - 2.3f, 3) * 58.0f;
    float wz = noise::fbm3(x * 0.0026f - 1.9f, 2.7f, z * 0.0026f + 5.6f, 3) * 58.0f;
    float xw = x + wx;
    float zw = z + wz;

    float coastR = 575.0f
                 + 52.0f * std::cos(2.0f * ang - 0.30f)
                 + 36.0f * std::sin(3.0f * ang + 0.55f)
                 - 24.0f * std::cos(4.0f * ang - 0.10f);
    float islandMask = 1.0f - noise::smoothstep(coastR - 85.0f, coastR + 65.0f, r);
    float borderFade = 1.0f - noise::smoothstep(WORLD_HALF - 75.0f, WORLD_HALF - 10.0f,
                                                std::max(std::abs(x), std::abs(z)));
    islandMask *= borderFade;

    float ridgeMacro = noise::ridged3(xw * 0.0036f + 1.2f, 0.5f, zw * 0.0036f - 0.7f, 6, 2.08f, 0.52f);
    float fbmHills   = noise::fbm3(x * 0.0052f, 0.0f, z * 0.0052f, 4);

    // Towering alpine massifs positioned cleanly INSIDE the circuit core (r < 245m) so the coastal-alpine
    // highway loops panoramically around their flanks with ZERO deep vertical sawtooth cuts!
    float mtSolaris = gaussian2D(x, z, -55.0f,  -55.0f, 140.0f, 135.0f);
    float mtNorthPk = gaussian2D(x, z,  40.0f, -155.0f,  95.0f,  90.0f);
    float redButte  = gaussian2D(x, z, -95.0f,  110.0f,  95.0f,  90.0f);
    float lagoon    = gaussian2D(x, z, 155.0f,   55.0f, 105.0f,  92.0f);

    // Dramatic coastal sea stacks cleanly offshore (r > 590m!)
    float seaStacks = (
        gaussian2D(x, z,  605.0f,  130.0f, 22.0f, 20.0f) * 38.0f +
        gaussian2D(x, z,  575.0f, -195.0f, 26.0f, 22.0f) * 44.0f +
        gaussian2D(x, z,  295.0f,  550.0f, 24.0f, 24.0f) * 34.0f +
        gaussian2D(x, z, -465.0f,  485.0f, 28.0f, 26.0f) * 42.0f
    ) * borderFade;

    // Gentle sunlit foothill apron matching the circuit elevation band (~15..68m)
    float foothillBase = 16.0f + 22.0f * (0.5f + 0.5f * fbmHills) + 18.0f * ridgeMacro;
    // Sharp pyramidal alpine peaks (NO hard flat top clamping!)
    float peaks = mtSolaris * (115.0f + 120.0f * ridgeMacro)
                + mtNorthPk * ( 82.0f +  85.0f * ridgeMacro)
                + redButte  * ( 68.0f +  65.0f * noise::terrace(std::clamp(ridgeMacro, 0.0f, 1.0f), 7.0f, 0.16f));

    float h = -14.0f + islandMask * (foothillBase + peaks) - lagoon * 38.0f * islandMask + seaStacks;
    outY = std::max(h, -15.0f);
}

} // namespace solaris

// Self-Contained C++ Hydraulic + Thermal Eroded Open World (2048x2048 = 8,388,608 tris!)
inline SourceMesh generateSolarisCircuit(uint32_t N = 2048) {
    using namespace solaris;

    // 1. Generate 768x768 tectonic base & run 320,000-droplet C++ Hydraulic + Thermal Erosion!
    const uint32_t E = 768u;
    std::vector<float> eHeight(static_cast<size_t>(E) * E);
    std::vector<float> eErode;
    const float eStep = (2.0f * WORLD_HALF) / static_cast<float>(E - 1u);

    #pragma omp parallel for schedule(static)
    for (uint32_t ez = 0; ez < E; ++ez) {
        float z = -WORLD_HALF + static_cast<float>(ez) * eStep;
        for (uint32_t ex = 0; ex < E; ++ex) {
            float x = -WORLD_HALF + static_cast<float>(ex) * eStep;
            evalBaseIslandTectonic(x, z, eHeight[static_cast<size_t>(ez) * E + ex]);
        }
    }

    runHydraulicAndThermalErosion(eHeight, eErode, E, 320000u);

    auto sampleEroded = [&](const std::vector<float>& grid, float x, float z) -> float {
        float fx = std::clamp((x + WORLD_HALF) / eStep, 0.0f, static_cast<float>(E - 1u));
        float fz = std::clamp((z + WORLD_HALF) / eStep, 0.0f, static_cast<float>(E - 1u));
        uint32_t x0 = static_cast<uint32_t>(fx), z0 = static_cast<uint32_t>(fz);
        uint32_t x1 = std::min(x0 + 1u, E - 1u), z1 = std::min(z0 + 1u, E - 1u);
        float tx = fx - static_cast<float>(x0), tz = fz - static_cast<float>(z0);
        float a = grid[static_cast<size_t>(z0) * E + x0];
        float b = grid[static_cast<size_t>(z0) * E + x1];
        float c = grid[static_cast<size_t>(z1) * E + x0];
        float d = grid[static_cast<size_t>(z1) * E + x1];
        return (a * (1.0f - tx) + b * tx) * (1.0f - tz) + (c * (1.0f - tx) + d * tx) * tz;
    };

    SourceMesh mesh;
    const uint32_t VSide = N + 1u;
    const size_t nv = static_cast<size_t>(VSide) * VSide;
    const size_t nt = static_cast<size_t>(2u) * N * N;
    mesh.positions.resize(nv);
    mesh.cavity.resize(nv);
    mesh.indices.resize(nt * 3u);

    TrackGrid trackGrid;
    trackGrid.build(buildTrackTable());

    const float step = (2.0f * WORLD_HALF) / static_cast<float>(N);

    #pragma omp parallel for schedule(static)
    for (uint32_t iz = 0; iz <= N; ++iz) {
        const float z = -WORLD_HALF + static_cast<float>(iz) * step;
        for (uint32_t ix = 0; ix <= N; ++ix) {
            const float x = -WORLD_HALF + static_cast<float>(ix) * step;
            const size_t idx = static_cast<size_t>(iz) * VSide + ix;

            float natY = sampleEroded(eHeight, x, z);
            float erodAmt = sampleEroded(eErode, x, z);

            // Fine rocky micro-detail layered cleanly onto hydraulically eroded alpine ridges
            float aboveWater = noise::smoothstep(-1.0f, 10.0f, natY);
            float micro = (noise::fbm3(x * 0.048f, 0.2f, z * 0.048f, 3) * 1.15f +
                           noise::perlin3(x * 0.16f, 0.0f, z * 0.16f) * 0.35f) * aboveWater;
            natY += micro;

            // Eroded river gullies get rich darker crevice AO; untouched sharp arêtes stay bright!
            float macroAo = std::clamp(0.68f - erodAmt * 0.085f + noise::smoothstep(65.0f, 185.0f, natY) * 0.16f, 0.14f, 0.96f);

            float finalY = natY;
            float finalAo = macroAo;

            auto q = trackGrid.query(x, z);
            if (q.nearTrack && q.absDist < BLEND_OUTER_DIST + 18.0f) {
                const float d = q.absDist;
                const float clampedOff = std::clamp(q.signedOff, -(ROAD_HALF_WIDTH + 1.8f), ROAD_HALF_WIDTH + 1.8f);
                const float bankedRoadY = q.roadCenterY + q.bankSlope * clampedOff;

                if (d <= ROAD_HALF_WIDTH) {
                    float u = d / ROAD_HALF_WIDTH;
                    finalY = bankedRoadY + 0.055f * (1.0f - u * u);
                    finalAo = 0.74f - 0.05f * u * u;
                } else if (d <= CURB_OUTER_DIST) {
                    float tCurb = (d - ROAD_HALF_WIDTH) / (CURB_OUTER_DIST - ROAD_HALF_WIDTH);
                    float cornerAmt = noise::smoothstep(0.0022f, 0.0052f, std::abs(q.turnRight));
                    float bevel = std::sin(std::clamp(tCurb, 0.0f, 1.0f) * 3.14159265f);
                    finalY = bankedRoadY + cornerAmt * 0.15f * bevel;
                    finalAo = 0.80f + 0.08f * cornerAmt * bevel;
                } else if (d <= PARAPET_OUTER_DIST) {
                    float dropOff = noise::smoothstep(3.0f, 9.0f, bankedRoadY - natY);
                    float tWall = (d - CURB_OUTER_DIST) / (PARAPET_OUTER_DIST - CURB_OUTER_DIST);
                    float wallProf = noise::smoothstep(0.0f, 0.25f, tWall) * (1.0f - noise::smoothstep(0.75f, 1.0f, tWall));
                    finalY = (natY > bankedRoadY + 1.0f)
                           ? noise::lerp(bankedRoadY, natY, tWall * 0.10f)
                           : (bankedRoadY + dropOff * wallProf * 0.85f);
                    finalAo = noise::lerp(0.66f, 0.86f, dropOff * wallProf);
                } else {
                    // Wide, natural 24..42m hillside shoulder blend (eliminates ALL steep trench artifacts!)
                    float dyAbs = std::abs(natY - bankedRoadY);
                    float dynBlend = std::clamp(BLEND_OUTER_DIST + dyAbs * 0.45f, BLEND_OUTER_DIST, 52.0f);
                    float tBlend = std::clamp((d - PARAPET_OUTER_DIST) / (dynBlend - PARAPET_OUTER_DIST), 0.0f, 1.0f);
                    float smoothT = tBlend * tBlend * (3.0f - 2.0f * tBlend);
                    finalY = noise::lerp(bankedRoadY, natY, smoothT);
                    finalAo = noise::lerp(0.60f, macroAo, smoothT);
                }
            }

            mesh.positions[idx] = {x, finalY, z};
            mesh.cavity[idx] = std::clamp(finalAo, 0.08f, 0.98f);
        }
    }

    #pragma omp parallel for schedule(static)
    for (uint32_t iz = 0; iz < N; ++iz) {
        const size_t rowBase = static_cast<size_t>(iz) * N;
        for (uint32_t ix = 0; ix < N; ++ix) {
            uint32_t i00 = iz * VSide + ix;
            uint32_t i10 = i00 + 1u;
            uint32_t i01 = i00 + VSide;
            uint32_t i11 = i01 + 1u;
            const size_t triOut = (rowBase + ix) * 6u;
            if (((ix + iz) & 1u) == 0u) {
                mesh.indices[triOut + 0] = i00;
                mesh.indices[triOut + 1] = i01;
                mesh.indices[triOut + 2] = i11;
                mesh.indices[triOut + 3] = i00;
                mesh.indices[triOut + 4] = i11;
                mesh.indices[triOut + 5] = i10;
            } else {
                mesh.indices[triOut + 0] = i00;
                mesh.indices[triOut + 1] = i01;
                mesh.indices[triOut + 2] = i10;
                mesh.indices[triOut + 3] = i10;
                mesh.indices[triOut + 4] = i01;
                mesh.indices[triOut + 5] = i11;
            }
        }
    }

    computeNormalsAndCavity(mesh);
    return mesh;
}

} // namespace vgm
