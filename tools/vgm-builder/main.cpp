#include "cluster_dag.hpp"
#include "lidar_world.hpp"
#include "mesh_gen.hpp"
#include "vgm_format.hpp"
#include "world_gen.hpp"

#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

static void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --preset <bigsur|solaris|citadel|reliquary|small>  Build world or sculpt asset\n"
              << "  --vmesh <path.vmesh>                               Load binary photogrammetry .vmesh\n"
              << "  --input <path.obj>                                 Load Wavefront OBJ mesh\n"
              << "  --res <N>                                          Override grid resolution\n"
              << "  --page-bytes <bytes>                               Max page size in bytes (default 32768)\n"
              << "  --merge-disconnected                               Allow spatial LOD collapsing for multi-component meshes (e.g. 3D foliage)\n"
              << "  --out <path.vgm>                                   Output .vgm file path\n";
}

int main(int argc, char** argv) {
    std::string preset = "citadel";
    std::string inputPath;
    std::string vmeshPath;
    std::string vmesh2Path;
    std::string outPath = "assets/basalt_citadel.vgm";
    uint32_t resOverride = 0;
    uint32_t pageBytes = vgm::DEFAULT_MAX_PAGE_BYTES;
    bool allowDisconnectedLod = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--preset") == 0 && i + 1 < argc) {
            preset = argv[++i];
        } else if (std::strcmp(argv[i], "--vmesh") == 0 && i + 1 < argc) {
            vmeshPath = argv[++i];
            preset.clear();
        } else if (std::strcmp(argv[i], "--vmesh2") == 0 && i + 1 < argc) {
            vmesh2Path = argv[++i];
            preset.clear();
        } else if (std::strcmp(argv[i], "--input") == 0 && i + 1 < argc) {
            inputPath = argv[++i];
            preset.clear();
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPath = argv[++i];
        } else if (std::strcmp(argv[i], "--res") == 0 && i + 1 < argc) {
            resOverride = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (std::strcmp(argv[i], "--page-bytes") == 0 && i + 1 < argc) {
            pageBytes = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (std::strcmp(argv[i], "--merge-disconnected") == 0) {
            allowDisconnectedLod = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return 0;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    vgm::SourceMesh mesh;
    uint32_t headerFlags = 0u;

    try {
        if (!vmesh2Path.empty()) {
            std::cout << "[vgm-builder] Loading UV/Laser Photogrammetry .vmesh2: " << vmesh2Path << "...\n";
            mesh = vgm::loadVmesh2(vmesh2Path);
            headerFlags = vgm::VGM_FLAG_PHOTOGRAMMETRY | (mesh.hasUvs ? vgm::VGM_FLAG_HAS_UVS : 0u);
        } else if (!vmeshPath.empty()) {
            std::cout << "[vgm-builder] Loading CC0 Photogrammetry .vmesh: " << vmeshPath << "...\n";
            mesh = vgm::loadVmesh(vmeshPath);
            headerFlags = vgm::VGM_FLAG_PHOTOGRAMMETRY;
        } else if (!inputPath.empty()) {
            std::cout << "[vgm-builder] Loading OBJ: " << inputPath << "...\n";
            mesh = vgm::loadObjMesh(inputPath);
        } else if (preset == "bigsur") {
            uint32_t N = resOverride ? resOverride : 2048u;
            std::cout << "[vgm-builder] Building 'Big Sur — Pacific Coast Highway' from 1m USGS LiDAR ("
                      << N << "x" << N << ", " << (2ull * N * N) << " tris)...\n";
            mesh = vgm::buildBigSurLidarWorld(
                "data_cache/big_sur/dem_2048.f32",
                "data_cache/big_sur/big_sur_track.bin",
                N,
                2400.0f
            );
            headerFlags = vgm::VGM_FLAG_BIG_SUR_WORLD;
        } else if (preset == "solaris") {
            uint32_t N = resOverride ? resOverride : 2048u;
            std::cout << "[vgm-builder] Generating 'Solaris Coast Grand Circuit' (" << N << "x" << N << ", "
                      << (2ull * N * N) << " tris)...\n";
            mesh = vgm::generateSolarisCircuit(N);
            headerFlags = vgm::VGM_FLAG_SOLARIS_WORLD;
        } else if (preset == "citadel") {
            uint32_t N = resOverride ? resOverride : 512u;
            std::cout << "[vgm-builder] Generating 'Basalt Citadel' (N=" << N << ", "
                      << (12ull * N * N) << " tris)...\n";
            mesh = vgm::generateBasaltCitadel(N);
        } else if (preset == "reliquary") {
            uint32_t U = resOverride ? resOverride : 1536u;
            uint32_t V = U / 2;
            std::cout << "[vgm-builder] Generating 'Obsidian Reliquary' (" << U << "x" << V << ", "
                      << (2ull * U * V) << " tris)...\n";
            mesh = vgm::generateObsidianReliquary(U, V);
        } else if (preset == "small") {
            uint32_t N = resOverride ? resOverride : 128u;
            std::cout << "[vgm-builder] Generating small test citadel (N=" << N << ")...\n";
            mesh = vgm::generateBasaltCitadel(N);
        } else {
            std::cerr << "Unknown preset: " << preset << "\n";
            printUsage(argv[0]);
            return 1;
        }

        auto tGen = std::chrono::steady_clock::now();
        double genSec = std::chrono::duration<double>(tGen - t0).count();
        std::cout << "  Source mesh ready: " << (mesh.indices.size() / 3) << " tris, "
                  << mesh.positions.size() << " verts (" << std::fixed << std::setprecision(2)
                  << genSec << " s)\n";

        vgm::DagBuildStats stats = vgm::buildAndWriteVgm(std::move(mesh), outPath, pageBytes, headerFlags, allowDisconnectedLod);

        auto tEnd = std::chrono::steady_clock::now();
        double totalSec = std::chrono::duration<double>(tEnd - t0).count();
        double mb = static_cast<double>(stats.fileBytes) / (1024.0 * 1024.0);
        double bytesPerSourceTri = static_cast<double>(stats.fileBytes) / std::max(1u, stats.sourceTris);

        std::cout << "[vgm-builder] Done in " << std::fixed << std::setprecision(2) << totalSec << " s!\n"
                  << "  Source tris:     " << stats.sourceTris << "\n"
                  << "  DAG clusters:    " << stats.totalDagClusters << " across "
                  << (stats.maxLodLevel + 1) << " LOD levels\n"
                  << "  DAG total tris:  " << stats.totalDagTris << "\n"
                  << "  Streaming pages: " << stats.totalPages
                  << " (root pinned: " << stats.rootPageCount << ")\n"
                  << "  File size:       " << mb << " MB (" << bytesPerSourceTri << " B/source tri incl. full LOD DAG)\n";
    } catch (const std::exception& e) {
        std::cerr << "[vgm-builder] ERROR: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
