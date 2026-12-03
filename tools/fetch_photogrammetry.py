#!/usr/bin/env python3
"""
Download real CC0 multi-million-triangle coastal photogrammetry scans from Poly Haven
(coastal_cliff_01, coast_rocks_01, boulder_01), extract exact geometry + normals + baked
photogrammetry AO from their 2K ARM maps, and save fast binary `.vmesh` inputs for `vgm-builder`
plus web-ready 1K/2K albedo textures in `assets/`.

All Poly Haven models & textures are CC0 1.0 Universal (Public Domain).
"""

import json
import math
import os
import struct
import urllib.request
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE_DIR = os.path.join(ROOT, "data_cache", "photogrammetry")
ASSETS_DIR = os.path.join(ROOT, "assets")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

HEADERS = {"User-Agent": "webgpu-virtual-mesh/1.0"}

# Curated CC0 coastal photogrammetry formations ideal for Big Sur headlands, coves & cliff overhangs!
POLYHAVEN_ASSETS = [
    ("coastal_cliff_01", "ph_coastal_cliff"),
    ("coast_rocks_01",   "ph_coast_rocks"),
    ("boulder_01",       "ph_boulder"),
]

COMP_FMT = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
TYPE_CNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def fetch_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def read_accessor(gltf, bin_data, acc_idx):
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_char, comp_sz = COMP_FMT[acc["componentType"]]
    n_comp = TYPE_CNT[acc["type"]]
    count = acc["count"]
    base_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", comp_sz * n_comp)
    elem_sz = comp_sz * n_comp
    if stride == elem_sz:
        return struct.unpack_from(f"<{count * n_comp}{comp_char}", bin_data, base_off)
    out = []
    for i in range(count):
        out.extend(struct.unpack_from(f"<{n_comp}{comp_char}", bin_data, base_off + i * stride))
    return out


def mat4_mul_pt(m, x, y, z):
    # Column-major 4x4
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def mat4_mul_dir(m, x, y, z):
    nx = m[0] * x + m[4] * y + m[8] * z
    ny = m[1] * x + m[5] * y + m[9] * z
    nz = m[2] * x + m[6] * y + m[10] * z
    l = math.hypot(nx, ny, nz) or 1.0
    return (nx / l, ny / l, nz / l)


def node_matrix(node):
    if "matrix" in node:
        return node["matrix"]
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    qx, qy, qz, qw = r
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        (1 - 2 * (yy + zz)) * s[0], (2 * (xy + wz)) * s[0], (2 * (xz - wy)) * s[0], 0.0,
        (2 * (xy - wz)) * s[1], (1 - 2 * (xx + zz)) * s[1], (2 * (yz + wx)) * s[1], 0.0,
        (2 * (xz + wy)) * s[2], (2 * (yz - wx)) * s[2], (1 - 2 * (xx + yy)) * s[2], 0.0,
        t[0], t[1], t[2], 1.0,
    ]


def mat4_mul(a, b):
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
    return out


def process_asset(ph_id: str, out_name: str):
    vmesh_path = os.path.join(CACHE_DIR, f"{out_name}.vmesh")
    diff_out = os.path.join(ASSETS_DIR, f"{out_name}_diff.jpg")

    if os.path.exists(vmesh_path) and os.path.exists(diff_out):
        print(f"[photo] Using cached {out_name}: {vmesh_path}")
        return

    print(f"[photo] Fetching CC0 Poly Haven photogrammetry '{ph_id}'...")
    files_meta = json.loads(fetch_bytes(f"https://api.polyhaven.com/files/{ph_id}").decode("utf-8"))
    g2k = files_meta["gltf"]["2k"]["gltf"]
    gltf_url = g2k["url"]
    inc = g2k.get("include", {})

    gltf_data = json.loads(fetch_bytes(gltf_url).decode("utf-8"))

    # Download binary geometry buffer (.bin) + 2K diffuse + 2K ARM (Ambient Occlusion in R channel!)
    bin_url = None
    diff_url = None
    arm_url = None
    for k, v in inc.items():
        kl = k.lower()
        if kl.endswith(".bin"):
            bin_url = v["url"]
        elif "diff" in kl and kl.endswith((".jpg", ".png")):
            diff_url = v["url"]
        elif "arm" in kl and kl.endswith((".jpg", ".png")):
            arm_url = v["url"]

    bin_path = os.path.join(CACHE_DIR, f"{ph_id}.bin")
    if not os.path.exists(bin_path):
        print(f"  Downloading geometry buffer ({bin_url.split('/')[-1]})...")
        with open(bin_path, "wb") as f:
            f.write(fetch_bytes(bin_url, timeout=120))
    with open(bin_path, "rb") as f:
        bin_data = f.read()

    # Save crisp 1024x1024 web-optimized diffuse texture to assets/
    if diff_url:
        diff_cache = os.path.join(CACHE_DIR, f"{ph_id}_diff.jpg")
        if not os.path.exists(diff_cache):
            with open(diff_cache, "wb") as f:
                f.write(fetch_bytes(diff_url, timeout=60))
        dimg = Image.open(diff_cache).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
        dimg.save(diff_out, quality=88, optimize=True)
        print(f"  Saved diffuse texture: {diff_out} ({os.path.getsize(diff_out)/1024:.0f} KB)")

    # Load ARM texture so we can bake true photogrammetry Ambient Occlusion (R channel) into vertex cavity!
    arm_pixels = None
    arm_w = arm_h = 0
    if arm_url:
        arm_cache = os.path.join(CACHE_DIR, f"{ph_id}_arm.jpg")
        if not os.path.exists(arm_cache):
            with open(arm_cache, "wb") as f:
                f.write(fetch_bytes(arm_url, timeout=60))
        aimg = Image.open(arm_cache).convert("RGB")
        arm_w, arm_h = aimg.size
        arm_pixels = aimg.tobytes()

    # Traverse glTF scene graph and extract highest-detail mesh primitives (LOD 0!)
    nodes = gltf_data.get("nodes", [])
    meshes = gltf_data.get("meshes", [])
    ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    all_pos = []
    all_norm = []
    all_cav = []
    all_idx = []

    def walk(node_idx, parent_m):
        node = nodes[node_idx]
        m = mat4_mul(parent_m, node_matrix(node))
        name_l = node.get("name", "").lower()
        # Skip low-res LOD helper nodes if present; keep primary/LOD0 photogrammetry mesh
        if "lod1" in name_l or "lod2" in name_l or "lod3" in name_l:
            return
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            for prim in mesh.get("primitives", []):
                attrs = prim["attributes"]
                if "POSITION" not in attrs:
                    continue
                pos_raw = read_accessor(gltf_data, bin_data, attrs["POSITION"])
                nv = len(pos_raw) // 3
                norm_raw = read_accessor(gltf_data, bin_data, attrs["NORMAL"]) if "NORMAL" in attrs else None
                uv_raw = read_accessor(gltf_data, bin_data, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None
                idx_raw = read_accessor(gltf_data, bin_data, prim["indices"]) if "indices" in prim else list(range(nv))

                v_base = len(all_pos) // 3
                for i in range(nv):
                    px, py, pz = mat4_mul_pt(m, pos_raw[3 * i], pos_raw[3 * i + 1], pos_raw[3 * i + 2])
                    all_pos.extend((px, py, pz))
                    if norm_raw:
                        nx, ny, nz = mat4_mul_dir(m, norm_raw[3 * i], norm_raw[3 * i + 1], norm_raw[3 * i + 2])
                    else:
                        nx, ny, nz = (0.0, 1.0, 0.0)
                    all_norm.extend((nx, ny, nz))

                    ao = 0.65
                    if uv_raw and arm_pixels:
                        u = uv_raw[2 * i] % 1.0
                        v = uv_raw[2 * i + 1] % 1.0
                        ix = min(arm_w - 1, max(0, int(u * arm_w)))
                        iy = min(arm_h - 1, max(0, int(v * arm_h)))
                        ao = arm_pixels[(iy * arm_w + ix) * 3] / 255.0
                    all_cav.append(ao)

                for idx in idx_raw:
                    all_idx.append(v_base + idx)

        for ch in node.get("children", []):
            walk(ch, m)

    scene_idx = gltf_data.get("scene", 0)
    for root_n in gltf_data["scenes"][scene_idx].get("nodes", []):
        walk(root_n, ident)

    nv_tot = len(all_pos) // 3
    nt_tot = len(all_idx) // 3
    min_x = min(all_pos[0::3]); max_x = max(all_pos[0::3])
    min_y = min(all_pos[1::3]); max_y = max(all_pos[1::3])
    min_z = min(all_pos[2::3]); max_z = max(all_pos[2::3])
    cx = 0.5 * (min_x + max_x)
    cz = 0.5 * (min_z + max_z)
    # Center horizontally around (0, 0) and put base cleanly at y = 0!
    for i in range(nv_tot):
        all_pos[3 * i + 0] -= cx
        all_pos[3 * i + 1] -= min_y
        all_pos[3 * i + 2] -= cz

    ext_x, ext_y, ext_z = max_x - min_x, max_y - min_y, max_z - min_z
    print(f"  Extracted '{ph_id}': {nt_tot:,} tris, {nv_tot:,} verts, extents=({ext_x:.2f}m x {ext_y:.2f}m x {ext_z:.2f}m)")

    # Write compact binary `.vmesh` (magic 'VMSH', nv, nt, positions, normals, cavity, indices)
    with open(vmesh_path, "wb") as f:
        f.write(b"VMSH")
        f.write(struct.pack("<II", nv_tot, nt_tot))
        f.write(struct.pack(f"<{nv_tot * 3}f", *all_pos))
        f.write(struct.pack(f"<{nv_tot * 3}f", *all_norm))
        f.write(struct.pack(f"<{nv_tot}f", *all_cav))
        f.write(struct.pack(f"<{nt_tot * 3}I", *all_idx))
    print(f"  Wrote {vmesh_path} ({os.path.getsize(vmesh_path)/(1024*1024):.2f} MB)")


def main():
    for ph_id, out_name in POLYHAVEN_ASSETS:
        process_asset(ph_id, out_name)


if __name__ == "__main__":
    main()
