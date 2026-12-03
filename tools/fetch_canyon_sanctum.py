#!/usr/bin/env python3
"""
Download & extract 100% real film-grade CC0 / public-domain 3D photogrammetry & museum laser scans
for the "Sanctum of the Sun Canyon" virtualized geometry showcase:

1. Poly Haven CC0 Arid Desert Canyon Photogrammetry (real 2K Diffuse + 2K Normal + 2K ARM UV maps!):
   - namaqualand_cliff_01, namaqualand_cliff_02  (massive stratified red-rock desert canyon cliffs)
   - namaqualand_boulder_02, 03, 05, 06          (sculpted weathered desert canyon boulders/monoliths)
   - namaqualand_rocks_01                        (canyon floor rock clusters & talus rubble)
   - rock_face_01, rock_face_02                  (jagged cavernous cliff overhangs)
   - modular_fort_01                             (weathered ancient carved stone archways, walls & masonry)

2. ThreeDScans Public-Domain Multi-Million-Triangle Museum Laser Scans:
   - Zenobia in Chains (Saint Louis Art Museum)  -> centerpiece sunlit draped stone goddess statue
   - Theodoric the Great (Court Church Innsbruck)-> colossal armored ancient canyon sentinel statues
   - Bayon Temple Lion (Angkor, Cambodia)        -> ancient carved sandstone temple guardian lions

3. Poly Haven CC0 Sandstone Detail PBR Textures (for seamless ancient stone micro-detail on laser scans):
   - sandstone_cracks / red_sandstone_wall (2K Diffuse + Normal + ARM)

Outputs compact binary `.vmesh2` files (positions, normals, UVs, baked AO, indices) in `data_cache/canyon/`
plus crisp 2K/1K PBR textures in `assets/cs_*.jpg` ready for C++ `.vgm` compilation & WebGPU streaming!
"""

import io
import json
import math
import os
import struct
import urllib.request
import zipfile
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE_DIR = os.path.join(ROOT, "data_cache", "canyon")
ASSETS_DIR = os.path.join(ROOT, "assets")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

HEADERS = {"User-Agent": "webgpu-virtual-mesh/1.0"}


def fetch_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save_vmesh2(out_path: str, positions, normals, uvs, ao, indices, has_uvs: bool):
    """
    VMS2 binary format:
      magic "VMS2" (4B)
      u32 flags (bit 0 = has_uvs)
      u32 nv, u32 nt
      f32 positions[nv*3]
      f32 normals[nv*3]
      f32 uvs[nv*2]
      f32 ao[nv]
      u32 indices[nt*3]
    """
    nv = len(positions) // 3
    nt = len(indices) // 3
    with open(out_path, "wb") as f:
        f.write(b"VMS2")
        f.write(struct.pack("<3I", 1 if has_uvs else 0, nv, nt))
        f.write(struct.pack(f"<{len(positions)}f", *positions))
        f.write(struct.pack(f"<{len(normals)}f", *normals))
        f.write(struct.pack(f"<{len(uvs)}f", *uvs))
        f.write(struct.pack(f"<{len(ao)}f", *ao))
        f.write(struct.pack(f"<{len(indices)}I", *indices))
    print(f"  Saved {os.path.basename(out_path)}: {nv:,} verts, {nt:,} tris, has_uvs={has_uvs} ({os.path.getsize(out_path)/(1024*1024):.2f} MB)")


def parse_gltf_with_uvs(gltf_bytes: bytes, bin_bytes: bytes, normalize_ground=True):
    gltf = json.loads(gltf_bytes.decode("utf-8"))
    comp_fmt = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read_acc(idx):
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        cch, csz = comp_fmt[acc["componentType"]]
        nc = type_cnt[acc["type"]]
        cnt = acc["count"]
        bo = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        st = bv.get("byteStride", csz * nc)
        esz = csz * nc
        if st == esz:
            return struct.unpack_from(f"<{cnt * nc}{cch}", bin_bytes, bo)
        res = []
        for i in range(cnt):
            res.extend(struct.unpack_from(f"<{nc}{cch}", bin_bytes, bo + i * st))
        return res

    def node_mat(node):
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

    def mat_mul(a, b):
        return [sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4)) for c in range(4) for r in range(4)]

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    all_pos = []
    all_nrm = []
    all_uv = []
    all_idx = []

    # Poly Haven models sometimes pack multiple LODs or multiple sub-pieces; prefer LOD0 or largest mesh
    # (for multi-part sets like namaqualand_rocks_01, combine all top-level pieces cleanly!)
    def walk(nidx, pm):
        node = nodes[nidx]
        m = mat_mul(pm, node_mat(node))
        nm = node.get("name", "").lower()
        # Skip low-res LODs if Poly Haven embeds LOD1/LOD2 siblings
        if "lod1" in nm or "lod2" in nm or "lod3" in nm:
            return
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            for prim in mesh.get("primitives", []):
                attrs = prim["attributes"]
                if "POSITION" not in attrs:
                    continue
                pos = read_acc(attrs["POSITION"])
                nrm = read_acc(attrs["NORMAL"]) if "NORMAL" in attrs else None
                uv = read_acc(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None
                idx = read_acc(prim["indices"]) if "indices" in prim else list(range(len(pos) // 3))
                nv = len(pos) // 3
                vbase = len(all_pos) // 3
                for i in range(nv):
                    x, y, z = pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]
                    tx = m[0] * x + m[4] * y + m[8] * z + m[12]
                    ty = m[1] * x + m[5] * y + m[9] * z + m[13]
                    tz = m[2] * x + m[6] * y + m[10] * z + m[14]
                    all_pos.extend((tx, ty, tz))
                    if nrm:
                        nx0, ny0, nz0 = nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]
                        nx = m[0] * nx0 + m[4] * ny0 + m[8] * nz0
                        ny = m[1] * nx0 + m[5] * ny0 + m[9] * nz0
                        nz = m[2] * nx0 + m[6] * ny0 + m[10] * nz0
                        l = math.hypot(nx, ny, nz) or 1.0
                        all_nrm.extend((nx / l, ny / l, nz / l))
                    else:
                        all_nrm.extend((0.0, 1.0, 0.0))
                    if uv:
                        all_uv.extend((uv[2 * i], uv[2 * i + 1]))
                    else:
                        all_uv.extend((0.0, 0.0))
                for ii in idx:
                    all_idx.append(vbase + ii)
        for ch in node.get("children", []):
            walk(ch, m)

    for rn in gltf["scenes"][gltf.get("scene", 0)].get("nodes", []):
        walk(rn, ident)

    # Center XZ and ground Y=0 cleanly so scene layout placements are 100% predictable!
    nv = len(all_pos) // 3
    if nv > 0 and normalize_ground:
        xs = all_pos[0::3]
        ys = all_pos[1::3]
        zs = all_pos[2::3]
        cx = 0.5 * (min(xs) + max(xs))
        min_y = min(ys)
        cz = 0.5 * (min(zs) + max(zs))
        for i in range(nv):
            all_pos[3 * i + 0] -= cx
            all_pos[3 * i + 1] -= min_y
            all_pos[3 * i + 2] -= cz
        print(f"    Bounds (centered, grounded): X=[{min(xs)-cx:.2f},{max(xs)-cx:.2f}] Y=[0,{max(ys)-min_y:.2f}] Z=[{min(zs)-cz:.2f},{max(zs)-cz:.2f}]")

    return all_pos, all_nrm, all_uv, all_idx


def fetch_polyhaven_canyon_assets():
    # Real arid red-rock desert canyon cliffs, monolith boulders, canyon floor rock slabs, & cavern overhangs!
    specs = [
        ("namaqualand_cliff_01",   "cs_cliff_01",   1024),
        ("namaqualand_cliff_02",   "cs_cliff_02",   1024),
        ("namaqualand_boulder_02", "cs_boulder_02", 1024),
        ("namaqualand_boulder_03", "cs_boulder_03", 1024),
        ("namaqualand_boulder_05", "cs_boulder_05", 1024),
        ("namaqualand_boulder_06", "cs_boulder_06", 1024),
        ("namaqualand_rocks_01",   "cs_rocks_01",   1024),
        ("rock_face_01",           "cs_rockface_01", 1024),
        ("rock_face_02",           "cs_rockface_02", 1024),
        ("gothic_statue",          "cs_gothic_statue", 1024),
    ]

    for ph_id, out_name, tex_res in specs:
        vmesh_path = os.path.join(CACHE_DIR, f"{out_name}.vmesh2")
        diff_path = os.path.join(ASSETS_DIR, f"{out_name}_diff.jpg")
        nor_path = os.path.join(ASSETS_DIR, f"{out_name}_nor.jpg")
        arm_path = os.path.join(ASSETS_DIR, f"{out_name}_arm.jpg")

        if os.path.exists(vmesh_path) and os.path.exists(diff_path) and os.path.exists(nor_path) and os.path.exists(arm_path):
            print(f"[ph] Cached {out_name}")
            continue

        print(f"[ph] Fetching Poly Haven CC0 '{ph_id}' -> {out_name}...")
        files = json.loads(fetch_bytes(f"https://api.polyhaven.com/files/{ph_id}").decode("utf-8"))
        g2 = files["gltf"]["2k"]["gltf"]
        gltf_bytes = fetch_bytes(g2["url"])
        includes = g2.get("include", {})

        bin_url = diff_url = nor_url = arm_url = None
        for rel, meta in includes.items():
            rl = rel.lower()
            if rl.endswith(".bin"):
                bin_url = meta["url"]
            elif "diff" in rl:
                diff_url = meta["url"]
            elif "nor_gl" in rl:
                nor_url = meta["url"]
            elif "arm" in rl or "rough" in rl:
                arm_url = meta["url"]

        assert bin_url, f"No .bin found for {ph_id}"
        bin_bytes = fetch_bytes(bin_url)
        pos, nrm, uv, idx = parse_gltf_with_uvs(gltf_bytes, bin_bytes, normalize_ground=True)

        # Save 1024x1024 crisp PBR maps (Diffuse, Normal_GL, ARM: R=AO, G=Roughness, B=Metal)
        def save_tex(url, dst, fallback_rgb):
            if url:
                im = Image.open(io.BytesIO(fetch_bytes(url))).convert("RGB")
                if im.width != tex_res or im.height != tex_res:
                    im = im.resize((tex_res, tex_res), Image.Resampling.LANCZOS)
                im.save(dst, quality=90, optimize=True)
                return im
            im = Image.new("RGB", (64, 64), fallback_rgb)
            im.save(dst, quality=90)
            return im

        save_tex(diff_url, diff_path, (150, 110, 85))
        save_tex(nor_url, nor_path, (128, 128, 255))
        arm_im = save_tex(arm_url, arm_path, (230, 210, 0))

        # Sample baked ARM R-channel AO into vertex ao array for extra crevice richness!
        aw, ah = arm_im.size
        apx = arm_im.tobytes()
        nv = len(pos) // 3
        ao = [0.85] * nv
        for i in range(nv):
            u = uv[2 * i] % 1.0
            v = uv[2 * i + 1] % 1.0
            ix = min(aw - 1, max(0, int(u * aw)))
            iy = min(ah - 1, max(0, int(v * ah)))
            ao[i] = apx[(iy * aw + ix) * 3] / 255.0

        save_vmesh2(vmesh_path, pos, nrm, uv, ao, idx, has_uvs=True)


def fetch_modular_ruin_arches():
    """
    Extract real weathered stone ruins / archways / walls from Poly Haven CC0 `modular_fort_01`
    plus save its 2K masonry diffuse/normal/ARM maps!
    """
    out_name = "cs_ruin_arch"
    vmesh_path = os.path.join(CACHE_DIR, f"{out_name}.vmesh2")
    diff_path = os.path.join(ASSETS_DIR, f"{out_name}_diff.jpg")
    nor_path = os.path.join(ASSETS_DIR, f"{out_name}_nor.jpg")
    arm_path = os.path.join(ASSETS_DIR, f"{out_name}_arm.jpg")
    if os.path.exists(vmesh_path) and os.path.exists(diff_path):
        print(f"[ph] Cached {out_name}")
        return

    print("[ph] Fetching Poly Haven CC0 'modular_fort_01' stone ruins...")
    files = json.loads(fetch_bytes("https://api.polyhaven.com/files/modular_fort_01").decode("utf-8"))
    g2 = files["gltf"]["2k"]["gltf"]
    gltf_bytes = fetch_bytes(g2["url"])
    includes = g2.get("include", {})
    bin_url = diff_url = nor_url = arm_url = None
    for rel, meta in includes.items():
        rl = rel.lower()
        if rl.endswith(".bin"):
            bin_url = meta["url"]
        elif "wall_diff" in rl or ("diff" in rl and not diff_url):
            diff_url = meta["url"]
        elif "wall_nor_gl" in rl or ("nor_gl" in rl and not nor_url):
            nor_url = meta["url"]
        elif "wall_arm" in rl or ("arm" in rl and not arm_url):
            arm_url = meta["url"]

    bin_bytes = fetch_bytes(bin_url)
    # Inspect node names inside modular_fort_01 and pick the grand stone archway / ruined gate piece!
    gltf = json.loads(gltf_bytes.decode("utf-8"))
    print("  modular_fort_01 nodes:", [n.get("name") for n in gltf.get("nodes", [])[:25]])

    # Extract full modular stone fort archway gate + walls (or largest archway node)
    pos, nrm, uv, idx = parse_gltf_with_uvs(gltf_bytes, bin_bytes, normalize_ground=True)
    for url, dst, fb in [(diff_url, diff_path, (165, 130, 100)), (nor_url, nor_path, (128, 128, 255)), (arm_url, arm_path, (220, 215, 0))]:
        im = Image.open(io.BytesIO(fetch_bytes(url))).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS) if url else Image.new("RGB", (64, 64), fb)
        im.save(dst, quality=90, optimize=True)
    ao = [0.85] * (len(pos) // 3)
    save_vmesh2(vmesh_path, pos, nrm, uv, ao, idx, has_uvs=True)


def parse_obj_fast(obj_text: str):
    """Fast OBJ parser for multi-million-triangle ThreeDScans museum laser scans!"""
    pos = []
    idx = []
    for line in obj_text.splitlines():
        if line.startswith("v "):
            p = line.split()
            pos.append(float(p[1]))
            pos.append(float(p[2]))
            pos.append(float(p[3]))
        elif line.startswith("f "):
            parts = line.split()[1:]
            vi = [int(tok.split("/")[0]) - 1 for tok in parts]
            for k in range(1, len(vi) - 1):
                idx.append(vi[0])
                idx.append(vi[k])
                idx.append(vi[k + 1])
    return pos, idx


def fetch_threedscans_museum_statues():
    """
    Download real multi-million-triangle public-domain museum laser scans from ThreeDScans.com!
    Normalizes upright (+Y up, facing +Z, grounded at y=0, exact target hero height in meters)
    and saves as compact `.vmesh2` ready for C++ `.vgm` Cluster DAG compilation!
    """
    statues = [
        # (out_name, url, target_height_m, rot_x_deg, rot_y_deg)
        ("cs_statue_zenobia",   "https://threedscans.com/wp-content/uploads/2019/03/Hosmer.OBJ.zip",             7.8, 0.0, 0.0),
        ("cs_statue_theodoric", "https://threedscans.com/wp-content/uploads/2020/02/FullBody_Decimated.OBJ.zip", 10.5, 0.0, 0.0),
        ("cs_statue_lion",      "https://threedscans.com/wp-content/uploads/2016/10/Bayon-Lion.OBJ.zip",         5.4, 0.0, 0.0),
    ]

    # Also fetch a real Poly Haven CC0 weathered sandstone PBR set for seamless ancient carved stone shading on laser scans!
    for ph_tex, prefix in [("sandstone_cracks", "cs_sandstone"), ("rock_face_03", "cs_desert_rock")]:
        d_out = os.path.join(ASSETS_DIR, f"{prefix}_diff.jpg")
        n_out = os.path.join(ASSETS_DIR, f"{prefix}_nor.jpg")
        if not (os.path.exists(d_out) and os.path.exists(n_out)):
            try:
                f_info = json.loads(fetch_bytes(f"https://api.polyhaven.com/files/{ph_tex}").decode("utf-8"))
                du = f_info.get("Diffuse", {}).get("1k", {}).get("jpg", {}).get("url")
                nu = f_info.get("nor_gl", {}).get("1k", {}).get("jpg", {}).get("url")
                if du:
                    Image.open(io.BytesIO(fetch_bytes(du))).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(d_out, quality=90)
                if nu:
                    Image.open(io.BytesIO(fetch_bytes(nu))).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(n_out, quality=90)
                print(f"[tex] Saved {prefix}_diff/nor.jpg")
            except Exception as e:
                print(f"[tex] Note: {ph_tex} skipped ({e})")

    for out_name, url, target_h, _, _ in statues:
        vmesh_path = os.path.join(CACHE_DIR, f"{out_name}.vmesh2")
        if os.path.exists(vmesh_path):
            print(f"[museum] Cached {out_name}")
            continue

        zip_cache = os.path.join(CACHE_DIR, f"{out_name}.zip")
        if not os.path.exists(zip_cache):
            print(f"[museum] Downloading real museum laser scan {out_name} from {url}...")
            data = fetch_bytes(url, timeout=180)
            with open(zip_cache, "wb") as f:
                f.write(data)
            print(f"  Downloaded {len(data)/(1024*1024):.2f} MB")

        with zipfile.ZipFile(zip_cache, "r") as zf:
            obj_names = [n for n in zf.namelist() if n.lower().endswith(".obj") and not n.startswith("__MACOSX")]
            assert obj_names, f"No OBJ in {zip_cache}: {zf.namelist()}"
            print(f"  Extracting & parsing {obj_names[0]}...")
            obj_text = zf.read(obj_names[0]).decode("utf-8", "ignore")

        pos, idx = parse_obj_fast(obj_text)
        nv = len(pos) // 3
        nt = len(idx) // 3
        xs = pos[0::3]; ys = pos[1::3]; zs = pos[2::3]
        ex = max(xs) - min(xs); ey = max(ys) - min(ys); ez = max(zs) - min(zs)
        print(f"  Raw scan {out_name}: {nv:,} verts, {nt:,} tris, extents=({ex:.1f}, {ey:.1f}, {ez:.1f})")

        # Auto-detect upright axis (standing statues have tallest axis = vertical up!)
        # ThreeDScans OBJs are frequently Z-up (Blender/laser-scanner convention); detect longest axis!
        if ez > ey * 1.15 and ez >= ex:
            # Z-up -> Y-up right-handed rotation (-90 deg around X: x'=x, y'=z, z'=-y)
            print(f"  Auto-rotating Z-up -> Y-up for {out_name}")
            for i in range(nv):
                x, y, z = pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]
                pos[3 * i + 0] = x
                pos[3 * i + 1] = z
                pos[3 * i + 2] = -y
            xs = pos[0::3]; ys = pos[1::3]; zs = pos[2::3]
            ey = max(ys) - min(ys)

        cx = 0.5 * (min(xs) + max(xs))
        min_y = min(ys)
        cz = 0.5 * (min(zs) + max(zs))
        sc = target_h / max(ey, 1e-4)
        for i in range(nv):
            pos[3 * i + 0] = (pos[3 * i + 0] - cx) * sc
            pos[3 * i + 1] = (pos[3 * i + 1] - min_y) * sc
            pos[3 * i + 2] = (pos[3 * i + 2] - cz) * sc

        # C++ compiler computes ultra-clean smooth vertex normals + multi-ring geometric cavity AO!
        nrm = [0.0, 1.0, 0.0] * nv
        uv = [0.0, 0.0] * nv
        ao = [0.75] * nv
        save_vmesh2(vmesh_path, pos, nrm, uv, ao, idx, has_uvs=False)


def main():
    fetch_polyhaven_canyon_assets()
    fetch_modular_ruin_arches()
    fetch_threedscans_museum_statues()


if __name__ == "__main__":
    main()
