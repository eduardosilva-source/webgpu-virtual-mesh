#!/usr/bin/env python3
"""
Download & extract 100% real film-grade CC0 / public-domain 3D photogrammetry & multi-million-triangle
museum laser scans for TWO additional visually distinct high-fidelity virtualized worlds
(ZERO asset overlap with Sanctum Canyon, Rimefrost Fjord, or Emerald Cloister!):

WORLD 4 — "Aurelian Spire Archipelago" (Aegean Volcanic & Limestone Sea-Spire Archipelago at Sunset):
  1. Poly Haven CC0 Coastal Limestone Headlands, Sea-Spires, Harbor Pier & Coastal Trees:
     - coast_line_01            -> sa_coast_line_01     (539K tris wide rocky limestone headland)
     - coast_line_02            -> sa_coast_line_02     (757K tris ridged coastal sea-cape)
     - coast_land_rocks_04      -> sa_island_plateau    (1.09M tris coastal acropolis rock plateau)
     - namaqualand_boulder_04   -> sa_spire_rock_01     (59K tris closed 360-deg monolithic spire boulder)
     - moon_rock_02, 04         -> sa_reef_rock_01/02   (closed 360-deg volcanic reef islets)
     - quiver_tree_02           -> sa_coastal_tree      (82K tris 100% opaque sculptural cliff tree)
     - modular_wooden_pier      -> sa_wood_pier         (weathered timber harbor jetty section)
     - stone_fire_pit           -> sa_beacon_brazier    (carved circular stone sea-beacon hearth)
     - lambis_shell             -> sa_reef_shell        (giant sculptural coastal reef shell)
  2. ThreeDScans Public-Domain Museum Laser Scans:
     - Athena (Minerva of Arezzo)           -> sa_statue_athena  (heroic Sea-Citadel Goddess centerpiece)
     - Triton (Ferdinandeum Innsbruck)      -> sa_statue_triton  (sea-herald rising in turquoise strait)
     - Seated Sphinx with Griffin Head      -> sa_statue_sphinx  (winged sea-gate harbor guardians)
     - Mercury (Lincoln Museum)             -> sa_statue_mercury (outer beacon sea-arch sentinel)
  3. Poly Haven CC0 Coastal Limestone PBR Detail Textures:
     - marble_rock_03           -> sa_limestone (seamless carved marble/limestone micro-grain)
     - coast_sand_01            -> sa_shore     (coastal beach/reef reference texture)

WORLD 5 — "Amberwood Alpine Cathedral" (Crisp Autumn Mountain Fir Forest & Ruined Granite Abbey):
  1. Poly Haven CC0 Real 3D-Needle Conifers, Alpine Granite Cliffs, Giant Roots & Abbey Ruins:
     - mountainside             -> af_mountainside      (153K tris soaring lichen-granite alpine cliff)
     - fir_sapling (node a & b) -> af_fir_tree_a/b      (157K & 151K tris 100% OPAQUE 3D-needle fir trees!)
     - root_cluster_01          -> af_root_cluster_01   (225K tris gnarled spreading forest root buttress)
     - root_cluster_02          -> af_root_cluster_02   (214K+ tris ancient cathedral tree root arch)
     - stone_01                 -> af_granite_rock_01   (53.5K tris closed 360-deg quartz-granite boulder)
     - rock_07, rock_09         -> af_granite_rock_02/03 (woodland granite trail boulders)
     - dead_quiver_trunk        -> af_weathered_trunk   (18K tris tall bleached timber forest snag)
     - large_castle_door        -> af_abbey_portal      (12.6K tris arched ancient timber & iron abbey door)
     - stone_fire_pit           -> af_hearth_ring       (carved woodland ceremonial fire ring)
  2. ThreeDScans Public-Domain Museum Laser Scans:
     - St. Anna Retable (Utrecht)           -> af_statue_retable    (ultra-intricate Gothic forest altar)
     - Centaur                              -> af_statue_centaur    (mythic woodland guardian)
     - Pan and Bacchus (restored)           -> af_statue_pan        (classical forest deity colonnade)
     - The Townley Greyhounds               -> af_statue_greyhounds (alert woodland hounds flanking steps)
  3. Poly Haven CC0 Autumn Forest & Lichen Granite PBR Detail Textures:
     - leaves_forest_ground     -> af_forest_floor (crisp warm russet-gold autumn leaf-litter ground)
     - lichen_rock              -> af_granite_detail (seamless alpine silver-granite micro-grain)

Outputs `.vmesh2` meshes into `data_cache/more_worlds/` and 1024x1024 PBR maps into `assets/sa_*` & `assets/af_*`.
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
CACHE_DIR = os.path.join(ROOT, "data_cache", "more_worlds")
ASSETS_DIR = os.path.join(ROOT, "assets")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

HEADERS = {"User-Agent": "webgpu-virtual-mesh/1.0"}


def fetch_bytes(url: str, timeout: int = 240) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save_vmesh2(out_path: str, positions, normals, uvs, ao, indices, has_uvs: bool):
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
    print(
        f"  Saved {os.path.basename(out_path)}: {nv:,} verts, {nt:,} tris, "
        f"has_uvs={has_uvs} ({os.path.getsize(out_path)/(1024*1024):.2f} MB)"
    )


def parse_gltf_with_uvs(
    gltf_bytes: bytes,
    bin_bytes: bytes,
    normalize_ground=True,
    node_name_filter=None,
    material_filter=None,
):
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

    all_pos, all_nrm, all_uv, all_idx = [], [], [], []

    def walk(nidx, pm, matched_ancestor=False):
        node = nodes[nidx]
        m = mat_mul(pm, node_mat(node))
        nm = node.get("name", "")
        nml = nm.lower()
        if "lod1" in nml or "lod2" in nml or "lod3" in nml:
            return
        matched = matched_ancestor or (node_name_filter is None) or (nm in node_name_filter)
        if matched and "mesh" in node:
            mesh = meshes[node["mesh"]]
            for prim in mesh.get("primitives", []):
                if material_filter is not None and prim.get("material", 0) not in material_filter:
                    continue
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
            walk(ch, m, matched)

    for rn in gltf["scenes"][gltf.get("scene", 0)].get("nodes", []):
        walk(rn, ident, False)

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
        print(
            f"    Bounds: X=[{min(xs)-cx:.2f},{max(xs)-cx:.2f}] "
            f"Y=[0,{max(ys)-min_y:.2f}] Z=[{min(zs)-cz:.2f},{max(zs)-cz:.2f}]"
        )

    return all_pos, all_nrm, all_uv, all_idx


def save_tex(url, dst, tex_res, fallback_rgb):
    if url:
        im = Image.open(io.BytesIO(fetch_bytes(url))).convert("RGB")
        if im.width != tex_res or im.height != tex_res:
            im = im.resize((tex_res, tex_res), Image.Resampling.LANCZOS)
        im.save(dst, quality=90, optimize=True)
        return im
    im = Image.new("RGB", (64, 64), fallback_rgb)
    im.save(dst, quality=90)
    return im


def pick_textures(includes, tex_prefix=None):
    diff_url = nor_url = arm_url = None
    for rel, meta in includes.items():
        rl = rel.lower()
        if rl.endswith(".bin"):
            continue
        if tex_prefix and tex_prefix.lower() not in rl:
            continue
        if "diff" in rl or "col" in rl:
            if not diff_url or "diff" in rl:
                diff_url = meta["url"]
        elif "nor_gl" in rl:
            nor_url = meta["url"]
        elif "arm" in rl or "rough" in rl:
            if not arm_url or "arm" in rl:
                arm_url = meta["url"]
    return diff_url, nor_url, arm_url


def fetch_polyhaven_models():
    # (ph_id, out_name, tex_res, node_filter, mat_filter, tex_prefix)
    specs = [
        # --- World 4: Aurelian Spire Archipelago ---
        ("coast_line_01",          "sa_coast_line_01",  1024, None, None, None),
        ("coast_line_02",          "sa_coast_line_02",  1024, None, None, None),
        ("coast_land_rocks_04",    "sa_island_plateau", 1024, None, None, None),
        ("namaqualand_boulder_04", "sa_spire_rock_01",  1024, None, None, None),
        ("moon_rock_02",           "sa_reef_rock_01",   1024, None, None, None),
        ("moon_rock_04",           "sa_reef_rock_02",   1024, None, None, None),
        ("quiver_tree_02",         "sa_coastal_tree",   1024, None, None, None),
        ("modular_wooden_pier",    "sa_wood_pier",      1024, {"modular_wooden_pier_section_01"}, None, "planks"),
        ("stone_fire_pit",         "sa_beacon_brazier", 1024, None, None, None),
        ("lambis_shell",           "sa_reef_shell",     1024, None, None, None),
        # --- World 5: Amberwood Alpine Cathedral ---
        ("mountainside",           "af_mountainside",    1024, None, None, None),
        ("fir_sapling",            "af_fir_tree_a",      1024, {"fir_sapling_a"}, None, "twigs"),
        ("fir_sapling",            "af_fir_tree_b",      1024, {"fir_sapling_b"}, None, "twigs"),
        ("root_cluster_01",        "af_root_cluster_01", 1024, None, None, None),
        ("root_cluster_02",        "af_root_cluster_02", 1024, {"root_cluster_02_a"}, None, None),
        ("stone_01",               "af_granite_rock_01", 1024, None, None, None),
        ("rock_07",                "af_granite_rock_02", 1024, None, None, None),
        ("rock_09",                "af_granite_rock_03", 1024, None, None, None),
        ("dead_quiver_trunk",      "af_weathered_trunk", 1024, None, None, None),
        ("large_castle_door",      "af_abbey_portal",    1024, None, None, None),
        ("stone_fire_pit",         "af_hearth_ring",     1024, None, None, None),
    ]

    gltf_cache = {}
    for ph_id, out_name, tex_res, node_filter, mat_filter, tex_prefix in specs:
        vmesh_path = os.path.join(CACHE_DIR, f"{out_name}.vmesh2")
        diff_path = os.path.join(ASSETS_DIR, f"{out_name}_diff.jpg")
        nor_path = os.path.join(ASSETS_DIR, f"{out_name}_nor.jpg")
        arm_path = os.path.join(ASSETS_DIR, f"{out_name}_arm.jpg")

        if os.path.exists(vmesh_path) and os.path.exists(diff_path) and os.path.exists(nor_path) and os.path.exists(arm_path):
            print(f"[ph] Cached {out_name}")
            continue

        print(f"[ph] Fetching Poly Haven CC0 '{ph_id}' -> {out_name}...")
        if ph_id not in gltf_cache:
            files = json.loads(fetch_bytes(f"https://api.polyhaven.com/files/{ph_id}").decode("utf-8"))
            gltf_bucket = files["gltf"].get("2k") or files["gltf"].get("1k")
            g2 = gltf_bucket["gltf"]
            gltf_bytes = fetch_bytes(g2["url"])
            includes = g2.get("include", {})
            bin_url = next((meta["url"] for rel, meta in includes.items() if rel.lower().endswith(".bin")), None)
            assert bin_url, f"No .bin found for {ph_id}"
            bin_bytes = fetch_bytes(bin_url)
            gltf_cache[ph_id] = (gltf_bytes, bin_bytes, includes)

        gltf_bytes, bin_bytes, includes = gltf_cache[ph_id]
        diff_url, nor_url, arm_url = pick_textures(includes, tex_prefix)
        pos, nrm, uv, idx = parse_gltf_with_uvs(
            gltf_bytes, bin_bytes, normalize_ground=True, node_name_filter=node_filter, material_filter=mat_filter
        )

        save_tex(diff_url, diff_path, tex_res, (128, 128, 128))
        save_tex(nor_url, nor_path, tex_res, (128, 128, 255))
        arm_im = save_tex(arm_url, arm_path, tex_res, (230, 210, 0))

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


def fetch_polyhaven_detail_textures():
    tex_specs = [
        ("marble_rock_03",       "sa_limestone"),
        ("coast_sand_01",        "sa_shore"),
        ("leaves_forest_ground", "af_forest_floor"),
        ("lichen_rock",          "af_granite_detail"),
    ]
    for ph_tex, prefix in tex_specs:
        d_out = os.path.join(ASSETS_DIR, f"{prefix}_diff.jpg")
        n_out = os.path.join(ASSETS_DIR, f"{prefix}_nor.jpg")
        if os.path.exists(d_out) and os.path.exists(n_out):
            print(f"[tex] Cached {prefix}")
            continue
        print(f"[tex] Fetching Poly Haven PBR texture '{ph_tex}' -> {prefix}...")
        f_info = json.loads(fetch_bytes(f"https://api.polyhaven.com/files/{ph_tex}").decode("utf-8"))
        du = (f_info.get("Diffuse") or f_info.get("col") or {}).get("1k", {}).get("jpg", {}).get("url")
        nu = (f_info.get("nor_gl") or {}).get("1k", {}).get("jpg", {}).get("url")
        save_tex(du, d_out, 1024, (150, 145, 138))
        save_tex(nu, n_out, 1024, (128, 128, 255))


def parse_obj_fast(obj_text: str):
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


def parse_stl_welded(stl_bytes: bytes):
    """Parse binary or ASCII STL and weld identical shared vertices into a clean indexed manifold!"""
    if len(stl_bytes) >= 84:
        nt = struct.unpack_from("<I", stl_bytes, 80)[0]
        if 84 + nt * 50 == len(stl_bytes):
            pos = []
            idx = []
            vmap = {}
            off = 84
            unpack_tri = struct.Struct("<12x9f2x").unpack_from
            for _ in range(nt):
                x0, y0, z0, x1, y1, z1, x2, y2, z2 = unpack_tri(stl_bytes, off)
                off += 50
                for v in ((x0, y0, z0), (x1, y1, z1), (x2, y2, z2)):
                    vid = vmap.get(v)
                    if vid is None:
                        vid = len(pos) // 3
                        vmap[v] = vid
                        pos.extend(v)
                    idx.append(vid)
            return pos, idx

    pos = []
    idx = []
    vmap = {}
    for line in stl_bytes.decode("utf-8", "ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            p = s.split()
            v = (float(p[1]), float(p[2]), float(p[3]))
            vid = vmap.get(v)
            if vid is None:
                vid = len(pos) // 3
                vmap[v] = vid
                pos.extend(v)
            idx.append(vid)
    return pos, idx


def fetch_threedscans_statues():
    """
    Download 8 brand-new real multi-million-triangle public-domain museum laser scans from ThreeDScans!
    (4 for Aurelian Spire Archipelago, 4 for Amberwood Alpine Cathedral — zero overlap with existing worlds!)
    """
    statues = [
        # (out_name, url, target_height_m, force_z_up, flip_rot_z180)
        # World 4: Aurelian Spire Archipelago
        ("sa_statue_athena",     "https://threedscans.com/wp-content/uploads/2016/02/Athena.obj.zip",                              9.4, None, True),
        ("sa_statue_triton",     "https://threedscans.com/wp-content/uploads/2020/08/200720_Triton-2.OBJ.zip",                     7.8, None, False),
        ("sa_statue_sphinx",     "https://threedscans.com/wp-content/uploads/2025/10/Seated-Sphinx-with-Griffin-Head.stl.zip",     5.8, None, False),
        ("sa_statue_mercury",    "https://threedscans.com/wp-content/uploads/2016/02/Mercury.stl.zip",                             9.0, None, False),
        # World 5: Amberwood Alpine Cathedral
        ("af_statue_retable",    "https://threedscans.com/wp-content/uploads/2016/10/Anna_te_Drieen_FINAL.stl.zip",                8.2, None, False),
        ("af_statue_centaur",    "https://threedscans.com/wp-content/uploads/2025/10/Centaur.stl.zip",                             6.2, None, False),
        ("af_statue_pan",        "https://threedscans.com/wp-content/uploads/2022/12/Pan_corrected_threedscans.obj.zip",           7.2, None, False),
        ("af_statue_greyhounds", "https://threedscans.com/wp-content/uploads/2020/02/Townley-Greyhounds.OBJ.zip",                  4.0, True, False),
    ]

    for out_name, url, target_h, force_z_up, flip_rot_z180 in statues:
        vmesh_path = os.path.join(CACHE_DIR, f"{out_name}.vmesh2")
        if os.path.exists(vmesh_path):
            print(f"[museum] Cached {out_name}")
            continue

        zip_cache = os.path.join(CACHE_DIR, f"{out_name}.zip")
        if not os.path.exists(zip_cache):
            print(f"[museum] Downloading {out_name} from {url}...")
            data = fetch_bytes(url, timeout=300)
            with open(zip_cache, "wb") as f:
                f.write(data)
            print(f"  Downloaded {len(data)/(1024*1024):.2f} MB")

        with zipfile.ZipFile(zip_cache, "r") as zf:
            names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
            obj_names = [n for n in names if n.lower().endswith(".obj")]
            stl_names = [n for n in names if n.lower().endswith(".stl")]
            if obj_names:
                print(f"  Parsing OBJ {obj_names[0]}...")
                pos, idx = parse_obj_fast(zf.read(obj_names[0]).decode("utf-8", "ignore"))
            elif stl_names:
                print(f"  Parsing & welding STL {stl_names[0]}...")
                pos, idx = parse_stl_welded(zf.read(stl_names[0]))
            else:
                raise RuntimeError(f"No OBJ/STL in {zip_cache}: {names}")

        nv = len(pos) // 3
        nt = len(idx) // 3
        xs = pos[0::3]; ys = pos[1::3]; zs = pos[2::3]
        ex = max(xs) - min(xs); ey = max(ys) - min(ys); ez = max(zs) - min(zs)
        print(f"  Raw scan {out_name}: {nv:,} verts, {nt:,} tris, extents=({ex:.1f}, {ey:.1f}, {ez:.1f})")

        should_rot_z_up = force_z_up if force_z_up is not None else (ez > ey * 1.15 and ez >= ex)
        if should_rot_z_up:
            print(f"  Rotating Z-up -> Y-up for {out_name}")
            for i in range(nv):
                x, y, z = pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]
                pos[3 * i + 0] = x
                pos[3 * i + 1] = z
                pos[3 * i + 2] = -y
            xs = pos[0::3]; ys = pos[1::3]; zs = pos[2::3]
            ex = max(xs) - min(xs); ey = max(ys) - min(ys); ez = max(zs) - min(zs)
            print(f"  Post-rot extents=({ex:.1f}, {ey:.1f}, {ez:.1f})")

        if flip_rot_z180:
            print(f"  Rotating 180 deg around Z (upright, preserving +Z facing & winding) for {out_name}")
            for i in range(nv):
                pos[3 * i + 0] = -pos[3 * i + 0]
                pos[3 * i + 1] = -pos[3 * i + 1]
            xs = pos[0::3]; ys = pos[1::3]; zs = pos[2::3]
            ex = max(xs) - min(xs); ey = max(ys) - min(ys); ez = max(zs) - min(zs)

        cx = 0.5 * (min(xs) + max(xs))
        min_y = min(ys)
        cz = 0.5 * (min(zs) + max(zs))
        sc = target_h / max(ey, 1e-4)
        for i in range(nv):
            pos[3 * i + 0] = (pos[3 * i + 0] - cx) * sc
            pos[3 * i + 1] = (pos[3 * i + 1] - min_y) * sc
            pos[3 * i + 2] = (pos[3 * i + 2] - cz) * sc

        print(
            f"  Final normalized {out_name}: X=[{(min(xs)-cx)*sc:.2f},{(max(xs)-cx)*sc:.2f}] "
            f"Y=[0,{ey*sc:.2f}] Z=[{(min(zs)-cz)*sc:.2f},{(max(zs)-cz)*sc:.2f}]"
        )

        nrm = [0.0, 1.0, 0.0] * nv
        uv = [0.0, 0.0] * nv
        ao = [0.75] * nv
        save_vmesh2(vmesh_path, pos, nrm, uv, ao, idx, has_uvs=False)


def main():
    fetch_polyhaven_models()
    fetch_polyhaven_detail_textures()
    fetch_threedscans_statues()
    print("[done] All World 4 (Aurelian Spire Archipelago) & World 5 (Amberwood Alpine Cathedral) scans ready!")


if __name__ == "__main__":
    main()
