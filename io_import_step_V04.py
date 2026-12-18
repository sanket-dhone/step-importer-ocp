bl_info = {
    "name": "STEP Importer (OCP)",
    "author": "Sanket Dhone",
    "version": (0, 5, 1),
    "blender": (4, 1, 0),
    "location": "File > Import > STEP (.step/.stp)",
    "description": "Import STEP CAD files with hierarchy, names, colors, "
                   "CAD normals and UVs via Open CASCADE (OCP)",
    "category": "Import-Export",
}

import contextlib
import math
import os
import re
import subprocess
import sys
import importlib
import json
import struct
import tempfile
import time

try:
    import numpy as np
except ImportError:  # the fast mesh path needs numpy; Blender bundles it
    np = None

try:
    import bpy
    from bpy_extras.io_utils import ImportHelper
    from bpy.props import (StringProperty, FloatProperty, BoolProperty,
                           EnumProperty, IntProperty)
    from mathutils import Matrix
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


# ----------------------------------------------------------------------------
# Core translator (pure OCP, no bpy) - sandbox verified
# ----------------------------------------------------------------------------

_AUTO_NAME = re.compile(r"^(=>|NAUO\d*$)")

# Coarsest tessellation the triangle budget search may reach
_BUDGET_MAX_ANGLE = 90.0  # deg - a full cylinder becomes a square beyond this
_BUDGET_MAX_CHORD = 10.0  # mm


def _coarsen(lin0, ang0, c):
    """Coarseness c >= 1 -> (chord mm, angle deg). Segments on a curve scale
    with 1/angle but only 1/sqrt(chord), so chord grows with c^2."""
    return (min(lin0 * c * c, max(lin0, _BUDGET_MAX_CHORD)),
            min(ang0 * c, max(ang0, _BUDGET_MAX_ANGLE)))


def _fit_budget(count_at, lin0, ang0, budget, max_passes=8):
    """Find the finest coarseness whose triangle count fits the budget.
    count_at(chord, angle) tessellates and returns the count. The given
    chord/angle are the finest allowed; they are only ever coarsened.
    Returns (c, count, passes, fits)."""
    n_lo = count_at(*_coarsen(lin0, ang0, 1.0))
    if n_lo <= budget:
        return 1.0, n_lo, 1, True
    c_max = max(1.0, _BUDGET_MAX_ANGLE / ang0,
                math.sqrt(_BUDGET_MAX_CHORD / lin0))
    if c_max <= 1.0:
        return 1.0, n_lo, 1, False
    lo, hi = 1.0, c_max
    n_hi = count_at(*_coarsen(lin0, ang0, hi))
    passes = 2
    if n_hi > budget:
        return hi, n_hi, passes, False
    # Count ~ power law in c: interpolate in log-log space, aim 2% under,
    # and keep each guess inside the bracket so it always shrinks.
    target = math.log(budget * 0.98)
    while passes < max_passes and n_hi < 0.95 * budget and hi / lo > 1.02:
        x_lo, x_hi = math.log(lo), math.log(hi)
        y_lo, y_hi = math.log(n_lo), math.log(max(n_hi, 1))
        x = x_lo + (x_hi - x_lo) * (y_lo - target) / (y_lo - y_hi)
        span = x_hi - x_lo
        c = math.exp(min(max(x, x_lo + 0.1 * span), x_hi - 0.1 * span))
        n = count_at(*_coarsen(lin0, ang0, c))
        passes += 1
        if n <= budget:
            hi, n_hi = c, n
        else:
            lo, n_lo = c, n
    return hi, n_hi, passes, True


# ----------------------------------------------------------------------------
# Fast mesh extraction: OCCT's C++ glTF writer dumps every part's
# triangulation, numpy reads it back. Replaces a per-corner Python loop that
# took ~15 s per million triangles.
# ----------------------------------------------------------------------------

_GLB_DTYPES = {5126: "float32", 5125: "uint32", 5123: "uint16", 5121: "uint8"}
_GLB_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _glb_read(path):
    with open(path, "rb") as f:
        data = f.read()
    length = struct.unpack_from("<III", data, 0)[2]
    off, js, binary = 12, None, None
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        if ctype == 0x4E4F534A:  # JSON
            js = json.loads(data[off:off + clen])
        elif ctype == 0x004E4942:  # BIN
            binary = memoryview(data)[off:off + clen]
        off += clen
    return js, binary


def _glb_accessor(js, binary, index):
    acc = js["accessors"][index]
    view = js["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_GLB_DTYPES[acc["componentType"]])
    width = _GLB_WIDTH[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    return np.array(np.ndarray((acc["count"], width), dtype, buffer=binary,
                               offset=start, strides=(stride, dtype.itemsize)))


def _glb_node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    if "scale" in node:
        m = np.diag(list(node["scale"]) + [1.0]) @ m
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.eye(4)
        r[:3, :3] = [[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]]
        m = r @ m
    if "translation" in node:
        t = np.eye(4)
        t[:3, 3] = node["translation"]
        m = t @ m
    return m


def _glb_part(js, binary, root):
    """Every triangle under one root node, in the root's frame:
    (positions (v,3), normals (v,3) or None, indices (t,3))."""
    P, N, I, base, has_n = [], [], [], 0, True
    stack = [(root, np.eye(4))]
    while stack:
        ni, parent = stack.pop()
        node = js["nodes"][ni]
        world = parent if ni == root else parent @ _glb_node_matrix(node)
        for ch in reversed(node.get("children", [])):
            stack.append((ch, world))
        if "mesh" not in node:
            continue
        moved = not np.allclose(world, np.eye(4))
        for prim in js["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:  # triangles only
                continue
            attrs = prim["attributes"]
            p = _glb_accessor(js, binary, attrs["POSITION"]).astype(float)
            n = (_glb_accessor(js, binary, attrs["NORMAL"])
                 if "NORMAL" in attrs else None)
            if "indices" in prim:
                idx = _glb_accessor(js, binary, prim["indices"])
            else:
                idx = np.arange(len(p))
            idx = idx.astype(np.int64).reshape(-1, 3)
            if moved:
                p = p @ world[:3, :3].T + world[:3, 3]
                if n is not None:
                    n = n @ np.linalg.inv(world[:3, :3])
                    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
            P.append(p)
            I.append(idx + base)
            base += len(p)
            if n is None:
                has_n = False
            else:
                N.append(n.astype(np.float32))
    if not P:
        return np.zeros((0, 3)), None, np.zeros((0, 3), np.int64)
    return (np.concatenate(P), np.concatenate(N) if has_n else None,
            np.concatenate(I))


def _weld_filter(P, N, I, max_edge, weld_eps, want_normals, info):
    """The Python extractor's rules on arrays: drop triangles with a long
    edge, weld close vertices, drop degenerate and repeated triangles."""
    if len(I) and max_edge > 0.0:
        c = P[I]
        e2 = np.maximum.reduce([((c[:, a] - c[:, b]) ** 2).sum(1)
                                for a, b in ((0, 1), (1, 2), (2, 0))])
        keep = e2 <= max_edge * max_edge
        info["filtered_tris"] += int((~keep).sum())
        I = I[keep]
    corners = I.ravel()
    if not len(corners):
        return {"verts": np.zeros((0, 3)), "tris": np.zeros((0, 3), np.int64),
                "loop_normals": None}
    key = (np.round(P[corners] / weld_eps).astype(np.int64)
           if weld_eps > 0.0 else P[corners])
    _, first, inv = np.unique(key, axis=0, return_index=True,
                              return_inverse=True)
    order = np.argsort(first, kind="stable")  # number in first-use order
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    verts = P[corners[first[order]]]
    T = rank[inv.ravel()].reshape(-1, 3)
    if weld_eps > 0.0:
        info["welded_verts"] += len(corners) - len(verts)
    degenerate = (T[:, 0] == T[:, 1]) | (T[:, 1] == T[:, 2]) | \
        (T[:, 0] == T[:, 2])
    _, firsts = np.unique(np.sort(T, axis=1), axis=0, return_index=True)
    keep = np.zeros(len(T), bool)
    keep[firsts] = True
    keep &= ~degenerate
    info["filtered_tris"] += int((~keep).sum())
    ln = None
    if want_normals and N is not None and keep.any():
        ln = N[I[keep]].reshape(-1, 3)
    return {"verts": verts, "tris": T[keep], "loop_normals": ln}


# ----------------------------------------------------------------------------
# Read cache: the assembly tree (JSON) plus every part shape (OCCT binary
# BRep) from the last few files read. Reading them back takes seconds where
# parsing and transferring the STEP file takes minutes.
# ----------------------------------------------------------------------------

_CACHE_KEEP = 3  # most recently used files kept in the cache folder
_CACHE_FORMAT = 1


def _cache_dir():
    return os.path.join(tempfile.gettempdir(), "blender_step_import_cache")


def _cache_base(path, ocp_version):
    """Cache path, without extension, for this exact file version."""
    import hashlib
    s = os.stat(path)
    key = "%s|%d|%d|%s|%d" % (os.path.normcase(os.path.abspath(path)),
                              s.st_size, s.st_mtime_ns, ocp_version,
                              _CACHE_FORMAT)
    return os.path.join(_cache_dir(),
                        hashlib.sha1(key.encode("utf-8")).hexdigest()[:20])


def _cache_load(base):
    """(tree, protos, uses) from the cache, or None."""
    if not (os.path.isfile(base + ".json") and os.path.isfile(base + ".brep")):
        return None
    from OCP.BinTools import BinTools
    from OCP.TopoDS import TopoDS_Shape, TopoDS_Iterator
    with open(base + ".json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != _CACHE_FORMAT:
        return None
    shape = TopoDS_Shape()
    if not BinTools.Read_s(shape, base + ".brep") or shape.IsNull():
        return None
    parts, it = [], TopoDS_Iterator(shape)
    while it.More():
        parts.append(it.Value())
        it.Next()
    if len(parts) != len(meta["keys"]):
        return None
    for ext in (".json", ".brep"):
        os.utime(base + ext)  # now the most recently used
    return meta["tree"], dict(zip(meta["keys"], parts)), meta["uses"]


def _cache_save(base, tree, protos, uses):
    from OCP.BinTools import BinTools
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder
    keys = list(protos)
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for k in keys:
        b.Add(c, protos[k])
    # Write into a side folder and move in: the JSON lands last, so a
    # half-written cache is never read.
    part = os.path.join(_cache_dir(), "partial", os.path.basename(base))
    os.makedirs(os.path.dirname(part), exist_ok=True)
    if not BinTools.Write_s(c, part + ".brep"):
        raise RuntimeError("BRep write failed")
    with open(part + ".json", "w", encoding="utf-8") as f:
        json.dump({"format": _CACHE_FORMAT, "keys": keys, "uses": uses,
                   "tree": tree}, f)
    os.replace(part + ".brep", base + ".brep")
    os.replace(part + ".json", base + ".json")
    _cache_prune()


def _cache_prune(keep=_CACHE_KEEP):
    d = _cache_dir()
    try:
        metas = sorted((os.path.join(d, f) for f in os.listdir(d)
                        if f.endswith(".json")),
                       key=os.path.getmtime, reverse=True)
    except OSError:
        return
    for meta in metas[keep:]:
        for f in (meta, meta[:-5] + ".brep"):
            try:
                os.remove(f)
            except OSError:
                pass


def translate_step(path, lin_defl=0.2, ang_defl=20.0, heal='AUTO',
                   max_edge=0.0, weld_eps=0.001, want_normals=True,
                   name_source='PRODUCT', max_tris=0, count_mode='RENDERED',
                   fast=True, use_cache=False, log=print):
    """Read a STEP file. Returns (roots, meshes, info):
    roots  - node dicts {name, matrix (3x4 rows), children, mesh_key, color}
    meshes - {entry: {"verts":[(x,y,z)], "tris":[(a,b,c)],
                      "loop_normals":[(x,y,z)]*3*len(tris) or None}}  (mm)
    info   - {"filtered_tris", "welded_verts", "chord", "angle",
              "budget": None or {"max", "mode", "tris", "passes", "fits"}}
    heal        - OCCT ShapeFix per part: 'AUTO' only parts that fail to
                  mesh, 'ALL' every part before meshing, 'OFF' none
                  (True/False mean 'ALL'/'OFF')
    max_edge    - drop triangles with an edge longer than this (mm), 0 = off
    weld_eps    - weld vertices closer than this (mm), 0 = off
    want_normals- carry exact CAD surface normals per triangle corner
    name_source - 'PRODUCT' (part definition names) or 'INSTANCE'
                  (occurrence names; falls back to the other when empty)
    max_tris    - triangle budget, 0 = off. lin_defl/ang_defl are coarsened
                  until the tessellation fits (see _fit_budget)
    count_mode  - 'RENDERED' counts every placed instance of a part,
                  'UNIQUE' counts each part's mesh once
    fast        - extract meshes through OCCT's glTF writer + numpy (arrays
                  in "verts"/"tris"/"loop_normals"); falls back to the Python
                  extractor (lists) if that fails
    use_cache   - keep the read assembly and part shapes in the temp folder;
                  reading the same unchanged file again skips the STEP
                  parse and transfer (see _CACHE_KEEP)
    log         - progress callback taking one string
    """
    heal = {True: 'ALL', False: 'OFF'}.get(heal, heal)
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString, TCollection_AsciiString
    from OCP.XCAFDoc import (XCAFDoc_DocumentTool, XCAFDoc_ColorTool,
                             XCAFDoc_ColorSurf, XCAFDoc_ColorGen)
    from OCP.TDF import TDF_Label, TDF_Tool, TDF_AttributeIterator
    try:
        from OCP.TDF import TDF_LabelSequence  # OCP 7.x
    except ImportError:  # OCP 8 moved the collection classes
        from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
    from OCP.TDataStd import TDataStd_Name
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopLoc import TopLoc_Location
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.BRep import BRep_Tool, BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS, TopoDS_Compound
    from OCP.Quantity import Quantity_Color
    from OCP.Interface import Interface_Static
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.BRepLib import BRepLib_ToolTriangulatedShape

    # OCP 8 dropped the _s suffix on the TopoDS casts
    as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face

    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    info = {"filtered_tris": 0, "welded_verts": 0, "budget": None,
            "chord": lin_defl, "angle": ang_defl, "unmeshed_faces": 0,
            "healed_parts": 0, "cache": None, "timings": {}}
    clock = [time.perf_counter()]

    def lap(stage):
        now = time.perf_counter()
        info["timings"][stage] = info["timings"].get(stage, 0.0) + \
            now - clock[0]
        clock[0] = now

    def entry_of(label):
        s = TCollection_AsciiString()
        TDF_Tool.Entry_s(label, s)
        return s.ToCString()

    def label_name(label):
        # Walk the attributes: TDF_Label.FindAttribute crashes the whole
        # process under OCP 8, and this works the same on 7.x.
        it = TDF_AttributeIterator(label)
        while it.More():
            attr = it.Value()
            if isinstance(attr, TDataStd_Name):
                n = TCollection_AsciiString(attr.Get()).ToCString()
                if n and not _AUTO_NAME.match(n):
                    return n
                return None
            it.Next()
        return None

    def shape_color(label):
        c = Quantity_Color()
        if XCAFDoc_ColorTool.GetColor_s(label, XCAFDoc_ColorSurf, c) or \
           XCAFDoc_ColorTool.GetColor_s(label, XCAFDoc_ColorGen, c):
            return (c.Red(), c.Green(), c.Blue())
        return None

    def healed(shape):
        try:
            sf = ShapeFix_Shape(shape)
            sf.Perform()
            return sf.Shape()
        except Exception:
            return shape

    def bare_faces(shape):
        """Faces of shape that have no triangulation."""
        out = []
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            face = as_face(exp.Current())
            if BRep_Tool.Triangulation_s(face, TopLoc_Location()) is None:
                out.append(face)
            exp.Next()
        return out

    def try_mesh(shape, lin, rad, parallel):
        try:
            BRepMesh_IncrementalMesh(shape, lin, False, rad, parallel)
        except Exception:
            pass

    def tri_count(shape):
        n = 0
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            tri = BRep_Tool.Triangulation_s(as_face(exp.Current()),
                                            TopLoc_Location())
            if tri is not None:
                n += tri.NbTriangles()
            exp.Next()
        return n

    def extract(shape):
        # 1) collect corners: ((x,y,z), (nx,ny,nz)) per triangle corner
        corners = []
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            face = as_face(exp.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is not None:
                trsf = loc.Transformation()
                if want_normals:
                    try:
                        BRepLib_ToolTriangulatedShape.ComputeNormals_s(
                            face, tri)
                    except Exception:
                        pass
                has_n = want_normals and tri.HasNormals()
                rev = face.Orientation() == TopAbs_REVERSED
                pts, nrm = [], []
                for i in range(1, tri.NbNodes() + 1):
                    p = tri.Node(i).Transformed(trsf)
                    pts.append((p.X(), p.Y(), p.Z()))
                    if has_n:
                        d = tri.Normal(i).Transformed(trsf)
                        nrm.append((-d.X(), -d.Y(), -d.Z()) if rev
                                   else (d.X(), d.Y(), d.Z()))
                    else:
                        nrm.append(None)
                for i in range(1, tri.NbTriangles() + 1):
                    a, b, c = tri.Triangle(i).Get()
                    if rev:
                        a, c = c, a
                    corners.append((pts[a-1], nrm[a-1]))
                    corners.append((pts[b-1], nrm[b-1]))
                    corners.append((pts[c-1], nrm[c-1]))
            exp.Next()

        # 2) weld + filter
        verts, tris, loops = [], [], []
        vmap, seen = {}, set()
        raw_nodes = len(corners) // 3 * 0  # counted below via map misses
        raw_seen = 0
        for t0 in range(0, len(corners), 3):
            tri_pts = [corners[t0][0], corners[t0+1][0], corners[t0+2][0]]
            if max_edge > 0.0:
                m2 = max_edge * max_edge
                if any(_d2(tri_pts[i], tri_pts[(i+1) % 3]) > m2
                       for i in range(3)):
                    info["filtered_tris"] += 1
                    continue
            idx = []
            for k in range(3):
                p = corners[t0 + k][0]
                raw_seen += 1
                if weld_eps > 0.0:
                    key = (round(p[0] / weld_eps), round(p[1] / weld_eps),
                           round(p[2] / weld_eps))
                else:
                    key = p
                j = vmap.get(key)
                if j is None:
                    j = len(verts)
                    vmap[key] = j
                    verts.append(p)
                idx.append(j)
            if idx[0] == idx[1] or idx[1] == idx[2] or idx[0] == idx[2]:
                info["filtered_tris"] += 1
                continue
            # Welding can produce repeats of the same triangle. Mesh.validate()
            # would delete them and the per-corner normals would no longer
            # line up, costing the whole part its CAD shading.
            tkey = tuple(sorted(idx))
            if tkey in seen:
                info["filtered_tris"] += 1
                continue
            seen.add(tkey)
            tris.append(tuple(idx))
            loops.extend(corners[t0 + k][1] for k in range(3))
        info["welded_verts"] += raw_seen - len(verts) if weld_eps > 0 else 0
        has_all_n = want_normals and loops and all(
            n is not None for n in loops)
        return {"verts": verts, "tris": tris,
                "loop_normals": loops if has_all_n else None}

    def extract_all_glb():
        """Every prototype through OCCT's glTF writer in one C++ pass."""
        from OCP.RWGltf import RWGltf_CafWriter
        from OCP.RWMesh import RWMesh_CoordinateSystemConverter
        from OCP.Message import Message_ProgressRange
        try:
            from OCP.TColStd import TColStd_IndexedDataMapOfStringString as FI
        except ImportError:  # OCP 8
            from OCP.collections import (
                IndexedDataMap_TCollection_AsciiString_TCollection_AsciiString
                as FI)
        if want_normals:
            for shape in protos.values():
                exp = TopExp_Explorer(shape, TopAbs_FACE)
                while exp.More():
                    face = as_face(exp.Current())
                    tri = BRep_Tool.Triangulation_s(face, TopLoc_Location())
                    if tri is not None:
                        try:
                            BRepLib_ToolTriangulatedShape.ComputeNormals_s(
                                face, tri)
                        except Exception:
                            pass
                    exp.Next()
            lap("normals")
        tmp = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
        tst = XCAFDoc_DocumentTool.ShapeTool_s(tmp.Main())
        keys, b = list(protos), BRep_Builder()
        for k in keys:
            # A location-free compound keeps each part one simple shape and
            # bakes any placement inside the part into its vertices.
            c = TopoDS_Compound()
            b.MakeCompound(c)
            b.Add(c, protos[k])
            tst.AddShape(c, False, False)
        fd, glb = tempfile.mkstemp(suffix=".glb", prefix="step_import_")
        os.close(fd)
        try:
            w = RWGltf_CafWriter(TCollection_AsciiString(glb), True)
            # Undefined units and axes: write the CAD coordinates as they are
            w.SetCoordinateSystemConverter(RWMesh_CoordinateSystemConverter())
            w.SetMergeFaces(True)
            w.SetParallel(True)
            if not w.Perform(tmp, FI(), Message_ProgressRange()):
                raise RuntimeError("glTF writer failed")
            lap("glTF write")
            js, binary = _glb_read(glb)
        finally:
            try:
                os.remove(glb)
            except OSError:
                pass
        roots_ = js["scenes"][js.get("scene", 0)]["nodes"]
        if len(roots_) != len(keys):
            raise RuntimeError("glTF has %d roots for %d parts"
                               % (len(roots_), len(keys)))
        out = {}
        for k, root in zip(keys, roots_):
            P, N, I = _glb_part(js, binary, root)
            out[k] = _weld_filter(P, N, I, max_edge, weld_eps, want_normals,
                                  info)
        return out

    def read_structure():
        """Parse and transfer the STEP file, then walk its assembly.
        Returns (tree, protos, uses). Nodes keep both the instance and the
        product name ("inst"/"prod") so a cached tree serves either choice."""
        reader = STEPCAFControl_Reader()
        reader.SetColorMode(True)
        reader.SetNameMode(True)
        if reader.ReadFile(path) != IFSelect_RetDone:
            raise RuntimeError("Failed to read STEP file: %s" % path)
        lap("parse")
        doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
        if not reader.Transfer(doc):
            raise RuntimeError("Failed to transfer STEP data")
        lap("transfer")
        st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
        protos, uses = {}, {}  # entry -> part shape, placed instance count

        def walk(label):
            ref = TDF_Label()
            target = label
            if st.IsReference_s(label):
                st.GetReferredShape_s(label, ref)
                target = ref
            t = st.GetLocation_s(label).Transformation()
            node = {"inst": label_name(label), "prod": label_name(target),
                    "matrix": [[t.Value(r, c) for c in range(1, 5)]
                               for r in range(1, 4)],
                    "children": [], "mesh_key": None,
                    "color": shape_color(target) or shape_color(label)}
            if st.IsAssembly_s(target):
                comps = TDF_LabelSequence()
                st.GetComponents_s(target, comps)
                for i in range(1, comps.Length() + 1):
                    node["children"].append(walk(comps.Value(i)))
            else:
                key = entry_of(target)
                if key not in protos:
                    protos[key] = st.GetShape_s(target)
                uses[key] = uses.get(key, 0) + 1
                node["mesh_key"] = key
            return node

        roots = TDF_LabelSequence()
        st.GetFreeShapes(roots)
        tree = [walk(roots.Value(i)) for i in range(1, roots.Length() + 1)]
        lap("structure")
        return tree, protos, uses

    tree = protos = uses = base = None
    if use_cache:
        try:
            import OCP
            base = _cache_base(path, getattr(OCP, "__version__", "?"))
            got = _cache_load(base)
            if got:
                tree, protos, uses = got
                info["cache"] = "hit"
                lap("cache read")
        except Exception as e:
            log("[STEP Importer] read cache unusable: %s" % e)
            tree = None
    if tree is None:
        tree, protos, uses = read_structure()
        if base:
            try:
                _cache_save(base, tree, protos, uses)
                info["cache"] = "saved"
            except Exception as e:
                log("[STEP Importer] could not cache the read file: %s" % e)
            lap("cache save")

    def name_nodes(node):
        inst, prod = node.pop("inst"), node.pop("prod")
        pick = (prod or inst) if name_source == 'PRODUCT' else (inst or prod)
        node["name"] = pick or "Part"
        for ch in node["children"]:
            name_nodes(ch)

    for node in tree:
        name_nodes(node)
    if heal == 'ALL':
        for key in protos:
            protos[key] = healed(protos[key])
        lap("heal")

    # Mesh every part in one parallel pass. Clean first: OCCT keeps an
    # existing triangulation when asked for a coarser one.
    def compound():
        c = TopoDS_Compound()
        b = BRep_Builder()
        b.MakeCompound(c)
        for shape in protos.values():
            b.Add(c, shape)
        return c

    everything = [compound()]
    meshed_at = [None]
    fixed = set()  # parts already healed

    def mesh_all(lin, ang):
        if meshed_at[0] == (lin, ang):
            return
        rad = math.radians(ang)
        BRepTools.Clean_s(everything[0])
        try_mesh(everything[0], lin, rad, True)
        # One face OCCT can't mesh can make it drop the whole compound while
        # still reporting success (an 815 MB test file: 0 of 269k faces meshed). Re-mesh
        # every part left with bare faces on its own, heal it if it still
        # fails (most parts never need ShapeFix, and when the compound pass
        # aborts, every part looks bare), then mesh what is left face by face.
        remeshed, bare, healed_now = 0, 0, 0
        for key in list(protos):
            shape = protos[key]
            if not bare_faces(shape):
                continue
            remeshed += 1
            BRepTools.Clean_s(shape)
            try_mesh(shape, lin, rad, True)
            if heal == 'AUTO' and key not in fixed and bare_faces(shape):
                fixed.add(key)
                shape = protos[key] = healed(shape)
                healed_now += 1
                BRepTools.Clean_s(shape)
                try_mesh(shape, lin, rad, True)
            for face in bare_faces(shape):
                try_mesh(face, lin, rad, False)
            bare += len(bare_faces(shape))
        if healed_now:
            everything[0] = compound()  # later passes mesh the healed parts
        if remeshed:
            log("[STEP Importer] %d of %d parts meshed separately (%d healed),"
                " %d faces could not be meshed"
                % (remeshed, len(protos), healed_now, bare))
        info["unmeshed_faces"] = bare
        info["healed_parts"] = len(fixed) if heal == 'AUTO' else (
            len(protos) if heal == 'ALL' else 0)
        meshed_at[0] = (lin, ang)

    if max_tris > 0:
        def count_at(lin, ang):
            mesh_all(lin, ang)
            n = sum(tri_count(s) * (uses[k] if count_mode == 'RENDERED'
                                    else 1)
                    for k, s in protos.items())
            log("[STEP Importer] budget trial: chord %.3f mm, angle %.1f "
                "deg -> %d triangles" % (lin, ang, n))
            return n

        c, n, passes, fits = _fit_budget(count_at, lin_defl, ang_defl,
                                         max_tris)
        lin_defl, ang_defl = _coarsen(lin_defl, ang_defl, c)
        info["budget"] = {"max": max_tris, "mode": count_mode, "tris": n,
                          "passes": passes, "fits": fits}
    mesh_all(lin_defl, ang_defl)
    lap("mesh")
    info["chord"], info["angle"] = lin_defl, ang_defl
    meshes = None
    if fast and np is not None:
        saved = dict(info)
        try:
            meshes = extract_all_glb()
        except Exception as e:
            info.update(saved)
            log("[STEP Importer] fast mesh path failed (%s), using the "
                "Python one" % e)
    if meshes is None:
        meshes = {k: extract(s) for k, s in protos.items()}
    lap("extract")
    log("[STEP Importer] " + ", ".join(
        "%s %.1f s" % kv for kv in info["timings"].items()))
    return tree, meshes, info


def step_file_info(path):
    """Detect STEP schema flavor and originating CAD system from the header.
    Pure text scan of the first 8 KB; never fails the import."""
    flavor, origin = "unknown schema", ""
    try:
        import re as _re
        with open(path, "r", errors="replace") as f:
            head = f.read(8192)
        m = _re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", head)
        if m:
            s = m.group(1).upper()
            if "AUTOMOTIVE_DESIGN" in s:
                flavor = "AP214"
            elif "CONFIG_CONTROL" in s or "CONFIGURATION_CONTROL" in s:
                flavor = "AP203"
            elif "AP242" in s:
                flavor = "AP242"
            else:
                flavor = s.split("{")[0].strip()[:40]
        m = _re.search(r"FILE_NAME\s*\((.*?)\)\s*;", head, _re.DOTALL)
        if m:
            strings = _re.findall(r"'([^']*)'", m.group(1))
            if len(strings) >= 2 and strings[-2].strip():
                origin = strings[-2].strip()  # originating_system field
    except Exception:
        pass
    return flavor, origin


def _d2(p, q):
    return (p[0]-q[0])**2 + (p[1]-q[1])**2 + (p[2]-q[2])**2


@contextlib.contextmanager
def _full_speed():
    """Keep Windows from throttling Blender while an import runs.
    Windows power throttling (EcoQoS) slows an unfocused Blender more than
    2x, and people switch windows during a long import. The previous
    setting is restored afterwards (another add-on may have set it)."""
    restore = None
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes as w

            class _State(ctypes.Structure):
                _fields_ = [("Version", w.ULONG), ("ControlMask", w.ULONG),
                            ("StateMask", w.ULONG)]

            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = w.HANDLE
            for fn in (k32.GetProcessInformation, k32.SetProcessInformation):
                fn.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p,
                               w.DWORD]
                fn.restype = w.BOOL
            proc, cls = k32.GetCurrentProcess(), 4  # ProcessPowerThrottling
            old = _State(1, 0, 0)
            had = k32.GetProcessInformation(proc, cls, ctypes.byref(old),
                                            ctypes.sizeof(old))
            new = _State(1, 1, 0)  # EXECUTION_SPEED: controlled, off
            if k32.SetProcessInformation(proc, cls, ctypes.byref(new),
                                         ctypes.sizeof(new)) and had:
                restore = (k32, proc, cls, old, ctypes)
        except Exception:
            restore = None
    try:
        yield
    finally:
        if restore:
            k32, proc, cls, old, ctypes = restore
            try:
                k32.SetProcessInformation(proc, cls, ctypes.byref(old),
                                          ctypes.sizeof(old))
            except Exception:
                pass


def _box_uvs(meshes):
    """UVs from each face's dominant axis, in scene units: a tiling texture
    keeps one real-world size on every part."""
    for me in meshes:
        n = len(me.polygons)
        if not n:
            continue
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        fn = np.empty(n * 3, np.float32)
        me.polygons.foreach_get("normal", fn)
        start = np.empty(n, np.int32)
        me.polygons.foreach_get("loop_start", start)
        total = np.empty(n, np.int32)
        me.polygons.foreach_get("loop_total", total)
        axis = np.zeros(len(me.loops), np.int8)
        axis[_loop_ranges(start, total)] = np.repeat(
            np.abs(fn.reshape(-1, 3)).argmax(1), total)
        p = co.reshape(-1, 3)[vi]
        uv = np.where((axis == 0)[:, None], p[:, [1, 2]],
                      np.where((axis == 1)[:, None], p[:, [0, 2]],
                               p[:, [0, 1]]))
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv.astype(np.float32).ravel())


def _loop_ranges(start, total):
    """Corner indices of every polygon, polygon by polygon, vectorized."""
    ends = np.cumsum(total)
    offs = np.repeat(start - (ends - total), total)
    return np.arange(ends[-1]) + offs


# ----------------------------------------------------------------------------
# Dependency management
# ----------------------------------------------------------------------------

def _modules_dir():
    return bpy.utils.user_resource('SCRIPTS', path="modules", create=True)


# The kernel the importer is measured and tested on (two large machine assemblies). OCP 8 also
# works; the range is the fallback for a Python with no 7.9.3 wheel.
_OCP_PIN = "cadquery-ocp==7.9.3.1.1"
_OCP_REQUIREMENT = "cadquery-ocp>=7.9,<9"
_TRASH = ".stepimp_replaced"  # old package files set aside by the installer


def _ocp_available():
    try:
        importlib.import_module("OCP.STEPCAFControl")
        return True
    except ImportError:
        return False


def _ocp_version():
    try:
        return getattr(importlib.import_module("OCP"), "__version__", "?")
    except ImportError:
        return None


def _dist_files(site, dist_info):
    """[(path relative to site, size or None)] from a dist-info RECORD."""
    import csv
    out = []
    try:
        with open(os.path.join(site, dist_info, "RECORD"), encoding="utf-8",
                  newline="") as f:
            for row in csv.reader(f):
                if row and not row[0].startswith(".."):
                    out.append((row[0].replace("\\", "/"),
                                int(row[2]) if len(row) > 2 and row[2]
                                else None))
    except (OSError, ValueError):
        return []
    return out


def _dist_intact(site, dist_info):
    """True if every file the RECORD lists is there at its recorded size."""
    files = _dist_files(site, dist_info)
    if not files:
        return False
    for rel, size in files:
        try:
            if size is not None and \
                    os.path.getsize(os.path.join(site, rel)) != size:
                return False
        except OSError:
            return False
    return True


def _empty_trash(target):
    """Delete package files set aside earlier. Files a running Blender still
    has loaded can't be deleted yet; they go on a later start."""
    import shutil
    trash = os.path.join(target, _TRASH)
    if not os.path.isdir(trash):
        return
    for d in os.listdir(trash):
        shutil.rmtree(os.path.join(trash, d), ignore_errors=True)
    try:
        os.rmdir(trash)
    except OSError:
        pass


def _install_kernel(py, target, log=print):
    """pip-install the CAD kernel into target (Blender's shared user modules
    folder) without deleting files a running Blender has loaded.

    `pip install --upgrade --target` deletes each old package folder before
    moving the new one in. Windows refuses to delete a loaded .pyd, and
    Blender always has numpy loaded from this folder, so pip stopped half way
    and left numpy and OCP gutted. Here pip installs into an empty staging
    folder instead. Packages already present at the same version and intact
    are left alone; the rest are swapped in by renaming the old copy aside
    (Windows allows renaming a loaded file, only not deleting it).

    Returns (installed, kept, needs_restart)."""
    import shutil
    os.makedirs(target, exist_ok=True)
    _empty_trash(target)
    subprocess.run([py, "-m", "ensurepip", "--upgrade"], check=False,
                   capture_output=True)

    def project(dist_info):
        return re.sub(r"[-_.]+", "-",
                      dist_info[:-10].rsplit("-", 1)[0]).lower()

    old = [d for d in os.listdir(target) if d.endswith(".dist-info")]
    # Repair, don't upgrade: hold every package already in the folder (other
    # add-ons may share them) at its installed version, unless pip can't.
    constraints = None
    try:
        from pip._vendor.packaging.version import Version
        newest = {}
        for d in old:
            ver = d[:-10].rsplit("-", 1)[1]
            if project(d).startswith("cadquery-ocp"):
                continue
            if project(d) not in newest or \
                    Version(ver) > Version(newest[project(d)]):
                newest[project(d)] = ver
        if newest:
            fd, constraints = tempfile.mkstemp(prefix="stepimp_", suffix=".txt")
            with os.fdopen(fd, "w") as f:
                f.write("".join("%s==%s\n" % kv for kv in newest.items()))
    except Exception:
        constraints = None
    # Staging next to target keeps every move on the same drive (a rename).
    stage = tempfile.mkdtemp(prefix="stepimp_pip_",
                             dir=os.path.dirname(os.path.abspath(target)))
    try:
        attempts = ([(_OCP_PIN, constraints)] if constraints else []) + \
            [(_OCP_PIN, None), (_OCP_REQUIREMENT, None)]
        for req, cons in attempts:
            shutil.rmtree(stage, ignore_errors=True)
            os.makedirs(stage, exist_ok=True)
            r = subprocess.run(
                [py, "-m", "pip", "install", "--target", stage,
                 "--disable-pip-version-check", "--no-warn-script-location"]
                + (["--constraint", cons] if cons else []) + [req],
                capture_output=True, text=True)
            if r.returncode == 0:
                break
            log("[STEP Importer] pip could not install %s%s: %s"
                % (req, " at the installed versions" if cons else "",
                   r.stderr.strip()[-300:]))
        else:
            raise RuntimeError("pip failed: " + r.stderr.strip()[-400:])

        new = sorted(d for d in os.listdir(stage) if d.endswith(".dist-info"))
        owners = {}  # top-level name -> dist-infos whose files sit under it
        for d in new:
            owners.setdefault(d, set()).add(d)
            for rel, _ in _dist_files(stage, d):
                owners.setdefault(rel.split("/")[0], set()).add(d)
        kept = [d for d in new if d in old and _dist_intact(target, d)]
        installed = [d for d in new if d not in kept]
        trash = os.path.join(target, _TRASH, time.strftime("%Y%m%d-%H%M%S"))
        moved = []

        def set_aside(path):
            dest = os.path.join(trash, os.path.relpath(path, target))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            os.replace(path, dest)
            moved.append(os.path.normcase(os.path.abspath(path)))

        # Other versions' metadata left by earlier installs (stale).
        fresh = {project(d) for d in new}
        for d in old:
            if project(d) in fresh and d not in new:
                set_aside(os.path.join(target, d))
        for item in os.listdir(stage):
            own = owners.get(item, set())
            if own and own <= set(kept):
                continue  # same version already there and intact
            src, dst = os.path.join(stage, item), os.path.join(target, item)
            if os.path.isdir(src) and len(own) != 1:
                # Shared folder (bin, share): merge file by file.
                for root, _, files in os.walk(src):
                    for f in files:
                        s = os.path.join(root, f)
                        t = os.path.join(target, os.path.relpath(s, stage))
                        os.makedirs(os.path.dirname(t), exist_ok=True)
                        if os.path.exists(t):
                            set_aside(t)
                        os.replace(s, t)
            else:
                if os.path.lexists(dst):
                    set_aside(dst)
                os.replace(src, dst)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if constraints:
            try:
                os.remove(constraints)
            except OSError:
                pass
    # Anything this Blender already loaded from a replaced package keeps
    # running the old copy until a restart.
    needs_restart = any(
        os.path.normcase(os.path.abspath(f)).startswith(tuple(
            m + os.sep for m in moved)) or
        os.path.normcase(os.path.abspath(f)) in moved
        for f in (getattr(mod, "__file__", None)
                  for mod in list(sys.modules.values())) if f)
    _empty_trash(target)
    return installed, kept, needs_restart


class STEPIMPORT_OT_install_deps(bpy.types.Operator if _IN_BLENDER else object):
    bl_idname = "stepimport.install_deps"
    bl_label = "Install CAD Kernel (OCP, ~250 MB download)"
    bl_description = ("Downloads Open CASCADE Python bindings (cadquery-ocp) "
                      "into Blender's user modules folder. Needs internet. "
                      "Also repairs a damaged install")

    def execute(self, context):
        target = _modules_dir()
        try:
            installed, kept, restart = _install_kernel(sys.executable, target)
        except Exception as e:
            self.report({'ERROR'}, "Install failed: %s" % e)
            return {'CANCELLED'}
        if target not in sys.path:
            sys.path.append(target)
        importlib.invalidate_caches()
        done = "%d packages installed, %d already up to date" % (
            len(installed), len(kept))
        if restart or not _ocp_available():
            self.report({'WARNING'}, done + ". Restart Blender to finish.")
        else:
            self.report({'INFO'}, done + ". STEP import is ready (OCP %s)."
                        % _ocp_version())
        return {'FINISHED'}


class STEPIMPORT_preferences(bpy.types.AddonPreferences if _IN_BLENDER else object):
    bl_idname = __name__

    def draw(self, context):
        col = self.layout.column()
        if _ocp_available():
            col.label(text="CAD kernel (OCP %s): installed" % _ocp_version(),
                      icon='CHECKMARK')
            col.operator("stepimport.install_deps",
                         text="Repair / Reinstall CAD Kernel", icon='FILE_REFRESH')
        else:
            col.label(text="CAD kernel (OCP): NOT installed", icon='ERROR')
            col.label(text="Click below once. Downloads ~250 MB. "
                           "Restart Blender afterwards if import fails.")
            col.operator("stepimport.install_deps", icon='IMPORT')


# ----------------------------------------------------------------------------
# Import operator
# ----------------------------------------------------------------------------

_import_bases = (bpy.types.Operator, ImportHelper) if _IN_BLENDER else (object,)


class STEPIMPORT_OT_import(*_import_bases):
    bl_idname = "import_scene.step_ocp"
    bl_label = "Import STEP"
    bl_options = {'REGISTER', 'UNDO'}

    if _IN_BLENDER:
        filename_ext = ".step"
        filter_glob: StringProperty(default="*.step;*.stp", options={'HIDDEN'})
        lin_defl: FloatProperty(
            name="Chord Tolerance (mm)", default=0.2, min=0.001, max=10.0,
            description="Max distance between mesh and true surface. "
                        "Lower = more triangles")
        ang_defl: FloatProperty(
            name="Angle Tolerance (deg)", default=20.0, min=1.0, max=60.0,
            description="Max angle between adjacent triangles")
        use_tri_budget: BoolProperty(
            name="Limit Triangles", default=False,
            description="Test-tessellate and coarsen the chord and angle "
                        "tolerance until the import fits the triangle "
                        "budget. The values above are the finest allowed")
        max_tris: IntProperty(
            name="Max Triangles", default=1000000, min=1000,
            soft_max=20000000, step=10000,
            description="Triangle budget for the whole import")
        budget_count: EnumProperty(
            name="Count", default='RENDERED',
            items=[('RENDERED', "All Instances (rendered)",
                    "Count every placed copy of a part. What a viewer or "
                    "headset draws"),
                   ('UNIQUE', "Unique Parts (stored)",
                    "Count each part's mesh once. What a GLB stores when "
                    "copies share their mesh")])
        unit_scale: EnumProperty(
            name="Units", default='MM',
            items=[('MM', "mm to meters (x0.001)",
                    "STEP data in mm, Blender scene in meters"),
                   ('RAW', "Keep raw values (x1.0)", "1 mm = 1 unit")])
        use_colors: BoolProperty(
            name="Import Colors as Materials", default=True)
        heal_mode: EnumProperty(
            name="Heal Geometry", default='AUTO',
            items=[('AUTO', "Parts That Fail to Mesh",
                    "Run OCCT ShapeFix only on parts that come out of "
                    "meshing with missing faces, then mesh them again. "
                    "Same result as healing everything, much faster"),
                   ('ALL', "All Parts",
                    "Run ShapeFix on every part before meshing (slow on "
                    "big files)"),
                   ('OFF', "Off", "Never repair geometry")])
        use_cache: BoolProperty(
            name="Cache Read File", default=True,
            description="Keep the parsed file in the temp folder so "
                        "importing the same unchanged file again (e.g. with "
                        "other tolerances) skips the slow STEP read. The "
                        "3 most recently used files are kept")
        max_edge: FloatProperty(
            name="Max Triangle Edge (mm)", default=0.0, min=0.0,
            description="Drop triangles with an edge longer than this. "
                        "0 = off. Backstop against spike artifacts")
        weld: FloatProperty(
            name="Weld Distance (mm)", default=0.001, min=0.0,
            description="Merge duplicate vertices within this distance "
                        "across CAD face borders. 0 = off")
        shading: EnumProperty(
            name="Shading", default='NORMALS',
            items=[('NORMALS', "CAD Normals (auto smooth)",
                    "Exact surface normals from the CAD kernel: smooth "
                    "curves, hard edges preserved automatically"),
                   ('FLAT', "Flat", "No smoothing")])
        name_source: EnumProperty(
            name="Object Names", default='PRODUCT',
            items=[('PRODUCT', "Product (part definitions)",
                    "Recommended. Avoids auto-generated NAUO instance ids"),
                   ('INSTANCE', "Instance (occurrences)",
                    "Use when the file has meaningful per-instance names")])
        gen_uvs: BoolProperty(
            name="Generate UVs", default=True,
            description="Give every unique mesh a UV map")
        uv_method: EnumProperty(
            name="UV Method", default='SMART',
            items=[('SMART', "Smart UV Project",
                    "Unwrap each part into its own 0-1 space. Slower on "
                    "files with many unique parts"),
                   ('BOX', "Box Projection (fast)",
                    "Project each face along its main axis in real-world "
                    "scale (1 UV unit per scene unit), so tiling textures "
                    "stay the same size on every part. Near-instant")])

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "lin_defl")
        layout.prop(self, "ang_defl")
        col = layout.column(heading="Triangle Budget")
        col.prop(self, "use_tri_budget")
        sub = col.column()
        sub.active = self.use_tri_budget
        sub.prop(self, "max_tris")
        sub.prop(self, "budget_count")
        for p in ("unit_scale", "use_colors", "heal_mode", "max_edge",
                  "weld", "shading", "name_source", "use_cache", "gen_uvs"):
            layout.prop(self, p)
        sub = layout.column()
        sub.active = self.gen_uvs
        sub.prop(self, "uv_method")

    def execute(self, context):
        if not _ocp_available():
            self.report({'ERROR'}, "CAD kernel not installed. Go to "
                        "Edit > Preferences > Add-ons > STEP Importer (OCP) "
                        "and click Install.")
            return {'CANCELLED'}
        with _full_speed():
            return self._import(context)

    def _import(self, context):
        try:
            roots, meshes, info = translate_step(
                self.filepath, self.lin_defl, self.ang_defl,
                heal=self.heal_mode, max_edge=self.max_edge,
                weld_eps=self.weld,
                want_normals=(self.shading == 'NORMALS'),
                name_source=self.name_source,
                max_tris=self.max_tris if self.use_tri_budget else 0,
                count_mode=self.budget_count, use_cache=self.use_cache)
        except Exception as e:
            self.report({'ERROR'}, "STEP read failed: %s" % e)
            return {'CANCELLED'}

        scale = 0.001 if self.unit_scale == 'MM' else 1.0
        coll = bpy.data.collections.new(
            os.path.splitext(os.path.basename(self.filepath))[0])
        context.scene.collection.children.link(coll)
        coll["step_chord_mm"] = info["chord"]
        coll["step_angle_deg"] = info["angle"]

        bmeshes, mats = {}, {}
        stats = {"objects": 0, "tris": 0, "rendered": 0}

        def material_for(rgb):
            key = tuple(round(v, 4) for v in rgb)
            if key not in mats:
                m = bpy.data.materials.new("CAD_%.2f_%.2f_%.2f" % key)
                m.use_nodes = True
                bsdf = m.node_tree.nodes.get("Principled BSDF")
                if bsdf:
                    bsdf.inputs["Base Color"].default_value = (*key, 1.0)
                m.diffuse_color = (*key, 1.0)
                mats[key] = m
            return mats[key]

        def mesh_for(key, name):
            if key not in bmeshes:
                data = meshes[key]
                me = bpy.data.meshes.new(name)
                verts, tris, ln = (data["verts"], data["tris"],
                                   data["loop_normals"])
                if np is not None and isinstance(verts, np.ndarray):
                    verts = (verts * scale).tolist()  # fast path: arrays
                    tris = tris.tolist()
                    ln = ln.tolist() if ln is not None else None
                else:
                    verts = [(v[0]*scale, v[1]*scale, v[2]*scale)
                             for v in verts]
                me.from_pydata(verts, [], tris)
                me.validate()
                me.update()
                if ln and len(me.loops) == len(ln):
                    me.polygons.foreach_set(
                        "use_smooth", [True] * len(me.polygons))
                    me.normals_split_custom_set(ln)
                bmeshes[key] = me
                stats["tris"] += len(data["tris"])
            return bmeshes[key]

        def to_matrix(m):
            return Matrix((
                (m[0][0], m[0][1], m[0][2], m[0][3]*scale),
                (m[1][0], m[1][1], m[1][2], m[1][3]*scale),
                (m[2][0], m[2][1], m[2][2], m[2][3]*scale),
                (0.0, 0.0, 0.0, 1.0)))

        def build(node, parent):
            if node["mesh_key"] is not None:
                obj = bpy.data.objects.new(
                    node["name"], mesh_for(node["mesh_key"], node["name"]))
                stats["rendered"] += len(obj.data.polygons)
                if self.use_colors and node["color"] and \
                        not obj.data.materials:
                    obj.data.materials.append(material_for(node["color"]))
            else:
                obj = bpy.data.objects.new(node["name"], None)
                obj.empty_display_size = 0.05
            obj.matrix_local = to_matrix(node["matrix"])
            obj.parent = parent
            coll.objects.link(obj)
            stats["objects"] += 1
            for ch in node["children"]:
                build(ch, obj)

        # Make and unwrap the unique meshes before the placed copies exist:
        # every UV operator call costs more the more objects the scene has.
        t0 = time.perf_counter()
        order, stack = [], list(reversed(roots))
        while stack:
            node = stack.pop()
            if node["mesh_key"] is not None and node["mesh_key"] not in bmeshes:
                mesh_for(node["mesh_key"], node["name"])
                order.append(bmeshes[node["mesh_key"]])
            stack.extend(reversed(node["children"]))
        t1 = time.perf_counter()
        if self.gen_uvs:
            if self.uv_method == 'BOX' and np is not None:
                _box_uvs(order)
            else:
                self._smart_uvs(context, coll, order)
        t2 = time.perf_counter()

        for r in roots:
            build(r, None)
        print("[STEP Importer] blender meshes %.1f s, UVs %.1f s, objects "
              "%.1f s" % (t1 - t0, t2 - t1, time.perf_counter() - t2))

        flavor, origin = step_file_info(self.filepath)
        tag = flavor + (", " + origin if origin else "")
        print("[STEP Importer] %s | %s" % (os.path.basename(self.filepath),
                                           tag))
        msg = "[%s] Imported %d objects, %d triangles (%d unique)" % (
            tag, stats["objects"], stats["rendered"], stats["tris"])
        if info["cache"] == "hit":
            msg += ", read from cache"
        if info["welded_verts"]:
            msg += ", %d duplicate verts welded" % info["welded_verts"]
        if info["filtered_tris"]:
            msg += ", %d spike/degenerate tris removed" % info["filtered_tris"]
        level = 'INFO'
        if info["unmeshed_faces"]:
            level = 'WARNING'
            msg += (", %d CAD faces could not be meshed and are missing"
                    % info["unmeshed_faces"])
        b = info["budget"]
        if b:
            used = "chord %.3g mm, angle %.3g deg" % (info["chord"],
                                                      info["angle"])
            if not b["fits"]:
                level = 'WARNING'
                msg += (". Budget %d NOT reachable: coarsest tessellation "
                        "(%s) still gives %d" % (b["max"], used, b["tris"]))
            elif b["passes"] == 1:
                msg += ". Within %d budget at your settings" % b["max"]
            else:
                msg += ". Fitted to %d budget: %s (%d test passes)" % (
                    b["max"], used, b["passes"])
        self.report({level}, msg)
        return {'FINISHED'}

    def _smart_uvs(self, context, coll, meshes):
        """Smart UV Project each mesh on its own, through temporary objects
        that are the only new objects in the scene at this point."""
        vl = context.view_layer
        for o in vl.objects:
            o.select_set(False)
        prev_active = vl.objects.active
        temps = []
        try:
            for me in meshes:
                if me.polygons:
                    o = bpy.data.objects.new("_step_uv", me)
                    coll.objects.link(o)
                    temps.append(o)
            for obj in temps:
                vl.objects.active = obj
                obj.select_set(True)
                try:
                    bpy.ops.object.mode_set(mode='EDIT')
                    bpy.ops.mesh.select_all(action='SELECT')
                    bpy.ops.uv.smart_project(
                        angle_limit=math.radians(66.0), island_margin=0.001)
                except Exception:
                    pass
                finally:
                    try:
                        bpy.ops.object.mode_set(mode='OBJECT')
                    except Exception:
                        pass
                    obj.select_set(False)
        finally:
            if temps:
                bpy.data.batch_remove(temps)
            vl.objects.active = prev_active


# ----------------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------------

def _menu_func(self, context):
    self.layout.operator(STEPIMPORT_OT_import.bl_idname,
                         text="STEP CAD (.step/.stp)")


_classes = ()
if _IN_BLENDER:
    _classes = (STEPIMPORT_OT_install_deps,
                STEPIMPORT_preferences,
                STEPIMPORT_OT_import)


def register():
    mods = _modules_dir()
    if mods not in sys.path:
        sys.path.append(mods)
    try:
        _empty_trash(mods)  # leftovers of a kernel install, now unlocked
    except Exception:
        pass
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(_menu_func)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu_func)
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__" and _IN_BLENDER:
    register()
