"""
==============================================================================
prepare_meshes.py - CAD STL meshes (URDF export) -> OBJ meshes the MJCF references
==============================================================================
The MJCF (assets/mjcf/ContinuumRobot_Native.xml) references base_link.obj, Elevator_Link.obj,
Base_Arm.obj, Dummy_Link1-15.obj and Seg1-15.obj. The CAD export ships them as binary STL
(ContinuumRobot_K22_URDF_V12/meshes, metres, link frames = the MJCF body frames).

Meshes above --max-faces triangles are simplified with a shape-preserving quadric decimation
(Base_Arm.STL: ~2M triangles, mostly six threaded ball screws). The result is checked against
the original surface: if any sampled point of the original is more than --max-dev-mm away
from the simplified mesh, the original mesh is kept, so the look in Isaac Sim never degrades.

    run.bat prepare_meshes.py                       (assets\\meshes_stl -> assets\\meshes)
    run.bat convert_mjcf_to_usd.py --visual-only     (builds continuum_visual.usda)
==============================================================================
"""

import argparse
import os

import numpy as np
import trimesh

TASK_DIR = os.path.dirname(os.path.abspath(__file__))


def max_deviation(original, simplified, n=80_000, seed=0):
    """Distance (m) from sampled vertices of the original mesh to the simplified surface."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(original.vertices), min(n, len(original.vertices)), replace=False)
    _, dist, _ = trimesh.proximity.closest_point(simplified, original.vertices[idx])
    return float(dist.max()), float(dist.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stl-dir", default=os.path.join(TASK_DIR, "assets", "meshes_stl"))
    p.add_argument("--out-dir", default=os.path.join(TASK_DIR, "assets", "meshes"))
    p.add_argument("--max-faces", type=int, default=300_000, help="simplify meshes with more triangles than this")
    p.add_argument("--max-dev-mm", type=float, default=0.5, help="keep the original if the simplified mesh "
                   "deviates more than this from it")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    stls = sorted(f for f in os.listdir(args.stl_dir) if f.lower().endswith(".stl"))
    if not stls:
        raise SystemExit(f"no STL files in {args.stl_dir}")
    for fname in stls:
        path, name = os.path.join(args.stl_dir, fname), os.path.splitext(fname)[0]
        mesh = trimesh.load_mesh(path, process=True)        # merges duplicate vertices
        n0, note = len(mesh.faces), ""
        if n0 > args.max_faces:
            import fast_simplification

            # agg=1: least aggressive collapse schedule - stops early rather than distorting thin parts
            v, f = fast_simplification.simplify(mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32),
                                                target_reduction=1.0 - args.max_faces / n0, agg=1)
            simple = trimesh.Trimesh(v, f, process=True)
            dmax, dmean = max_deviation(mesh, simple)
            if dmax * 1e3 <= args.max_dev_mm:
                mesh, note = simple, f"  deviation mean {dmean * 1e3:.3f} mm, max {dmax * 1e3:.3f} mm"
            else:
                note = f"  kept original (simplified deviates {dmax * 1e3:.2f} mm > {args.max_dev_mm} mm)"
        mesh.export(os.path.join(args.out_dir, f"{name}.obj"), file_type="obj", include_normals=False)
        print(f"{name:15s} faces {n0:8d} -> {len(mesh.faces):7d}   size {np.round(mesh.extents, 4)} m{note}")


if __name__ == "__main__":
    main()
