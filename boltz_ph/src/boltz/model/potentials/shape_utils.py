"""
Utilities for generating simple OBJ mesh shapes for ShapeContainerPotential.

Usage:
    python shape_utils.py --shape sphere --radius 20 --out my_sphere.obj
    python shape_utils.py --shape ellipsoid --a 30 --b 20 --c 15 --out my_ellipsoid.obj
    python shape_utils.py --shape capsule --radius 10 --height 40 --out my_capsule.obj
"""

import argparse
import numpy as np
from pathlib import Path


def _write_obj(vertices: np.ndarray, faces: np.ndarray, path: str):
    """Write vertices and triangular faces to an OBJ file."""
    path = Path(path)
    with open(path, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for face in faces:
            # OBJ is 1-indexed
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
    print(f"Saved: {path}  ({len(vertices)} vertices, {len(faces)} faces)")


def make_sphere(radius: float = 20.0, subdivisions: int = 4) -> tuple:
    """Icosphere of given radius."""
    try:
        import trimesh
        mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
        return np.array(mesh.vertices), np.array(mesh.faces)
    except ImportError:
        return _sphere_numpy(radius, n_lat=32, n_lon=32)


def _sphere_numpy(radius, n_lat=32, n_lon=32):
    verts, faces = [], []
    for i in range(n_lat + 1):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2 * np.pi * j / n_lon
            x = radius * np.sin(theta) * np.cos(phi)
            y = radius * np.sin(theta) * np.sin(phi)
            z = radius * np.cos(theta)
            verts.append([x, y, z])
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * n_lon + j
            b = i * n_lon + (j + 1) % n_lon
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + (j + 1) % n_lon
            faces += [[a, b, c], [b, d, c]]
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def make_ellipsoid(a: float = 30.0, b: float = 20.0, c: float = 15.0,
                   subdivisions: int = 4) -> tuple:
    """Ellipsoid with semi-axes a, b, c (Å)."""
    verts, faces = make_sphere(radius=1.0, subdivisions=subdivisions)
    verts = verts * np.array([a, b, c])
    return verts, faces


def make_capsule(radius: float = 10.0, height: float = 40.0,
                 subdivisions: int = 3) -> tuple:
    """Capsule (cylinder + two hemispherical caps) aligned along Z axis."""
    try:
        import trimesh
        mesh = trimesh.creation.capsule(radius=radius, height=height,
                                        count=[subdivisions * 8, subdivisions * 4])
        return np.array(mesh.vertices), np.array(mesh.faces)
    except ImportError:
        raise RuntimeError("trimesh required for capsule generation")


SHAPES = {
    "sphere": make_sphere,
    "ellipsoid": make_ellipsoid,
    "capsule": make_capsule,
}


def generate_shape(shape: str, out: str, **kwargs) -> Path:
    """Generate a shape mesh and save as OBJ. Returns the output path."""
    if shape not in SHAPES:
        raise ValueError(f"Unknown shape '{shape}'. Choose from: {list(SHAPES)}")
    verts, faces = SHAPES[shape](**kwargs)
    _write_obj(verts, faces, out)
    return Path(out)


def main():
    parser = argparse.ArgumentParser(description="Generate simple OBJ shapes for ShapeContainerPotential")
    parser.add_argument("--shape", choices=list(SHAPES), default="sphere",
                        help="Shape type (default: sphere)")
    parser.add_argument("--out", default="shape.obj", help="Output OBJ file path")
    parser.add_argument("--subdivisions", type=int, default=4,
                        help="Mesh refinement level (default: 4)")
    # sphere / ellipsoid
    parser.add_argument("--radius", type=float, default=20.0,
                        help="Radius in Å for sphere/capsule (default: 20)")
    # ellipsoid
    parser.add_argument("--a", type=float, default=30.0, help="Semi-axis a in Å (ellipsoid)")
    parser.add_argument("--b", type=float, default=20.0, help="Semi-axis b in Å (ellipsoid)")
    parser.add_argument("--c", type=float, default=15.0, help="Semi-axis c in Å (ellipsoid)")
    # capsule
    parser.add_argument("--height", type=float, default=40.0,
                        help="Cylinder height in Å (capsule)")
    args = parser.parse_args()

    kwargs = {"subdivisions": args.subdivisions}
    if args.shape == "sphere":
        kwargs["radius"] = args.radius
    elif args.shape == "ellipsoid":
        kwargs.update(a=args.a, b=args.b, c=args.c)
    elif args.shape == "capsule":
        kwargs.update(radius=args.radius, height=args.height)

    generate_shape(args.shape, args.out, **kwargs)


if __name__ == "__main__":
    main()
