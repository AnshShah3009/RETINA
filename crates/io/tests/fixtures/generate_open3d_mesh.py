"""Writes open3d_mesh_binary.ply, the PLY fixture of ply_binary.rs.

Made with Open3D 0.20: python3 generate_open3d_mesh.py
"""

import pathlib

import open3d as o3d

mesh = o3d.geometry.TriangleMesh()
mesh.vertices = o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [1, 1, 0.5], [0, 1, -0.25]])
mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]])
mesh.vertex_normals = o3d.utility.Vector3dVector([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1]])
mesh.vertex_colors = o3d.utility.Vector3dVector([[1, 0, 0], [0, 0.5, 0], [0, 0, 1], [0.1, 0.2, 0.3]])
path = pathlib.Path(__file__).with_name("open3d_mesh_binary.ply")
o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False)
