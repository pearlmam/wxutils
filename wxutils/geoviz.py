# -*- coding: utf-8 -*-

import numpy as np
from numpy import cos,sin,tan,exp,sqrt
import functools
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

try:
    import trimesh
    from skimage import measure
    # needs module shapely, mapbox-earcut
    ENABLED = True
except ImportError:
    # silently ignore import errors
    ENABLED = False
    pass

def require_dependency(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not ENABLED:
            raise ImportError(f"'{func.__name__}' requires packages 'trimesh' and 'skimage'.")
        return func(*args, **kwargs)
    return wrapper

def plot_grid(x,z):
    plt.plot(x, z, color='black', alpha=0.2, linewidth=0.5)
    plt.plot(x.T, z.T, color='black', alpha=0.2, linewidth=0.5)

@require_dependency
def plot_impl(grid, func,enhanceFactor=1.0,fig=1,clear=True):
    dim = len(grid.upper_bound)
    xyz = [0] * 3
    lb = grid.lower_bound
    ub = grid.upper_bound
    nc = np.array(grid.number_of_cells)* enhanceFactor
    
    for i in range(dim):
        xyz[i] = np.linspace(lb[i], ub[i], int(nc[i])+1)

    if dim > 1: 
        # Create grid variables matching the names used inside your 'func' string
        x, z = np.meshgrid(xyz[0], xyz[1], indexing='ij')
        
        # Evaluate the implicit function string safely using local variables
        volume = eval(func)
        
        contours = measure.find_contours(volume, level=0.0)
        if len(contours) > 0:
            contour = contours[0]
            
            # Map index grid back to actual bounding box coordinates
            # Note: indexing='ij' means contour[:, 0] maps to axis 0 (x) and contour[:, 1] maps to axis 1 (z)
            scaled_x = np.interp(contour[:, 0], [0, nc[0]-1], [lb[0], ub[0]])
            scaled_z = np.interp(contour[:, 1], [0, nc[1]-1], [lb[1], ub[1]])
            
            plt.figure(fig,clear=clear)
            plot_grid(x,z)
            plt.plot(scaled_x, scaled_z, color='k', linewidth=1.5, label='Outline')

        
    elif dim > 2:
        x, y, z = np.meshgrid(xyz[0], xyz[1],xyz[2], indexing='ij')
        volume = eval(func)
    
    
        # 3. Extract isosurface using Marching Cubes
        verts, faces, normals, values = measure.marching_cubes(volume, level=0.0)
        
        # 4. Create the trimesh object
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        
        # Optional: check if the mesh is valid
        print(mesh.is_watertight)

@require_dependency
def plot_impl_trimesh(grid, func,fig=1,clear=True):
    dim = len(grid.upper_bound)
    xyz = [0] * 3
    lb = grid.lower_bound
    ub = grid.upper_bound
    nc = grid.number_of_cells
    
    for i in range(dim):
        xyz[i] = np.linspace(lb[i], ub[i], int(nc[i]))

    if dim > 1: 
        # Create grid variables matching the names used inside your 'func' string
        x, z = np.meshgrid(xyz[0], xyz[1], indexing='ij')
        
        # Evaluate the implicit function string safely using local variables
        volume = eval(func)
        
        contours = measure.find_contours(volume, level=0.0)
        if len(contours) > 0:
            contour = contours[0]
            
            # Map index grid back to actual bounding box coordinates
            # Note: indexing='ij' means contour[:, 0] maps to axis 0 (x) and contour[:, 1] maps to axis 1 (z)
            scaled_x = np.interp(contour[:, 0], [0, nc[0]-1], [lb[0], ub[0]])
            scaled_z = np.interp(contour[:, 1], [0, nc[1]-1], [lb[1], ub[1]])
            
            vertices_2d = np.column_stack((scaled_x, scaled_z))
        
            ## FIX: Form pairs of indices to close the loop (0->1, 1->2, ..., N-1->0)
            num_verts = len(vertices_2d)
            lines = []
            for i in range(num_verts):
                start_idx = i
                end_idx = (i + 1) % num_verts # Loops back to 0 at the end
                lines.append(trimesh.path.entities.Line([start_idx, end_idx]))

            # Initialize the 2D Path with closed entities
            path = trimesh.path.Path2D(entities=lines, vertices=vertices_2d)
            
            # This will now successfully compute the interior triangles
            tri_vertices, tri_faces = path.triangulate()
            
            # Check if triangles were successfully generated before plotting
            if len(tri_faces) == 0:
                print("Triangulation failed. Ensure the contour forms a clean closed loop.")
                return

            tri_x = tri_vertices[:, 0]
            tri_z = tri_vertices[:, 1]
            
            triangulation = mtri.Triangulation(tri_x, tri_z, tri_faces)
            # triangulation = mtri.Triangulation(scaled_x, scaled_z)
            
            plt.figure(fig,clear=clear)
            plot_grid(x,z)
            plt.triplot(triangulation, 'k-', linewidth=0.5)

        
    elif dim > 2:
        x, y, z = np.meshgrid(xyz[0], xyz[1],xyz[2], indexing='ij')
        volume = eval(func)
    
    
        # 3. Extract isosurface using Marching Cubes
        verts, faces, normals, values = measure.marching_cubes(volume, level=0.0)
        
        # 4. Create the trimesh object
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        
        # Optional: check if the mesh is valid
        print(mesh.is_watertight)

import numpy as np
from skimage import measure
import trimesh


def save_contours_to_vtk(contours_xz, path="output_outline.vtk", mode="lines"):
    """
    Save one or more 2D contours [(x1, z1), (x2, z2), ...] to a Legacy ASCII VTK PolyData file.
    """
    mode = mode.lower().strip()
    if mode not in ("lines", "polygons"):
        raise ValueError(f"Invalid mode '{mode}'. Choose 'lines' or 'polygons'.")

    all_points = []
    cells = []
    point_offset = 0

    for scaled_x, scaled_z in contours_xz:
        x = np.asarray(scaled_x, dtype=float)
        z = np.asarray(scaled_z, dtype=float)

        is_closed = len(x) > 2 and np.allclose([x[0], z[0]], [x[-1], z[-1]])
        if is_closed:
            x = x[:-1]
            z = z[:-1]

        num_pts = len(x)
        if num_pts < 2:
            continue

        for px, pz in zip(x, z):
            all_points.append((px, 0.0, pz))

        indices = list(range(point_offset, point_offset + num_pts))
        if mode == "lines" and is_closed:
            indices.append(point_offset)
        cells.append(indices)

        point_offset += num_pts

    total_pts = len(all_points)
    num_cells = len(cells)
    total_cell_ints = sum(1 + len(c) for c in cells)

    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Shape Outline Data\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")

        f.write(f"POINTS {total_pts} float\n")
        for px, py, pz in all_points:
            f.write(f"{px} {py} {pz}\n")

        section = "LINES" if mode == "lines" else "POLYGONS"
        f.write(f"\n{section} {num_cells} {total_cell_ints}\n")
        for c in cells:
            indices_str = " ".join(map(str, c))
            f.write(f"{len(c)} {indices_str}\n")

    print(f"Saved {num_cells} 2D contour(s) ({mode}) to {path}")


def save_trimesh_to_vtk(mesh, path="output_mesh.vtk"):
    """
    Save a 3D trimesh.Trimesh object directly to a Legacy ASCII VTK PolyData file.
    """
    verts = mesh.vertices
    faces = mesh.faces
    num_pts = len(verts)
    num_faces = len(faces)
    # Each triangle face row has: 1 (vertex count = 3) + 3 vertex indices = 4 integers
    total_face_ints = num_faces * 4

    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("3D Implicit Isosurface\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")

        f.write(f"POINTS {num_pts} float\n")
        for vx, vy, vz in verts:
            f.write(f"{vx} {vy} {vz}\n")

        f.write(f"\nPOLYGONS {num_faces} {total_face_ints}\n")
        for f0, f1, f2 in faces:
            f.write(f"3 {f0} {f1} {f2}\n")

    print(f"Saved 3D mesh ({num_pts} verts, {num_faces} faces) to {path}")


@require_dependency
def gen_impl_vtk(grid, func, enhanceFactor=1.0, path="output_outline.vtk", mode="lines"):
    dim = len(grid.upper_bound)
    lb = np.array(grid.lower_bound, dtype=float)
    ub = np.array(grid.upper_bound, dtype=float)
    nc = np.round(np.array(grid.number_of_cells) * enhanceFactor).astype(int)

    # Ensure odd grid point count on symmetric axes so 0.0 lands cleanly on a grid node
    for i in range(dim):
        if np.isclose(lb[i], -ub[i]) and nc[i] % 2 == 0:
            nc[i] += 1

    xyz = [np.linspace(lb[i], ub[i], nc[i]) for i in range(dim)]

    if dim == 2:
        x, z = np.meshgrid(xyz[0], xyz[1], indexing="ij")
        volume = eval(func)
        contours = measure.find_contours(volume, level=0.0)

        if len(contours) > 0:
            scaled_contours = []
            for contour in contours:
                scaled_x = np.interp(contour[:, 0], [0, nc[0] - 1], [lb[0], ub[0]])
                scaled_z = np.interp(contour[:, 1], [0, nc[1] - 1], [lb[1], ub[1]])
                scaled_contours.append((scaled_x, scaled_z))

            save_contours_to_vtk(scaled_contours, path=path, mode=mode)
        else:
            print("Warning: No 2D contours found at level=0.0")
        return None

    elif dim == 3:
        x, y, z = np.meshgrid(xyz[0], xyz[1], xyz[2], indexing="ij")
        volume = eval(func)

        verts, faces, normals, values = measure.marching_cubes(volume, level=0.0)

        # Map voxel indices back to physical bounding box coordinates
        for axis in range(3):
            verts[:, axis] = np.interp(verts[:, axis], [0, nc[axis] - 1], [lb[axis], ub[axis]])

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
        print(f"Mesh watertight: {mesh.is_watertight}")

        save_trimesh_to_vtk(mesh, path=path)
        return mesh

    else:
        raise ValueError(f"Unsupported grid dimension: {dim}. Expected 2 or 3.")
    
def save_clean_contour_to_vtk(scaled_x, scaled_z, path="output_perfect_outline.vtk"):
    num_pts = len(scaled_x)
    pts = np.column_stack((scaled_x, np.zeros(num_pts), scaled_z))
    
    # 1. Detect where the line jumps (where distance between points is large)
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    
    # Set a threshold slightly larger than your grid spacing
    # If a gap is larger than this, it's an artificial crossing jump
    threshold = (max(scaled_x) - min(scaled_x)) / 10.0 
    jump_indices = np.where(diffs > threshold)[0]
    
    # Split the point indices into separate independent lines
    line_segments = []
    start_idx = 0
    for jump in jump_indices:
        line_segments.append(list(range(start_idx, jump + 1)))
        start_idx = jump + 1
    line_segments.append(list(range(start_idx, num_pts)))
    
    # Calculate the exact size needed for the VTK connectivity table header
    # Total integers = (num of lines) + (sum of points in all lines)
    total_connectivity_entries = len(line_segments) + num_pts

    # 2. Write the formatted VTK file
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Clean Multi-Line Shape Outline\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        
        # Write coordinates
        f.write(f"POINTS {num_pts} float\n")
        for p in pts:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")
            
        # Write separate lines to break the interior connection
        f.write(f"\nLINES {len(line_segments)} {total_connectivity_entries}\n")
        for segment in line_segments:
            segment_str = " ".join(map(str, segment))
            f.write(f"{len(segment)} {segment_str}\n")
            
    print(f"Saved clean wireframe mesh with {len(line_segments)} separated lines.")



def heaviside(x1,x2):
    return np.heaviside(x1,x2)

def max(x1,x2=None):
    if x2 is None:
        return np.max(x1)
    else:
        return np.maximum(x1,x2)
