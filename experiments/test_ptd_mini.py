"""Minimal PTD test"""
import numpy as np
from scipy.spatial import Delaunay
import time

print("PTD mini test starting...")
np.random.seed(42)
n = 50000
print(f"Generating {n} points...")
x = np.random.uniform(571573, 571732, n)
y = np.random.uniform(4186228, 4187551, n)
z = 400 + 30 * np.sin(x/50) + 20 * np.cos(y/80) + np.random.normal(0, 2, n)
# Add objects
is_obj = np.random.rand(n) < 0.15
z[is_obj] += np.random.uniform(3, 25, is_obj.sum())

xyz = np.column_stack([x, y, z])
print(f"Data ready: {n} points")

# PTD
cell_size = 10.0
dist_threshold = 1.0
angle_threshold_rad = np.deg2rad(10.0)

x_min, x_max = x.min(), x.max()
y_min, y_max = y.min(), y.max()
cols = int(np.ceil((x_max - x_min) / cell_size)) + 1
rows = int(np.ceil((y_max - y_min) / cell_size)) + 1
print(f"Grid: {rows}x{cols}")

col_idx = np.floor((x - x_min) / cell_size).astype(np.int64)
row_idx = np.floor((y - y_min) / cell_size).astype(np.int64)
np.clip(col_idx, 0, cols - 1, out=col_idx)
np.clip(row_idx, 0, rows - 1, out=row_idx)

grid_best_idx = np.full((rows, cols), -1, dtype=np.int64)
grid_min_z = np.full((rows, cols), np.inf)
for i in range(n):
    r, c = row_idx[i], col_idx[i]
    if z[i] < grid_min_z[r, c]:
        grid_min_z[r, c] = z[i]
        grid_best_idx[r, c] = i

seed_mask = np.zeros(n, dtype=bool)
valid_seeds = grid_best_idx[grid_best_idx >= 0]
seed_mask[valid_seeds] = True
print(f"Initial seeds: {seed_mask.sum()}")

ground_mask = seed_mask.copy()

for iteration in range(5):
    t0 = time.time()
    seed_xy = np.column_stack([x[ground_mask], y[ground_mask]])
    n_seeds = seed_xy.shape[0]
    if n_seeds < 3:
        print(f"  Too few seeds, stopping")
        break

    print(f"  Iter {iteration+1}: building TIN with {n_seeds} seeds...")
    tri = Delaunay(seed_xy)
    print(f"    TIN: {len(tri.simplices)} triangles, {tri.simplices.nbytes/1024:.0f} KB")

    unclassified = np.where(~ground_mask)[0]
    n_unclass = len(unclassified)
    print(f"    Unclassified: {n_unclass}")

    newly_ground = np.zeros(n_unclass, dtype=bool)
    batch_size = 50000

    for batch_start in range(0, n_unclass, batch_size):
        batch_end = min(batch_start + batch_size, n_unclass)
        batch_idx = unclassified[batch_start:batch_end]
        batch_xy = np.column_stack([x[batch_idx], y[batch_idx]])
        batch_z = z[batch_idx]

        simplex_idx = tri.find_simplex(batch_xy)
        in_hull = simplex_idx >= 0
        if not in_hull.any():
            continue

        in_hull_simplex = simplex_idx[in_hull]
        in_hull_xy = batch_xy[in_hull]
        in_hull_z = batch_z[in_hull]

        tri_vertices = tri.simplices[in_hull_simplex]
        v0 = seed_xy[tri_vertices[:, 0]]
        v1 = seed_xy[tri_vertices[:, 1]]
        v2 = seed_xy[tri_vertices[:, 2]]

        seed_z_all = z[ground_mask]
        v0_z = seed_z_all[tri_vertices[:, 0]]
        v1_z = seed_z_all[tri_vertices[:, 1]]
        v2_z = seed_z_all[tri_vertices[:, 2]]

        e1 = np.column_stack([v1 - v0, v1_z - v0_z])
        e2 = np.column_stack([v2 - v0, v2_z - v0_z])

        nx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
        ny = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
        nz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        norm = np.sqrt(nx*nx + ny*ny + nz*nz)
        norm = np.maximum(norm, 1e-12)

        px_x0 = in_hull_xy[:, 0] - v0[:, 0]
        py_y0 = in_hull_xy[:, 1] - v0[:, 1]
        pz_z0 = in_hull_z - v0_z
        dist_to_plane = np.abs(nx * px_x0 + ny * py_y0 + nz * pz_z0) / norm

        dist_ok = dist_to_plane < dist_threshold
        if not dist_ok.any():
            continue

        dist_ok_idx = np.where(dist_ok)[0]
        candidates_z = in_hull_z[dist_ok_idx]

        v0_z_ok = v0_z[dist_ok_idx]
        v1_z_ok = v1_z[dist_ok_idx]
        v2_z_ok = v2_z[dist_ok_idx]

        candidates_xy = in_hull_xy[dist_ok_idx]
        d0_z = candidates_z - v0_z_ok
        d1_z = candidates_z - v1_z_ok
        d2_z = candidates_z - v2_z_ok

        d0_xy = candidates_xy - v0[dist_ok_idx]
        d1_xy = candidates_xy - v1[dist_ok_idx]
        d2_xy = candidates_xy - v2[dist_ok_idx]

        d0_len = np.sqrt(d0_xy[:, 0]**2 + d0_xy[:, 1]**2 + d0_z**2)
        d1_len = np.sqrt(d1_xy[:, 0]**2 + d1_xy[:, 1]**2 + d1_z**2)
        d2_len = np.sqrt(d2_xy[:, 0]**2 + d2_xy[:, 1]**2 + d2_z**2)

        proj_dist = dist_to_plane[dist_ok_idx]
        sin0 = np.minimum(proj_dist / np.maximum(d0_len, 1e-12), 1.0)
        sin1 = np.minimum(proj_dist / np.maximum(d1_len, 1e-12), 1.0)
        sin2 = np.minimum(proj_dist / np.maximum(d2_len, 1e-12), 1.0)

        min_angle = np.minimum(np.minimum(
            np.arcsin(sin0), np.arcsin(sin1)), np.arcsin(sin2))
        angle_ok = min_angle < angle_threshold_rad

        in_hull_indices = np.where(in_hull)[0]
        dist_ok_indices = in_hull_indices[dist_ok]
        final_indices = dist_ok_indices[angle_ok]
        newly_ground[batch_start + final_indices] = True

    n_new = newly_ground.sum()
    dt = time.time() - t0
    ground_mask[unclassified[newly_ground]] = True
    print(f"    +{n_new:>8,} new ground, total={ground_mask.sum():>9,} "
          f"({ground_mask.sum()/n*100:.1f}%), t={dt:.1f}s")

    if n_new == 0:
        print(f"  Converged!")
        break

print(f"\nFinal ground: {ground_mask.sum():,} ({ground_mask.sum()/n*100:.1f}%)")
print("PTD mini test PASSED")
