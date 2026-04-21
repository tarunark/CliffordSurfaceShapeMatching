"""
Simplified 3D Generalized Hough Transform — Radial (r, phi, theta) Formulation

Drops surface normal orientation from the R-table. Instead, each surface point
contributes a single entry: the distance and 3D direction (spherical angles)
from the surface point to the reference center-of-gravity (CoG).

This is the direct 3D analog of the 2D (r, theta) contour representation:
  - 2D: contour point → (r, theta) relative to centroid
  - 3D: surface point → (r, phi, theta) relative to CoG

Voting: for each test surface point, each R-table entry produces a candidate
CoG position = test_point + r * direction(phi, theta). Votes accumulate in
a 3D grid; the peak is the estimated CoG position.

Without normal-based indexing, we iterate all R-table entries per test point.
Subsampling the R-table to a fixed budget keeps this tractable.
"""

import numpy as np
import numba as nb
from numba import njit, prange
from scipy import ndimage as ndi
from sklearn.neighbors import NearestNeighbors


# ============================================================
# 1. Data Loading (reuse from HoughTransform3D)
# ============================================================

def readSegmentedObjectFull(fl, segment):
    """Load organ surface mesh from .npy file."""
    npDict = np.load(fl, allow_pickle=True)
    obj = npDict.item().get(segment)
    if obj is None:
        raise ValueError(f"Segment {segment} not found in {fl}")
    verts = obj['verts']
    faces = obj.get('faces', None)
    normals = obj.get('normals', None)
    return verts, faces, normals


def build_faces_from_knn(verts, k=6):
    """Build approximate triangulation from point cloud using k-NN."""
    nn = NearestNeighbors(n_neighbors=k, algorithm='kd_tree')
    nn.fit(verts)
    _, indices = nn.kneighbors(verts)
    faces = []
    seen = set()
    for i in range(len(verts)):
        nbrs = indices[i, 1:]
        for j in range(len(nbrs) - 1):
            tri = tuple(sorted([i, nbrs[j], nbrs[j + 1]]))
            if tri not in seen:
                seen.add(tri)
                faces.append(tri)
    return np.array(faces, dtype=np.int32)


# ============================================================
# 2. R-Table Construction (radial formulation)
# ============================================================

def compute_cog(verts, faces=None):
    """Compute center of gravity, area-weighted if faces are provided."""
    if faces is not None and len(faces) > 0:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = np.linalg.norm(cross, axis=1) * 0.5
        centroids = (v0 + v1 + v2) / 3.0
        total_area = areas.sum()
        if total_area > 1e-12:
            return (centroids * areas[:, None]).sum(axis=0) / total_area
    return verts.mean(axis=0)


def cart_to_spherical(vec):
    """Convert (N, 3) Cartesian vectors to (r, phi, theta).

    phi   : azimuth in [0, 2*pi)   — angle in x-y plane from +x
    theta : elevation in [0, pi]   — angle from +z axis
    """
    r = np.linalg.norm(vec, axis=1)
    safe_r = np.maximum(r, 1e-12)
    theta = np.arccos(np.clip(vec[:, 2] / safe_r, -1, 1))
    phi = np.arctan2(vec[:, 1], vec[:, 0])
    phi[phi < 0] += 2 * np.pi
    return r, phi, theta


def spherical_to_cart(r, phi, theta):
    """Convert spherical (r, phi, theta) to (N, 3) Cartesian vectors."""
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.column_stack([x, y, z])


def build_rtable_radial(verts, faces=None, max_entries=5000):
    """Build the radial R-table from a reference surface.

    For each surface point (or triangle centroid if faces given),
    stores the displacement to CoG as (r, phi, theta).

    Parameters
    ----------
    verts : (N, 3) float64
    faces : (M, 3) int32 or None
    max_entries : int – subsample to this many entries for tractability

    Returns
    -------
    rtable : dict with 'r', 'phi', 'theta', 'directions' (unit vectors)
    cog : (3,) center of gravity
    surface_points : (K, 3) the surface points used
    """
    cog = compute_cog(verts, faces)

    # Use triangle centroids if faces available, else raw vertices
    if faces is not None and len(faces) > 0:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        points = (v0 + v1 + v2) / 3.0
    else:
        points = verts.copy()

    # Subsample if too many
    if len(points) > max_entries:
        idx = np.linspace(0, len(points) - 1, max_entries, dtype=int)
        points = points[idx]

    # Displacement vectors from surface point TO CoG
    to_cog = cog - points
    r, phi, theta = cart_to_spherical(to_cog)

    # Unit direction vectors (for fast voting)
    valid = r > 1e-12
    directions = np.zeros_like(to_cog)
    directions[valid] = to_cog[valid] / r[valid, None]

    # Filter out degenerate points
    points = points[valid]
    r = r[valid]
    phi = phi[valid]
    theta = theta[valid]
    directions = directions[valid]

    rtable = {
        'r': r.astype(np.float64),
        'phi': phi.astype(np.float64),
        'theta': theta.astype(np.float64),
        'directions': directions.astype(np.float64),
    }
    return rtable, cog, points


def build_rtable_binned(rtable, n_r_bins=50):
    """Organize R-table entries into distance bins for optional distance-selective voting.

    Parameters
    ----------
    rtable : dict from build_rtable_radial
    n_r_bins : number of radial distance bins

    Returns
    -------
    binned : dict with 'bin_edges', 'bin_indices' (list of index arrays per bin),
             plus original rtable arrays
    """
    r = rtable['r']
    r_min, r_max = r.min(), r.max()
    bin_edges = np.linspace(r_min, r_max + 1e-6, n_r_bins + 1)
    bin_ids = np.digitize(r, bin_edges) - 1
    bin_ids = np.clip(bin_ids, 0, n_r_bins - 1)

    bin_indices = []
    for b in range(n_r_bins):
        bin_indices.append(np.where(bin_ids == b)[0])

    return {
        **rtable,
        'bin_edges': bin_edges,
        'bin_indices': bin_indices,
        'n_r_bins': n_r_bins,
    }


# ============================================================
# 3. Voting Kernels
# ============================================================

@njit(cache=True, parallel=True)
def _vote_coarse_radial(test_points, rt_directions, rt_distances,
                        scale,
                        acc_shape_0, acc_shape_1, acc_shape_2,
                        origin_x, origin_y, origin_z,
                        voxel_size):
    """Numba-accelerated coarse voting — radial formulation.

    For each test point and each R-table entry, compute:
        candidate_cog = test_point + r * direction
    and cast a vote at that position.
    """
    accumulator = np.zeros((acc_shape_0, acc_shape_1, acc_shape_2), dtype=nb.int32)
    n_test = test_points.shape[0]
    n_rt = rt_directions.shape[0]

    for ti in prange(n_test):
        tx = test_points[ti, 0]
        ty = test_points[ti, 1]
        tz = test_points[ti, 2]

        for ri in range(n_rt):
            d = rt_distances[ri] * scale
            est_x = tx + rt_directions[ri, 0] * d
            est_y = ty + rt_directions[ri, 1] * d
            est_z = tz + rt_directions[ri, 2] * d

            vx = nb.int32((est_x - origin_x) / voxel_size)
            vy = nb.int32((est_y - origin_y) / voxel_size)
            vz = nb.int32((est_z - origin_z) / voxel_size)

            if 0 <= vx < acc_shape_0 and 0 <= vy < acc_shape_1 and 0 <= vz < acc_shape_2:
                accumulator[vx, vy, vz] += 1

    return accumulator


@njit(cache=True)
def _vote_fine_radial(test_points, rt_directions, rt_distances,
                      scale,
                      fine_shape,
                      fine_origin_x, fine_origin_y, fine_origin_z,
                      fine_voxel_size,
                      dist_var_steps, dist_var_range):
    """Numba-accelerated fine voting — radial formulation."""
    accumulator = np.zeros((fine_shape, fine_shape, fine_shape), dtype=nb.int32)
    n_test = test_points.shape[0]
    n_rt = rt_directions.shape[0]

    for ti in range(n_test):
        tx = test_points[ti, 0]
        ty = test_points[ti, 1]
        tz = test_points[ti, 2]

        for ri in range(n_rt):
            base_dist = rt_distances[ri] * scale

            for dv in range(dist_var_steps):
                factor = 1.0 + dist_var_range * (2.0 * dv / max(dist_var_steps - 1, 1) - 1.0)
                d = base_dist * factor

                est_x = tx + rt_directions[ri, 0] * d
                est_y = ty + rt_directions[ri, 1] * d
                est_z = tz + rt_directions[ri, 2] * d

                dx = est_x - fine_origin_x
                dy = est_y - fine_origin_y
                dz = est_z - fine_origin_z

                vx = nb.int32(dx / fine_voxel_size)
                vy = nb.int32(dy / fine_voxel_size)
                vz = nb.int32(dz / fine_voxel_size)

                if 0 <= vx < fine_shape and 0 <= vy < fine_shape and 0 <= vz < fine_shape:
                    accumulator[vx, vy, vz] += 1

    return accumulator


# ============================================================
# 4. Coarse Voting
# ============================================================

def get_surface_points(verts, faces=None, max_points=5000):
    """Extract surface points for voting (centroids if faces, else vertices)."""
    if faces is not None and len(faces) > 0:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        points = (v0 + v1 + v2) / 3.0
    else:
        points = verts.copy()

    if len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points, dtype=int)
        points = points[idx]
    return points.astype(np.float64)


def coarse_vote_radial(test_verts, test_faces, rtable,
                       coarse_voxel_size=10.0, scales=None,
                       padding=1.2, max_test_points=5000):
    """Coarse voting phase — radial formulation.

    Parameters
    ----------
    test_verts, test_faces : test surface mesh
    rtable : dict from build_rtable_radial
    coarse_voxel_size : accumulator voxel size
    scales : list of scale factors to try
    padding : bounding box padding factor
    max_test_points : subsample test surface for speed

    Returns
    -------
    results : list of (accumulator, scale, origin, voxel_size)
    test_points : the test surface points used
    """
    if scales is None:
        scales = [1.0]

    test_points = get_surface_points(test_verts, test_faces, max_test_points)
    rt_directions = rtable['directions']
    rt_distances = rtable['r']

    # Bounding box
    max_dist = rt_distances.max()
    max_scale = max(scales)
    expand = max_dist * max_scale * padding

    bbox_min = test_points.min(axis=0) - expand
    bbox_max = test_points.max(axis=0) + expand

    acc_shape = np.ceil((bbox_max - bbox_min) / coarse_voxel_size).astype(np.int32)
    acc_shape = np.maximum(acc_shape, 1)
    origin = bbox_min.copy()

    results = []
    for scale in scales:
        acc = _vote_coarse_radial(
            test_points, rt_directions, rt_distances,
            np.float64(scale),
            np.int32(acc_shape[0]), np.int32(acc_shape[1]), np.int32(acc_shape[2]),
            np.float64(origin[0]), np.float64(origin[1]), np.float64(origin[2]),
            np.float64(coarse_voxel_size)
        )
        results.append((acc, scale, origin.copy(), coarse_voxel_size))

    return results, test_points


def extract_candidates(results, top_k=10):
    """Extract top candidates from coarse voting results."""
    all_candidates = []

    for acc, scale, origin, voxel_size in results:
        acc_smooth = ndi.gaussian_filter(acc.astype(np.float64), sigma=1.0)
        max_val = acc_smooth.max()
        if max_val < 1:
            continue

        threshold = max_val * 0.3
        labeled, n_features = ndi.label(acc_smooth > threshold)

        for label_id in range(1, n_features + 1):
            region = acc_smooth * (labeled == label_id)
            peak_idx = np.unravel_index(region.argmax(), region.shape)
            peak_val = int(acc[peak_idx])
            position = origin + (np.array(peak_idx) + 0.5) * voxel_size

            all_candidates.append({
                'position': position,
                'scale': scale,
                'votes': peak_val,
            })

    all_candidates.sort(key=lambda c: c['votes'], reverse=True)

    # Suppress nearby duplicates
    if all_candidates:
        voxel_size = results[0][3]
        suppress_radius = 2 * voxel_size
        filtered = []
        for cand in all_candidates:
            is_dup = False
            for kept in filtered:
                if np.linalg.norm(cand['position'] - kept['position']) < suppress_radius:
                    is_dup = True
                    break
            if not is_dup:
                filtered.append(cand)
        all_candidates = filtered

    candidates = all_candidates[:top_k]
    best_scale = candidates[0]['scale'] if candidates else 1.0
    return candidates, best_scale


# ============================================================
# 5. Fine Voting
# ============================================================

def fine_vote_radial(test_verts, test_faces, rtable, candidates,
                     fine_voxel_size=2.0, search_radius=30.0,
                     distance_variance=0.05, dist_var_steps=5,
                     max_test_points=5000):
    """Fine voting phase around coarse candidates — radial formulation."""
    test_points = get_surface_points(test_verts, test_faces, max_test_points)
    rt_directions = rtable['directions']
    rt_distances = rtable['r']

    fine_shape = max(3, int(np.ceil(2 * search_radius / fine_voxel_size)))

    refined = []
    for cand in candidates:
        pos = cand['position']
        scale = cand['scale']
        fine_origin = pos - search_radius

        acc = _vote_fine_radial(
            test_points, rt_directions, rt_distances,
            np.float64(scale),
            np.int32(fine_shape),
            np.float64(fine_origin[0]), np.float64(fine_origin[1]), np.float64(fine_origin[2]),
            np.float64(fine_voxel_size),
            np.int32(dist_var_steps),
            np.float64(distance_variance)
        )

        peak_idx = np.unravel_index(acc.argmax(), acc.shape)
        peak_votes = int(acc[peak_idx])
        refined_pos = fine_origin + (np.array(peak_idx) + 0.5) * fine_voxel_size

        local_region = acc[
            max(0, peak_idx[0]-1):min(fine_shape, peak_idx[0]+2),
            max(0, peak_idx[1]-1):min(fine_shape, peak_idx[1]+2),
            max(0, peak_idx[2]-1):min(fine_shape, peak_idx[2]+2)
        ]
        vote_density = local_region.sum() / max(local_region.size, 1)

        refined.append({
            'position': refined_pos,
            'scale': scale,
            'votes': peak_votes,
            'vote_density': float(vote_density),
            'accumulator': acc,
            'fine_origin': fine_origin,
        })

    refined.sort(key=lambda r: r['vote_density'], reverse=True)
    return refined


# ============================================================
# 6. Transform Estimation
# ============================================================

def estimate_transform(ref_verts, test_verts, estimated_cog, ref_cog, scale=1.0,
                       use_icp=True, icp_max_iter=50, icp_rms_tol=1.0):
    """Estimate rigid transform from Hough result, optionally refined with ICP."""
    t_init = estimated_cog - ref_cog * scale
    ref_transformed = ref_verts * scale + t_init

    result = {
        'R_init': np.eye(3) * scale,
        't_init': t_init,
        'scale': scale,
    }

    if use_icp:
        from point_matching import IterativeClosestPoint
        pairing, R, t, rms = IterativeClosestPoint(
            ref_transformed, test_verts,
            maxIterations=icp_max_iter,
            rmsTolerance=icp_rms_tol,
            noChangeTolerance=0.001
        )
        ref_final = ref_transformed @ R + t
        result['R_icp'] = R
        result['t_icp'] = t
        result['rms'] = rms
        result['pairing'] = pairing
        result['transformed_verts'] = ref_final
    else:
        nn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree')
        nn.fit(test_verts)
        dists, _ = nn.kneighbors(ref_transformed)
        result['rms'] = np.sqrt(np.mean(dists ** 2))
        result['transformed_verts'] = ref_transformed

    return result


# ============================================================
# 7. Full Pipeline
# ============================================================

def run_ght3d_radial(ref_verts, ref_faces, test_verts, test_faces,
                     coarse_voxel_size=10.0, fine_voxel_size=2.0,
                     scales=None, max_entries=5000,
                     top_k=5, distance_variance=0.05,
                     use_icp=True, verbose=True):
    """Run the complete radial 3D GHT pipeline.

    Parameters
    ----------
    ref_verts, ref_faces : reference surface mesh
    test_verts, test_faces : test surface mesh
    coarse_voxel_size, fine_voxel_size : voxel sizes
    scales : list of scale factors for coarse voting
    max_entries : R-table subsample budget
    top_k : coarse candidates for fine voting
    distance_variance : fractional variance for fine voting
    use_icp : refine with ICP
    verbose : print progress
    """
    import time

    if scales is None:
        scales = [0.8, 0.9, 1.0, 1.1, 1.2]

    # Step 1: R-Table
    t0 = time.time()
    if verbose:
        print(f"Building radial R-table (max {max_entries} entries)...")
    rtable, ref_cog, ref_points = build_rtable_radial(ref_verts, ref_faces, max_entries)
    t_rtable = time.time() - t0
    if verbose:
        print(f"  {len(rtable['r'])} entries, CoG={np.round(ref_cog, 2)}, "
              f"r range=[{rtable['r'].min():.1f}, {rtable['r'].max():.1f}]")

    # Step 2: Coarse voting
    t0 = time.time()
    if verbose:
        print(f"Coarse voting ({len(scales)} scales, voxel={coarse_voxel_size})...")
    coarse_results, test_points = coarse_vote_radial(
        test_verts, test_faces, rtable,
        coarse_voxel_size=coarse_voxel_size, scales=scales
    )
    candidates, best_scale = extract_candidates(coarse_results, top_k=top_k)
    t_coarse = time.time() - t0
    if verbose:
        print(f"  {len(candidates)} candidates, best: votes={candidates[0]['votes']}, "
              f"scale={best_scale:.2f}")

    # Step 3: Fine voting
    t0 = time.time()
    if verbose:
        print(f"Fine voting ({len(candidates)} candidates, voxel={fine_voxel_size})...")
    refined = fine_vote_radial(
        test_verts, test_faces, rtable, candidates,
        fine_voxel_size=fine_voxel_size,
        distance_variance=distance_variance,
    )
    t_fine = time.time() - t0
    if verbose and refined:
        print(f"  Best: pos={np.round(refined[0]['position'], 1)}, "
              f"density={refined[0]['vote_density']:.1f}")

    # Step 4: Transform estimation
    best = refined[0] if refined else candidates[0]
    t0 = time.time()
    if verbose:
        print("Estimating transform...")
    transform = estimate_transform(
        ref_verts, test_verts,
        best['position'], ref_cog, best['scale'],
        use_icp=use_icp
    )
    t_transform = time.time() - t0
    if verbose:
        print(f"  RMS error: {transform['rms']:.4f}")

    return {
        'rtable': rtable,
        'ref_cog': ref_cog,
        'ref_points': ref_points,
        'test_points': test_points,
        'coarse_results': coarse_results,
        'coarse_candidates': candidates,
        'best_scale': best_scale,
        'refined_candidates': refined,
        'best_candidate': best,
        'transform': transform,
        'timing': {
            'rtable': t_rtable,
            'coarse': t_coarse,
            'fine': t_fine,
            'transform': t_transform,
        },
    }


# ============================================================
# 8. Visualization
# ============================================================

def visualize_rtable_radial(rtable, ref_cog, ref_points=None):
    """Plot radial R-table statistics."""
    import matplotlib.pyplot as plt

    r = rtable['r']
    phi = rtable['phi']
    theta = rtable['theta']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Distance histogram
    ax = axes[0]
    ax.hist(r, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(r.mean(), color='r', linestyle='--', label=f'mean={r.mean():.1f}')
    ax.set_xlabel('Distance to CoG (r)')
    ax.set_ylabel('Count')
    ax.set_title('Radial Distance Distribution')
    ax.legend()

    # Phi-theta scatter (angular distribution of directions to CoG)
    ax = axes[1]
    sc = ax.scatter(np.degrees(phi), np.degrees(theta), c=r, s=2, alpha=0.5, cmap='viridis')
    ax.set_xlabel('Azimuth phi (deg)')
    ax.set_ylabel('Elevation theta (deg)')
    ax.set_title('Direction Distribution (color=distance)')
    plt.colorbar(sc, ax=ax, label='r')

    # 3D view of R-table directions (as line segments from origin)
    ax = axes[2]
    ax.remove()
    ax = fig.add_subplot(1, 3, 3, projection='3d')
    dirs = rtable['directions']
    idx = np.linspace(0, len(dirs) - 1, min(500, len(dirs)), dtype=int)
    lengths = r[idx] / r.max() * 0.5
    endpoints = dirs[idx] * lengths[:, None]
    for ep in endpoints:
        ax.plot([0, ep[0]], [0, ep[1]], [0, ep[2]], 'b-', alpha=0.15, linewidth=0.5)
    ax.set_title('R-table Directions (from origin)')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    plt.tight_layout()
    plt.show()


def visualize_result_3d(ref_verts, test_verts, transformed_verts=None,
                        ref_cog=None, est_cog=None,
                        subsample=500, title='3D GHT Radial Result'):
    """3D scatter plot of reference, test, and transformed surfaces."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    def sub(v):
        if len(v) > subsample:
            idx = np.linspace(0, len(v) - 1, subsample, dtype=int)
            return v[idx]
        return v

    ax.scatter(*sub(ref_verts).T, c='blue', alpha=0.3, s=1, label='Reference')
    ax.scatter(*sub(test_verts).T, c='green', alpha=0.3, s=1, label='Test')

    if transformed_verts is not None:
        ax.scatter(*sub(transformed_verts).T, c='red', alpha=0.5, s=2, label='Transformed Ref')
    if ref_cog is not None:
        ax.scatter(*ref_cog, c='blue', s=100, marker='x', label='Ref CoG')
    if est_cog is not None:
        ax.scatter(*est_cog, c='red', s=100, marker='x', label='Est CoG')

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()


def hausdorff_distance(A, B):
    """Compute directed and symmetric Hausdorff distance between point sets."""
    nn_ab = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(B)
    dists_ab, _ = nn_ab.kneighbors(A)
    nn_ba = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(A)
    dists_ba, _ = nn_ba.kneighbors(B)

    return {
        'directed_ab': float(dists_ab.max()),
        'directed_ba': float(dists_ba.max()),
        'symmetric': float(max(dists_ab.max(), dists_ba.max())),
        'mean_ab': float(dists_ab.mean()),
        'mean_ba': float(dists_ba.mean()),
    }
