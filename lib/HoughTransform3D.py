"""
3D Generalized Hough Transform for organ surface shape matching.

Uses triangle mesh surfaces from CT-segmented organs to find shape
occurrences across different CT scans. Employs a coarse-to-fine voting
strategy with CGA (Conformal Geometric Algebra) for final transform estimation.
"""

import numpy as np
from numpy.linalg import norm
import numba as nb
from numba import njit, prange
from scipy import ndimage as ndi
from sklearn.neighbors import NearestNeighbors


# ============================================================
# 1. Data Loading
# ============================================================

def readSegmentedObjectFull(fl, segment):
    """Load organ surface mesh from .npy file.

    Returns verts, faces, normals (all available fields).
    Falls back gracefully if faces/normals are missing.
    """
    npDict = np.load(fl, allow_pickle=True)
    obj = npDict.item().get(segment)
    if obj is None:
        raise ValueError(f"Segment {segment} not found in {fl}")

    verts = obj['verts']
    faces = obj.get('faces', None)
    normals = obj.get('normals', None)
    return verts, faces, normals


# ============================================================
# 2. Triangle Mesh Geometry
# ============================================================

def compute_triangle_properties(verts, faces):
    """Compute centroids, unit normals, and areas for each triangle.

    Parameters
    ----------
    verts : (N, 3) float64
    faces : (M, 3) int32 - triangle vertex indices

    Returns
    -------
    dict with keys: centroids (M,3), normals (M,3), areas (M,)
    """
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    edge1 = v1 - v0
    edge2 = v2 - v0

    cross = np.cross(edge1, edge2)
    magnitudes = np.linalg.norm(cross, axis=1, keepdims=True)
    magnitudes = np.maximum(magnitudes, 1e-12)

    normals = cross / magnitudes
    areas = magnitudes.ravel() * 0.5
    centroids = (v0 + v1 + v2) / 3.0

    return {'centroids': centroids, 'normals': normals, 'areas': areas}


def estimate_normals_knn(verts, k=15):
    """Estimate surface normals from point cloud using PCA on k-nearest neighbors.

    Fallback when faces are not available.
    """
    nn = NearestNeighbors(n_neighbors=k, algorithm='kd_tree')
    nn.fit(verts)
    _, indices = nn.kneighbors(verts)

    normals = np.zeros_like(verts)
    for i in range(len(verts)):
        neighbors = verts[indices[i]]
        centered = neighbors - neighbors.mean(axis=0)
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        normals[i] = eigvecs[:, 0]  # smallest eigenvalue = normal direction

    # Orient normals outward (away from centroid)
    cog = np.mean(verts, axis=0)
    outward = verts - cog
    flip = np.sum(normals * outward, axis=1) < 0
    normals[flip] *= -1

    return normals


def build_faces_from_knn(verts, k=6):
    """Build approximate triangulation from point cloud using k-nearest neighbors.

    Creates triangles from each point to pairs of its neighbors.
    This is a rough approximation for when faces data is unavailable.
    """
    nn = NearestNeighbors(n_neighbors=k, algorithm='kd_tree')
    nn.fit(verts)
    _, indices = nn.kneighbors(verts)

    faces = []
    seen = set()
    for i in range(len(verts)):
        nbrs = indices[i, 1:]  # skip self
        for j in range(len(nbrs) - 1):
            tri = tuple(sorted([i, nbrs[j], nbrs[j + 1]]))
            if tri not in seen:
                seen.add(tri)
                faces.append(tri)

    return np.array(faces, dtype=np.int32)


# ============================================================
# 3. Orientation Discretization
# ============================================================

def discretize_normal(normal, n_phi=36, n_theta=18):
    """Convert unit normal to spherical bin indices.

    Returns (phi_bin, theta_bin) where phi in [0, 2pi), theta in [0, pi].
    """
    nx, ny, nz = normal
    theta = np.arccos(np.clip(nz, -1, 1))
    phi = np.arctan2(ny, nx)
    if phi < 0:
        phi += 2 * np.pi

    phi_bin = int(phi / (2 * np.pi) * n_phi) % n_phi
    theta_bin = min(int(theta / np.pi * n_theta), n_theta - 1)
    return phi_bin, theta_bin


def discretize_normals_batch(normals, n_phi=36, n_theta=18):
    """Vectorized discretization of multiple normals.

    Returns (phi_bins, theta_bins) as int arrays of shape (M,).
    """
    theta = np.arccos(np.clip(normals[:, 2], -1, 1))
    phi = np.arctan2(normals[:, 1], normals[:, 0])
    phi[phi < 0] += 2 * np.pi

    phi_bins = (phi / (2 * np.pi) * n_phi).astype(np.int32) % n_phi
    theta_bins = np.minimum((theta / np.pi * n_theta).astype(np.int32), n_theta - 1)
    return phi_bins, theta_bins


def bin_center_normal(phi_bin, theta_bin, n_phi=36, n_theta=18):
    """Return unit normal vector for the center of a spherical bin."""
    phi = (phi_bin + 0.5) / n_phi * 2 * np.pi
    theta = (theta_bin + 0.5) / n_theta * np.pi
    return np.array([np.sin(theta) * np.cos(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(theta)])


# ============================================================
# 4. Rotation Between Two Normals
# ============================================================

def rotation_matrix_between_normals(n_from, n_to):
    """Compute 3x3 rotation matrix that rotates n_from onto n_to.

    Uses Rodrigues' rotation formula. Pure numpy, numba-compatible logic.
    """
    n_from = n_from / (np.linalg.norm(n_from) + 1e-12)
    n_to = n_to / (np.linalg.norm(n_to) + 1e-12)

    v = np.cross(n_from, n_to)
    c = np.dot(n_from, n_to)
    s = np.linalg.norm(v)

    if s < 1e-10:
        if c > 0:
            return np.eye(3)
        else:
            # Antiparallel: 180-degree rotation around arbitrary perpendicular axis
            perp = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(n_from, perp)) > 0.9:
                perp = np.array([0.0, 1.0, 0.0])
            axis = np.cross(n_from, perp)
            axis = axis / np.linalg.norm(axis)
            # R = 2 * outer(axis, axis) - I
            return 2.0 * np.outer(axis, axis) - np.eye(3)

    # Skew-symmetric cross-product matrix of v
    vx = np.array([[0, -v[2], v[1]],
                    [v[2], 0, -v[0]],
                    [-v[1], v[0], 0]])

    R = np.eye(3) + vx + vx @ vx * (1.0 - c) / (s * s)
    return R


@njit(cache=True)
def _rodrigues_rotate(n_from, n_to, vec):
    """Numba-inlined: rotate vec by the rotation that maps n_from to n_to.

    Returns the rotated vector. All inputs are (3,) float64 arrays.
    """
    # cross product n_from x n_to
    vx = n_from[1] * n_to[2] - n_from[2] * n_to[1]
    vy = n_from[2] * n_to[0] - n_from[0] * n_to[2]
    vz = n_from[0] * n_to[1] - n_from[1] * n_to[0]

    c = n_from[0] * n_to[0] + n_from[1] * n_to[1] + n_from[2] * n_to[2]
    s = np.sqrt(vx * vx + vy * vy + vz * vz)

    if s < 1e-10:
        if c > 0:
            return vec.copy()
        else:
            return -vec.copy()

    # Rodrigues formula: v_rot = v*cos(theta) + (k x v)*sin(theta) + k*(k.v)*(1-cos(theta))
    # where k = (vx,vy,vz)/s is rotation axis, cos(theta)=c, sin(theta)=s
    kx, ky, kz = vx / s, vy / s, vz / s

    # k x vec
    cx = ky * vec[2] - kz * vec[1]
    cy = kz * vec[0] - kx * vec[2]
    cz = kx * vec[1] - ky * vec[0]

    # k . vec
    kdv = kx * vec[0] + ky * vec[1] + kz * vec[2]

    result = np.empty(3)
    result[0] = vec[0] * c + cx * s + kx * kdv * (1.0 - c)
    result[1] = vec[1] * c + cy * s + ky * kdv * (1.0 - c)
    result[2] = vec[2] * c + cz * s + kz * kdv * (1.0 - c)
    return result


def rotor_between_normals(n_from, n_to):
    """Compute CGA rotor that rotates n_from onto n_to.

    Uses clifford.g3c. For final transform estimation only (not inner loops).
    """
    from clifford.g3c import e1, e2, e3

    a = n_from[0] * e1 + n_from[1] * e2 + n_from[2] * e3
    b = n_to[0] * e1 + n_to[1] * e2 + n_to[2] * e3

    R = 1 + b * a
    # Normalize
    R_sq = (R * ~R).value[0]
    if R_sq > 1e-10:
        R = R / np.sqrt(abs(R_sq))
    else:
        # Antiparallel fallback
        from cga_utils import R_euler
        R = R_euler(np.pi, 0, 0)
    return R


# ============================================================
# 5. R-Table Construction
# ============================================================

def build_rtable(verts, faces, n_phi=36, n_theta=18):
    """Build the R-Table from a reference organ surface mesh.

    Parameters
    ----------
    verts : (N, 3) float64 - mesh vertices
    faces : (M, 3) int32 - triangle vertex indices
    n_phi, n_theta : angular bin counts

    Returns
    -------
    rtable : dict mapping (phi_bin, theta_bin) -> list of (normal_3d, to_cog_dir_3d, distance)
    cog : (3,) center of gravity
    tri_props : dict from compute_triangle_properties
    """
    tri_props = compute_triangle_properties(verts, faces)
    centroids = tri_props['centroids']
    normals = tri_props['normals']
    areas = tri_props['areas']

    # Area-weighted center of gravity
    total_area = areas.sum()
    if total_area > 1e-12:
        cog = (centroids * areas[:, None]).sum(axis=0) / total_area
    else:
        cog = centroids.mean(axis=0)

    # Build R-Table
    rtable = {}
    to_cog_vecs = cog - centroids  # direction from surface toward CoG
    distances = np.linalg.norm(to_cog_vecs, axis=1)

    # Avoid division by zero
    valid = distances > 1e-12
    to_cog_dirs = np.zeros_like(to_cog_vecs)
    to_cog_dirs[valid] = to_cog_vecs[valid] / distances[valid, None]

    phi_bins, theta_bins = discretize_normals_batch(normals, n_phi, n_theta)

    for i in range(len(centroids)):
        if not valid[i]:
            continue
        key = (int(phi_bins[i]), int(theta_bins[i]))
        entry = (normals[i].copy(), to_cog_dirs[i].copy(), float(distances[i]))
        if key not in rtable:
            rtable[key] = []
        rtable[key].append(entry)

    return rtable, cog, tri_props


def flatten_rtable(rtable, n_phi=36, n_theta=18):
    """Convert R-Table dict to flat numpy arrays for numba voting kernels.

    Returns
    -------
    dict with:
        ref_normals : (K, 3) float64
        to_cog_dirs : (K, 3) float64
        distances   : (K,) float64
        bin_keys    : (K, 2) int32
        bin_starts  : (n_phi*n_theta,) int32 - start index for each bin
        bin_counts  : (n_phi*n_theta,) int32 - number of entries per bin
    """
    # Collect all entries
    all_normals = []
    all_dirs = []
    all_dists = []
    all_keys = []

    # Sort by bin key for contiguous access
    for key in sorted(rtable.keys()):
        for (n, d, dist) in rtable[key]:
            all_normals.append(n)
            all_dirs.append(d)
            all_dists.append(dist)
            all_keys.append(key)

    ref_normals = np.array(all_normals, dtype=np.float64)
    to_cog_dirs = np.array(all_dirs, dtype=np.float64)
    distances = np.array(all_dists, dtype=np.float64)
    bin_keys = np.array(all_keys, dtype=np.int32)

    # Build bin index for fast lookup
    n_bins = n_phi * n_theta
    bin_starts = np.zeros(n_bins, dtype=np.int32)
    bin_counts = np.zeros(n_bins, dtype=np.int32)

    for i in range(len(bin_keys)):
        flat_idx = bin_keys[i, 0] * n_theta + bin_keys[i, 1]
        bin_counts[flat_idx] += 1

    # Compute start positions
    cumsum = 0
    for i in range(n_bins):
        bin_starts[i] = cumsum
        cumsum += bin_counts[i]

    return {
        'ref_normals': ref_normals,
        'to_cog_dirs': to_cog_dirs,
        'distances': distances,
        'bin_keys': bin_keys,
        'bin_starts': bin_starts,
        'bin_counts': bin_counts,
    }


# ============================================================
# 6. Coarse Voting
# ============================================================

@njit(cache=True)
def _get_neighbor_bins(phi_bin, theta_bin, n_phi, n_theta):
    """Get flat indices of a bin and its 8 neighbors on the spherical grid."""
    indices = np.empty(9, dtype=nb.int32)
    count = 0
    for dp in range(-1, 2):
        for dt in range(-1, 2):
            p = (phi_bin + dp) % n_phi
            t = theta_bin + dt
            if 0 <= t < n_theta:
                indices[count] = p * n_theta + t
                count += 1
    return indices[:count]


@njit(cache=True, parallel=True)
def _vote_kernel_coarse(test_centroids, test_normals,
                        ref_normals, to_cog_dirs, distances,
                        bin_starts, bin_counts,
                        n_phi, n_theta,
                        scale,
                        acc_shape_0, acc_shape_1, acc_shape_2,
                        origin_x, origin_y, origin_z,
                        voxel_size):
    """Numba-accelerated coarse voting kernel.

    Casts votes into a 3D accumulator array.
    """
    accumulator = np.zeros((acc_shape_0, acc_shape_1, acc_shape_2), dtype=nb.int32)

    n_test = test_centroids.shape[0]

    for ti in prange(n_test):
        # Discretize test normal
        nx, ny, nz = test_normals[ti, 0], test_normals[ti, 1], test_normals[ti, 2]
        theta = np.arccos(min(max(nz, -1.0), 1.0))
        phi = np.arctan2(ny, nx)
        if phi < 0:
            phi += 2 * np.pi

        phi_bin = int(phi / (2 * np.pi) * n_phi) % n_phi
        theta_bin = min(int(theta / np.pi * n_theta), n_theta - 1)

        # Get neighbor bins
        neighbor_bins = _get_neighbor_bins(phi_bin, theta_bin, n_phi, n_theta)

        for nb_idx in range(len(neighbor_bins)):
            flat_bin = neighbor_bins[nb_idx]
            start = bin_starts[flat_bin]
            count = bin_counts[flat_bin]

            for ri in range(start, start + count):
                # Rotate to_cog_dir by the rotation mapping test_normal -> ref_normal
                rotated_dir = _rodrigues_rotate(test_normals[ti], ref_normals[ri],
                                                to_cog_dirs[ri])

                # Estimated CoG position
                est_x = test_centroids[ti, 0] + rotated_dir[0] * distances[ri] * scale
                est_y = test_centroids[ti, 1] + rotated_dir[1] * distances[ri] * scale
                est_z = test_centroids[ti, 2] + rotated_dir[2] * distances[ri] * scale

                # Convert to voxel coordinates
                vx = int((est_x - origin_x) / voxel_size)
                vy = int((est_y - origin_y) / voxel_size)
                vz = int((est_z - origin_z) / voxel_size)

                if 0 <= vx < acc_shape_0 and 0 <= vy < acc_shape_1 and 0 <= vz < acc_shape_2:
                    accumulator[vx, vy, vz] += 1

    return accumulator


def coarse_vote(test_verts, test_faces, flat_rtable,
                coarse_voxel_size=10.0,
                scales=None,
                n_phi=36, n_theta=18,
                padding=1.2):
    """Run coarse voting phase of the 3D Generalized Hough Transform.

    Parameters
    ----------
    test_verts, test_faces : test organ mesh
    flat_rtable : from flatten_rtable()
    coarse_voxel_size : voxel size in data units
    scales : list of scale factors to try (default [1.0])
    padding : bounding box padding factor

    Returns
    -------
    results : list of (accumulator, scale, origin, voxel_size) per scale
    test_tri_props : triangle properties of test mesh
    """
    if scales is None:
        scales = [1.0]

    test_props = compute_triangle_properties(test_verts, test_faces)
    test_centroids = test_props['centroids'].astype(np.float64)
    test_normals = test_props['normals'].astype(np.float64)

    ref_normals = flat_rtable['ref_normals']
    to_cog_dirs = flat_rtable['to_cog_dirs']
    distances = flat_rtable['distances']
    bin_starts = flat_rtable['bin_starts']
    bin_counts = flat_rtable['bin_counts']

    # Bounding box from test centroids expanded by max distance * max scale
    max_dist = distances.max()
    max_scale = max(scales)
    expand = max_dist * max_scale * padding

    bbox_min = test_centroids.min(axis=0) - expand
    bbox_max = test_centroids.max(axis=0) + expand

    acc_shape = np.ceil((bbox_max - bbox_min) / coarse_voxel_size).astype(np.int32)
    acc_shape = np.maximum(acc_shape, 1)

    origin = bbox_min.copy()

    results = []
    for scale in scales:
        acc = _vote_kernel_coarse(
            test_centroids, test_normals,
            ref_normals, to_cog_dirs, distances,
            bin_starts, bin_counts,
            np.int32(n_phi), np.int32(n_theta),
            np.float64(scale),
            np.int32(acc_shape[0]), np.int32(acc_shape[1]), np.int32(acc_shape[2]),
            np.float64(origin[0]), np.float64(origin[1]), np.float64(origin[2]),
            np.float64(coarse_voxel_size)
        )
        results.append((acc, scale, origin.copy(), coarse_voxel_size))

    return results, test_props


def extract_coarse_candidates(results, top_k=10):
    """Extract top candidates from coarse voting results.

    Parameters
    ----------
    results : list of (accumulator, scale, origin, voxel_size) from coarse_vote
    top_k : number of candidates to return

    Returns
    -------
    candidates : list of dict with keys:
        position (3,), scale, votes, acc_index
    best_scale : the scale with highest peak vote
    """
    all_candidates = []

    for acc, scale, origin, voxel_size in results:
        # Smooth accumulator for better peak detection
        acc_smooth = ndi.gaussian_filter(acc.astype(np.float64), sigma=1.0)
        max_val = acc_smooth.max()
        if max_val < 1:
            continue

        # Find local maxima
        threshold = max_val * 0.3
        labeled, n_features = ndi.label(acc_smooth > threshold)

        for label_id in range(1, n_features + 1):
            region = acc_smooth * (labeled == label_id)
            peak_idx = np.unravel_index(region.argmax(), region.shape)
            peak_val = acc[peak_idx]  # use raw vote count

            position = origin + (np.array(peak_idx) + 0.5) * voxel_size

            all_candidates.append({
                'position': position,
                'scale': scale,
                'votes': int(peak_val),
                'acc_index': peak_idx,
            })

    # Sort by votes descending and take top_k
    all_candidates.sort(key=lambda c: c['votes'], reverse=True)

    # Suppress nearby duplicates (within 2*voxel_size of a higher-ranked candidate)
    if len(all_candidates) > 0:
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
# 7. Fine Voting
# ============================================================

@njit(cache=True)
def _vote_kernel_fine(test_centroids, test_normals,
                      ref_normals, to_cog_dirs, distances,
                      bin_starts, bin_counts,
                      n_phi, n_theta,
                      scale,
                      cand_x, cand_y, cand_z,
                      fine_shape, fine_origin_x, fine_origin_y, fine_origin_z,
                      fine_voxel_size,
                      dist_var_steps, dist_var_range):
    """Numba-accelerated fine voting kernel for a single candidate."""
    accumulator = np.zeros((fine_shape, fine_shape, fine_shape), dtype=nb.int32)

    n_test = test_centroids.shape[0]
    half_range = fine_shape * fine_voxel_size * 0.5

    for ti in range(n_test):
        nx, ny, nz = test_normals[ti, 0], test_normals[ti, 1], test_normals[ti, 2]
        theta = np.arccos(min(max(nz, -1.0), 1.0))
        phi = np.arctan2(ny, nx)
        if phi < 0:
            phi += 2 * np.pi

        phi_bin = int(phi / (2 * np.pi) * n_phi) % n_phi
        theta_bin = min(int(theta / np.pi * n_theta), n_theta - 1)

        neighbor_bins = _get_neighbor_bins(phi_bin, theta_bin, n_phi, n_theta)

        for nb_idx in range(len(neighbor_bins)):
            flat_bin = neighbor_bins[nb_idx]
            start = bin_starts[flat_bin]
            count = bin_counts[flat_bin]

            for ri in range(start, start + count):
                rotated_dir = _rodrigues_rotate(test_normals[ti], ref_normals[ri],
                                                to_cog_dirs[ri])

                # Base estimated position
                base_dist = distances[ri] * scale

                # Cast votes along radial line with distance variance
                for dv in range(dist_var_steps):
                    factor = 1.0 + dist_var_range * (2.0 * dv / max(dist_var_steps - 1, 1) - 1.0)
                    d = base_dist * factor

                    est_x = test_centroids[ti, 0] + rotated_dir[0] * d
                    est_y = test_centroids[ti, 1] + rotated_dir[1] * d
                    est_z = test_centroids[ti, 2] + rotated_dir[2] * d

                    # Check if within fine accumulator bounds
                    dx = est_x - fine_origin_x
                    dy = est_y - fine_origin_y
                    dz = est_z - fine_origin_z

                    vx = int(dx / fine_voxel_size)
                    vy = int(dy / fine_voxel_size)
                    vz = int(dz / fine_voxel_size)

                    if 0 <= vx < fine_shape and 0 <= vy < fine_shape and 0 <= vz < fine_shape:
                        accumulator[vx, vy, vz] += 1

    return accumulator


def fine_vote(test_verts, test_faces, flat_rtable, candidates,
              fine_voxel_size=2.0, search_radius=None,
              distance_variance=0.05, dist_var_steps=5,
              n_phi=36, n_theta=18):
    """Run fine voting phase around coarse candidates.

    Parameters
    ----------
    candidates : list of dicts from extract_coarse_candidates
    fine_voxel_size : voxel size for fine accumulator
    search_radius : half-width of fine accumulator (default: 30 units)
    distance_variance : fractional variance on R-Table distance (e.g., 0.05 = +/-5%)
    dist_var_steps : number of steps along radial line

    Returns
    -------
    refined : list of dicts with 'position', 'scale', 'votes', 'vote_density'
    """
    if search_radius is None:
        search_radius = 30.0

    test_props = compute_triangle_properties(test_verts, test_faces)
    test_centroids = test_props['centroids'].astype(np.float64)
    test_normals = test_props['normals'].astype(np.float64)

    ref_normals = flat_rtable['ref_normals']
    to_cog_dirs = flat_rtable['to_cog_dirs']
    distances = flat_rtable['distances']
    bin_starts = flat_rtable['bin_starts']
    bin_counts = flat_rtable['bin_counts']

    fine_shape = int(np.ceil(2 * search_radius / fine_voxel_size))
    fine_shape = max(fine_shape, 3)

    refined = []
    for cand in candidates:
        pos = cand['position']
        scale = cand['scale']

        fine_origin = pos - search_radius

        acc = _vote_kernel_fine(
            test_centroids, test_normals,
            ref_normals, to_cog_dirs, distances,
            bin_starts, bin_counts,
            np.int32(n_phi), np.int32(n_theta),
            np.float64(scale),
            np.float64(pos[0]), np.float64(pos[1]), np.float64(pos[2]),
            np.int32(fine_shape),
            np.float64(fine_origin[0]), np.float64(fine_origin[1]), np.float64(fine_origin[2]),
            np.float64(fine_voxel_size),
            np.int32(dist_var_steps),
            np.float64(distance_variance)
        )

        # Find peak
        peak_idx = np.unravel_index(acc.argmax(), acc.shape)
        peak_votes = int(acc[peak_idx])
        refined_pos = fine_origin + (np.array(peak_idx) + 0.5) * fine_voxel_size

        # Vote density: votes per voxel in a small neighborhood around peak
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
            'fine_voxel_size': fine_voxel_size,
        })

    refined.sort(key=lambda r: r['vote_density'], reverse=True)
    return refined


# ============================================================
# 8. Transform Estimation
# ============================================================

def estimate_transform(ref_verts, test_verts, estimated_cog, ref_cog, scale=1.0,
                       use_icp=True, icp_max_iter=50, icp_rms_tol=1.0):
    """Estimate rigid transform from Hough result, optionally refined with ICP.

    Parameters
    ----------
    ref_verts : (N, 3) reference vertices
    test_verts : (M, 3) test vertices
    estimated_cog : (3,) estimated position of reference CoG in test space
    ref_cog : (3,) reference CoG
    scale : estimated scale factor
    use_icp : whether to refine with ICP

    Returns
    -------
    result : dict with R, t, scale, rms, transformed_verts
    """
    # Initial transform: translate ref CoG to estimated position, apply scale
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
        from point_matching import computeRms
        # Nearest neighbor matching for RMS
        nn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree')
        nn.fit(test_verts)
        dists, _ = nn.kneighbors(ref_transformed)
        result['rms'] = np.sqrt(np.mean(dists ** 2))
        result['transformed_verts'] = ref_transformed

    return result


def estimate_transform_cga(ref_verts, test_verts, estimated_cog, ref_cog, scale=1.0,
                           use_icp=True):
    """Estimate CGA versor transform from Hough result.

    Uses ICP for refinement, then computes CGA versor from matched points.
    """
    result = estimate_transform(ref_verts, test_verts, estimated_cog, ref_cog,
                                scale, use_icp)

    # Compute CGA versor from correspondence
    try:
        from cga_utils import computeTransformVersor, verifyTransform

        # Use a subset of matched points for versor estimation
        transformed = result['transformed_verts']
        n_pts = min(50, len(transformed))
        idx = np.linspace(0, len(ref_verts) - 1, n_pts, dtype=int)

        if use_icp and 'pairing' in result:
            # Map reference points to their ICP-matched test points
            test_matched = test_verts[result['pairing'][idx]]
        else:
            nn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree')
            nn.fit(test_verts)
            _, nn_idx = nn.kneighbors(transformed[idx])
            test_matched = test_verts[nn_idx.ravel()]

        V, components = computeTransformVersor(ref_verts[idx], test_matched)
        result['versor'] = V
        result['versor_components'] = components
        result['versor_rms'] = components['rms_error']
    except Exception as ex:
        result['versor_error'] = str(ex)

    return result


# ============================================================
# 9. Full Pipeline
# ============================================================

def run_ght3d(ref_verts, ref_faces, test_verts, test_faces,
              coarse_voxel_size=10.0, fine_voxel_size=2.0,
              scales=None, n_phi=36, n_theta=18,
              top_k=5, distance_variance=0.05,
              use_icp=True, verbose=True):
    """Run the complete 3D Generalized Hough Transform pipeline.

    Parameters
    ----------
    ref_verts, ref_faces : reference organ mesh
    test_verts, test_faces : test organ mesh
    coarse_voxel_size, fine_voxel_size : voxel sizes
    scales : list of scale factors for coarse voting
    top_k : number of coarse candidates for fine voting
    distance_variance : fractional variance for fine voting
    use_icp : refine with ICP after Hough
    verbose : print progress

    Returns
    -------
    result : dict with all intermediate and final results
    """
    if scales is None:
        scales = [0.8, 0.9, 1.0, 1.1, 1.2]

    # Step 1: Build R-Table
    if verbose:
        print(f"Building R-Table from {len(ref_faces)} triangles...")
    rtable, ref_cog, ref_props = build_rtable(ref_verts, ref_faces, n_phi, n_theta)
    flat_rt = flatten_rtable(rtable, n_phi, n_theta)
    if verbose:
        print(f"  R-Table: {len(flat_rt['distances'])} entries, "
              f"{len(rtable)} bins occupied, CoG={np.round(ref_cog, 2)}")

    # Step 2: Coarse voting
    if verbose:
        print(f"Coarse voting ({len(test_faces)} test triangles, "
              f"{len(scales)} scales, voxel={coarse_voxel_size})...")
    coarse_results, test_props = coarse_vote(
        test_verts, test_faces, flat_rt,
        coarse_voxel_size=coarse_voxel_size,
        scales=scales, n_phi=n_phi, n_theta=n_theta
    )

    candidates, best_scale = extract_coarse_candidates(coarse_results, top_k=top_k)
    if verbose:
        print(f"  Found {len(candidates)} candidates. "
              f"Best: votes={candidates[0]['votes']}, scale={best_scale:.2f}")
        for i, c in enumerate(candidates[:3]):
            print(f"    #{i+1}: pos={np.round(c['position'], 1)}, "
                  f"votes={c['votes']}, scale={c['scale']:.2f}")

    # Step 3: Fine voting
    if verbose:
        print(f"Fine voting ({len(candidates)} candidates, voxel={fine_voxel_size})...")
    refined = fine_vote(
        test_verts, test_faces, flat_rt, candidates,
        fine_voxel_size=fine_voxel_size,
        distance_variance=distance_variance,
        n_phi=n_phi, n_theta=n_theta
    )
    if verbose and refined:
        print(f"  Best refined: pos={np.round(refined[0]['position'], 1)}, "
              f"density={refined[0]['vote_density']:.1f}")

    # Step 4: Transform estimation
    best = refined[0] if refined else candidates[0]
    if verbose:
        print("Estimating transform...")
    transform = estimate_transform(
        ref_verts, test_verts,
        best['position'], ref_cog, best['scale'],
        use_icp=use_icp
    )
    if verbose:
        print(f"  RMS error: {transform['rms']:.4f}")

    return {
        'rtable': rtable,
        'flat_rtable': flat_rt,
        'ref_cog': ref_cog,
        'ref_props': ref_props,
        'test_props': test_props,
        'coarse_results': coarse_results,
        'coarse_candidates': candidates,
        'best_scale': best_scale,
        'refined_candidates': refined,
        'best_candidate': best,
        'transform': transform,
    }


# ============================================================
# 10. Visualization Helpers
# ============================================================

def visualize_rtable_stats(rtable, ref_cog, n_phi=36, n_theta=18):
    """Plot R-Table statistics: bin heatmap and distance histogram."""
    import matplotlib.pyplot as plt

    # Bin count heatmap
    heatmap = np.zeros((n_phi, n_theta))
    all_dists = []
    for key, entries in rtable.items():
        heatmap[key[0], key[1]] = len(entries)
        for _, _, d in entries:
            all_dists.append(d)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    im = ax.imshow(heatmap.T, aspect='auto', origin='lower',
                   extent=[0, 360, 0, 180])
    ax.set_xlabel('Azimuth (phi bins)')
    ax.set_ylabel('Elevation (theta bins)')
    ax.set_title('R-Table Entry Count per Orientation Bin')
    plt.colorbar(im, ax=ax, label='Count')

    ax = axes[1]
    ax.hist(all_dists, bins=50, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Distance to CoG')
    ax.set_ylabel('Count')
    ax.set_title(f'R-Table Distance Distribution (CoG={np.round(ref_cog, 1)})')
    ax.axvline(np.mean(all_dists), color='r', linestyle='--',
               label=f'Mean={np.mean(all_dists):.1f}')
    ax.legend()

    plt.tight_layout()
    plt.show()


def visualize_accumulator_slice(acc, origin, voxel_size, axis=0, slice_idx=None,
                                candidates=None, title='Accumulator Slice'):
    """Show a 2D slice through the 3D voting accumulator."""
    import matplotlib.pyplot as plt

    if slice_idx is None:
        # Use slice with maximum votes
        if axis == 0:
            sums = acc.sum(axis=(1, 2))
        elif axis == 1:
            sums = acc.sum(axis=(0, 2))
        else:
            sums = acc.sum(axis=(0, 1))
        slice_idx = np.argmax(sums)

    if axis == 0:
        img = acc[slice_idx, :, :]
        xlabel, ylabel = 'Y', 'Z'
    elif axis == 1:
        img = acc[:, slice_idx, :]
        xlabel, ylabel = 'X', 'Z'
    else:
        img = acc[:, :, slice_idx]
        xlabel, ylabel = 'X', 'Y'

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    im = ax.imshow(img.T, aspect='auto', origin='lower')
    ax.set_xlabel(xlabel + ' (voxels)')
    ax.set_ylabel(ylabel + ' (voxels)')
    ax.set_title(f'{title} (axis={axis}, slice={slice_idx})')
    plt.colorbar(im, ax=ax, label='Votes')

    if candidates:
        for c in candidates:
            pos_voxel = (c['position'] - origin) / voxel_size
            if axis == 0:
                ax.plot(pos_voxel[1], pos_voxel[2], 'r*', markersize=15)
            elif axis == 1:
                ax.plot(pos_voxel[0], pos_voxel[2], 'r*', markersize=15)
            else:
                ax.plot(pos_voxel[0], pos_voxel[1], 'r*', markersize=15)

    plt.tight_layout()
    plt.show()


def visualize_result_3d(ref_verts, test_verts, transformed_verts=None,
                        ref_cog=None, est_cog=None,
                        subsample=500, title='3D GHT Result'):
    """3D scatter plot of reference, test, and transformed surfaces."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Subsample for visibility
    def sub(v):
        if len(v) > subsample:
            idx = np.linspace(0, len(v) - 1, subsample, dtype=int)
            return v[idx]
        return v

    ref_s = sub(ref_verts)
    test_s = sub(test_verts)

    ax.scatter(ref_s[:, 0], ref_s[:, 1], ref_s[:, 2],
               c='blue', alpha=0.3, s=1, label='Reference')
    ax.scatter(test_s[:, 0], test_s[:, 1], test_s[:, 2],
               c='green', alpha=0.3, s=1, label='Test')

    if transformed_verts is not None:
        trans_s = sub(transformed_verts)
        ax.scatter(trans_s[:, 0], trans_s[:, 1], trans_s[:, 2],
                   c='red', alpha=0.5, s=2, label='Transformed Ref')

    if ref_cog is not None:
        ax.scatter(*ref_cog, c='blue', s=100, marker='x', label='Ref CoG')
    if est_cog is not None:
        ax.scatter(*est_cog, c='red', s=100, marker='x', label='Est CoG')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# 11. Evaluation Metrics
# ============================================================

def hausdorff_distance(A, B):
    """Compute directed and symmetric Hausdorff distance between point sets."""
    nn_ab = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(B)
    dists_ab, _ = nn_ab.kneighbors(A)

    nn_ba = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(A)
    dists_ba, _ = nn_ba.kneighbors(B)

    h_ab = dists_ab.max()
    h_ba = dists_ba.max()

    return {
        'directed_ab': float(h_ab),
        'directed_ba': float(h_ba),
        'symmetric': float(max(h_ab, h_ba)),
        'mean_ab': float(dists_ab.mean()),
        'mean_ba': float(dists_ba.mean()),
    }
