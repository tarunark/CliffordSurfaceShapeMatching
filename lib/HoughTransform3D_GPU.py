"""
GPU-accelerated 3D Generalized Hough Transform voting kernels.

Uses a compiled CUDA shared library (ght3d_vote.so) called via ctypes.
This bypasses numba.cuda which has context issues on WSL2.

Compile the CUDA kernels with:
    nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_75 -o ght3d_vote.so ght3d_vote.cu

Falls back to CPU if the .so is not found.
"""

import numpy as np
import ctypes
import os

# ============================================================
# Load compiled CUDA library
# ============================================================

_lib_dir = os.path.dirname(os.path.abspath(__file__))
_so_path = os.path.join(_lib_dir, 'ght3d_vote.so')

HAS_CUDA = False
_cuda_lib = None

if os.path.exists(_so_path):
    try:
        _cuda_lib = ctypes.CDLL(_so_path)
        HAS_CUDA = True
        print(f"[HoughTransform3D_GPU] Loaded CUDA kernels from {_so_path}")
    except OSError as ex:
        print(f"[HoughTransform3D_GPU] Failed to load {_so_path}: {ex}")
else:
    print(f"[HoughTransform3D_GPU] CUDA library not found at {_so_path}")
    print(f"  Compile with: nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_75 -o ght3d_vote.so ght3d_vote.cu")


# ============================================================
# ctypes helpers
# ============================================================

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int_p = ctypes.POINTER(ctypes.c_int)


def _as_double_p(arr):
    """Ensure C-contiguous float64 array and return ctypes pointer."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a.ctypes.data_as(_c_double_p), a


def _as_int_p(arr):
    """Ensure C-contiguous int32 array and return ctypes pointer."""
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a.ctypes.data_as(_c_int_p), a


# ============================================================
# GPU voting wrappers
# ============================================================

def gpu_coarse_vote(test_verts, test_faces, flat_rtable,
                    coarse_voxel_size=10.0, scales=None,
                    n_phi=36, n_theta=18, padding=1.2):
    """GPU-accelerated coarse voting. Drop-in replacement for coarse_vote().

    Same interface and return format as the CPU version.
    """
    from HoughTransform3D import compute_triangle_properties

    if not HAS_CUDA:
        raise RuntimeError("CUDA library not available. Compile ght3d_vote.cu first.")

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

    n_test = test_centroids.shape[0]
    n_ref = ref_normals.shape[0]
    n_bins = n_phi * n_theta

    max_dist = distances.max()
    max_scale = max(scales)
    expand = max_dist * max_scale * padding

    bbox_min = test_centroids.min(axis=0) - expand
    bbox_max = test_centroids.max(axis=0) + expand

    acc_shape = np.ceil((bbox_max - bbox_min) / coarse_voxel_size).astype(np.int32)
    acc_shape = np.maximum(acc_shape, 1)
    origin = bbox_min.copy()

    # Prepare ctypes pointers
    p_tc, tc = _as_double_p(test_centroids)
    p_tn, tn = _as_double_p(test_normals)
    p_rn, rn = _as_double_p(ref_normals)
    p_td, td = _as_double_p(to_cog_dirs)
    p_dist, dist = _as_double_p(distances)
    p_bs, bs = _as_int_p(bin_starts)
    p_bc, bc = _as_int_p(bin_counts)

    ax, ay, az = int(acc_shape[0]), int(acc_shape[1]), int(acc_shape[2])

    # Use batch function: one GPU allocation, all scales in a loop
    scales_arr = np.array(scales, dtype=np.float64)
    n_scales = len(scales)
    all_accs = np.zeros((n_scales, ax, ay, az), dtype=np.int32)

    _cuda_lib.launch_coarse_vote_batch(
        p_tc, p_tn, ctypes.c_int(n_test),
        p_rn, p_td, p_dist, ctypes.c_int(n_ref),
        p_bs, p_bc, ctypes.c_int(n_bins),
        ctypes.c_int(n_phi), ctypes.c_int(n_theta),
        scales_arr.ctypes.data_as(_c_double_p), ctypes.c_int(n_scales),
        ctypes.c_double(origin[0]), ctypes.c_double(origin[1]), ctypes.c_double(origin[2]),
        ctypes.c_double(coarse_voxel_size),
        ctypes.c_int(ax), ctypes.c_int(ay), ctypes.c_int(az),
        all_accs.ctypes.data_as(_c_int_p)
    )

    results = []
    for i, scale in enumerate(scales):
        results.append((all_accs[i], scale, origin.copy(), coarse_voxel_size))

    return results, test_props


def gpu_fine_vote(test_verts, test_faces, flat_rtable, candidates,
                  fine_voxel_size=2.0, search_radius=None,
                  distance_variance=0.05, dist_var_steps=5,
                  n_phi=36, n_theta=18):
    """GPU-accelerated fine voting. Drop-in replacement for fine_vote()."""
    from HoughTransform3D import compute_triangle_properties

    if not HAS_CUDA:
        raise RuntimeError("CUDA library not available. Compile ght3d_vote.cu first.")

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

    n_test = test_centroids.shape[0]
    n_ref = ref_normals.shape[0]
    n_bins = n_phi * n_theta

    fine_shape = int(np.ceil(2 * search_radius / fine_voxel_size))
    fine_shape = max(fine_shape, 3)

    # Prepare ctypes pointers (done once, reused across candidates)
    p_tc, tc = _as_double_p(test_centroids)
    p_tn, tn = _as_double_p(test_normals)
    p_rn, rn = _as_double_p(ref_normals)
    p_td, td = _as_double_p(to_cog_dirs)
    p_dist, dist = _as_double_p(distances)
    p_bs, bs = _as_int_p(bin_starts)
    p_bc, bc = _as_int_p(bin_counts)

    refined = []
    for cand in candidates:
        pos = cand['position']
        scale = cand['scale']
        fine_origin = pos - search_radius

        acc = np.zeros((fine_shape, fine_shape, fine_shape), dtype=np.int32)
        p_acc = acc.ctypes.data_as(_c_int_p)

        _cuda_lib.launch_fine_vote(
            p_tc, p_tn, ctypes.c_int(n_test),
            p_rn, p_td, p_dist, ctypes.c_int(n_ref),
            p_bs, p_bc, ctypes.c_int(n_bins),
            ctypes.c_int(n_phi), ctypes.c_int(n_theta),
            ctypes.c_double(scale),
            ctypes.c_double(fine_origin[0]), ctypes.c_double(fine_origin[1]), ctypes.c_double(fine_origin[2]),
            ctypes.c_double(fine_voxel_size), ctypes.c_int(fine_shape),
            ctypes.c_int(dist_var_steps), ctypes.c_double(distance_variance),
            p_acc
        )

        # Find peak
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
            'fine_voxel_size': fine_voxel_size,
        })

    refined.sort(key=lambda r: r['vote_density'], reverse=True)
    return refined


# ============================================================
# Full GPU pipeline
# ============================================================

def run_ght3d_gpu(ref_verts, ref_faces, test_verts, test_faces,
                  coarse_voxel_size=10.0, fine_voxel_size=2.0,
                  scales=None, n_phi=36, n_theta=18,
                  top_k=5, distance_variance=0.05,
                  use_icp=True, verbose=True):
    """GPU-accelerated full 3D GHT pipeline. Drop-in replacement for run_ght3d().

    Uses compiled CUDA kernels for coarse and fine voting, CPU for everything else.
    """
    import time
    from HoughTransform3D import (
        build_rtable, flatten_rtable, extract_coarse_candidates,
        estimate_transform
    )

    if scales is None:
        scales = [0.8, 0.9, 1.0, 1.1, 1.2]

    # Step 1: Build R-Table (CPU - fast enough)
    t0 = time.time()
    rtable, ref_cog, ref_props = build_rtable(ref_verts, ref_faces, n_phi, n_theta)
    flat_rt = flatten_rtable(rtable, n_phi, n_theta)
    if verbose:
        print(f"R-Table: {len(flat_rt['distances'])} entries, "
              f"{len(rtable)} bins, CoG={np.round(ref_cog, 2)} [{time.time()-t0:.2f}s]")

    # Step 2: Coarse voting (GPU)
    t0 = time.time()
    coarse_results, test_props = gpu_coarse_vote(
        test_verts, test_faces, flat_rt,
        coarse_voxel_size=coarse_voxel_size,
        scales=scales, n_phi=n_phi, n_theta=n_theta
    )
    candidates, best_scale = extract_coarse_candidates(coarse_results, top_k=top_k)
    if verbose:
        print(f"Coarse voting (GPU): {len(candidates)} candidates, "
              f"best={candidates[0]['votes']} votes, scale={best_scale:.2f} [{time.time()-t0:.2f}s]")

    # Step 3: Fine voting (GPU)
    t0 = time.time()
    refined = gpu_fine_vote(
        test_verts, test_faces, flat_rt, candidates,
        fine_voxel_size=fine_voxel_size,
        distance_variance=distance_variance,
        n_phi=n_phi, n_theta=n_theta
    )
    if verbose and refined:
        print(f"Fine voting (GPU): best density={refined[0]['vote_density']:.1f} [{time.time()-t0:.2f}s]")

    # Step 4: Transform estimation (CPU)
    t0 = time.time()
    best = refined[0] if refined else candidates[0]
    transform = estimate_transform(
        ref_verts, test_verts,
        best['position'], ref_cog, best['scale'],
        use_icp=use_icp
    )
    if verbose:
        print(f"Transform: RMS={transform['rms']:.4f} [{time.time()-t0:.2f}s]")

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
