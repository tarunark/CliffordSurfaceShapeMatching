"""
Adaptive 3D Surface Matching Pipeline for CT Organ Segmentations
=================================================================

Combines three techniques from the 3D shape matching framework into an end-to-end
algorithm that aligns a reference organ surface to a target and transfers labels:

  Stage 1: Surface from segmentation (precomputed, e.g. CT-ORG .npy files).
  Stage 2: Adaptive coarse-to-fine rigid alignment.
           At each frequency level:
             - FFT cross-correlation on band-limited spherical depth maps
               recovers rotation (Z-axis shift in polar map domain).
             - GHT confirmation: band-limited R-table votes for CoG position,
               providing a translation correction that is consistent with the
               current level of surface detail.
  Stage 3: Non-rigid TPS warp from rigid-aligned reference onto target
           for local shape deformation.
  Stage 4: Label transfer from reference voxel volume onto target voxel grid
           using the composed rigid + TPS transform.
  Stage 5: Evaluation via surface Hausdorff distance and (optional) volumetric
           Dice against ground-truth labels.

All stages build on lib/SphericalRadialMap, lib/FFTSurfaceAlign,
lib/HoughTransform3D_Radial, and lib/DeformableMatch.
"""

import numpy as np
from scipy.fft import fft2, ifft2
from sklearn.neighbors import NearestNeighbors

from SphericalRadialMap import to_polar_map, fill_gaps, from_polar_map
from FFTSurfaceAlign import (
    truncate_spectrum_2d, fft_cross_correlation_2d, circular_shift_2d,
    build_frequency_schedule,
)
from HoughTransform3D_Radial import (
    build_rtable_radial, compute_cog, coarse_vote_radial, extract_candidates,
)


# ============================================================
# 1. Helpers
# ============================================================

def _rot_z(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _apply_rigid(verts, R, t, scale=1.0):
    """Apply (R, t, scale) as: verts_out = scale * verts @ R.T + t."""
    return scale * verts @ R.T + t


def _surface_hausdorff(a, b, percentile=95):
    """Symmetric Hausdorff distance (percentile-clipped) between two point sets."""
    nn_ab = NearestNeighbors(n_neighbors=1).fit(b)
    d_ab, _ = nn_ab.kneighbors(a)
    nn_ba = NearestNeighbors(n_neighbors=1).fit(a)
    d_ba, _ = nn_ba.kneighbors(b)
    return {
        'mean_ab': float(d_ab.mean()),
        'mean_ba': float(d_ba.mean()),
        'mean_sym': float(0.5 * (d_ab.mean() + d_ba.mean())),
        f'p{percentile}_sym': float(max(np.percentile(d_ab, percentile),
                                        np.percentile(d_ba, percentile))),
        'max_sym': float(max(d_ab.max(), d_ba.max())),
    }


# ============================================================
# 2. Adaptive coarse-to-fine rigid alignment (FFT + GHT)
# ============================================================

def adaptive_rigid_align(ref_verts, ref_faces, tgt_verts, tgt_faces,
                          n_levels=5, n_phi=180, n_theta=90,
                          max_rtable=2000,
                          coarse_voxel_size=12.0,
                          use_final_icp=True,
                          verbose=True):
    """Adaptive coarse-to-fine rigid alignment combining FFT + GHT per level.

    The algorithm maintains a cumulative rigid transform (R_cum, t_cum) that
    maps target vertices into the reference frame.  At each frequency level:

      1. Apply current transform to target.
      2. Build band-limited depth maps (ref and transformed target).
      3. FFT cross-correlation -> dphi pixel shift -> Z-axis rotation angle.
      4. Compose rotation into R_cum.
      5. GHT vote on the band-limited surfaces with a band-limited R-table
         -> refined CoG position; delta from reference CoG is folded into t_cum.

    A final ICP (via estimate_transform) polishes the rigid estimate.

    Parameters
    ----------
    ref_verts, ref_faces : reference surface mesh
    tgt_verts, tgt_faces : target surface mesh
    n_levels : int -- number of coarse-to-fine FFT levels
    n_phi, n_theta : depth-map resolution
    max_rtable : subsample budget for the R-table at each GHT confirmation step
    coarse_voxel_size : voxel size for GHT accumulator
    use_final_icp : whether to run ICP after the adaptive loop

    Returns
    -------
    result : dict with
      'R', 't', 'scale'        -- final rigid transform (tgt -> ref frame)
      'tgt_aligned'            -- (N, 3) target vertices after transform
      'ref_cog', 'tgt_cog0'    -- initial centers
      'levels'                 -- list of per-level diagnostics
      'hausdorff'              -- Hausdorff stats between aligned target and reference
    """
    ref_verts = np.asarray(ref_verts, dtype=float)
    tgt_verts = np.asarray(tgt_verts, dtype=float)

    ref_cog = compute_cog(ref_verts, ref_faces)
    tgt_cog0 = compute_cog(tgt_verts, tgt_faces)

    # Initial: translate target so its CoG coincides with reference CoG.
    R_cum = np.eye(3)
    t_cum = ref_cog - tgt_cog0
    scale = 1.0
    tgt_cur = _apply_rigid(tgt_verts, R_cum, t_cum)

    # Build band-limited depth maps on a fixed grid.
    # The phi axis (axis 0) covers [-pi, pi], n_phi bins.
    max_freq_phi = n_phi // 2
    max_freq_theta = n_theta // 2
    cutoffs = build_frequency_schedule(max_freq_phi, max_freq_theta,
                                        n_levels, 'exponential')

    levels_info = []
    prev_dphi_total = 0  # cumulative pixel shift for narrowing search window

    for lvl, (kp, kt) in enumerate(cutoffs):
        # Build polar maps on the CURRENT target state (after previous updates)
        ref_map, ref_cnt, _ = to_polar_map(ref_verts, n_phi, n_theta, center=ref_cog)
        tgt_map, tgt_cnt, _ = to_polar_map(tgt_cur, n_phi, n_theta, center=ref_cog)
        ref_filled = fill_gaps(ref_map, ref_cnt)
        tgt_filled = fill_gaps(tgt_map, tgt_cnt)

        # Truncate to current frequency level
        spec_ref = truncate_spectrum_2d(fft2(ref_filled), kp, kt)
        spec_tgt = truncate_spectrum_2d(fft2(tgt_filled), kp, kt)
        ref_bl = ifft2(spec_ref).real
        tgt_bl = ifft2(spec_tgt).real

        # Search window: full at first two levels, then narrow
        if lvl <= 1:
            sr_phi, sr_theta = None, None
        else:
            sr_phi = max(3, int(n_phi * 0.2 / lvl))
            sr_theta = max(3, int(n_theta * 0.2 / lvl))

        dphi, dtheta, corr = fft_cross_correlation_2d(
            ref_bl, tgt_bl,
            search_center_phi=0, search_center_theta=0,
            search_radius_phi=sr_phi, search_radius_theta=sr_theta,
        )

        # Convert phi shift to a Z-axis rotation.
        # dphi>n_phi/2 means the shift wrapped around: interpret as negative.
        dphi_signed = dphi if dphi <= n_phi // 2 else dphi - n_phi
        # The cross-correlation finds the shift needed to align target TO ref.
        # In the polar map, a phi shift of +k corresponds to rotating by
        # +k * (2*pi/n_phi) around Z.
        rot_angle = dphi_signed * (2 * np.pi / n_phi)
        R_level = _rot_z(rot_angle)

        # Compose into cumulative rotation (around ref_cog)
        R_new = R_level @ R_cum
        t_new = ref_cog - R_level @ (ref_cog - t_cum) + R_level @ (np.zeros(3))
        # Equivalent to: apply R_level around ref_cog:  p -> ref_cog + R_level @ (p - ref_cog)
        # For a target point p_t, currently at p_cur = R_cum @ p_t * scale + t_cum.
        # After rotation around ref_cog: R_level @ (p_cur - ref_cog) + ref_cog
        #                               = R_level @ R_cum @ p_t + R_level @ t_cum - R_level @ ref_cog + ref_cog
        # So R_cum <- R_level @ R_cum ; t_cum <- R_level @ (t_cum - ref_cog) + ref_cog
        R_cum = R_level @ R_cum
        t_cum = R_level @ (t_cum - ref_cog) + ref_cog
        tgt_cur = _apply_rigid(tgt_verts, R_cum, t_cum, scale)

        # --- GHT confirmation at this level ---
        # Build a small R-table from the band-limited reference surface
        # (reconstructed from ref_bl).  Use the target current state to vote.
        ref_bl_verts = from_polar_map(ref_bl, {
            'center': ref_cog,
            'phi_range': (-np.pi, np.pi),
            'theta_range': (-np.pi / 2, np.pi / 2),
            'n_phi': n_phi, 'n_theta': n_theta,
        })
        if len(ref_bl_verts) < 50:
            ref_bl_verts = ref_verts  # fallback
        rtable_lvl, _, _ = build_rtable_radial(ref_bl_verts, faces=None,
                                                max_entries=min(max_rtable, len(ref_bl_verts)))

        # Vote at current level (single scale = 1.0 since we are in rigid mode)
        coarse_results, _ = coarse_vote_radial(
            tgt_cur, tgt_faces, rtable_lvl,
            coarse_voxel_size=coarse_voxel_size,
            scales=[1.0], padding=1.3,
            max_test_points=min(2000, len(tgt_cur)),
        )
        cands, _ = extract_candidates(coarse_results, top_k=1)
        if cands:
            ght_cog = np.array(cands[0]['position'])
            delta_t = ref_cog - ght_cog
            # Dampen the correction at finer levels so that FFT rotation dominates
            damp = 1.0 if lvl == 0 else 0.5
            t_cum = t_cum + damp * delta_t
            tgt_cur = _apply_rigid(tgt_verts, R_cum, t_cum, scale)
            ght_votes = int(cands[0]['votes'])
        else:
            ght_cog = np.array([np.nan, np.nan, np.nan])
            ght_votes = 0

        # Level diagnostics
        level_entry = {
            'freq_cutoff': (kp, kt),
            'dphi': int(dphi), 'dtheta': int(dtheta),
            'dphi_signed': int(dphi_signed),
            'rot_angle_deg': float(np.degrees(rot_angle)),
            'fft_peak': float(corr.max()),
            'ght_cog': ght_cog,
            'ght_votes': ght_votes,
            'ref_bl_pts': len(ref_bl_verts),
        }
        levels_info.append(level_entry)
        if verbose:
            print(f"  [L{lvl}] freq=({kp},{kt})  dphi={dphi_signed:+d}  "
                  f"rot={np.degrees(rot_angle):+.1f}deg  "
                  f"GHT votes={ght_votes}")

    # --- Final ICP polish ---
    if use_final_icp:
        from point_matching import IterativeClosestPoint
        # ICP uses row-vector convention: tgt_cur @ R + t ~ ref_verts
        # Subsample for ICP speed
        n_icp = min(3000, len(tgt_cur))
        idx_a = np.random.default_rng(0).choice(len(tgt_cur), n_icp, replace=False)
        idx_b = np.random.default_rng(1).choice(len(ref_verts),
                                                  min(3000, len(ref_verts)), replace=False)
        _, R_icp_row, t_icp_row, rms = IterativeClosestPoint(
            tgt_cur[idx_a], ref_verts[idx_b],
            maxIterations=30, rmsTolerance=0.5, noChangeTolerance=0.01,
        )
        # Apply to all target vertices
        tgt_cur = tgt_cur @ R_icp_row + t_icp_row
        # Update cumulative (row-vector composition):
        # previously tgt_cur_row = tgt_verts @ R_cum.T + t_cum  (col convention)
        # new: tgt_cur_row @ R_icp_row + t_icp_row
        #     = tgt_verts @ (R_cum.T @ R_icp_row) + (t_cum @ R_icp_row + t_icp_row)
        # Back to col convention: R_cum_new = (R_cum.T @ R_icp_row).T = R_icp_row.T @ R_cum
        R_cum = R_icp_row.T @ R_cum
        t_cum = t_cum @ R_icp_row + t_icp_row
        if verbose:
            print(f"  [ICP] rms={rms:.3f}")

    hd = _surface_hausdorff(tgt_cur, ref_verts)

    return {
        'R': R_cum,
        't': t_cum,
        'scale': scale,
        'tgt_aligned': tgt_cur,
        'ref_cog': ref_cog,
        'tgt_cog0': tgt_cog0,
        'levels': levels_info,
        'hausdorff': hd,
    }


# ============================================================
# 3. TPS non-rigid refinement
# ============================================================

def tps_refine_surfaces(ref_verts, tgt_verts_aligned, n_samples=300,
                        lamda1_init=0.1, lamda2_init=0.001,
                        T_init=0.5, T_finalfac=100, anneal_rate=0.93,
                        nn_max_dist_factor=3.0, verbose=True):
    """Fit a TPS warp that deforms the rigid-aligned reference onto the target.

    Uses fixed nearest-neighbor correspondences (NOT soft-assign) to avoid
    correspondence collapse when the coordinate scale is mismatched to the
    annealing temperature.  Coordinates are normalized to unit scale before
    TPS fitting for numerical stability, then de-normalized in the returned
    `warp_fn`.

    Pipeline:
      1. Sample n reference points.
      2. For each, find its nearest neighbor in the rigid-aligned target.
      3. Reject correspondences whose distance exceeds
         `nn_max_dist_factor * median(nn_dist)` (outlier protection).
      4. Normalize both point sets (center + scale).
      5. Call tpsMatchImpl with `correspond=False` so `m = I` stays fixed and
         the algorithm only anneals the regularization weights.
      6. Return a warp_fn that round-trips normalized coords.

    Parameters
    ----------
    ref_verts : (N, 3) reference surface points
    tgt_verts_aligned : (M, 3) rigid-aligned target points
    n_samples : number of ref points to use as TPS control points
    lamda1_init : affine-regularization weight (smaller = more flexible)
    T_init, T_finalfac, anneal_rate : lambda-annealing schedule
    nn_max_dist_factor : drop correspondences beyond this * median NN dist

    Returns
    -------
    tps_result : dict with 'c', 'd', 'warp_fn', 'rms', etc.
    """
    from DeformableMatch import tpsMatchImpl, ctps_gen_K

    rng = np.random.default_rng(0)
    n = min(n_samples, len(ref_verts), len(tgt_verts_aligned))
    idx_r = rng.choice(len(ref_verts), size=n, replace=False)
    x_ref = ref_verts[idx_r]

    # Deterministic one-to-one correspondence via nearest neighbor
    nn = NearestNeighbors(n_neighbors=1).fit(tgt_verts_aligned)
    nn_dists, nn_idx = nn.kneighbors(x_ref)
    y_tgt = tgt_verts_aligned[nn_idx[:, 0]]

    # Reject outlier correspondences (too far from current rigid alignment)
    med = float(np.median(nn_dists))
    keep = (nn_dists[:, 0] < nn_max_dist_factor * max(med, 1e-3))
    x_ref = x_ref[keep]
    y_tgt = y_tgt[keep]
    n_kept = len(x_ref)
    if verbose:
        print(f"  [TPS] {n_kept}/{n} NN correspondences kept "
              f"(median dist={med:.2f}, threshold={nn_max_dist_factor*med:.2f})")

    if n_kept < 10:
        raise ValueError(f"TPS: only {n_kept} correspondences survived filtering")

    # Normalize coordinates so TPS temperature/lambda schedules are well-scaled.
    center = x_ref.mean(axis=0)
    rms_ref = float(np.sqrt(np.mean(np.sum((x_ref - center) ** 2, axis=1))))
    scale = max(rms_ref, 1e-6)

    x_n = (x_ref - center) / scale
    y_n = (y_tgt - center) / scale

    # Homogeneous form: (n, dim+1) with last col = 1
    x_h = np.hstack([x_n, np.ones((n_kept, 1))])
    y_h = np.hstack([y_n, np.ones((n_kept, 1))])

    result = tpsMatchImpl(
        x_h, y_h,
        T_init=T_init, T_finalfac=T_finalfac, anneal_rate=anneal_rate,
        lamda1_init=lamda1_init, lamda2_init=lamda2_init,
        disp=0, correspond=False,   # fixed NN correspondences
    )

    c = result['c']
    d = result['d']

    def warp_fn(pts):
        """Apply the fitted TPS to arbitrary 3D points.

        Handles the normalization roundtrip: pts_world -> pts_normalized ->
        warp -> de-normalize -> pts_world.
        """
        pts = np.asarray(pts, dtype=float)
        pts_n = (pts - center) / scale
        pts_h = np.hstack([pts_n, np.ones((len(pts_n), 1))])
        K = ctps_gen_K(pts_h, x_h)
        warped_nh = pts_h @ d + K @ c
        warped_n = warped_nh[:, :3]
        return warped_n * scale + center

    rms_final = result['error'][-1] if result.get('error') else np.nan
    if verbose:
        # Residual reported by tpsMatchImpl is in normalized units
        print(f"  [TPS] fitted on {n_kept} samples, "
              f"residual (normalized)={rms_final:.4f}  "
              f"(~ {rms_final * scale:.2f} in world units)")

    return {
        'x_h': x_h, 'y_h': y_h,
        'c': c, 'd': d,
        'center': center, 'scale': scale,
        'warp_fn': warp_fn,
        'rms': float(rms_final) if not np.isnan(rms_final) else None,
    }


# ============================================================
# 4. Full transform + label transfer
# ============================================================

def compose_transform(rigid_result, tps_result=None):
    """Return a function that maps reference points into target space.

    The rigid_result from adaptive_rigid_align gives a transform T_rigid
    that maps TARGET -> REFERENCE frame.  To transfer reference labels INTO
    target space, we need the INVERSE of the rigid transform and the INVERSE
    of the TPS warp.

    For convenience this function returns BOTH:
      forward_fn  : ref points -> target points  (for label transfer)
      inverse_fn  : target points -> ref points  (for querying reference labels)
    """
    R = rigid_result['R']
    t = rigid_result['t']
    s = rigid_result['scale']
    R_inv = R.T  # orthogonal
    # target = s * R @ source + t  (applied to the target in the adaptive algo)
    # The rigid_result maps ORIGINAL target -> reference frame.  Its inverse
    # maps reference frame -> original target:
    #     p_tgt = R_inv @ (p_ref - t) / s

    def forward_fn(pts_ref):
        """Reference frame -> target frame (inverse rigid, no TPS since TPS
        was fit in the reference frame between aligned_tgt and ref)."""
        pts_ref = np.asarray(pts_ref, dtype=float)
        return (pts_ref - t) @ R_inv.T / s

    def inverse_fn(pts_tgt):
        """Target frame -> reference frame (forward rigid, then optional TPS)."""
        pts_tgt = np.asarray(pts_tgt, dtype=float)
        pts_ref = s * pts_tgt @ R.T + t
        if tps_result is not None:
            pts_ref = tps_result['warp_fn'](pts_ref)
        return pts_ref

    return forward_fn, inverse_fn


def transfer_labels_to_target(ref_label_volume, ref_spacing,
                                tgt_shape, tgt_spacing,
                                forward_fn,
                                ref_origin=(0, 0, 0), tgt_origin=(0, 0, 0)):
    """Push reference voxel labels into a target label volume.

    For each nonzero reference voxel, compute its world coordinates in the
    reference frame, map to target world coordinates via forward_fn, then
    splat the label into the target voxel grid.  Empty target voxels are
    filled by nearest-neighbor dilation.

    Parameters
    ----------
    ref_label_volume : (D, H, W) int label volume
    ref_spacing, tgt_spacing : (3,) voxel size in world units
    tgt_shape : (3,) output target volume shape
    forward_fn : callable ref_world_pts -> tgt_world_pts
    ref_origin, tgt_origin : (3,) world coord of voxel (0,0,0)

    Returns
    -------
    tgt_label_volume : (D, H, W) int label volume
    """
    nonzero = np.argwhere(ref_label_volume > 0)
    if len(nonzero) == 0:
        return np.zeros(tgt_shape, dtype=ref_label_volume.dtype)

    labels = ref_label_volume[nonzero[:, 0], nonzero[:, 1], nonzero[:, 2]]

    # Convert voxel indices to world coordinates
    ref_spacing = np.asarray(ref_spacing)
    tgt_spacing = np.asarray(tgt_spacing)
    ref_origin = np.asarray(ref_origin)
    tgt_origin = np.asarray(tgt_origin)

    ref_world = nonzero.astype(float) * ref_spacing + ref_origin
    tgt_world = forward_fn(ref_world)

    # Convert target world coords back to voxel indices
    tgt_vox = np.round((tgt_world - tgt_origin) / tgt_spacing).astype(int)

    # Clip to volume bounds
    tgt_shape = np.asarray(tgt_shape)
    valid = np.all((tgt_vox >= 0) & (tgt_vox < tgt_shape), axis=1)
    tgt_vox = tgt_vox[valid]
    labels_v = labels[valid]

    tgt_label_volume = np.zeros(tgt_shape, dtype=ref_label_volume.dtype)
    tgt_label_volume[tgt_vox[:, 0], tgt_vox[:, 1], tgt_vox[:, 2]] = labels_v

    return tgt_label_volume


def dice_score(a, b, label=None):
    """Dice coefficient between two integer label volumes (optionally per label)."""
    if label is not None:
        a_m = (a == label)
        b_m = (b == label)
    else:
        a_m = a > 0
        b_m = b > 0
    inter = np.logical_and(a_m, b_m).sum()
    s = a_m.sum() + b_m.sum()
    if s == 0:
        return 1.0
    return 2.0 * inter / s
