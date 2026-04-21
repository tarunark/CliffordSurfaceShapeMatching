"""
Unified 3D Surface Alignment in Conformal Geometric Algebra
===========================================================

Implements the Chapter 8 unification in code:

  * **Offset (translation) estimation** via the radial 3D Generalised Hough
    Transform (GHT_3D_CGA). The GHT's R-table is the Spherical Radial
    Distance Map entry set, and its best vote peak is the estimated
    centre-of-gravity (CoG) of the target surface.

  * **Rotation estimation** via 2D coarse-to-fine FFT cross-correlation on
    the Spherical Depth Map (3D_FFT_CoarseToFine). A rotation of the
    surface about the vertical axis shows up as a circular shift along the
    phi axis of the depth map; a shift along theta corresponds to a
    nutation rotation.

Both recovered components are packaged as **CGA versors** using the
existing cga_utils building blocks. The full rigid transform is then a
single composite versor

        V  =  T_target  *  R_phi  *  R_theta  *  T_ref^{-1}

which, when applied with the sandwich product  V * up(P) * ~V, maps a
point on the reference surface to its position on the target surface.
The decomposed versors (T_ref, R, T_target) are all returned as
diagnostics so downstream code can inspect or interpolate any of them.

The file deliberately wraps the existing implementations instead of
re-deriving them: the GHT lives in HoughTransform3D_Radial.py, the
coarse-to-fine FFT aligner lives in FFTSurfaceAlign.py, and the CGA
primitives live in cga_utils.py. This module is the unification layer.
"""

from __future__ import annotations

import numpy as np

# --- existing components from lib/ ----------------------------------------

from HoughTransform3D_Radial import (
    run_ght3d_radial,
    build_rtable_radial,
    compute_cog,
)
from FFTSurfaceAlign import (
    align_surfaces,
    coarse_to_fine_surface_align,
    to_polar_map,
    fill_gaps,
    from_polar_map,
    circular_shift_2d,
)

# CGA primitives. `clifford.g3c` exposes e1..e5, e12, e23, e13, E0, einf, eo,
# up(), down(). cga_utils wraps these in translation/rotation/dilator helpers.
from clifford.g3c import e1, e2, e3, e12, e13, e23, einf, eo, E0, up, down
from cga_utils import (
    translation,
    dialation,
    applyVersor,
)


# ============================================================================
# 1. Translator extraction — GHT_3D_CGA
# ============================================================================

def estimate_translation_versor(ref_verts, ref_faces,
                                test_verts, test_faces,
                                coarse_voxel_size=10.0,
                                fine_voxel_size=2.0,
                                scales=None,
                                max_entries=5000,
                                top_k=5,
                                distance_variance=0.05,
                                use_icp=False,
                                verbose=False):
    """Run the radial 3D GHT and package its result as a CGA translator.

    Parameters
    ----------
    ref_verts, ref_faces : reference (template) surface mesh
    test_verts, test_faces : target (query) surface mesh
    coarse_voxel_size, fine_voxel_size : GHT accumulator resolutions (mm)
    scales : list[float] | None — scale hypotheses for coarse voting
    max_entries : int — R-table subsample budget
    top_k : int — coarse candidates forwarded to fine voting
    distance_variance : float — fractional distance slack in fine voting
    use_icp : bool — run ICP as a final refinement (slower, more accurate)
    verbose : bool

    Returns
    -------
    result : dict with fields
        'T'            – clifford multivector, the CGA translator from the
                         reference CoG to the estimated target CoG.
        'T_ref'        – translator encoding the reference CoG position
        'T_tgt'        – translator encoding the estimated target CoG
        'offset'       – (3,) numpy array, Cartesian target_cog - ref_cog
        'ref_cog'      – (3,) numpy array, reference CoG
        'est_cog'      – (3,) numpy array, estimated target CoG
        'scale'        – float, uniform scale recovered by GHT
        'S'            – clifford multivector, the CGA dilator (uniform scale)
        'ght_result'   – full result dict from run_ght3d_radial for downstream
                         inspection / visualization.

    Notes
    -----
    The CGA translator ``T = exp(-t · e_inf / 2)`` satisfies
    ``T * up(X) * ~T = up(X + t)``, so applying ``T`` to a conformal point
    translates the underlying Euclidean point by ``t``. Here ``t`` is the
    vector from the reference CoG to the estimated target CoG. The uniform
    scale factor is returned as a separate dilator ``S`` so the caller can
    compose ``T * R * S * T_ref^{-1}`` with whichever ordering they prefer.
    """
    ght_result = run_ght3d_radial(
        ref_verts=ref_verts, ref_faces=ref_faces,
        test_verts=test_verts, test_faces=test_faces,
        coarse_voxel_size=coarse_voxel_size,
        fine_voxel_size=fine_voxel_size,
        scales=scales,
        max_entries=max_entries,
        top_k=top_k,
        distance_variance=distance_variance,
        use_icp=use_icp,
        verbose=verbose,
    )

    ref_cog = np.asarray(ght_result['ref_cog'], dtype=float)
    best = ght_result['best_candidate']
    est_cog = np.asarray(best['position'], dtype=float)
    scale_factor = float(best['scale'])

    offset = est_cog - ref_cog

    # Build the CGA translators and dilator via cga_utils.
    offset_mv = offset[0] * e1 + offset[1] * e2 + offset[2] * e3
    ref_cog_mv = ref_cog[0] * e1 + ref_cog[1] * e2 + ref_cog[2] * e3
    est_cog_mv = est_cog[0] * e1 + est_cog[1] * e2 + est_cog[2] * e3

    T = translation(offset_mv)           # pure offset in reference frame
    T_ref = translation(ref_cog_mv)      # reference CoG as a translator
    T_tgt = translation(est_cog_mv)      # target CoG as a translator
    S = dialation(scale_factor)          # uniform scale

    return {
        'T': T,
        'T_ref': T_ref,
        'T_tgt': T_tgt,
        'S': S,
        'offset': offset,
        'ref_cog': ref_cog,
        'est_cog': est_cog,
        'scale': scale_factor,
        'ght_result': ght_result,
    }


# ============================================================================
# 2. Rotor extraction — 3D_FFT_CoarseToFine
# ============================================================================

def _depth_map_shifts_to_rotor(rot_phi_deg: float, rot_theta_deg: float):
    """Convert depth-map (phi, theta) circular shifts into a CGA rotor.

    The Spherical Depth Map is parameterized so that:
      * phi   — azimuth about the world +z axis. A circular shift along phi
                by  Δφ  is the footprint of a 3D rotation about +z by the
                same angle.
      * theta — elevation from +z. A circular shift along theta by  Δθ  is
                the footprint of a small-angle nutation. We model it as a
                rotation about the world +x axis (bivector e23). This is
                the same convention used in cga_utils.R_euler.

    The composed rotor is  R = R_phi * R_theta  (phi first, then theta),
    applied as  R * X * ~R.

    Parameters
    ----------
    rot_phi_deg : float — phi-axis rotation in degrees
    rot_theta_deg : float — theta-axis rotation in degrees

    Returns
    -------
    R : clifford multivector — the composed rotor
    R_phi, R_theta : individual components (returned as a tuple for
        diagnostics)
    """
    phi_rad = np.deg2rad(rot_phi_deg)
    theta_rad = np.deg2rad(rot_theta_deg)

    # Exponential-of-bivector form:  R = exp(-θ/2 · B)
    # e12 is the bivector of the x-y plane → rotates points about +z
    # e23 is the bivector of the y-z plane → rotates points about +x
    R_phi = np.e ** (-phi_rad / 2.0 * e12)
    R_theta = np.e ** (-theta_rad / 2.0 * e23)
    R = R_phi * R_theta

    return R, R_phi, R_theta


def estimate_rotation_rotor(ref_verts, tgt_verts,
                            n_phi=360, n_theta=180,
                            n_levels=6, schedule='exponential',
                            refine_window_fraction=0.3,
                            ref_center=None, tgt_center=None):
    """Run the coarse-to-fine FFT surface aligner and package the result as a rotor.

    Parameters
    ----------
    ref_verts, tgt_verts : (N, 3) float — surface point clouds. These are
        expected to have already had their translation removed (i.e.
        centred at a common origin). The recommended workflow is to first
        call ``estimate_translation_versor`` and use its ``offset`` to
        bring the two surfaces into a common frame before calling this
        function.
    n_phi, n_theta : depth-map resolution (bins)
    n_levels : number of coarse-to-fine frequency levels
    schedule : 'exponential' or 'linear' frequency schedule
    refine_window_fraction : window shrinkage per level
    ref_center, tgt_center : optional explicit (3,) centre overrides;
        default is each cloud's own centroid.

    Returns
    -------
    result : dict with fields
        'R'            – clifford multivector, the composed rotor
        'R_phi'        – clifford multivector, the phi-component (about +z)
        'R_theta'      – clifford multivector, the theta-component (about +x)
        'rot_phi_deg'  – float
        'rot_theta_deg'– float
        'dphi_bins'    – int, phi-shift in pixels
        'dtheta_bins'  – int, theta-shift in pixels
        'fft_result'   – SurfaceAlignmentResult from FFTSurfaceAlign
        'aligned_verts'– (M, 3) target surface after applying the shift
        'maps'         – dict with ref_map, tgt_map, aligned map, params
    """
    fft_result, aligned_verts, maps = align_surfaces(
        ref_verts=ref_verts, tgt_verts=tgt_verts,
        n_phi=n_phi, n_theta=n_theta,
        n_levels=n_levels, schedule=schedule,
        ref_center=ref_center, tgt_center=tgt_center,
        refine_window_fraction=refine_window_fraction,
    )

    rot_phi_deg, rot_theta_deg = fft_result.final_rotation_deg
    R, R_phi, R_theta = _depth_map_shifts_to_rotor(rot_phi_deg, rot_theta_deg)

    return {
        'R': R,
        'R_phi': R_phi,
        'R_theta': R_theta,
        'rot_phi_deg': float(rot_phi_deg),
        'rot_theta_deg': float(rot_theta_deg),
        'dphi_bins': int(fft_result.final_dphi),
        'dtheta_bins': int(fft_result.final_dtheta),
        'fft_result': fft_result,
        'aligned_verts': aligned_verts,
        'maps': maps,
    }


# ============================================================================
# 3. Top-level: compose the full CGA versor
# ============================================================================

def align_surfaces_cga(ref_verts, ref_faces,
                       test_verts, test_faces,
                       coarse_voxel_size=10.0,
                       fine_voxel_size=2.0,
                       scales=None,
                       max_entries=5000,
                       top_k=5,
                       distance_variance=0.05,
                       use_icp=False,
                       n_phi=360, n_theta=180,
                       n_levels=6, schedule='exponential',
                       refine_window_fraction=0.3,
                       verbose=False):
    """Estimate the full CGA versor V aligning reference → target surface.

    Pipeline:
      1. **GHT_3D_CGA** estimates the CoG offset and uniform scale. Its
         output is packaged as a CGA translator ``T`` and dilator ``S``.
      2. Both surfaces are translated into a common frame (their estimated
         CoGs coincide at the origin). This removes the offset so the
         residual misalignment is pure rotation.
      3. **3D_FFT_CoarseToFine** runs 2D coarse-to-fine FFT correlation on
         the spherical depth maps of the centred surfaces. The recovered
         ``(Δφ, Δθ)`` shift is packaged as a CGA rotor ``R``.
      4. The composite versor is built as

             V  =  T_tgt  *  R  *  S  *  T_ref^{-1}

         which, applied with the sandwich product ``V * up(P) * ~V``,
         maps a reference-frame point to the target frame: it first
         subtracts the reference CoG, rescales, rotates, and then adds the
         estimated target CoG.

    Parameters
    ----------
    ref_verts, ref_faces, test_verts, test_faces : surface meshes
    (remaining params): passed through to the underlying GHT / FFT stages.

    Returns
    -------
    result : dict with fields
        'V'            – composite versor
        'T'            – pure-offset translator (est_cog - ref_cog)
        'T_ref'        – translator encoding the reference CoG
        'T_tgt'        – translator encoding the estimated target CoG
        'R'            – rotation rotor from the coarse-to-fine FFT
        'R_phi', 'R_theta' – individual rotor components
        'S'            – dilator (uniform scale)
        'offset'       – (3,) Cartesian offset
        'scale'        – float
        'rot_phi_deg', 'rot_theta_deg' : float
        'ref_cog', 'est_cog' : (3,) arrays
        'ght_result'   – full GHT result dict
        'fft_result'   – SurfaceAlignmentResult
        'maps'         – depth map dict from FFT stage
        'transformed_ref_verts' – (N, 3), reference surface under V
        'aligned_tgt_verts'     – (M, 3), target surface after rotation
                                  back into the reference frame
        'rms_error_before'      – RMS nearest-neighbour error pre-alignment
        'rms_error_after'       – RMS nearest-neighbour error post-alignment
    """
    if verbose:
        print("[GHT3D_CGA] Stage 1: GHT offset estimation")
    trans = estimate_translation_versor(
        ref_verts, ref_faces, test_verts, test_faces,
        coarse_voxel_size=coarse_voxel_size,
        fine_voxel_size=fine_voxel_size,
        scales=scales,
        max_entries=max_entries,
        top_k=top_k,
        distance_variance=distance_variance,
        use_icp=use_icp,
        verbose=verbose,
    )
    T = trans['T']
    T_ref = trans['T_ref']
    T_tgt = trans['T_tgt']
    S = trans['S']
    offset = trans['offset']
    ref_cog = trans['ref_cog']
    est_cog = trans['est_cog']
    scale_factor = trans['scale']
    ght_result = trans['ght_result']

    # --- Stage 2: bring both surfaces into a common CoG frame --------------
    # We run the rotation estimator on surfaces centred at their respective
    # estimated CoGs so the residual difference is purely rotational.
    if verbose:
        print("[GHT3D_CGA] Stage 2: centreing surfaces for rotation estimation")
    ref_centred = ref_verts - ref_cog
    tgt_centred = test_verts - est_cog

    # --- Stage 3: coarse-to-fine FFT rotor estimation ----------------------
    if verbose:
        print("[GHT3D_CGA] Stage 3: coarse-to-fine FFT rotation estimation")
    rot = estimate_rotation_rotor(
        ref_centred, tgt_centred,
        n_phi=n_phi, n_theta=n_theta,
        n_levels=n_levels, schedule=schedule,
        refine_window_fraction=refine_window_fraction,
        ref_center=np.zeros(3),
        tgt_center=np.zeros(3),
    )
    R = rot['R']
    R_phi = rot['R_phi']
    R_theta = rot['R_theta']
    rot_phi_deg = rot['rot_phi_deg']
    rot_theta_deg = rot['rot_theta_deg']
    fft_result = rot['fft_result']
    maps = rot['maps']

    # --- Stage 4: compose the full versor ----------------------------------
    # Conceptually the pipeline is: subtract ref_cog, scale, rotate, add est_cog.
    # In CGA that's T_tgt * R * S * T_ref^{-1}. The inverse of a translator
    # by vector v is the translator by -v, which clifford handles via ~T_ref
    # for rotors but for a translator  ~T  is NOT the inverse. We build
    # T_ref_inv explicitly from -ref_cog.
    ref_cog_neg_mv = -(ref_cog[0] * e1 + ref_cog[1] * e2 + ref_cog[2] * e3)
    T_ref_inv = translation(ref_cog_neg_mv)
    V = T_tgt * R * S * T_ref_inv

    # --- Apply V to the reference surface ---------------------------------
    if verbose:
        print("[GHT3D_CGA] Applying composite versor to reference surface")
    transformed_ref_verts = _apply_versor_to_points(V, ref_verts)

    # RMS nearest-neighbour diagnostics (cheap — uses existing KD-tree helper)
    from sklearn.neighbors import NearestNeighbors
    nn_pre = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(test_verts)
    d_pre, _ = nn_pre.kneighbors(ref_verts)
    rms_before = float(np.sqrt(np.mean(d_pre ** 2)))

    nn_post = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(test_verts)
    d_post, _ = nn_post.kneighbors(transformed_ref_verts)
    rms_after = float(np.sqrt(np.mean(d_post ** 2)))

    return {
        'V': V,
        'T': T,
        'T_ref': T_ref,
        'T_tgt': T_tgt,
        'R': R,
        'R_phi': R_phi,
        'R_theta': R_theta,
        'S': S,
        'offset': offset,
        'scale': scale_factor,
        'rot_phi_deg': rot_phi_deg,
        'rot_theta_deg': rot_theta_deg,
        'ref_cog': ref_cog,
        'est_cog': est_cog,
        'ght_result': ght_result,
        'fft_result': fft_result,
        'maps': maps,
        'transformed_ref_verts': transformed_ref_verts,
        'aligned_tgt_verts': rot['aligned_verts'],
        'rms_error_before': rms_before,
        'rms_error_after': rms_after,
    }


# ============================================================================
# 4. Utility: vectorised versor application
# ============================================================================

def _apply_versor_to_points(V, pts):
    """Apply a CGA versor V to each row of an (N, 3) array of Euclidean points.

    clifford's multivector operations are pure-Python per point, so this is
    a simple loop; it's fast enough for meshes with a few thousand points
    which is all the downstream code needs.
    """
    pts = np.asarray(pts, dtype=float)
    out = np.empty_like(pts)
    for i in range(pts.shape[0]):
        out[i] = applyVersor(V, pts[i])
    return out


apply_versor_to_points = _apply_versor_to_points  # public alias


# ============================================================================
# 5. Visualization helpers
# ============================================================================

def visualize_alignment(result, ref_verts, test_verts, subsample=800,
                        title='GHT_3D_CGA + FFT Coarse-to-Fine Alignment'):
    """3D scatter: reference (blue), target (green), transformed ref (red)."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection='3d')

    def sub(v):
        if len(v) > subsample:
            idx = np.linspace(0, len(v) - 1, subsample, dtype=int)
            return v[idx]
        return v

    ax.scatter(*sub(ref_verts).T, c='blue', alpha=0.25, s=2, label='Reference')
    ax.scatter(*sub(test_verts).T, c='green', alpha=0.25, s=2, label='Target')
    ax.scatter(*sub(result['transformed_ref_verts']).T,
               c='red', alpha=0.5, s=3, label='Ref under V')

    ax.scatter(*result['ref_cog'], c='blue', s=120, marker='x',
               linewidths=2.5, label='Ref CoG')
    ax.scatter(*result['est_cog'], c='red', s=120, marker='x',
               linewidths=2.5, label='Est CoG (GHT)')

    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title(f"{title}\nRMS: {result['rms_error_before']:.2f} → "
                 f"{result['rms_error_after']:.2f} mm   "
                 f"offset={np.round(result['offset'], 1)}   "
                 f"rot=({result['rot_phi_deg']:+.1f}°, "
                 f"{result['rot_theta_deg']:+.1f}°)   "
                 f"scale={result['scale']:.2f}")
    ax.legend(loc='upper right', fontsize=9)
    plt.tight_layout()
    return fig


def visualize_fft_levels(result, figsize=(16, 9)):
    """Per-level phase of the coarse-to-fine FFT stage.

    One row per level: (reference band-limited map, target band-limited map,
    correlation surface with the recovered (dphi, dtheta) peak marked).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fft_res = result['fft_result']
    n_lvl = len(fft_res.levels)

    fig, axes = plt.subplots(n_lvl, 3, figsize=figsize)
    if n_lvl == 1:
        axes = axes.reshape(1, 3)

    for row, lvl in enumerate(fft_res.levels):
        kp, kt = lvl['freq_cutoff']

        ax = axes[row, 0]
        ax.imshow(lvl['ref_reconstructed'], cmap='viridis', aspect='auto')
        ax.set_title(f"Level {row}: ref  k=({kp},{kt})", fontsize=10)
        ax.set_xlabel('theta bin')
        ax.set_ylabel('phi bin')

        ax = axes[row, 1]
        ax.imshow(lvl['tgt_reconstructed'], cmap='viridis', aspect='auto')
        ax.set_title(f"Level {row}: tgt  k=({kp},{kt})", fontsize=10)
        ax.set_xlabel('theta bin')
        ax.set_ylabel('phi bin')

        ax = axes[row, 2]
        corr = np.fft.fftshift(lvl['correlation'])
        ax.imshow(corr, cmap='magma', aspect='auto')
        N_phi, N_theta = corr.shape
        # Mark the recovered peak (already in corrected coords → convert back)
        dphi = lvl['dphi']
        dtheta = lvl['dtheta']
        peak_y = (dphi + N_phi // 2) % N_phi
        peak_x = (dtheta + N_theta // 2) % N_theta
        ax.axhline(peak_y, color='cyan', linestyle='--', linewidth=1)
        ax.axvline(peak_x, color='cyan', linestyle='--', linewidth=1)
        ax.set_title(
            f"Level {row}: corr  (dphi={dphi}, dtheta={dtheta})",
            fontsize=10,
        )
        ax.set_xlabel('shift dtheta')
        ax.set_ylabel('shift dphi')

    fig.suptitle(
        f"3D_FFT_CoarseToFine: rotation "
        f"(phi={result['rot_phi_deg']:+.2f}°, "
        f"theta={result['rot_theta_deg']:+.2f}°)",
        fontsize=13, y=1.002,
    )
    plt.tight_layout()
    return fig


def visualize_depth_maps(result, figsize=(14, 4)):
    """Reference / target / aligned depth maps side by side."""
    import matplotlib.pyplot as plt

    maps = result['maps']
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, key, title in [
        (axes[0], 'ref_filled', 'Reference depth map'),
        (axes[1], 'tgt_filled', 'Target depth map'),
        (axes[2], 'tgt_aligned_map', 'Target after FFT rotor'),
    ]:
        ax.imshow(maps[key], cmap='viridis', aspect='auto')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('theta bin')
        ax.set_ylabel('phi bin')

    fig.suptitle(
        "Spherical Depth Maps — unified representation",
        fontsize=13, y=1.04,
    )
    plt.tight_layout()
    return fig


def describe_versor(result):
    """Pretty-print the recovered CGA versor and its components."""
    print("=" * 72)
    print("GHT_3D_CGA + 3D_FFT_CoarseToFine — composite CGA versor")
    print("=" * 72)
    print(f"  Reference CoG              : {np.round(result['ref_cog'], 3)}")
    print(f"  Estimated target CoG (GHT) : {np.round(result['est_cog'], 3)}")
    print(f"  Cartesian offset           : {np.round(result['offset'], 3)}")
    print(f"  Uniform scale (GHT)        : {result['scale']:.4f}")
    print(f"  Rotation phi   (FFT)       : {result['rot_phi_deg']:+.3f} deg")
    print(f"  Rotation theta (FFT)       : {result['rot_theta_deg']:+.3f} deg")
    print(f"  RMS error before V         : {result['rms_error_before']:.3f}")
    print(f"  RMS error after  V         : {result['rms_error_after']:.3f}")
    print()
    print(f"  Translator T (offset) =\n    {result['T']}")
    print(f"  Rotor      R          =\n    {result['R']}")
    print(f"  Dilator    S          =\n    {result['S']}")
    print(f"  Composite  V          =\n    {result['V']}")
    print("=" * 72)
