"""
Coarse-to-Fine FFT Surface Shape Matching via Spherical Radial Distance Maps

The 3D extension of FFTContourAlign:
  - 2D contour:  r(theta)       → 1D FFT cross-correlation → rotational shift
  - 3D surface:  r(phi, theta)  → 2D FFT cross-correlation → (dphi, dtheta) shift

Algorithm:
  1. Convert both surfaces to Spherical Radial Distance Maps r(phi, theta)
  2. Fill gaps from sparse sampling
  3. Compute 2D FFT of both maps
  4. Starting from low frequencies (coarse shape), iteratively include
     higher frequencies (finer detail)
  5. At each frequency level, use 2D FFT cross-correlation to find the
     (dphi, dtheta) shift, seeded by the previous level's result
  6. Apply the recovered shift to align the surfaces

A circular shift in phi corresponds to rotation around the vertical (Z) axis.
A shift in theta approximates tilting. Together they capture the dominant
rotational misalignment between two star-shaped surfaces.

References:
  - Brechbuhler, Gerig & Kubler (1995), SPHARM.
  - Parallels FFTContourAlign.py (2D case) in this repository.
"""

import numpy as np
from scipy.fft import fft2, ifft2

from SphericalRadialMap import (
    to_polar_map, from_polar_map, fill_gaps,
    to_spherical, from_spherical,
)


# ============================================================
# 1. 2D spectrum truncation
# ============================================================

def truncate_spectrum_2d(spectrum, n_keep_phi, n_keep_theta=None):
    """Zero out all but the lowest n_keep frequency bins along each axis.

    Keeps a cross-shaped low-frequency region:
      phi:   bins [0..k_phi-1] and [N_phi-k_phi+1..N_phi-1]
      theta: bins [0..k_theta-1] and [N_theta-k_theta+1..N_theta-1]

    Parameters
    ----------
    spectrum : (N_phi, N_theta) complex — full 2D FFT
    n_keep_phi : int
    n_keep_theta : int or None (defaults to n_keep_phi)

    Returns
    -------
    truncated : (N_phi, N_theta) complex
    """
    if n_keep_theta is None:
        n_keep_theta = n_keep_phi

    N_phi, N_theta = spectrum.shape
    kp = min(n_keep_phi, N_phi // 2)
    kt = min(n_keep_theta, N_theta // 2)

    truncated = np.zeros_like(spectrum)

    # Keep the four corner blocks of the 2D spectrum (low frequencies)
    truncated[:kp, :kt] = spectrum[:kp, :kt]
    if kt > 1:
        truncated[:kp, -kt+1:] = spectrum[:kp, -kt+1:]
    if kp > 1:
        truncated[-kp+1:, :kt] = spectrum[-kp+1:, :kt]
    if kp > 1 and kt > 1:
        truncated[-kp+1:, -kt+1:] = spectrum[-kp+1:, -kt+1:]

    # Always keep DC
    truncated[0, 0] = spectrum[0, 0]
    return truncated


# ============================================================
# 2. 2D FFT cross-correlation
# ============================================================

def fft_cross_correlation_2d(map1, map2,
                              search_center_phi=0, search_center_theta=0,
                              search_radius_phi=None, search_radius_theta=None):
    """Find the (dphi, dtheta) shift that best aligns map2 to map1.

    Uses 2D FFT cross-correlation: ifft2(A * conj(B)).
    The peak position gives the (phi, theta) circular shift.

    Parameters
    ----------
    map1, map2 : (N_phi, N_theta) float64 — polar maps (same shape)
    search_center_phi, search_center_theta : int
        Center of search window (from previous level).
    search_radius_phi, search_radius_theta : int or None
        Half-width of search window. None = full search.

    Returns
    -------
    best_dphi : int — shift along phi axis
    best_dtheta : int — shift along theta axis
    correlation : (N_phi, N_theta) float64 — correlation surface
    """
    A = fft2(map1)
    B = fft2(map2)
    corr = np.abs(ifft2(A * np.conj(B)))

    N_phi, N_theta = corr.shape

    if search_radius_phi is None and search_radius_theta is None:
        # Full search
        peak = np.unravel_index(np.argmax(corr), corr.shape)
        best_dphi, best_dtheta = peak[0], peak[1]
    else:
        # Windowed search around previous estimate
        r_phi = search_radius_phi if search_radius_phi is not None else N_phi // 2
        r_theta = search_radius_theta if search_radius_theta is not None else N_theta // 2

        phi_indices = np.arange(
            search_center_phi - r_phi,
            search_center_phi + r_phi + 1
        ) % N_phi
        theta_indices = np.arange(
            search_center_theta - r_theta,
            search_center_theta + r_theta + 1
        ) % N_theta

        # Extract sub-region of correlation surface
        local_corr = corr[np.ix_(phi_indices, theta_indices)]
        local_peak = np.unravel_index(np.argmax(local_corr), local_corr.shape)
        best_dphi = int(phi_indices[local_peak[0]])
        best_dtheta = int(theta_indices[local_peak[1]])

    return best_dphi, best_dtheta, corr


def circular_shift_2d(image, dphi, dtheta):
    """Circularly shift a 2D image by (dphi, dtheta) pixels."""
    return np.roll(np.roll(image, dphi, axis=0), dtheta, axis=1)


# ============================================================
# 3. Frequency schedule
# ============================================================

def build_frequency_schedule(max_freq_phi, max_freq_theta, n_levels,
                              schedule='exponential'):
    """Generate increasing frequency cutoff pairs for coarse-to-fine alignment.

    Parameters
    ----------
    max_freq_phi : int — max frequency bins for phi axis
    max_freq_theta : int — max frequency bins for theta axis
    n_levels : int
    schedule : 'exponential' or 'linear'

    Returns
    -------
    cutoffs : list of (k_phi, k_theta) tuples
    """
    def _schedule_1d(max_f, n):
        min_f = max(3, max_f // 15)
        if schedule == 'exponential':
            k = np.arange(n)
            tau = max(1, n / 4)
            raw = 1 - np.exp(-k / tau)
            vals = min_f + raw / raw[-1] * (max_f - min_f)
        else:
            vals = np.linspace(min_f, max_f, n)
        return np.unique(np.clip(np.round(vals), 3, max_f).astype(int))

    phi_cuts = _schedule_1d(max_freq_phi, n_levels)
    theta_cuts = _schedule_1d(max_freq_theta, n_levels)

    # Pair them up; if lengths differ after unique, zip to shorter
    n = min(len(phi_cuts), len(theta_cuts))
    return [(int(phi_cuts[i]), int(theta_cuts[i])) for i in range(n)]


# ============================================================
# 4. Alignment result container
# ============================================================

class SurfaceAlignmentResult:
    """Stores results of coarse-to-fine surface alignment."""

    def __init__(self):
        self.levels = []
        self.final_dphi = 0
        self.final_dtheta = 0
        self.final_rotation_deg = (0.0, 0.0)
        self.params_ref = None
        self.params_tgt = None

    def add_level(self, freq_cutoff, dphi, dtheta,
                  ref_recon, tgt_recon, tgt_aligned, correlation):
        self.levels.append({
            'freq_cutoff': freq_cutoff,
            'dphi': dphi,
            'dtheta': dtheta,
            'ref_reconstructed': ref_recon,
            'tgt_reconstructed': tgt_recon,
            'tgt_aligned': tgt_aligned,
            'correlation': correlation,
        })
        self.final_dphi = dphi
        self.final_dtheta = dtheta


# ============================================================
# 5. Core: coarse-to-fine surface alignment
# ============================================================

def coarse_to_fine_surface_align(map_ref, map_tgt,
                                  n_levels=6, schedule='exponential',
                                  refine_window_fraction=0.3):
    """Iteratively align two spherical radial distance maps from coarse to fine.

    This is the 3D analog of coarse_to_fine_align() from FFTContourAlign:
      - 2D contour: 1D r(theta) → 1D FFT → circular shift = rotation
      - 3D surface: 2D r(phi,theta) → 2D FFT → (dphi,dtheta) shift = rotation

    Strategy:
      - Early levels (first half): full unrestricted search over the entire
        correlation surface. Low-frequency depth maps are too ambiguous
        (symmetric blobs) to trust for seeding — we just want the best
        global candidate at each resolution.
      - Late levels (second half): search window seeded from the previous
        level's estimate. The higher-frequency detail is distinctive enough
        to refine without risking lock-on to a wrong peak.

    Parameters
    ----------
    map_ref : (N_phi, N_theta) float64 — reference polar map (gap-filled)
    map_tgt : (N_phi, N_theta) float64 — target polar map (gap-filled)
    n_levels : int — number of frequency levels
    schedule : 'exponential' or 'linear'
    refine_window_fraction : float — search window as fraction of map size
        (only used in late levels)

    Returns
    -------
    result : SurfaceAlignmentResult
    """
    assert map_ref.shape == map_tgt.shape, "Maps must have the same shape"
    N_phi, N_theta = map_ref.shape

    max_freq_phi = N_phi // 2
    max_freq_theta = N_theta // 2
    cutoffs = build_frequency_schedule(max_freq_phi, max_freq_theta,
                                        n_levels, schedule)

    # Full 2D spectra
    spec_ref = fft2(map_ref)
    spec_tgt = fft2(map_tgt)

    result = SurfaceAlignmentResult()
    prev_dphi, prev_dtheta = 0, 0

    # First half of levels: full search (no window constraint).
    # Second half: progressively narrowing window seeded by previous level.
    n_full_search = max(2, len(cutoffs) // 2)

    for i, (kp, kt) in enumerate(cutoffs):
        # Truncate to current frequency level
        spec_ref_trunc = truncate_spectrum_2d(spec_ref, kp, kt)
        spec_tgt_trunc = truncate_spectrum_2d(spec_tgt, kp, kt)

        # Reconstruct band-limited polar maps
        ref_recon = ifft2(spec_ref_trunc).real
        tgt_recon = ifft2(spec_tgt_trunc).real

        # Search window: full search for early levels, narrowing for late levels
        if i < n_full_search:
            sr_phi = None
            sr_theta = None
        else:
            # Levels into the refinement phase (0-based within that phase)
            refine_step = i - n_full_search + 1
            # Window shrinks gently: fraction / (1 + step * 0.5)
            sr_phi = max(5, int(N_phi * refine_window_fraction / (1 + refine_step * 0.5)))
            sr_theta = max(3, int(N_theta * refine_window_fraction / (1 + refine_step * 0.5)))

        dphi, dtheta, corr = fft_cross_correlation_2d(
            ref_recon, tgt_recon,
            search_center_phi=prev_dphi % N_phi,
            search_center_theta=prev_dtheta % N_theta,
            search_radius_phi=sr_phi,
            search_radius_theta=sr_theta,
        )

        tgt_aligned = circular_shift_2d(tgt_recon, dphi, dtheta)

        result.add_level((kp, kt), dphi, dtheta,
                         ref_recon, tgt_recon, tgt_aligned, corr)
        prev_dphi, prev_dtheta = dphi, dtheta

    result.final_dphi = prev_dphi
    result.final_dtheta = prev_dtheta

    # Convert pixel shifts to angular rotation of the target relative to reference.
    # The cross-correlation finds the correction shift: how much to shift the target
    # map to align it with the reference. The actual rotation of the target is the
    # negative of the correction shift, normalized to [-180, 180].
    dphi_bins = prev_dphi if prev_dphi <= N_phi // 2 else prev_dphi - N_phi
    dtheta_bins = prev_dtheta if prev_dtheta <= N_theta // 2 else prev_dtheta - N_theta
    rot_phi_deg = -dphi_bins / N_phi * 360.0
    rot_theta_deg = -dtheta_bins / N_theta * 180.0
    result.final_rotation_deg = (rot_phi_deg, rot_theta_deg)

    return result


# ============================================================
# 6. End-to-end: from 3D points to aligned surface
# ============================================================

def align_surfaces(ref_verts, tgt_verts,
                   n_phi=360, n_theta=180,
                   n_levels=6, schedule='exponential',
                   ref_center=None, tgt_center=None,
                   refine_window_fraction=0.3):
    """Align two 3D star-shaped surfaces using coarse-to-fine FFT on polar maps.

    End-to-end pipeline:
      1. Convert both surfaces to spherical radial distance maps
      2. Fill sampling gaps
      3. Run coarse-to-fine 2D FFT alignment
      4. Apply the recovered angular shift to reconstruct the aligned surface

    Parameters
    ----------
    ref_verts, tgt_verts : (N, 3) float64 — surface point clouds
    n_phi, n_theta : int — polar map resolution
    n_levels : int — coarse-to-fine frequency levels
    schedule : 'exponential' or 'linear'
    ref_center, tgt_center : (3,) or None — reference points (default: centroids)
    refine_window_fraction : float

    Returns
    -------
    result : SurfaceAlignmentResult (with .levels, .final_dphi, .final_dtheta)
    aligned_verts : (M, 3) — target surface after rotational alignment
    maps : dict with 'ref_map', 'tgt_map', 'ref_filled', 'tgt_filled',
           'tgt_aligned_map', 'ref_params', 'tgt_params'
    """
    # Step 1: build polar maps
    ref_map, ref_count, ref_params = to_polar_map(ref_verts, n_phi, n_theta, ref_center)
    tgt_map, tgt_count, tgt_params = to_polar_map(tgt_verts, n_phi, n_theta, tgt_center)

    # Step 2: fill gaps
    ref_filled = fill_gaps(ref_map, ref_count)
    tgt_filled = fill_gaps(tgt_map, tgt_count)

    # Step 3: coarse-to-fine FFT alignment
    result = coarse_to_fine_surface_align(
        ref_filled, tgt_filled,
        n_levels=n_levels, schedule=schedule,
        refine_window_fraction=refine_window_fraction,
    )
    result.params_ref = ref_params
    result.params_tgt = tgt_params

    # Step 4: apply shift to target polar map and reconstruct 3D points
    tgt_aligned_map = circular_shift_2d(tgt_filled, result.final_dphi, result.final_dtheta)

    # Reconstruct aligned surface using the REFERENCE params (center + grid)
    # so the result lives in the reference coordinate frame
    aligned_verts = from_polar_map(tgt_aligned_map, ref_params)

    maps = {
        'ref_map': ref_map,
        'tgt_map': tgt_map,
        'ref_filled': ref_filled,
        'tgt_filled': tgt_filled,
        'tgt_aligned_map': tgt_aligned_map,
        'ref_params': ref_params,
        'tgt_params': tgt_params,
        'ref_count': ref_count,
        'tgt_count': tgt_count,
    }

    return result, aligned_verts, maps


def align_surface_sequence(surfaces, n_phi=360, n_theta=180,
                            n_levels=6, schedule='exponential',
                            refine_window_fraction=0.3):
    """Align a sequence of surfaces to the first one.

    Parameters
    ----------
    surfaces : list of (N_i, 3) float64 arrays

    Returns
    -------
    results : list of SurfaceAlignmentResult
    aligned_surfaces : list of (M_i, 3) arrays
    aligned_maps : list of (n_phi, n_theta) polar maps after alignment
    """
    if not surfaces:
        return [], [], []

    ref = surfaces[0]
    ref_map, ref_count, ref_params = to_polar_map(ref, n_phi, n_theta)
    ref_filled = fill_gaps(ref_map, ref_count)

    results = [None]  # identity for first
    aligned_surfaces = [ref]
    aligned_maps = [ref_filled]

    for tgt in surfaces[1:]:
        tgt_map, tgt_count, tgt_params = to_polar_map(tgt, n_phi, n_theta)
        tgt_filled = fill_gaps(tgt_map, tgt_count)

        res = coarse_to_fine_surface_align(
            ref_filled, tgt_filled,
            n_levels=n_levels, schedule=schedule,
            refine_window_fraction=refine_window_fraction,
        )
        res.params_ref = ref_params
        res.params_tgt = tgt_params

        tgt_aligned_map = circular_shift_2d(tgt_filled, res.final_dphi, res.final_dtheta)
        aligned_verts = from_polar_map(tgt_aligned_map, ref_params)

        results.append(res)
        aligned_surfaces.append(aligned_verts)
        aligned_maps.append(tgt_aligned_map)

    return results, aligned_surfaces, aligned_maps


# ============================================================
# 7. Visualization
# ============================================================

def plot_alignment_levels(result, figsize=(20, 8)):
    """Show the coarse-to-fine alignment at each frequency level.

    Top row: reference and target polar maps before alignment
    Bottom row: reference and aligned target after shift correction
    """
    import matplotlib.pyplot as plt

    n = len(result.levels)
    fig, axes = plt.subplots(3, n, figsize=(figsize[0], figsize[1]),
                              squeeze=False)

    for i, level in enumerate(result.levels):
        kp, kt = level['freq_cutoff']

        # Row 0: reference reconstruction
        ax = axes[0, i]
        ax.imshow(level['ref_reconstructed'], aspect='auto', origin='lower',
                  cmap='viridis')
        ax.set_title(f'ref freq<=({kp},{kt})', fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

        # Row 1: target reconstruction (before alignment)
        ax = axes[1, i]
        ax.imshow(level['tgt_reconstructed'], aspect='auto', origin='lower',
                  cmap='viridis')
        ax.set_title(f'tgt (before)', fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

        # Row 2: target aligned
        ax = axes[2, i]
        ax.imshow(level['tgt_aligned'], aspect='auto', origin='lower',
                  cmap='viridis')
        ax.set_title(f'aligned dphi={level["dphi"]}, dth={level["dtheta"]}',
                     fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    axes[0, 0].set_ylabel('Reference')
    axes[1, 0].set_ylabel('Target')
    axes[2, 0].set_ylabel('Aligned')
    fig.suptitle('Coarse-to-Fine Surface Alignment (2D FFT on Polar Maps)',
                 fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_difference_maps(result, figsize=(20, 4)):
    """Show |ref - aligned_target| difference at each level."""
    import matplotlib.pyplot as plt

    n = len(result.levels)
    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)

    for i, level in enumerate(result.levels):
        diff = np.abs(level['ref_reconstructed'] - level['tgt_aligned'])
        kp, kt = level['freq_cutoff']

        ax = axes[0, i]
        im = ax.imshow(diff, aspect='auto', origin='lower', cmap='hot')
        ax.set_title(f'|diff| freq<=({kp},{kt})', fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle('Residual Difference After Alignment at Each Level', fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_correlation_peaks(result, figsize=(20, 4)):
    """Show the 2D cross-correlation surface at each level with peak marked."""
    import matplotlib.pyplot as plt

    n = len(result.levels)
    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)

    for i, level in enumerate(result.levels):
        corr = level['correlation']
        kp, kt = level['freq_cutoff']

        ax = axes[0, i]
        ax.imshow(corr, aspect='auto', origin='lower', cmap='hot')
        ax.plot(level['dtheta'], level['dphi'], 'c+', markersize=12, markeredgewidth=2)
        ax.set_title(f'corr freq<=({kp},{kt})', fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle('Cross-Correlation Surfaces (+ = peak)', fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_surfaces_3d(ref_verts, tgt_verts, aligned_verts=None,
                     subsample=1000, title='Surface Alignment Result'):
    """3D scatter comparing original and aligned surfaces."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    def sub(v):
        if len(v) > subsample:
            idx = np.linspace(0, len(v) - 1, subsample, dtype=int)
            return v[idx]
        return v

    ax.scatter(*sub(ref_verts).T, c='blue', alpha=0.3, s=2, label='Reference')
    ax.scatter(*sub(tgt_verts).T, c='green', alpha=0.3, s=2, label='Target')

    if aligned_verts is not None:
        ax.scatter(*sub(aligned_verts).T, c='red', alpha=0.5, s=2,
                   label='Aligned Target')

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()
