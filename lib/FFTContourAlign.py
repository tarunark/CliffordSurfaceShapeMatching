"""
Coarse-to-Fine FFT Contour Alignment

Aligns 2D contour shapes represented in polar coordinates (r, theta)
using an iterative frequency-domain approach:
  1. Convert contours to polar (r, theta) relative to centroid
  2. Compute FFT of radial profiles
  3. Starting from low frequencies (coarse shape), iteratively include
     higher frequencies (finer detail)
  4. At each frequency level, use FFT cross-correlation to find the
     rotational offset, seeded by the previous level's result
  5. Return the refined alignment and reconstructed contours at each level

This implements a multi-resolution matching strategy where gross shape
drives initial alignment and fine detail refines it.
"""

import numpy as np
from scipy import fft as scipy_fft


def polar_from_contour(contour_yx, ref_pt=None):
    """Convert Nx2 (y,x) contour to polar coordinates around centroid.

    Parameters
    ----------
    contour_yx : ndarray, shape (N, 2)
        Contour points as (y, x) pairs.
    ref_pt : tuple (y, x) or None
        Reference point; if None, uses centroid.

    Returns
    -------
    r : ndarray  – radial distances
    theta : ndarray – angles
    ref_pt : tuple (y, x)
    """
    pts = np.asarray(contour_yx)
    if ref_pt is None:
        ref_pt = (pts[:, 0].mean(), pts[:, 1].mean())
    dy = pts[:, 0] - ref_pt[0]
    dx = pts[:, 1] - ref_pt[1]
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    return r, theta, ref_pt


def pad_to_length(arr, length):
    """Zero-pad or truncate array to a fixed length."""
    if len(arr) >= length:
        return arr[:length]
    return np.pad(arr, (0, length - len(arr)), mode='constant')


def circular_shift(arr, offset):
    """Circular shift of array by offset positions."""
    idx = np.arange(offset, len(arr) + offset)
    return arr.take(idx, mode='wrap')


def truncate_spectrum(spectrum, n_keep):
    """Zero out all frequency bins except the lowest `n_keep` on each side.

    For a spectrum of length N, keeps bins [0..n_keep-1] and [N-n_keep+1..N-1]
    (the DC component plus the lowest positive and negative frequencies).
    Bins in between are set to zero.

    Parameters
    ----------
    spectrum : ndarray (complex)
        Full FFT spectrum.
    n_keep : int
        Number of low-frequency bins to keep on each side.

    Returns
    -------
    truncated : ndarray (complex)
    """
    N = len(spectrum)
    truncated = np.zeros_like(spectrum)
    k = min(n_keep, N // 2)
    truncated[:k] = spectrum[:k]
    if k > 1:
        # For k=1 this slice would evaluate to [0:] and copy the whole spectrum.
        truncated[-k + 1:] = spectrum[-k + 1:]
    # always keep DC
    truncated[0] = spectrum[0]
    return truncated


def fft_cross_correlation_offset(r1, r2, n_fft, search_center=0, search_radius=None):
    """Find rotational offset between two radial profiles using FFT cross-correlation.

    Parameters
    ----------
    r1, r2 : ndarray
        Radial profiles (will be padded to n_fft).
    n_fft : int
        FFT length.
    search_center : int
        Center of the search window (from previous iteration).
    search_radius : int or None
        Half-width of the search window around search_center.
        None means search the full range.

    Returns
    -------
    best_offset : int
        Circular shift that best aligns r2 to r1.
    correlation : ndarray
        Full cross-correlation magnitude.
    """
    a = scipy_fft.fft(pad_to_length(r1, n_fft))
    b = scipy_fft.fft(pad_to_length(r2, n_fft))
    # Cross-correlation: ifft(A * conj(B))
    corr = np.abs(scipy_fft.ifft(a * np.conj(b)))

    if search_radius is None:
        best_offset = int(np.argmax(corr))
    else:
        # Search within a window around the previous estimate
        indices = np.arange(
            search_center - search_radius,
            search_center + search_radius + 1
        ) % n_fft
        local_corr = corr[indices]
        best_local = int(np.argmax(local_corr))
        best_offset = int(indices[best_local])

    return best_offset, corr


def build_frequency_schedule(max_freq, n_levels, schedule='exponential'):
    """Generate an increasing sequence of frequency cutoffs.

    Parameters
    ----------
    max_freq : int
        Maximum number of frequency bins (typically N_FFT // 2).
    n_levels : int
        Number of coarse-to-fine levels.
    schedule : str
        'exponential' – exponentially spaced (rapid early growth, slow later).
        'linear' – evenly spaced.

    Returns
    -------
    cutoffs : list of int
        Increasing frequency cutoffs, ending at max_freq.
    """
    min_freq = max(3, max_freq // 20)  # start with enough bins to resolve shape
    if schedule == 'linear':
        cutoffs = np.linspace(min_freq, max_freq, n_levels)
    elif schedule == 'exponential':
        # 1 - 1/exp(k/tau) curve, scaled to [min_freq, max_freq]
        k = np.arange(n_levels)
        tau = max(1, n_levels / 4)
        raw = 1 - np.exp(-k / tau)
        cutoffs = min_freq + raw / raw[-1] * (max_freq - min_freq)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    cutoffs = np.unique(np.clip(np.round(cutoffs), 2, max_freq).astype(int))
    return cutoffs.tolist()


class AlignmentResult:
    """Stores the result of coarse-to-fine alignment between two contours."""

    def __init__(self):
        self.levels = []          # list of dicts, one per frequency level
        self.final_offset = 0
        self.n_fft = 0

    def add_level(self, freq_cutoff, offset, correlation, r1_recon, r2_recon, r2_aligned):
        self.levels.append({
            'freq_cutoff': freq_cutoff,
            'offset': offset,
            'correlation': correlation,
            'r1_reconstructed': r1_recon,
            'r2_reconstructed': r2_recon,
            'r2_aligned': r2_aligned,
        })
        self.final_offset = offset


def coarse_to_fine_align(r1, r2, n_levels=6, n_fft=None,
                          schedule='exponential', refine_window_fraction=0.3):
    """Iteratively align two radial profiles from coarse to fine frequency content.

    Parameters
    ----------
    r1, r2 : ndarray
        Radial profiles of the reference and target contours.
    n_levels : int
        Number of frequency levels to iterate through.
    n_fft : int or None
        FFT length; defaults to max(len(r1), len(r2)).
    schedule : str
        Frequency schedule type ('exponential' or 'linear').
    refine_window_fraction : float
        At each level after the first, the search window narrows to this
        fraction of the FFT length, centered on the previous level's offset.

    Returns
    -------
    result : AlignmentResult
    """
    if n_fft is None:
        n_fft = max(len(r1), len(r2))

    max_freq = n_fft // 2
    cutoffs = build_frequency_schedule(max_freq, n_levels, schedule)

    result = AlignmentResult()
    result.n_fft = n_fft

    # Full spectra
    spec1_full = scipy_fft.fft(pad_to_length(r1, n_fft))
    spec2_full = scipy_fft.fft(pad_to_length(r2, n_fft))

    prev_offset = 0

    for i, n_keep in enumerate(cutoffs):
        # Truncate spectra to current frequency level
        spec1_trunc = truncate_spectrum(spec1_full, n_keep)
        spec2_trunc = truncate_spectrum(spec2_full, n_keep)

        # Reconstruct band-limited radial profiles
        r1_recon = scipy_fft.ifft(spec1_trunc).real
        r2_recon = scipy_fft.ifft(spec2_trunc).real

        # Determine search window: full search for first 2 levels to establish
        # a reliable coarse estimate, then progressively narrow
        if i <= 1:
            search_radius = None  # full search at coarsest levels
        else:
            search_radius = max(3, int(n_fft * refine_window_fraction / i))

        offset, corr = fft_cross_correlation_offset(
            r1_recon, r2_recon, n_fft,
            search_center=prev_offset % n_fft,
            search_radius=search_radius
        )

        r2_aligned = circular_shift(pad_to_length(r2_recon, n_fft), offset)

        result.add_level(n_keep, offset, corr, r1_recon, r2_recon, r2_aligned)
        prev_offset = offset

    result.final_offset = prev_offset
    return result


def align_contour_sequence(contours_r, n_levels=6, n_fft=None,
                            schedule='exponential', refine_window_fraction=0.3):
    """Align a temporal sequence of radial profiles to the first one.

    Parameters
    ----------
    contours_r : list of ndarray
        Radial profiles for each time step.
    n_levels, n_fft, schedule, refine_window_fraction :
        Passed to coarse_to_fine_align.

    Returns
    -------
    results : list of AlignmentResult
        One per contour (first entry has offset=0).
    aligned_profiles : list of ndarray
        Radial profiles after applying final offsets.
    offsets : list of int
        Final rotational offsets.
    """
    if not contours_r:
        return [], [], []

    ref = contours_r[0]
    if n_fft is None:
        n_fft = max(len(r) for r in contours_r)

    results = []
    aligned_profiles = [pad_to_length(ref, n_fft).copy()]
    offsets = [0]

    # First entry: identity alignment
    dummy = AlignmentResult()
    dummy.n_fft = n_fft
    dummy.final_offset = 0
    results.append(dummy)

    for r in contours_r[1:]:
        res = coarse_to_fine_align(ref, r, n_levels=n_levels, n_fft=n_fft,
                                    schedule=schedule,
                                    refine_window_fraction=refine_window_fraction)
        results.append(res)
        offsets.append(res.final_offset)
        aligned_profiles.append(
            circular_shift(pad_to_length(r, n_fft), res.final_offset)
        )

    return results, aligned_profiles, offsets


def reconstruct_contour_xy(r, theta, ref_pt, offset=0):
    """Reconstruct (x, y) contour from polar representation with rotational offset.

    Parameters
    ----------
    r : ndarray – radial distances
    theta : ndarray – angles
    ref_pt : tuple (y, x) – center point
    offset : int – circular shift to apply to r

    Returns
    -------
    x, y : ndarray
    """
    r_shifted = circular_shift(r, offset)
    min_len = min(len(r_shifted), len(theta))
    x = ref_pt[1] + r_shifted[:min_len] * np.cos(theta[:min_len])
    y = ref_pt[0] + r_shifted[:min_len] * np.sin(theta[:min_len])
    return x, y


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def plot_alignment_levels(result, title_prefix='', figsize=(18, 4)):
    """Plot the reconstruction and alignment at each frequency level.

    Parameters
    ----------
    result : AlignmentResult
        Output of coarse_to_fine_align.
    title_prefix : str
    figsize : tuple
    """
    import matplotlib.pyplot as plt

    n = len(result.levels)
    fig, axes = plt.subplots(2, n, figsize=(figsize[0], figsize[1] * 2),
                              squeeze=False)

    for i, level in enumerate(result.levels):
        # Top row: reconstructed profiles before alignment
        ax = axes[0, i]
        ax.plot(level['r1_reconstructed'], label='ref', alpha=0.8)
        ax.plot(level['r2_reconstructed'], label='target', alpha=0.8)
        ax.set_title(f'freq≤{level["freq_cutoff"]}  (before)')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # Bottom row: after alignment
        ax = axes[1, i]
        ax.plot(level['r1_reconstructed'], label='ref', alpha=0.8)
        ax.plot(level['r2_aligned'], label='aligned', alpha=0.8)
        ax.set_title(f'freq≤{level["freq_cutoff"]}  off={level["offset"]}')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    axes[0, 0].set_ylabel('radial distance (px)')
    axes[1, 0].set_ylabel('radial distance (px)')
    fig.suptitle(f'{title_prefix}Coarse-to-Fine Alignment', fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_contour_reconstructions(r, theta, ref_pt, result, figsize=(18, 4)):
    """Show spatial contour reconstructions at each frequency level.

    Parameters
    ----------
    r : ndarray – original target radial profile
    theta : ndarray – original target angles
    ref_pt : tuple (y, x)
    result : AlignmentResult
    """
    import matplotlib.pyplot as plt

    n = len(result.levels)
    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)

    for i, level in enumerate(result.levels):
        ax = axes[0, i]
        # Reference contour at this frequency level
        r1_r = level['r1_reconstructed']
        min_len = min(len(r1_r), len(theta))
        x_ref = ref_pt[1] + r1_r[:min_len] * np.cos(theta[:min_len])
        y_ref = ref_pt[0] + r1_r[:min_len] * np.sin(theta[:min_len])

        # Aligned target contour at this frequency level
        r2_a = level['r2_aligned']
        min_len2 = min(len(r2_a), len(theta))
        x_tgt = ref_pt[1] + r2_a[:min_len2] * np.cos(theta[:min_len2])
        y_tgt = ref_pt[0] + r2_a[:min_len2] * np.sin(theta[:min_len2])

        ax.plot(x_ref, y_ref, 'b-', label='ref', alpha=0.7)
        ax.plot(x_tgt, y_tgt, 'r-', label='aligned', alpha=0.7)
        ax.set_title(f'freq≤{level["freq_cutoff"]}')
        ax.set_aspect('equal')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Spatial Contour Reconstructions (coarse → fine)', fontsize=13)
    plt.tight_layout()
    plt.show()
