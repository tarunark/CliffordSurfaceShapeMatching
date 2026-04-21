"""
Spherical Radial Distance Map — r(phi, theta)

Converts a 3D star-shaped surface into a 2D image by spherical parameterization:
  - Compute centroid (center of gravity) of the surface
  - For each surface point, compute spherical coordinates relative to centroid:
      phi   = azimuth angle in [-pi, pi]     (longitude)
      theta = elevation angle in [-pi/2, pi/2] (latitude)
      r     = radial distance from centroid
  - Bin onto a regular (phi, theta) grid; pixel intensity = mean radial distance

This is the "Spherical Parameterization of a Star-shaped Surface"
(Brechbuhler, Gerig & Kubler, 1995). When decomposed into spherical
harmonic basis functions it becomes SPHARM — the direct 3D analog of
Fourier descriptors on a 2D contour.

The 2D polar map image can be processed with standard 2D tools:
  - Gaussian smoothing → surface smoothing
  - FFT frequency truncation → coarse-to-fine shape approximation
  - Cross-correlation → rotational alignment between shapes

References:
  - Brechbuhler et al. (1995), "Parametrization of Closed Surfaces for
    3-D Shape Description," CVIU 61(2), 154-170.
  - Shen, Makedon & Saykin (2004), SPHARM-PDM (medical imaging).
  - Cao et al. (2017), "3D Object Classification via Spherical Projections," 3DV.
"""

import numpy as np
from scipy import ndimage as ndi


# ============================================================
# 1. Spherical coordinate conversion
# ============================================================

def to_spherical(verts, center=None):
    """Convert 3D points to spherical coordinates relative to a center.

    Uses geographic convention:
      phi   = azimuth = arctan2(dy, dx)       in [-pi, pi]
      theta = elevation = arctan2(dz, r_xy)   in [-pi/2, pi/2]

    Parameters
    ----------
    verts : (N, 3) float64 — surface points
    center : (3,) or None — reference point; if None, uses centroid

    Returns
    -------
    r : (N,) radial distances
    phi : (N,) azimuth angles
    theta : (N,) elevation angles
    center : (3,) the center used
    """
    verts = np.asarray(verts, dtype=np.float64)
    if center is None:
        center = verts.mean(axis=0)
    center = np.asarray(center, dtype=np.float64)

    d = verts - center
    r_xy = np.sqrt(d[:, 0]**2 + d[:, 1]**2)
    r = np.sqrt(d[:, 0]**2 + d[:, 1]**2 + d[:, 2]**2)

    phi = np.arctan2(d[:, 1], d[:, 0])          # [-pi, pi]
    theta = np.arctan2(d[:, 2], r_xy)            # [-pi/2, pi/2]

    return r, phi, theta, center


def from_spherical(r, phi, theta, center):
    """Convert spherical coordinates back to 3D Cartesian points.

    Parameters
    ----------
    r, phi, theta : (N,) arrays
    center : (3,) reference point

    Returns
    -------
    verts : (N, 3) float64
    """
    r_xy = r * np.cos(theta)
    x = center[0] + r_xy * np.cos(phi)
    y = center[1] + r_xy * np.sin(phi)
    z = center[2] + r * np.sin(theta)
    return np.column_stack((x, y, z))


# ============================================================
# 2. Polar map construction
# ============================================================

def to_polar_map(verts, n_phi=360, n_theta=180, center=None):
    """Convert a 3D surface to a 2D spherical radial distance map.

    The map is a 2D image of shape (n_phi, n_theta) where:
      - axis 0 corresponds to azimuth phi in [-pi, pi]
      - axis 1 corresponds to elevation theta in [-pi/2, pi/2]
      - pixel value = mean radial distance of points falling in that bin

    Parameters
    ----------
    verts : (N, 3) float64 — surface points (must be star-shaped from centroid)
    n_phi : int — number of azimuth bins (full 360 degrees)
    n_theta : int — number of elevation bins (full 180 degrees)
    center : (3,) or None — reference point

    Returns
    -------
    polar_map : (n_phi, n_theta) float64 — radial distance image
    count_map : (n_phi, n_theta) int32 — number of points per bin
    params : dict with keys needed for inverse mapping:
        'center', 'phi_range', 'theta_range', 'n_phi', 'n_theta'
    """
    r, phi, theta, center = to_spherical(verts, center)

    # Fixed angular ranges (full sphere coverage)
    phi_min, phi_max = -np.pi, np.pi
    theta_min, theta_max = -np.pi / 2, np.pi / 2

    # Map angles to bin indices (vectorized)
    phi_idx = ((phi - phi_min) / (phi_max - phi_min) * n_phi).astype(np.int32)
    theta_idx = ((theta - theta_min) / (theta_max - theta_min) * n_theta).astype(np.int32)

    # Clip to valid range
    np.clip(phi_idx, 0, n_phi - 1, out=phi_idx)
    np.clip(theta_idx, 0, n_theta - 1, out=theta_idx)

    # Accumulate radial distances and counts (vectorized with np.add.at)
    polar_map = np.zeros((n_phi, n_theta), dtype=np.float64)
    count_map = np.zeros((n_phi, n_theta), dtype=np.int32)

    np.add.at(polar_map, (phi_idx, theta_idx), r)
    np.add.at(count_map, (phi_idx, theta_idx), 1)

    # Average where we have data
    mask = count_map > 0
    polar_map[mask] /= count_map[mask]

    params = {
        'center': center,
        'phi_range': (phi_min, phi_max),
        'theta_range': (theta_min, theta_max),
        'n_phi': n_phi,
        'n_theta': n_theta,
    }

    return polar_map, count_map, params


def from_polar_map(polar_map, params):
    """Reconstruct 3D surface points from a spherical radial distance map.

    Parameters
    ----------
    polar_map : (n_phi, n_theta) float64 — radial distance image
    params : dict from to_polar_map

    Returns
    -------
    verts : (M, 3) float64 — reconstructed surface points (only non-zero bins)
    """
    center = params['center']
    phi_min, phi_max = params['phi_range']
    theta_min, theta_max = params['theta_range']
    n_phi = params['n_phi']
    n_theta = params['n_theta']

    # Find non-zero bins
    idx_phi, idx_theta = np.where(polar_map > 0)
    r_vals = polar_map[idx_phi, idx_theta]

    # Bin centers → angles
    phi_vals = phi_min + (idx_phi + 0.5) / n_phi * (phi_max - phi_min)
    theta_vals = theta_min + (idx_theta + 0.5) / n_theta * (theta_max - theta_min)

    return from_spherical(r_vals, phi_vals, theta_vals, center)


# ============================================================
# 3. Gap filling for sparse surfaces
# ============================================================

def fill_gaps(polar_map, count_map, method='nearest', max_iterations=50):
    """Fill empty bins in the polar map caused by sparse sampling.

    Parameters
    ----------
    polar_map : (n_phi, n_theta) float64
    count_map : (n_phi, n_theta) int32
    method : 'nearest' — iterative nearest-neighbor dilation
             'interpolate' — distance-weighted interpolation

    Returns
    -------
    filled : (n_phi, n_theta) float64 — gap-filled map
    """
    filled = polar_map.copy()
    empty = count_map == 0

    if method == 'nearest':
        # Iteratively dilate non-empty regions into gaps
        for _ in range(max_iterations):
            if not empty.any():
                break
            # Average of non-zero neighbors (3x3 window, wrapping phi)
            padded = np.pad(filled, ((1, 1), (1, 1)), mode='wrap')
            padded_count = np.pad((~empty).astype(np.float64), ((1, 1), (1, 1)), mode='wrap')

            neighbor_sum = np.zeros_like(filled)
            neighbor_count = np.zeros_like(filled)
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    if di == 0 and dj == 0:
                        continue
                    neighbor_sum += padded[1+di:1+di+filled.shape[0],
                                           1+dj:1+dj+filled.shape[1]]
                    neighbor_count += padded_count[1+di:1+di+filled.shape[0],
                                                   1+dj:1+dj+filled.shape[1]]

            fillable = empty & (neighbor_count > 0)
            filled[fillable] = neighbor_sum[fillable] / neighbor_count[fillable]
            empty[fillable] = False

    elif method == 'interpolate':
        # Distance transform based interpolation
        dist, indices = ndi.distance_transform_edt(empty, return_indices=True)
        filled[empty] = filled[indices[0][empty], indices[1][empty]]

    return filled


# ============================================================
# 4. Smoothing in the polar map domain
# ============================================================

def smooth_polar_map(polar_map, sigma=2.0):
    """Smooth the polar map with a Gaussian filter.

    Wraps the azimuth (phi) axis to avoid boundary artifacts,
    since phi is periodic [-pi, pi].

    Parameters
    ----------
    polar_map : (n_phi, n_theta) float64
    sigma : float — Gaussian sigma in pixels

    Returns
    -------
    smoothed : (n_phi, n_theta) float64
    """
    # Pad phi axis with wrap-around for periodic boundary
    pad_width = int(3 * sigma) + 1
    padded = np.pad(polar_map, ((pad_width, pad_width), (0, 0)), mode='wrap')
    # Reflect theta axis (elevation has hard boundaries at poles)
    padded = np.pad(padded, ((0, 0), (pad_width, pad_width)), mode='reflect')

    smoothed = ndi.gaussian_filter(padded, sigma=sigma)

    # Strip padding
    smoothed = smoothed[pad_width:-pad_width, pad_width:-pad_width]
    return smoothed


def smooth_surface(verts, sigma=2.0, n_phi=360, n_theta=180, center=None):
    """Smooth a 3D surface via the polar map domain.

    Converts to polar map, smooths, converts back.

    Parameters
    ----------
    verts : (N, 3) surface points
    sigma : Gaussian sigma in angular bins
    n_phi, n_theta : grid resolution

    Returns
    -------
    smoothed_verts : (M, 3) smoothed surface points
    """
    polar_map, count_map, params = to_polar_map(verts, n_phi, n_theta, center)
    filled = fill_gaps(polar_map, count_map)
    smoothed = smooth_polar_map(filled, sigma=sigma)
    return from_polar_map(smoothed, params)


# ============================================================
# 5. FFT on the polar map (2D Fourier descriptors for 3D shape)
# ============================================================

def truncate_polar_map_fft(polar_map, n_keep_phi, n_keep_theta=None):
    """Truncate the 2D FFT of a polar map to keep only low frequencies.

    This is the 3D analog of truncating Fourier descriptors on a 2D contour:
    low frequencies capture coarse shape, high frequencies add detail.

    Parameters
    ----------
    polar_map : (n_phi, n_theta) float64
    n_keep_phi : int — number of low-frequency bins to keep along phi axis
    n_keep_theta : int or None — along theta axis (defaults to n_keep_phi)

    Returns
    -------
    reconstructed : (n_phi, n_theta) float64 — band-limited polar map
    spectrum : (n_phi, n_theta) complex — the truncated spectrum
    """
    if n_keep_theta is None:
        n_keep_theta = n_keep_phi

    from scipy.fft import fft2, ifft2

    spectrum = fft2(polar_map)

    # Build frequency mask: keep lowest n_keep bins on each side of each axis
    n_phi, n_theta = polar_map.shape
    mask = np.zeros_like(spectrum, dtype=bool)

    kp = min(n_keep_phi, n_phi // 2)
    kt = min(n_keep_theta, n_theta // 2)

    mask[:kp, :kt] = True
    mask[:kp, -kt+1:] = True
    mask[-kp+1:, :kt] = True
    mask[-kp+1:, -kt+1:] = True
    # Always keep DC
    mask[0, 0] = True

    spectrum[~mask] = 0
    reconstructed = ifft2(spectrum).real

    return reconstructed, spectrum


def coarse_to_fine_polar_maps(polar_map, n_levels=6, schedule='exponential'):
    """Generate a sequence of increasingly detailed polar map reconstructions.

    Parameters
    ----------
    polar_map : (n_phi, n_theta) float64
    n_levels : int
    schedule : 'exponential' or 'linear'

    Returns
    -------
    levels : list of (reconstructed_map, n_keep) tuples
    """
    max_freq = min(polar_map.shape) // 2

    if schedule == 'exponential':
        k = np.arange(n_levels)
        tau = max(1, n_levels / 4)
        raw = 1 - np.exp(-k / tau)
        cutoffs = 3 + raw / raw[-1] * (max_freq - 3)
    else:
        cutoffs = np.linspace(3, max_freq, n_levels)

    cutoffs = np.unique(np.clip(np.round(cutoffs), 3, max_freq).astype(int))

    levels = []
    for n_keep in cutoffs:
        recon, _ = truncate_polar_map_fft(polar_map, n_keep)
        levels.append((recon, int(n_keep)))

    return levels


# ============================================================
# 6. Visualization
# ============================================================

def plot_polar_map(polar_map, params=None, title='Spherical Radial Distance Map',
                   count_map=None, figsize=(14, 5)):
    """Display the polar map as a 2D image.

    Parameters
    ----------
    polar_map : (n_phi, n_theta) float64
    params : dict from to_polar_map (for axis labels)
    title : str
    count_map : optional (n_phi, n_theta) — show sampling density alongside
    """
    import matplotlib.pyplot as plt

    n_plots = 2 if count_map is not None else 1
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    ax = axes[0]
    if params is not None:
        extent = [np.degrees(params['theta_range'][0]),
                  np.degrees(params['theta_range'][1]),
                  np.degrees(params['phi_range'][0]),
                  np.degrees(params['phi_range'][1])]
        im = ax.imshow(polar_map, aspect='auto', origin='lower',
                       extent=extent, cmap='viridis')
        ax.set_xlabel('Elevation theta (deg)')
        ax.set_ylabel('Azimuth phi (deg)')
    else:
        im = ax.imshow(polar_map, aspect='auto', origin='lower', cmap='viridis')
        ax.set_xlabel('theta bin')
        ax.set_ylabel('phi bin')
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label='Radial distance')

    if count_map is not None:
        ax = axes[1]
        if params is not None:
            im = ax.imshow(count_map, aspect='auto', origin='lower',
                           extent=extent, cmap='hot')
            ax.set_xlabel('Elevation theta (deg)')
            ax.set_ylabel('Azimuth phi (deg)')
        else:
            im = ax.imshow(count_map, aspect='auto', origin='lower', cmap='hot')
        ax.set_title('Sampling Density (points per bin)')
        plt.colorbar(im, ax=ax, label='Count')

    plt.tight_layout()
    plt.show()


def plot_coarse_to_fine(levels, params=None, figsize=(18, 4)):
    """Show coarse-to-fine polar map reconstructions side by side."""
    import matplotlib.pyplot as plt

    n = len(levels)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for i, (recon, n_keep) in enumerate(levels):
        ax = axes[i]
        ax.imshow(recon, aspect='auto', origin='lower', cmap='viridis')
        ax.set_title(f'freq <= {n_keep}')
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle('Coarse-to-Fine Shape Approximation via 2D FFT on Polar Map',
                 fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_reconstruction_3d(verts_original, verts_reconstructed,
                           center=None, title='3D Reconstruction',
                           subsample=1000):
    """Compare original and reconstructed 3D surfaces."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    def sub(v):
        if len(v) > subsample:
            idx = np.linspace(0, len(v) - 1, subsample, dtype=int)
            return v[idx]
        return v

    orig = sub(verts_original)
    recon = sub(verts_reconstructed)

    ax.scatter(*orig.T, c='blue', alpha=0.3, s=2, label='Original')
    ax.scatter(*recon.T, c='red', alpha=0.5, s=2, label='Reconstructed')

    if center is not None:
        ax.scatter(*center, c='black', s=100, marker='x', label='Center')

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()
