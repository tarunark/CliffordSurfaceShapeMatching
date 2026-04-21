"""
2D contour extraction and representation.

Consolidates the reusable Contour / ContourSet machinery from
CellTracking-4.ipynb. Polar / FFT operations delegate to
lib.FFTContourAlign so we keep one implementation of the radial-profile
spectral pipeline.
"""

import numpy as np
import matplotlib.pyplot as plt
import imageio as iio

from scipy import ndimage as ndi
from scipy.interpolate import interp1d
from skimage import measure

from . import FFTContourAlign as fca


# ---------------------------------------------------------------------------
# Image I/O + display helpers
# ---------------------------------------------------------------------------

def smooth(img, sigma=1.0):
    return ndi.gaussian_filter(img, sigma)


def readImage(fl):
    return iio.v2.imread(fl).astype(np.float32)


def showImage(img, label=None, centers=None):
    plt.figure(figsize=(8, 8))
    if label is not None:
        plt.title(label)

    if isinstance(img, list):
        plt.imshow(img[0], cmap='gray')
        plt.imshow(img[1], alpha=0.4)
    else:
        plt.imshow(img, cmap='gray')
    plt.colorbar()

    if centers is not None:
        centers = np.asarray(centers)
        flat = centers.flatten()
        xs = flat[1::2]
        ys = flat[0::2]
        plt.scatter(xs, ys)

    plt.show()


# ---------------------------------------------------------------------------
# Core classes
# ---------------------------------------------------------------------------

class Contour:
    """A single 2D contour: Nx2 (y, x) array plus a metadata dict."""

    def __init__(self, contour):
        self.contour = np.asarray(contour)
        self.properties = {}

    def getYXCoords(self):
        arr = self.contour.flatten()
        x = arr[1::2]
        y = arr[0::2]
        return y, x

    def getCog(self):
        arr = self.contour.flatten()
        n = arr.shape[0] / 2
        x = np.sum(arr[1::2]) / n
        y = np.sum(arr[0::2]) / n
        return y, x

    def getDistance(self, other):
        y1, x1 = self.getCog()
        y2, x2 = other.getCog()
        dy = y1 - y2
        dx = x1 - x2
        return np.sqrt(dx * dx + dy * dy)

    def getMinMax(self):
        y, x = self.getYXCoords()
        return np.min(y), np.max(y), np.min(x), np.max(x)

    def getRTheta(self, refPt=None):
        """Polar (r, theta, refPt) of the contour about `refPt` (CoG if None).

        Delegates to lib.FFTContourAlign.polar_from_contour so the radial-profile
        convention stays consistent across the codebase.
        """
        if refPt is None:
            refPt = self.getCog()
        return fca.polar_from_contour(self.contour, ref_pt=refPt)

    def setProperties(self, properties):
        self.properties = dict(properties)

    def doesSelectionMatch(self, selection):
        for k, v in selection.items():
            if isinstance(v, list):
                if self.properties.get(k) not in v:
                    return False
            else:
                if self.properties.get(k) != v:
                    return False
        return True


class ContourSet:
    """An ordered collection of Contour objects (e.g., one object across time)."""

    def __init__(self, first):
        self.collection = [first]

    def add(self, contour):
        self.collection.append(contour)

    def first(self):
        return self.collection[0]

    def last(self):
        return self.collection[-1]

    def getContours(self, selection):
        return [c for c in self.collection if c.doesSelectionMatch(selection)]

    def maxExtent(self):
        ay0 = ay1 = ax0 = ax1 = None
        for c in self.collection:
            y0, y1, x0, x1 = c.getMinMax()
            if ay0 is None:
                ay0, ay1, ax0, ax1 = y0, y1, x0, x1
            else:
                ay0 = min(ay0, y0); ay1 = max(ay1, y1)
                ax0 = min(ax0, x0); ax1 = max(ax1, x1)
        return ay0, ay1, ax0, ax1


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def getContourObjs(image, sigma=3, threshold=0.4, time=0):
    """Detect contours in `image` after Gaussian smoothing at `sigma`, thresholding
    the [0,1]-normalized image at `threshold`. Returns a list of Contour objects."""
    img = smooth(image, sigma)
    m = float(np.max(img))
    img_n = img / m if m > 0 else img
    raw = measure.find_contours(img_n, threshold)

    props = {'sigma': sigma, 'threshold': threshold, 'time': time}
    result = []
    for c in raw:
        obj = Contour(c)
        obj.setProperties(props)
        result.append(obj)
    return result


def showContours(image, contours, ax=None):
    """Overlay a list of Contour or ContourSet objects on `image`."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(image, cmap=plt.cm.gray)
        show_after = True
    else:
        show_after = False

    if not contours:
        if show_after:
            plt.show()
        return ax

    if isinstance(contours[0], ContourSet):
        for cs in contours:
            color = np.random.random(size=3)
            for c in cs.collection:
                y, x = c.getYXCoords()
                ax.plot(x, y, color=color)
    elif isinstance(contours[0], Contour):
        for c in contours:
            color = np.random.random(size=3)
            y, x = c.getYXCoords()
            ax.plot(x, y, color=color)

    if show_after:
        plt.show()
    return ax


# ---------------------------------------------------------------------------
# Polar / spectral helpers (new)
# ---------------------------------------------------------------------------

def contour_polar(contour, ref_pt=None, n_samples=256):
    """Resample a Contour's radial profile onto a uniform theta grid.

    Returns
    -------
    r_grid : ndarray, shape (n_samples,)
        Radial distances sampled on a uniform theta grid in [-pi, pi).
    theta_grid : ndarray, shape (n_samples,)
        Uniform theta grid.
    ref_pt : tuple (y, x)
    """
    if isinstance(contour, Contour):
        pts = contour.contour
    else:
        pts = np.asarray(contour)

    r, theta, ref_pt = fca.polar_from_contour(pts, ref_pt=ref_pt)

    order = np.argsort(theta)
    theta_s = theta[order]
    r_s = r[order]

    # Deduplicate repeated theta values by taking the max radius (handles
    # non-star-shaped contours where multiple points share an angle).
    uniq_theta, inv = np.unique(theta_s, return_inverse=True)
    uniq_r = np.zeros_like(uniq_theta)
    for i in range(len(uniq_theta)):
        uniq_r[i] = np.max(r_s[inv == i])

    # Wrap for circular interpolation.
    theta_ext = np.concatenate([uniq_theta - 2 * np.pi, uniq_theta, uniq_theta + 2 * np.pi])
    r_ext = np.concatenate([uniq_r, uniq_r, uniq_r])

    theta_grid = np.linspace(-np.pi, np.pi, n_samples, endpoint=False)
    f = interp1d(theta_ext, r_ext, kind='linear', bounds_error=False, fill_value=np.nan)
    r_grid = f(theta_grid)

    if np.any(np.isnan(r_grid)):
        r_grid = np.nan_to_num(r_grid, nan=float(np.mean(uniq_r)))
    return r_grid, theta_grid, ref_pt


def grand_cog(contours):
    """Mean of per-contour centroids. Returns (y, x) or None if empty."""
    if not contours:
        return None
    cogs = np.array([c.getCog() for c in contours])
    return float(cogs[:, 0].mean()), float(cogs[:, 1].mean())


def displacement_polar(cog, grand):
    """(r, theta) of `cog` relative to `grand`. Both are (y, x) tuples."""
    dy = cog[0] - grand[0]
    dx = cog[1] - grand[1]
    return float(np.sqrt(dx * dx + dy * dy)), float(np.arctan2(dy, dx))
