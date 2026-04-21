import numpy as np
from scipy.special import gamma, factorial
from scipy import ndimage as ndi


# --- 1D Fractional Order Filters (from FilterConstruct) ---

def getFW(v, n):
    num = gamma(-v + 1)
    dem = factorial(n) * gamma(-v - n + 1)
    return (num / dem)


def getFO1DFilter(alpha, size):
    n = np.arange(0, size)
    cen = int(size / 2)
    d = n - cen
    result = getFW(alpha, np.abs(d))
    return result


# --- Standard Edge Detection Filters ---

def getRoberts():
    gx = [[1, 0], [0, -1]]
    gy = [[0, 1], [-1, 0]]
    return 'Roberts', np.array(gx), np.array(gy)


def getSobel():
    gx = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    gy = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    return 'Sobel', np.array(gx), np.array(gy)


def getPrewitt():
    gx = [[1, 1, 1], [0, 0, 0], [-1, -1, -1]]
    gy = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]
    return 'Prewitt', np.array(gx), np.array(gy)


# --- Fractional Order Filter Variants ---

def getFM1(a):
    gx = [[0, 0, 0], [(a * a - a) / 2, -a, 1], [0, 0, 0]]
    gy = [[0, (a * a - a) / 2, 0], [0, -a, 0], [0, 1, 0]]
    return 'FM1_α=' + str(a), np.array(gx), np.array(gy)


def getFM2(a):
    n1 = (a * a - a)
    gx = np.array([[n1 / 6, n1 / 6, n1 / 6], [-a / 5, -a / 5, -a / 5], [-a / 5, 1, -a / 5]])
    gy = gx.transpose()
    return 'FM2_α=' + str(a), gx, gy


def getFM3(a):
    gx = np.array([[0, 0, 1], [0, -a, 0], [(a * a - a) / 2, 0, 0]])
    gy = np.array([[(a * a - a) / 2, 0, 0], [0, -a, 0], [0, 0, 1]])
    return 'FM3_α=' + str(a), gx, gy


def getFM16(a):
    gx = np.array([[0, (a * a - a) / 2, 0], [0, -a, 0], [0, 1, 0]])
    gy = np.array([[0, 0, 0], [(a * a - a) / 2, -a, 1], [0, 0, 0]])
    return 'FM16_α=' + str(a), gx, gy


def getFLap(a):
    gx = np.array([[-a, -a, -a], [-a, 8, -a], [-a, -a, -a]])
    gy = np.array([[-a, -a, -a], [-a, 8, -a], [-a, -a, -a]])
    return 'FLapa_α=' + str(a), gx, gy


def getFOSobel(a):
    n = (a * a - a)
    gx = np.array([[n / 4, n / 2, n / 4], [-a / 2, -a, -a / 2], [1 / 2, 1, 1 / 2]])
    gy = gx.transpose()
    return 'FOSobel_α=' + str(a), gx, gy


def getLeftFoSobel(a):
    gx = np.array([[0.5 * a * a - 1.5 * a, a * a - 3 * a, 0.5 * a * a - 1.5 * a],
                    [1 - a, 2 - 2 * a, 1 - a],
                    [1, 2, 1]])
    gy = gx.transpose()
    return 'LeftFoSobel_α=' + str(a), gx, gy


def getRightFoSobel(a):
    gx = np.array([[-1, -2, -1],
                    [-0.5 * a * a + 1.5 * a, -a * a + 3 * a, -0.5 * a * a + 1.5 * a],
                    [-1 + a, -2 + 2 * a, -1 + a]])
    gy = gx.transpose()
    return 'RightFoSobel_α=' + str(a), gx, gy


def getBoLiFO(a):
    n = (a * a - a) / 2.0
    gx = np.array([[n, 0, n, 0, n],
                    [0, -a, -a, -a, 0],
                    [n, -a, 8, -a, n],
                    [0, -a, -a, -a, 0],
                    [n, 0, n, 0, n]])
    gy = gx.transpose()
    return 'boli', gx, gy


# --- Smoothing ---

def smooth(img, sigma=1.0):
    smoothImage = ndi.gaussian_filter(img, sigma)
    return smoothImage
