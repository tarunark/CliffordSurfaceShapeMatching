import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import ndimage as ndi
import SimpleITK as sitk
import pandas as pd


# --- Normalization ---

def norm(arr):
    maxv = np.max(arr)
    minv = np.min(arr)
    return (arr - minv) / (maxv - minv)


# --- Metrics ---

def computeDiff(a, b):
    a = norm(a)
    b = norm(b)
    rmse = np.sqrt(np.sum((a - b) ** 2) / (a.shape[0] * a.shape[1]))
    psnr = 20 * np.log(1 / rmse)
    return rmse, psnr


def computeDiffFilterList(origImage, noiseImage, filterList, draw=False):
    df = pd.DataFrame(columns=['name', 'RMSEx', 'RMSEy', 'PSnRx', 'PSnRy'])

    for f in filterList:
        sdx1, sdy1 = procImage(origImage, f, draw=draw)[:2]
        sdx2, sdy2 = procImage(noiseImage, f, draw=draw)[:2]

        rmsex = np.sqrt(np.sum((sdx1 - sdx2) ** 2) / (origImage.shape[0] * origImage.shape[1]))
        rmsey = np.sqrt(np.sum((sdy1 - sdy2) ** 2) / (origImage.shape[0] * origImage.shape[1]))

        psnrx = 20 * np.log(1 / rmsex)
        psnry = 20 * np.log(1 / rmsey)

        df.loc[len(df)] = (f[0], rmsex, rmsey, psnrx, psnry)

    return df


# --- Display ---

def showImage(img, label=None):
    print(label)
    plt.figure(figsize=(8, 8))
    plt.imshow(img, cmap='gray')
    plt.colorbar()
    plt.show()


def show(ims, name=''):
    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.title(name)
    plt.imshow(ims[0], cmap='gray')
    plt.colorbar(label='intensity')
    plt.xlabel('x (pixel)')
    plt.ylabel('y (pixel)')

    if len(ims) > 1:
        plt.subplot(1, 2, 2)
        plt.imshow(ims[1], cmap='gray')
        plt.colorbar()

    plt.show()


# --- Image Processing ---

def procImage(imageSlice, f, draw=True):
    name, gx, gy = f
    sdx = ndi.convolve(imageSlice, gx)
    sdy = ndi.convolve(imageSlice, gy)

    nx = np.square(sdx)
    ny = np.square(sdy)
    mag = np.sqrt(nx + ny)

    if draw:
        show([mag], name)

    return sdx, sdy, mag


# --- Noise ---

def addPepperNoise(img, white=0.5, count=100):
    result = img.copy()
    ys = np.random.uniform(0, result.shape[0] - 1, count)
    xs = np.random.uniform(0, result.shape[1] - 1, count)

    for x, y in zip(xs, ys):
        x = int(round(x))
        y = int(round(y))
        result[x, y] += white

    return result


def addSaltPepperNoise(img, count, amp):
    noise = np.random.uniform(size=(count, 3))
    noise[:, 0] = noise[:, 0] * (img.shape[0] - 1)
    noise[:, 1] = noise[:, 1] * (img.shape[1] - 1)
    noise[:, 2] = noise[:, 2] * amp

    result = img.copy()
    for i in range(0, count):
        y = int(round(noise[i, 0]))
        x = int(round(noise[i, 1]))
        c = noise[i, 2]
        result[y, x] = c

    return result


# --- Filter Visualization ---

def drawFilter(gx, gy):
    fig = plt.figure(figsize=(6, 6))
    print('gx:')
    print(gx)

    ax = fig.add_subplot(1, 1, 1, projection='3d')
    X = np.arange(0, gx.shape[1])
    Y = np.arange(0, gx.shape[1])
    X, Y = np.meshgrid(X, Y)
    Z = gx
    ax.plot_wireframe(X, Y, Z, rstride=1, cstride=1, cmap=cm.coolwarm,
                      linewidth=1, antialiased=False)
    ax.set_xlabel('x-position (pixels)')
    ax.set_ylabel('y-position (pixels)')
    ax.set_zlabel('graylevel (intensities)')
    ax.view_init(20, 10, 0)
    plt.show()

    print('gy:')
    print(gy)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    X = np.arange(0, gx.shape[1])
    Y = np.arange(0, gx.shape[1])
    X, Y = np.meshgrid(X, Y)
    Z = gy
    ax.plot_wireframe(X, Y, Z, rstride=1, cstride=1, cmap=cm.coolwarm,
                      linewidth=1, antialiased=False)
    ax.set_xlabel('x-position (pixels)')
    ax.set_ylabel('y-position (pixels)')
    ax.set_zlabel('graylevel (intensities)')
    ax.view_init(20, 10, 0)
    plt.show()


def drawFilters(filters):
    colors = ['b', 'g', 'r', 'c', 'y', 'm', 'k', 'w']
    fig = plt.figure(figsize=(15, 10))
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    i = 0
    for f in filters:
        name, gx, gy = f
        X = np.arange(0, gx.shape[1])
        Y = np.arange(0, gx.shape[1])
        X, Y = np.meshgrid(X, Y)
        ax1.plot_wireframe(X, Y, gx, color=colors[i], rstride=1, cstride=1,
                           linewidth=1, antialiased=False, label=name)
        ax2.plot_wireframe(X, Y, gy, color=colors[i], rstride=1, cstride=1,
                           linewidth=1, antialiased=False, label=name)
        i += 1

    ax1.legend()
    ax2.legend()
    ax1.view_init(10, 25, 0)
    ax2.view_init(10, 25, 0)
    plt.show()


# --- Trace Analysis ---

def pickTrace(sdx, sdy, imageShape, swap=True):
    if swap:
        tracex = sdy[int(round(imageShape[0] / 2)), :]
        tracey = sdx[:, int(round(imageShape[1] / 2))]
    else:
        tracex = sdx[int(round(imageShape[0] / 2)), :]
        tracey = sdy[:, int(round(imageShape[1] / 2))]
    return tracex, tracey


def processFilterListForTrace(blockImg, filterListx):
    show([blockImg])

    tracexs = []
    traceys = []
    names = []

    tracexs.append(blockImg[:, int(round(blockImg.shape[1] / 2))])
    traceys.append(blockImg[int(round(blockImg.shape[1] / 2)), :])
    names.append('orig')

    for f in filterListx:
        sdx, sdy = procImage(blockImg, f)[:2]
        tracex, tracey = pickTrace(sdx, sdy, blockImg.shape, swap=True)
        tracexs.append(tracex)
        traceys.append(tracey)
        names.append(f[0])

    plt.figure(figsize=(6, 6))

    c = 0
    for name, tracex, tracey in zip(names, tracexs, traceys):
        plt.plot(np.arange(0, len(tracex)) + c, tracex, label=name)
        plt.xlabel('position(pixel)')
        plt.ylabel('graylevel(intensity)')
        c = c + 0.5

    plt.grid()
    plt.legend()
    plt.show()


# --- Medical Image I/O ---

def readMhd(filename):
    itkimage = sitk.ReadImage(filename)
    scan = sitk.GetArrayFromImage(itkimage)
    spacing = itkimage.GetSpacing()
    origin = itkimage.GetOrigin()
    transfmat = itkimage.GetDirection()
    return scan, spacing, origin, transfmat
