import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import ndimage as ndi
from scipy.interpolate import interp1d
from scipy.fft import fft, ifft
from functools import partial
from skimage.transform.radon_transform import _get_fourier_filter

from lib.image_utils import norm


# --- Utility Functions ---

def invert(arr):
    minv = np.min(arr)
    maxv = np.max(arr)
    result = (maxv - arr) + minv
    return result


def wrappedAdd(a, b, maxv):
    result = a + b
    if result >= maxv:
        result = result - maxv
    return result


# --- Backprojection Methods ---

def backProject(sinogram1, crossAngles=None, w1=None, w2=None, theta=None):
    sinogram = sinogram1.transpose()

    sgw = sinogram.shape[1]
    sgh = sinogram.shape[0]

    hsgw = int(round(sgw / 2))
    angularSliceSize = (np.max(theta) - np.min(theta)) / sgh

    print(angularSliceSize)

    result = np.zeros(shape=(sgw, sgw), dtype=np.float64)
    repeats = 1

    for k in range(0, repeats):
        for i in range(0, sgh):
            row = sinogram[i, :]
            row = np.ones(len(row))
            if w1 is not None:
                row = np.convolve(row, w1, mode='same')
            arr = np.transpose(np.repeat(row, sgw).reshape((sgw, sgw)))

            row2df = np.ones(sinogram.shape[1])

            if crossAngles is not None:
                for ca in crossAngles:
                    row2offset = int(round(ca / angularSliceSize))
                    currRow2Offset = wrappedAdd(i, row2offset, sgh)
                    row2 = sinogram[currRow2Offset, :]

                    if w2 is not None:
                        row2 = np.convolve(row2, w2, mode='same')

                    row2 = norm(row2)
                    cparam = np.sin(np.pi * ca / 180)
                    row2 = row2 / (row2 + cparam * (1 - row2))

                    row2df = row2df * norm(row2)

                    arr2 = np.transpose(np.repeat(row2, sgw).reshape((sgw, sgw)))
                    arr2 = ndi.rotate(arr2, ca, reshape=False)
                    arr = norm(arr * arr2)

            result = result + arr
            result = ndi.rotate(result, -angularSliceSize, reshape=False)

    result = (result - np.sum(sinogram[0, :])) / (repeats * (sgw * sgh))
    return result


def backProject2(sinogram1, sinogram2, crossAngles=None, w1=None, w2=None, theta=None):
    sinogram = sinogram1.transpose()
    sinogram2 = sinogram2.transpose()

    sgw = sinogram.shape[1]
    sgh = sinogram.shape[0]

    hsgw = int(round(sgw / 2))
    angularSliceSize = (np.max(theta) - np.min(theta)) / sgh

    print(angularSliceSize)

    result = np.zeros(shape=(sgw, sgw), dtype=np.float64)
    repeats = 1

    for k in range(0, repeats):
        for i in range(0, sgh):
            row = sinogram[i, :]
            row = np.ones(len(row))
            if w1 is not None:
                row = np.convolve(row, w1, mode='same')
            arr = np.transpose(np.repeat(row, sgw).reshape((sgw, sgw)))

            row2df = np.ones(sinogram.shape[1])

            if crossAngles is not None:
                for ca in crossAngles:
                    row2offset = int(round(ca / angularSliceSize))
                    currRow2Offset = wrappedAdd(i, row2offset, sgh)
                    row2 = sinogram2[currRow2Offset, :]

                    if w2 is not None:
                        row2 = np.convolve(row2, w2, mode='same')

                    row2 = norm(row2)
                    cparam = np.sin(np.pi * ca / 180)
                    row2 = row2 / (row2 + cparam * (1 - row2))

                    row2df = row2df * norm(row2)

                    arr2 = np.transpose(np.repeat(row2, sgw).reshape((sgw, sgw)))
                    arr2 = ndi.rotate(arr2, ca, reshape=False)
                    arr = norm(arr * arr2)

            result = result + arr
            result = ndi.rotate(result, -angularSliceSize, reshape=False)

    result = (result - np.sum(sinogram[0, :])) / (repeats * (sgw * sgh))
    return result


def backProject3(sinogram1, sinogram2, crossAngles=None, w1=None, w2=None, theta=None, plotBackProjection=False):
    sinogram = sinogram1.transpose()
    sinogram2 = sinogram2.transpose()

    sgw = sinogram.shape[1]
    sgh = sinogram.shape[0]

    hsgw = int(round(sgw / 2))
    angularSliceSize = (np.max(theta) - np.min(theta)) / sgh

    print(angularSliceSize)

    result = np.zeros(shape=(sgw, sgw), dtype=np.float64)
    repeats = 1

    for k in range(0, repeats):
        for i in range(0, sgh):
            row = sinogram[i, :]
            if w1 is not None:
                row = np.convolve(row, w1, mode='same')
            arr = np.transpose(np.repeat(row, sgw).reshape((sgw, sgw)))

            row2df = np.ones(sinogram.shape[1])

            if crossAngles is not None:
                for ca in crossAngles:
                    row2offset = int(round(ca / angularSliceSize))
                    currRow2Offset = wrappedAdd(i, row2offset, sgh)
                    row2 = sinogram2[currRow2Offset, :]

                    if w2 is not None:
                        row2 = np.convolve(row2, w2, mode='same')

                    row2 = norm(row2)
                    cparam = np.sin(np.pi * ca / 180)
                    row2 = row2 / (row2 + cparam * (1 - row2))

                    row2df = row2df * norm(row2)

                    arr2 = np.transpose(np.repeat(row2, sgw).reshape((sgw, sgw)))
                    arr2 = ndi.rotate(arr2, ca, reshape=False)
                    arr = norm(arr * arr2)

            result = result + arr

            if plotBackProjection:
                if i % 20 == 0:
                    plt.imshow(result, cmap='gray')
                    plt.show()

            result = ndi.rotate(result, -angularSliceSize, reshape=False)

    result = (result - np.sum(sinogram[0, :])) / (repeats * (sgw * sgh))
    return result


# --- Filter Utilities ---

def getStdFilter(index, length=2000):
    filters = ['ramp', 'shepp-logan', 'cosine', 'hamming', 'hann']
    f = _get_fourier_filter(length, filters[index]).flatten()
    return f, filters[index]


def filterSinogram(sinogram, filterArr):
    result = sinogram.copy()

    img_shape = sinogram.shape[0]
    projection_size_padded = max(64, int(2 ** np.ceil(np.log2(2 * img_shape))))

    for i in range(0, result.shape[1]):
        col = fft(sinogram[:, i]) * filterArr
        result[:, i] = ifft(col).real

    return result


def showFilters(fs, names):
    for ix, name in enumerate(names):
        plt.plot(fs[ix], label=name)
    plt.legend()
    plt.show()


# --- Custom iradon ---

def convert_to_float(image, preserve_range):
    if image.dtype == np.float16:
        return image.astype(np.float32)
    if preserve_range:
        if image.dtype.char not in 'df':
            image = image.astype(float)
    else:
        from skimage.util.dtype import img_as_float
        image = img_as_float(image)
    return image


def _sinogram_circle_to_square(sinogram):
    diagonal = int(np.ceil(np.sqrt(2) * sinogram.shape[0]))
    pad = diagonal - sinogram.shape[0]
    old_center = sinogram.shape[0] // 2
    new_center = diagonal // 2
    pad_before = new_center - old_center
    pad_width = ((pad_before, pad - pad_before), (0, 0))
    return np.pad(sinogram, pad_width, mode='constant', constant_values=0)


def iradon(radon_image, theta=None, output_size=None,
           filter_name="ramp", interpolation="linear", circle=True,
           preserve_range=True):
    if radon_image.ndim != 2:
        raise ValueError('The input image must be 2-D')

    if theta is None:
        theta = np.linspace(0, 180, radon_image.shape[1], endpoint=False)

    angles_count = len(theta)
    if angles_count != radon_image.shape[1]:
        raise ValueError("The given ``theta`` does not match the number of "
                         "projections in ``radon_image``.")

    interpolation_types = ('linear', 'nearest', 'cubic')
    if interpolation not in interpolation_types:
        raise ValueError(f"Unknown interpolation: {interpolation}")

    filter_types = ('ramp', 'shepp-logan', 'cosine', 'hamming', 'hann', None)
    if filter_name not in filter_types:
        raise ValueError(f"Unknown filter: {filter_name}")

    radon_image = convert_to_float(radon_image, preserve_range)
    dtype = radon_image.dtype

    img_shape = radon_image.shape[0]
    if output_size is None:
        if circle:
            output_size = img_shape
        else:
            output_size = int(np.floor(np.sqrt((img_shape) ** 2 / 2.0)))

    if circle:
        radon_image = _sinogram_circle_to_square(radon_image)
        img_shape = radon_image.shape[0]

    projection_size_padded = max(64, int(2 ** np.ceil(np.log2(2 * img_shape))))
    pad_width = ((0, projection_size_padded - img_shape), (0, 0))
    img = np.pad(radon_image, pad_width, mode='constant', constant_values=0)

    fourier_filter = _get_fourier_filter(projection_size_padded, filter_name)
    projection = fft(img, axis=0) * fourier_filter
    radon_filtered = np.real(ifft(projection, axis=0)[:img_shape, :])

    reconstructed = np.zeros((output_size, output_size), dtype=dtype)
    radius = output_size // 2
    xpr, ypr = np.mgrid[:output_size, :output_size] - radius
    x = np.arange(img_shape) - img_shape // 2

    for col, angle in zip(radon_filtered.T, np.deg2rad(theta)):
        t = ypr * np.cos(angle) - xpr * np.sin(angle)
        if interpolation == 'linear':
            interpolant = partial(np.interp, xp=x, fp=col, left=0, right=0)
        else:
            interpolant = interp1d(x, col, kind=interpolation,
                                   bounds_error=False, fill_value=0)
        reconstructed += interpolant(t)

    if circle:
        out_reconstruction_circle = (xpr ** 2 + ypr ** 2) > radius ** 2
        reconstructed[out_reconstruction_circle] = 0.

    return reconstructed * np.pi / (2 * angles_count), radon_filtered


# --- Evaluation ---

def Evaluate(bpImg3, image, caseName='', display=True, df=None):
    if display:
        fig, axs = plt.subplots(1, 3, figsize=(15, 3))
        fig.suptitle(caseName)

        im0 = axs[0].imshow(norm(image), cmap='gray')
        fig.colorbar(im0, ax=axs[0], orientation='vertical')
        axs[0].set_title('Original')
        axs[0].set_xlabel('X (pixel)')
        axs[0].set_ylabel('Y (pixel)')

        im1 = axs[1].imshow(norm(bpImg3), cmap='gray')
        fig.colorbar(im1, ax=axs[1], orientation='vertical')
        axs[1].set_title('Reconstructed')
        axs[1].set_xlabel('X (pixel)')
        axs[1].set_ylabel('Y (pixel)')

        diff = norm(bpImg3) - norm(image)
        im2 = axs[2].imshow(diff, cmap='gray')
        fig.colorbar(im2, ax=axs[2], orientation='vertical')
        axs[2].set_title('Difference')
        axs[2].set_xlabel('X (pixel)')
        axs[2].set_ylabel('Y (pixel)')

        plt.show()

    diff = norm(bpImg3) - norm(image)
    rms = np.sqrt((np.sum(diff ** 2) / (diff.shape[0] * diff.shape[1])))

    print(caseName + ' - RMSe: ' + str(rms))
    if df is not None:
        df.loc[len(df)] = [caseName, rms]

    return
