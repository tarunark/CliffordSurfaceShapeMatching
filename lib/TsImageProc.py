from scipy.io import *
import imageio as iio
import numpy as np
import matplotlib.pyplot as plt




def norm(arr):
    arr = arr.astype(dtype=np.float32)
    minv = np.min(arr)
    maxv = np.max(arr)
    
    return (arr-minv)/(maxv-minv)

def flipColor(arr):
    arr = arr.astype(dtype=np.float32)
    minv = np.min(arr)
    maxv = np.max(arr)
    
    return (maxv - arr)
    

def showImage(img, label=None, centers=None, xlabel = 'x-position pixels', ylabel = 'y-position pixels'):
    plt.figure(figsize=(8, 8))
    plt.title(label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.imshow(img, cmap='gray')
    plt.colorbar()
    plt.show()
    
def readImage(fl):
    return iio.v2.imread(fl).astype(np.float32)

