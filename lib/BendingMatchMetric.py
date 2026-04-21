import os
import sys
import json

#sys.path.append("./../lib/Display3D/")
#sys.path.append("./../lib/")


from processors import *
from rpc import *

import numpy as np
from numpy.linalg import *
np.set_printoptions(formatter={'float': '{: 0.6f}'.format})

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import *
#%matplotlib inline

from sklearn.neighbors import NearestNeighbors
from scipy.io import *
from scipy import ndimage as ndi

from skimage.morphology import flood_fill
from skimage.morphology import skeletonize, binary_closing


import numba as nb
from numba import jit, njit
from numba import stencil
from numba import generated_jit, types
from numba.typed import Dict

from scipy.fft import *


import SimpleITK as sitk
import nibabel as nib


import pandas as pd


def getScanNum(fl):
    p1 = fl.find('-')+1
    p2 = fl.find('.', p1)
    return int(fl[p1:p2])


def readSegmentedObject(fl, segment):
    npDict = np.load(fl, allow_pickle=True)
    obj = npDict.item().get(segment)
    verts = obj['verts']
    #normals = obj['normals']
    #colors = obj['colors']
    #faces = obj['faces']

    return verts





def defineGridPoints(v, count=10):
    minv = np.min(v)
    maxv = np.max(v)
    return np.linspace(minv, maxv, count).astype(np.int32)
    

def subSelectOnGrid(arr, count=10):
    a0 = defineGridPoints(arr[:, 0], count)
    a1 = defineGridPoints(arr[:, 1], count)
    a2 = defineGridPoints(arr[:, 2], count)
    print(a0)
    
    a2 = arr.astype(np.int32)
    
    a0mask = np.isin(a2[:,0], a0)
    a1mask = np.isin(a2[:,1], a1)
    a2mask = np.isin(a2[:,2], a2)
    
    mask = a0mask + a1mask + a2mask
    
    return arr[mask]




def toPolar(v):
    
    a = np.sum(v[:, 0]) / v.shape[0]
    b = np.sum(v[:, 1]) / v.shape[0]
    c = np.sum(v[:, 2]) / v.shape[0]
    
    dx = v[:, 0] - a
    dy = v[:, 1] - b
    dz = v[:, 2] - c
    
    r = np.sqrt(dx**2 + dy**2 + dz**2)
    a1 = np.arctan2(dy, dx)
    
    r2 = np.sqrt(dx**2 + dy**2)
    a2 = np.arctan2(dz, r2)
    
    
    return r, a1, a2, a,b,c

def fromPolar(r, a1, a2, a,b,c):
    
    r2 = r*np.cos(a2)
    z = c + r*np.sin(a2)
    x = a + r2*np.cos(a1)
    y = b + r2*np.sin(a1)
    
    return np.column_stack((x,y,z))
    

def toPolarMap(v, angularCount = 360):
    rs, a1s, a2s, a, b,c = toPolar(v)
    
    polarMap = np.zeros(shape=(angularCount, angularCount))
    countMap = np.zeros(shape=(angularCount, angularCount))
    
    mina1 = np.min(a1s)
    maxa1 = np.max(a1s)
    ma1 = angularCount/(maxa1-mina1+1)
    ca1 = mina1
    
    mina2 = np.min(a2s)
    maxa2 = np.max(a2s)
    ma2 = angularCount/(maxa2-mina2+1)
    ca2 = mina2

    
    for r, a1, a2 in zip(rs, a1s, a2s):
        polarMap[int((a1-ca1)*ma1), int((a2-ca2)*ma2)]+=r
        countMap[int((a1-ca1)*ma1), int((a2-ca2)*ma2)]+=1
        
    for i in range(0, countMap.shape[0]):
        for j in range(0, countMap.shape[1]):
            if(countMap[i, j]>0):
                polarMap[i,j] = polarMap[i,j] / countMap[i,j]
        
    return polarMap, a,b,c, ma1, ca1, ma2, ca2
    
    
def fromPolarMap(polarMap, a,b,c, ma1, ca1, ma2, ca2):
    
    rs =[]
    a1s = []
    a2s = []
    
    for i in range(0, polarMap.shape[0]):
        for j in range(0, polarMap.shape[1]):
            if(polarMap[i, j]>0):
                rs.append(polarMap[i, j])
                a1s.append(i/ma1+ca1)
                a2s.append(j/ma2+ca2)
            
            
            
    return fromPolar(np.array(rs), np.array(a1s), np.array(a2s), a,b,c)
    
     
    
def selectSubPoints(v1, v2, targetCount = 500, draw=True):


    n = int(v1.shape[0]/targetCount)
    
    #print(v1.shape)
    #v1 = subSelectOnGrid(v1, count=10)
    v1 = v1[::n,:]

    #print(v1.shape)
    if(draw):
        plt.scatter(v1[:, 0], v1[:, 1])
        plt.xlabel('x (pixels)')
        plt.ylabel('y (pixels)')
        
        plt.show()

    #print(v2.shape)

    #v2 = subSelectOnGrid(v2, count=10)
    n = int(v2.shape[0]/targetCount)
    v2 = v2[::n, :]
    #print(v2.shape)
    if(draw):
        plt.scatter(v2[:, 0], v2[:, 1])
        plt.xlabel('x (pixels)')
        plt.ylabel('y (pixels)')

        plt.show()
    #print(v1.shape)
    #print(v2.shape)

    minSize = min(v1.shape[0], v2.shape[0])

    v1=v1[:minSize]
    v2=v2[:minSize]

    #print(v1.shape)
    #print(v2.shape)
    
    return v1, v2


def drawPointClouds(arrs, names, colors = None, clear=True, asPolygon=False):
    
    server = RPCClient('100.65.91.31', 8080)
    server.connect()
    if(clear):
        server.Clear()
        
    if(colors is None):
        colors=[]
        for i in range(0, len(arrs)):
            color=np.random.random(4)
            color[3] = 1
            colors.append(color)
            

    for arr, name, color in zip(arrs, names, colors):
        command={}
        if(asPolygon):
            command['polygon'] = arr
        else:
            newdata = arr.copy()
            newdata[:, 0] = arr[:,2]
            newdata[:, 1] = arr[:,1]
            newdata[:, 2] = arr[:,0]
            
            command['points'] = newdata

        command['color'] = color
        command['objectName'] = name
        server.AddObjectCommand(PackCommand(command))
    
    return




def drawLines(arrs, names, colors = None, clear=True, asPolygon=False):
    
    server = RPCClient('127.0.0.1', 8080)
    server.connect()
    if(clear):
        server.Clear()
        
    if(colors is None):
        colors=[]
        for i in range(0, len(arrs)):
            color=np.random.random(4)
            color[3] = 1
            colors.append(color)
            

    for arr, name, color in zip(arrs, names, colors):
        command={}
        if(asPolygon):
            command['polygon'] = arr
        else:
            command['points'] = arr
        command['color'] = color
        command['objectName'] = name
        server.AddObjectCommand(PackCommand(command))
    
    return



def toFft(im):
    return fft2(im)

def fromFft(fft, cutoff=None):
    
    cutoff 
    
    return ifft2(fft).real




def gaussuian_filter(kernel_size, sigma=1, muu=0):
 
    # Initializing value of x,y as grid of kernel size
    # in the range of kernel size
 
    x, y = np.meshgrid(np.linspace(-1, 1, kernel_size),
                       np.linspace(-1, 1, kernel_size))
    dst = np.sqrt(x**2+y**2)
 
    # lower normal part of gaussian
    normal = 1/(2.0 * np.pi * sigma**2)
 
    # Calculating Gaussian filter
    gauss = np.exp(-((dst-muu)**2 / (2.0 * sigma**2))) * normal
    
    return gauss


def smoothPolarMap(v1, sigma = 0.1):
    polarMap, a,b,c, ma1, ca1, ma2, ca2 = toPolarMap(v1)
    plt.imshow(polarMap, cmap='gray')
    plt.show()


    gf = gaussuian_filter(polarMap.shape[0], sigma=sigma)
    plt.imshow(gf, cmap='gray')
    plt.show()


    m1 = toFft(polarMap)
    gff = toFft(gf)


    reimg = fromFft(m1 * gff)
    plt.imshow(reimg, cmap='gray')
    plt.show()


    result = fromPolarMap(reimg, a,b,c, ma1, ca1, ma2, ca2)
    return result


def ndiSmooth(v1, sigma=1.0):
    polarMap, a,b,c, ma1, ca1, ma2, ca2 = toPolarMap(v1)
    plt.imshow(polarMap, cmap='gray')
    plt.show()

    reimg = ndi.gaussian_filter(polarMap, sigma= sigma)     
    plt.imshow(reimg, cmap='gray')
    plt.show()

    result = fromPolarMap(reimg, a,b,c, ma1, ca1, ma2, ca2)
    return result
