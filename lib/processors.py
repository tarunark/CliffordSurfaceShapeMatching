import numpy as np
import numba as nb
from numba import jit, njit
from numba import stencil
from scipy import ndimage as ndi
from scipy import ndimage as ndi
from skimage.morphology import flood_fill
import matplotlib.pyplot as plt



def makeMask(ar, minv, maxv, outside_seed = (10, 10, 10)):

    #print("minmax " + str((minv, maxv)))
    r1 = np.zeros(ar.shape)
    r1 [ar > minv] = 1    
    
    r2 = np.zeros(ar.shape)
    r2 [ar < maxv] = 1    
    
    r1 = r1 * r2
    
    r1 = ndi.binary_dilation(r1, iterations=1)
    r1 = ndi.binary_erosion (r1, iterations=1)
    
    r1 = ndi.binary_erosion (r1, iterations=3)
    r1 = ndi.binary_dilation(r1, iterations=3)
    
    if(outside_seed is not None):
        r1 = flood_fill(r1, outside_seed, 0)
        #r1 = ndi.binary_erosion (r1, iterations=1)
    
    return r1


    
def show2d(arr):
    plt.figure(figsize = (12, 12))
    plt.imshow(arr, cmap='gray',origin='lower')
    plt.show()    
    

def showProjection(mask, invertcolor=False):
    px = np.apply_over_axes(np.sum, mask, [2])
    py = np.apply_over_axes(np.sum, mask, [1]) 
    pz = np.apply_over_axes(np.sum, mask, [0]) 
    #print(px.shape)
    #print(py.shape)
    #print(pz.shape)

    px2 = np.zeros((px.shape[0], px.shape[1]))
    px2[:, :] = px[:,:, 0]
    #show2d(px2)

    py2 = np.zeros((py.shape[0], py.shape[2]))
    py2[:, :] = py[:,0,:]
    #show2d(py2)
    
    pz2 = np.zeros((pz.shape[1], pz.shape[2]))
    pz2[:, :] = pz[0, :,:]
    #show2d(pz2)
 
    colors = 'gray'
    if(invertcolor):
        colors = 'gray_r'
    plt.figure(figsize = (15, 15))
    plt.subplot(2,2,2)
    plt.imshow(px2, cmap=colors,origin='lower')
    
    plt.subplot(2,2,1)
    plt.imshow(py2, cmap=colors,origin='lower')

    plt.subplot(2,2,3)
    plt.imshow(pz2, cmap=colors,origin='upper')
    
    plt.show()
    
    return 

diagLen = np.sqrt(3)

#@njit(parallel=True)
def distanceFactors(ad,bd,cd):
    p1 = (diagLen-np.sqrt(ad*ad+bd*bd+cd*cd))
    p2 = (diagLen-np.sqrt((1-ad)*(1-ad)+bd*bd+cd*cd))
    p3 = (diagLen-np.sqrt((1-ad)*(1-ad)+(1-bd)*(1-bd)+cd*cd))
    p4 = (diagLen-np.sqrt(ad*ad+(1-bd)*(1-bd)+cd*cd))
    p5 = (diagLen-np.sqrt(ad*ad+bd*bd+(1-cd)*(1-cd)))
    p6 = (diagLen-np.sqrt((1-ad)*(1-ad)+bd*bd+(1-cd)*(1-cd)))
    p7 = (diagLen-np.sqrt((1-ad)*(1-ad)+(1-bd)*(1-bd)+(1-cd)*(1-cd)))
    p8 = (diagLen-np.sqrt(ad*ad+(1-bd)*(1-bd)+(1-cd)*(1-cd)))
    
    return np.array([p1,p2,p3,p4,p5,p6,p7,p8])/diagLen
    
#@njit(parallel=True)    
def within(sh, a, b,c):
    return (a>0 and a<sh[2] and b>0 and b<sh[1] and c>0 and c<sh[0])

#@njit(parallel=True)
def putValue(arr, c, b, a, value, maxVal = True):
    if(within(arr.shape, a,b,c)):
        if(maxVal):
            arr[c,b,a] = max(arr[c,b,a], value)
        else:
            arr[c,b,a] += value
    
    pass

#@njit(parallel=True)
def mark(arr, r,q,p, val=1, maxVal = True):
    sh = arr.shape
    
    a = int(p)
    b = int(q)
    c = int(r)
    
    ad = p-a
    bd = q-b
    cd = r-c
    
    dfs = distanceFactors(ad,bd,cd)
    
    putValue(arr, c,b,a, val * dfs[0], maxVal)
    putValue(arr, c,b, a+1, val * dfs[1], maxVal)
    putValue(arr, c, b+1,a+1, val * dfs[2], maxVal)
    putValue(arr, c,b+1,a, val * dfs[3], maxVal)
    putValue(arr, c+1,b,a, val * dfs[4], maxVal)
    putValue(arr, c+1,b,a+1, val * dfs[5], maxVal)
    putValue(arr, c+1,b+1,a+1, val * dfs[6], maxVal)
    putValue(arr, c+1,b+1,a, val * dfs[7], maxVal)
        
    pass



def norm(arr):
    minv = np.min(arr)
    maxv = np.max(arr)
    return (arr-minv)/(maxv-minv)


def computeProjections(arr):
    #f = np.sum
    f = np.max
    px = np.apply_over_axes(f, arr, [2])
    py = np.apply_over_axes(f, arr, [1]) 
    pz = np.apply_over_axes(f, arr, [0]) 

    px2 = np.zeros((px.shape[0], px.shape[1]))
    px2[:, :] = px[:,:, 0]

    py2 = np.zeros((py.shape[0], py.shape[2]))
    py2[:, :] = py[:,0,:]
    
    pz2 = np.zeros((pz.shape[1], pz.shape[2]))
    pz2[:, :] = pz[0, :,:]
    
    px2 = norm(px2)
    py2 = norm(py2)
    pz2 = norm(pz2)
    
    return px2, py2, pz2
    

def flipBlack(arr):
    maxV = np.max(arr) *2
    res = arr.copy()
    sel = np.sum(arr, axis=2)
    res[sel==0] = (maxV, maxV, maxV)
    return res

def showProjections(arrs, cols = None, invertBlack = False):
    sx = None
    sy = None
    sz = None
    
    count =0 
    
    for arr in arrs:
        px, py, pz = computeProjections(arr.astype(float))
        
        if(cols is None):
            color = np.random.random(3)
        else:
            color = cols[count]
        count+=1
        
        if(sx is None):
            sx = np.zeros(shape=(px.shape[0], px.shape[1], 3))
        if(sy is None):
            sy = np.zeros(shape=(py.shape[0], py.shape[1], 3))
        if(sz is None):
            sz = np.zeros(shape=(pz.shape[0], pz.shape[1], 3))
            
        sx[:, :, 0] = sx[:, :, 0] + color[0] * px
        sx[:, :, 1] = sx[:, :, 1] + color[1] * px
        sx[:, :, 2] = sx[:, :, 2] + color[2] * px
        
        sy[:, :, 0] = sy[:, :, 0] + color[0] * py
        sy[:, :, 1] = sy[:, :, 1] + color[1] * py
        sy[:, :, 2] = sy[:, :, 2] + color[2] * py

        sz[:, :, 0] = sz[:, :, 0] + color[0] * pz
        sz[:, :, 1] = sz[:, :, 1] + color[1] * pz
        sz[:, :, 2] = sz[:, :, 2] + color[2] * pz

        
    if(invertBlack):
        sx = flipBlack(sx)
        sy = flipBlack(sy)
        sz = flipBlack(sz)

    plt.figure(figsize = (15, 15))
    plt.subplot(2,2,2)
    plt.xlabel('y')
    plt.ylabel('z')

    plt.imshow(sx, origin='lower')
    
    plt.subplot(2,2,1)
    plt.xlabel('x')
    plt.ylabel('z')
    plt.imshow(sy, origin='lower')

    plt.subplot(2,2,3)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.imshow(sz, origin='upper')
    
    plt.show()
    
