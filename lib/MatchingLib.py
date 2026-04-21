import numpy as np
import matplotlib.pyplot as plt
#%matplotlib inline
#matplotlib inline

from sklearn.neighbors import NearestNeighbors
np.set_printoptions(formatter={'float': '{: 0.6f}'.format})

from numpy.linalg import *
from matplotlib.patches import *
from scipy.io import *
import sys
from processors import *
import numpy as np
import json
from rpc import *
from matplotlib import colors



from scipy import ndimage as ndi
from scipy import ndimage as ndi
from skimage.morphology import flood_fill
from skimage.morphology import skeletonize, binary_closing
from scipy import ndimage as ndi


from processors import *

import numba as nb
from numba import jit, njit
from numba import stencil

from numba import generated_jit, types

from numba.typed import Dict
import SimpleITK as sitk






def readMhd(filename):
    # read mhd/raw image
    itkimage = sitk.ReadImage(filename)
    scan = sitk.GetArrayFromImage(itkimage) #3D image
    spacing = itkimage.GetSpacing() #voxelsize
    origin = itkimage.GetOrigin() #world coordinates of origin
    transfmat = itkimage.GetDirection() #3D rotation matrix
    return scan,spacing,origin,transfmat    



def log(obj, name=''):
    if(isinstance(obj, dict)): 
        for k in obj.keys():
            log(obj[k], k)
    else:
        sep = ': '
        st = str(obj)
        if('\n' in st):
            sep = ':\n'
        print(str(name) + sep  + str(obj))
    

def createRandomTransform(numberOfDim, pertubution = 0.00001):
    result = np.zeros((numberOfDim+1, numberOfDim+1), dtype=np.float32)
    for i in range(0, numberOfDim+1):
        result[i, i] = 1.0
        
    for i in range(0, numberOfDim):
        for j in range(0, numberOfDim+1):
            result[i, j] += np.random.normal(loc=0.0, scale=pertubution)
    
    return result

def createRandomSet(minv=0, maxv = 1000, numberOfDim = 2, count = 1000):
    variables = []
    
    for i in range(0, numberOfDim):
        v = np.int32(np.round(np.random.uniform(minv, maxv, count)))
        variables.append(v)
    
    variables.append(np.ones(count))

    A=np.stack(variables, axis=1)
    return A


def computeRms(A, B):
    assert A.shape == B.shape
    sumOfSquaredDiff = np.sum((A - B)**2)
    return np.sqrt(sumOfSquaredDiff / A.shape[0])


def computeRigidTransform(A, B):
    """SVD-based rigid registration (Procrustes).
    A and B are (n, dim) point arrays (no homogeneous column).
    Returns R (dim, dim) rotation and t (dim,) translation such that B ~ A @ R + t.
    """
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    A_c = A - centroid_A
    B_c = B - centroid_B

    H = A_c.T @ B_c
    U, S, Vt = np.linalg.svd(H)

    d = np.linalg.det(Vt.T @ U.T)
    sign_matrix = np.eye(U.shape[1])
    sign_matrix[-1, -1] = np.sign(d)

    R = Vt.T @ sign_matrix @ U.T
    t = centroid_B - centroid_A @ R

    return R, t


def draw2DPoints(As, minv=0, maxv=1000):
    
    plt.figure(figsize=(8, 8))
    
    colors = ['r', 'g', 'b']
    c=0
    for A in As:
        plt.scatter(A[:, 0], A[:, 1], color = colors[c])
            
        c += 1
    plt.grid()
    plt.xlim((minv, maxv))
    plt.ylim((minv, maxv))
    plt.show()
        
    return     
    
def shuffleArr(B):
    arr = np.arange(B.shape[0])
    np.random.shuffle(arr)
    arr = arr.copy()
    Bp = B.copy()
    Bp[arr] = B.copy()
    
    return Bp, arr
    
def distance(a, b):
    return np.sqrt(np.sum((a-b)**2))
    
def nearestPairIndex(A, B):
    nn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree')
    nn.fit(B)
    distances, indices = nn.kneighbors(A)
    return distances.ravel(), indices.ravel().astype(np.int32)
    

def Match(A, Bp):
    distances, indices = nearestPairIndex(A, Bp)
    Bpp = Bp[indices]

    R, t = computeRigidTransform(A, Bpp)
    Ap = A @ R + t
    rms = computeRms(Ap, Bpp)

    return (indices, R, t, rms)

def IterativeClosestPoint(A, B, maxIterations=20, rmsTolerance = 10, noChangeTolerance=0.001):
    Ap = A.copy()
    R_total = np.eye(A.shape[1])
    t_total = np.zeros(A.shape[1])

    lastRms = None
    pairing = None
    for i in range(0, maxIterations):
        pairing, R, t, rms = Match(Ap, B)

        if(rms < rmsTolerance):
            R_total = R_total @ R
            t_total = t_total @ R + t
            Ap = A @ R_total + t_total
            lastRms = rms
            break

        if(lastRms is not None):
            if(abs(rms - lastRms) < noChangeTolerance or lastRms < rms):
                break

        R_total = R_total @ R
        t_total = t_total @ R + t
        Ap = A @ R_total + t_total
        lastRms = rms

    return pairing, R_total, t_total, lastRms

def AppendSet(A, other):
    result = np.zeros((A.shape[0] + other.shape[0], A.shape[1]))
    result[:A.shape[0], :] = A
    result[A.shape[0]:, :] = other
    
    #result = np.append(A, other)
    return result

def TestAffineTransform(org, current, threshold=0.001):
    diff = current - org
    
    res={}
    res['diff'] = diff
    res['highlight'] = diff>threshold
        
    return res

def TestPairing(orgOrder, newOrder):
    
    res={}
    sameCount = 0
    diffCount = 0
    
    for i in range(0, len(orgOrder)):
        if(orgOrder[i] == newOrder[i]):
            sameCount +=1
        else:
            diffCount +=1
            
    extraCount = len(newOrder) - len(orgOrder)
    
    res['sameCount'] = sameCount
    res['diffCount'] = diffCount
    res['extraCount'] = extraCount
            
    return res


def makeGridPts(arr, c,d, gridLineCount=3):
    dim = arr.shape[1]-1
    
    axisPoints = []
    
    
    for i in range(0, dim):
        minv = np.min(arr[:, i])
        maxv = np.max(arr[:, i])
        oneAxisPoints = np.linspace(minv, maxv, gridLineCount)
        #print((minv, maxv, gridLineCount))#, oneAxisPoints)
        axisPoints.append(oneAxisPoints)
        
    
    coords = axisPoints#np.array(axisPoints)
    #print(coords)
    g = np.meshgrid(*coords)
    #print(g)

    k =[]
    for kg in g:
        k.append(np.ravel(kg))
    
    result = np.vstack(k).T
    #result = np.vstack(map(np.ravel, g)).T
    if(c is not None and d is not None):
        r2 = np.ones((result.shape[0], dim+1))
        r2[:, 0:dim] = result[:, 0:dim]
        result = r2
        K = ctps_gen_K(result, arr)
        result = result @ d + K @ c 
    
    #print(result.shape)
    if(dim==2):
        a = result[:,0].reshape(gridLineCount, gridLineCount)
        b = result[:,1].reshape(gridLineCount, gridLineCount)
        return [a, b]
    elif(dim==3):
        a = result[:,0].reshape(gridLineCount, gridLineCount, gridLineCount)
        b = result[:,1].reshape(gridLineCount, gridLineCount, gridLineCount)
        c = result[:,2].reshape(gridLineCount, gridLineCount, gridLineCount)
        return [a, b, c]
    
    #print(a)
    #print(b)
    
    return [a, b]


def drawGrids(plt, gps, label='', color='g'):
    
    
    dim = len(gps)
    if(dim ==2):
        rows, cols = gps[0].shape
        for i in range(0, rows-1):
            for j in range(0, cols-1):
                path = [[gps[0][i,j], gps[1][i,j]],
                        [gps[0][i+1,j], gps[1][i+1,j]],
                        [gps[0][i+1,j+1], gps[1][i+1,j+1]],
                        [gps[0][i,j+1], gps[1][i,j+1]]]
                plt.gca().add_patch(Polygon(path, color=color, fill=False, closed=True, alpha=0.5))
    elif(dim==3):
        layers, rows, cols = gps[0].shape
        for i in range(0, layers-1):
            for j in range(0, rows-1):
                for k in range(0, cols-1):
                    path = np.array([[gps[0][i,j,k], gps[1][i,j,k], gps[2][i,j,k]],
                                     [gps[0][i,j,k+1], gps[1][i,j,k+1], gps[2][i,j,k+1]],
                                     [gps[0][i,j+1,k+1], gps[1][i,j+1,k+1], gps[2][i,j+1,k+1]],
                                     [gps[0][i,j+1,k], gps[1][i,j+1,k], gps[2][i,j+1,k]],
                                     
                                     [gps[0][i,j,k], gps[1][i,j,k], gps[2][i,j,k]],
                                     
                                     [gps[0][i+1,j,k], gps[1][i+1,j,k], gps[2][i+1,j,k]],
                                     [gps[0][i+1,j,k+1], gps[1][i+1,j,k+1], gps[2][i+1,j,k+1]],
                                     [gps[0][i+1,j+1,k+1], gps[1][i+1,j+1,k+1], gps[2][i+1,j+1,k+1]],
                                     [gps[0][i+1,j+1,k], gps[1][i+1,j+1,k], gps[2][i+1,j+1,k]],
                                     [gps[0][i+1,j,k], gps[1][i+1,j,k], gps[2][i+1,j,k]]])
                            
                    command={}
                    command['polygon'] = path
                    command['color'] = colors.to_rgba(color)#[1,0,0,1]
                    command['objectName'] = label
                    server.AddObjectCommand(PackCommand(command))

                    #plt.gca().add_patch(Polygon(path, color=color, fill=False, closed=True, alpha=0.5))
        
    return





#q1, q2, r1, zero
def desc(a, name = ''):
    
    #print(name + ' :' + str(a.shape))
    pass

def rectQr(A):
    n, m = A.shape
    q, r = np.linalg.qr(A, 'complete')
    q1 = q[:,:m]
    q2 = q[:,m:]
    r = r[:m, :m]
    zero = r[m:, m:]

    return q1, q2, r, zero


def ctps_gen(x, y, lamda1, lamda2):
    K = ctps_gen_K(x, x)
    q1, q2, r, zero = rectQr(x)
    desc(x, 'x')
    desc(y, 'y')
    desc(q1, 'q1')
    desc(q2, 'q2')
    desc(r, 'r')
    #c, d = ctps_gen_cd(lamda1, q1, q2, r, K, y)
    c, d = ctps_gen_cd_regularized(lamda1, lamda2, q1, q2, r, K, y)
    return c, d


def ctps_gen_cd(lamda1, q1, q2, R, K, y):
    n, M = y.shape
    
    g1 = q2.T @ K @ q2
    g2 = lamda1 * np.eye(n-M)
    
    gamma = inv(g1 + g2) @ q2.T @ y
    c = q2 @ gamma
    
    
    d = inv(R) @ q1.T @ (y- K@q2@gamma)
    
    return c, d    

               
def ctps_gen_cd_regularized (lamda1,lamda2,q1,q2,R,K,y):
    n,M = y.shape
    dim = M - 1

    gamma =  inv (q2.T@K@q2 + lamda1*np.eye(n-M)) @ q2.T @ y
    c     = q2@gamma

    A1 = inv(R.T@R + lamda2 * np.eye(R.shape[0]))
    A2 = ( R.T@q1.T@(y-K@q2@gamma) - R.T@R)
    A = A1 @ A2
    d = A + np.eye(dim+1)
    
    return c, d

#@jit(nopython=True)
def ctps_gen_K(x, z):
    n, M = x.shape
    m, M = z.shape
    
    dim = M-1
    
    K = np.zeros((n,m))
    
    for i in range(0, M):
        t1 = np.outer(x[:, i], np.ones((1, m)))
        t2 = np.outer(np.ones((n, 1)), z[:, i].T)
        #print(t1.shape)
        #print(t2.shape)
        tmp = t1 - t2
        tmp = np.square(tmp)
        K = K + tmp
        
    if(dim==2):
        mask = K < 1e-10
        K = 0.5 * K * np.log(K + mask) * (K>1e-10)
    else:
        K = - np.sqrt(K)
        
    return K

def ctps_wrap_pts(x, c, d):
    K = ctps_gen_K(x, x)
    vx = x @ d + K @ c 
    
    return vx

#@jit(nopython=True)
def cMix_normalize(M):
    n,m = M.shape
    threshold = 0.05
    maxNormIteration = 25
    
    for i in range(0, maxNormIteration):
        stillNormalizing = False
        for a in range(0, n):
            s = np.sum(M[a,:])
            if(abs(s-1)>threshold):
                stillNormalizing = True
                M[a,:] /=s
                
        for i in range(0, m):
            s = np.sum(M[:,i])
            if(abs(s-1)>threshold):
                stillNormalizing = True
                M[:, i] /=s
        
        #err = ((sx-1)'*(sx-1) + (sy-1)*(sy-1)')/(length(sx)+length(sy))
        #if err < (norm_threshold .* norm_threshold) break, end

        if(not stillNormalizing):
            break

    count=0
    for a in range(0, n):
        s = np.sum(M[a,:])
        if(abs(s-1)>threshold):
            count+=1
                
    for i in range(0, m):
        s = np.sum(M[:,i])
        if(abs(s-1)>threshold):
            count+=1
            
    if(count>0):
        print('unresolved' + str((count,(m+n))))
    return M    


def cMix_calc_m_dep(x, z, T, T0):
    n, M = x.shape
    m, M = z.shape
    
    dim = M-1
    
    K = np.zeros((n,m))
    
    for i in range(0, M):
        t1 = np.outer(x[:, i], np.ones((1, m)))
        t2 = np.outer(np.ones((n, 1)), z[:, i].T)
        #print(t1.shape)
        #print(t2.shape)
        tmp = t1 - t2
        tmp = np.square(tmp)
        K = K + tmp
    
    #m_tmp = (1/np.sqrt(T)) * np.exp(-K/T)
    m_tmp = np.exp(-K/T)
    #m_tmp += np.random.uniform(0, (0.001/n), size=(n, m))
    
    #K2 = np.ones((n+1,m+1))
    #K2 = (1/np.sqrt(T0)) * np.exp(-K2)
    #K2 = np.exp(-K2)
    
    #K2[:n, :m] = m_tmp[:n, :m]
    
    M = cMix_normalize(m_tmp)
    #K = np.zeros((n,m))
    #K[:n, :m] = M[:n, :m]
    return M

#@jit(nopython=True)
def l2normSq(v):
    #return np.sqrt(np.sum(np.square(v)))
    return np.sum(np.square(v))
    
#@jit(nopython=True)
def cMix_calc_m(x, z, T, T0):
    n, M = x.shape
    m, M = z.shape
    
    dim = M-1
    
    K = np.zeros((n,m))
    
    '''
    for i in range(0, M):
        t1 = np.outer(x[:, i], np.ones((1, m)))
        t2 = np.outer(np.ones((n, 1)), z[:, i].T)
        #print(t1.shape)
        #print(t2.shape)
        tmp = t1 - t2
        tmp = np.square(tmp)
        K = K + tmp
    '''
    
    for i in range(0, n):
        for j in range(0, m):
            K[i, j] = l2normSq(x[i] - z[j])
            
    
            
    maxv = np.max(K)
    minv = np.min(K)
    
    #m_tmp = K.copy()

    TScale = 1
    tp= maxv * T 
    
    m_tmp = (1/np.sqrt(T0)) * np.exp(-K/tp)
    #m_tmp = np.exp(-K/(maxv*T))
    #m_tmp += np.random.normal(size=(n, m)) * (1/n) * 0.001
    
    #K2 = np.ones((n+1,m+1))
    #K2 = (1/np.sqrt(T0)) * np.exp(-K2)
    #K2 = np.exp(-K2)
    
    #K2[:n, :m] = m_tmp[:n, :m]
    
    for i in range(0, n):
        s = np.sum(m_tmp[i, :])
        if(abs(s)>0.000001):
            m_tmp[i, :] /= s

        
    for i in range(0, m):
        s = np.sum(m_tmp[:, i])
        if(abs(s)>0.000001):
            m_tmp[:, i] /= s

    
    return m_tmp

def energy(v):
    sm =0
    for i in range(0, v.shape[1]):
        sm+=np.sum(v[:,i]**2)
    return np.sqrt(sm)


def calResidual(a, b):
    df = a-b
    return energy(df)


def tpsMatchImpl(x, y, T_init=0.5, T_finalfac=500, anneal_rate=0.93, lamda1_init = 1.0, lamda2_init = 0.01, 
             disp=0, dispGrid = False, correspond=False, perT_maxit = 1):
    
    result = {}
    xmax = x.shape[0]
    ymax = y.shape[0]
    dim = x.shape[1]-1
    
    m              = np.eye(ymax)
    T0             = np.max(x[:,1])**2

    c_tps = np.zeros ((xmax,dim+1))
    d_tps = np.eye(dim+1, dim+1) 

    T       = T_init
    T_final = T_init / T_finalfac
    
    

    vx = x.copy()
    y1 = y.copy()

    it_total = 1
    flag_stop = False
    logging = False
    first = True
    err=[]
    
    bendingEnergy =[]
    lamb1s = []
    lamb2s = []
    
    bestErr = None
    bestCd = None
    while (not flag_stop):
        for i in range(0, perT_maxit):     # repeat at each termperature.
            if(correspond):
                m = cMix_calc_m (y1, vx, T, T_init)
            
            vy = m @ y1
            
            lamda1 = lamda1_init* x.shape[0]*(T)
            lamda2 = lamda2_init* x.shape[0]*(T_init - T)
            
            lamb1s.append(lamda1)
            lamb2s.append(lamda2)

            c_tps, d_tps = ctps_gen(x, vy, lamda1, lamda2)

            vx = ctps_wrap_pts (x, c_tps, d_tps)
            
            bendingEnergy.append(energy(c_tps))
            
            currErr = calResidual( y, vx)
            err.append(currErr)
            
            if(bestErr is None):
                bestErr = currErr
                bestCd = (c_tps, d_tps)
            else:
                 if(currErr < bestErr):
                    bestErr = currErr
                    bestCd = (c_tps, d_tps)

        T = T * anneal_rate
        first = False

        if (T < T_final):
            flag_stop = True

        it_total = it_total + 1
        
    
    c_tps, d_tps = bestCd
    vx = ctps_wrap_pts (x, c_tps, d_tps)
    
    result['vx'] = vx
    result['m'] = m
    result['c'] = c_tps
    result['d'] = d_tps
    result['error'] = err
    result['bendingEnergy'] = bendingEnergy
    result['lambda1s'] = lamb1s
    result['lambda2s'] = lamb2s
    

    return result





def tpsMatch(x, y, T_init=0.5, T_finalfac=500, anneal_rate=0.93, lamda1_init = 1.0, lamda2_init = 0.01, 
             disp=0, dispGrid = False, correspond=False):
    
    
    plt.figure(figsize=(10, 10))
    plt.scatter(x[:, 0], x[:,1], label='patient1')
    plt.scatter(y[:, 0]+disp, y[:,1], label='patient2')
    
    plt.xlabel('x (pixels)')
    plt.ylabel('y (pixels)')
    
    plt.legend()
    plt.show()

    
    result = tpsMatchImpl(x, y, T_init, T_finalfac, anneal_rate, lamda1_init , lamda2_init, disp, dispGrid , correspond)
    
    plt.imshow(result['m'])
    plt.show()
    
    
    vx = ctps_wrap_pts (x, result['c'], result['d'])
    
    plt.figure(figsize=(10, 10))
    plt.scatter(x[:, 0], x[:,1], label='parient1')
    plt.scatter(y[:, 0]+disp, y[:,1], label='patient2')
    plt.scatter(vx[:, 0]-disp, vx[:,1], label='patient1-transformed')
    
    
    if(dispGrid):
        gridPoints = makeGridPts(x, c=None, d=None, gridLineCount=10)
        drawGrids(plt, gridPoints, label='o', color='b')
        
        gridPoints = makeGridPts(x,result['c'], result['d'], gridLineCount=10)
        drawGrids(plt, gridPoints, label='m', color='g')
        
        plt.quiver(vx[:, 0], vx[:, 1], -result['c'][:, 0], -result['c'][:, 1])
    
    plt.xlabel('x (pixels)')
    plt.ylabel('y (pixels)')

    plt.legend()
    plt.show()
    
    plt.title('error')
    plt.plot(result['error'])
    plt.ylabel('rms error')
    plt.xlabel('iterations')
    
    plt.show()
    
    
    plt.title('bendingEnergy')
    plt.plot(result['bendingEnergy'])
    plt.ylabel('squareSum of bending vectors')
    plt.xlabel('iterations')
    plt.show()

    plt.title('lambda1s')
    plt.plot(result['lambda1s'])
    plt.xlabel('iterations')    
    plt.show()
    
    plt.title('lambda2s')
    plt.plot(result['lambda2s'])
    plt.xlabel('iterations')
    plt.show()

    
    
    return result



def leastSquares(A, B):
    #pairing, R, rms = computeTransform(B, A)
    R, res, rank, s = np.linalg.lstsq(A, B, rcond=None)
    
    return R, res, rank, s



'''
Example

t = '4'
fl = basePath + '/Study2024/Documents/Study/TPS-RPM/demodata_ex'+t +'.mat'
dt = loadmat(fl)
#print(dt)
t='1'
#print(dt['y1'])
a = 'x1'
b = 'y2a'
print(dt[a].shape)
x = np.ones((dt[a].shape[0], 3))
x[:, 0:2] = dt[a][:, 0:2]

#print(x)

y = np.ones((dt[b].shape[0], 3))
y[:, 0:2] = dt[b][:, 0:2]


#c, d = tpsMatch(x, y, anneal_rate=0.97, lamda1_init=1.0, lamda2_init=0.01, T_finalfac=500, dispGrid=True, correspond=False)
result = tpsMatch(x, y, anneal_rate=0.98, lamda1_init=1.0, lamda2_init=0.01, T_finalfac=5000, dispGrid=True, correspond=False)
#c, d = tpsMatch(x, y, T_init=1.0, T_finalfac=5000, lamda1_init=2000.0, lamda2_init=1.01, dispGrid=True, correspond=True)



d=d.T
log(d, 'd')
log(c, 'c')




'''
