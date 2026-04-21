import numpy as np
import matplotlib.pyplot as plt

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
    
    #return [a, b]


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
    c, d = ctps_gen_cd_regularized(lamda1, lamda2, q1, q2, r, K, y)
    return c, d

def ctps_gen_cd(lamda1, q1, q2, R, K, y):
    n, M = y.shape
    
    g1 = q2.T @ K @ q2
    g2 = lamda1 @ np.eye(n-M, n-M)
    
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


def ctps_wrap_pts2(x, y, c, d):
    K = ctps_gen_K(x, y)
    vx = x @ d + K @ c 
    return vx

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

def l2norm(v):
    return np.sqrt(np.sum(np.square(v)))
    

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
            K[i, j] = l2norm(x[i] - z[j])
            
    K = K**2
            
    maxv = np.max(K)
    minv = np.min(K)
    
    #m_tmp = K.copy()

    TScale = 1000 
    tp= TScale * T
    
    m_tmp = (1/np.sqrt(tp)) * np.exp(-K/tp)
    #m_tmp = np.exp(-K/(maxv*T))
    m_tmp += np.random.normal(size=(n, m)) * (1/n) * 0.001
    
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



def tpsMatch(x, y, T_init=0.5, T_finalfac=500, anneal_rate=0.93, lamda1_init = 1.0, lamda2_init = 0.01, 
             disp=0, dispGrid = False, correspond=False):
    
    plt.figure(figsize=(10, 10))
    plt.scatter(x[:, 0], x[:,1], label='x')
    plt.scatter(y[:, 0]+disp, y[:,1], label='y')
    
    plt.legend()
    plt.show()

    xmax = x.shape[0]
    ymax = y.shape[0]
    
    dim = x.shape[1]-1
    
    # init m:
    m              = np.ones((xmax, ymax)) / (xmax * ymax) 

    T0             = np.max(x[:,1])**2
    #moutlier       = 1/sqrt(T0)*exp(-1)       # /xmax *0.001
    # moutlier       = 1/xmax*0.01
    #m_outliers_row = ones (1,ymax) * moutlier 
    #m_outliers_col = ones (xmax,1) * moutlier 

    # init transformation parameters:
    #theta = 0 t = zeros (2,1) s = 1

    c_tps = np.zeros ((xmax,dim+1))
    d_tps = np.eye(dim+1, dim+1) 

    #w     = zeros (xmax+dim+1, dim)

    # -------------------------------------------------------------------
    # Annealing procedure:
    # -------------------------------------------------------------------
    T       = T_init
    T_final = T_init / T_finalfac
    
    perT_maxit = 15
    

    vx = x.copy()
    y1 = y.copy()

    it_total = 1
    flag_stop = False
    logging = False
    first = True
    while (not flag_stop):
        for i in range(0, perT_maxit):     # repeat at each termperature.
            # Given vx, y, Update m:
            #if debug_flag disp ('calc m ...') end
            y1 = y.copy()
            
            if(correspond):
                m = cMix_calc_m (vx, y1, T, T0)
            
                if(logging):
                    plt.imshow(m)
                    plt.show()
                    log(m, 'm')

            # Given m, update transformation:
            #vy = m @ y# ./ ( (sum(m'))' * ones(1,dim))
            #vy = m[:-1,:-1] @ y #/ ( np.outer((np.sum(m.T, axis=0)).T , np.ones((1,dim+1))))
            
                vy = m @ y1 #/ ( np.outer((np.sum(m.T, axis=0)).T , np.ones((1,dim+1))))
            else:
                vy = y1
            #vy = y
            if(logging):
                log(y, 'y')
                log(vy, 'vy')
                flag_stop = True
                break
            
            #vx = m @ x

            lamda1 = lamda1_init* x.shape[0]*T 
            lamda2 = lamda2_init* x.shape[0]*T
            #lamda1 = lamda1_init
            #lamda2 = lamda2_init

            #if debug_flag disp ('calc c,d ...') end
            c_tps, d_tps = ctps_gen(x, vy, lamda1, lamda2)

            # w(1:length(z),:) = w(1:length(z),:)*0
            # d_tps = d_tps * 0 + eye(dim+1,dim+1) 
            # c_tps = c_tps *0

            #if debug_flag disp ('calc new x ...') end
            vx = ctps_wrap_pts (x, c_tps, d_tps.T)
            
            #rmsErr = computeRms(vx, vy)
            #log(rmsErr, 'rmsErr')

        T = T * anneal_rate
        first = False

          # Determine if it's time to stop:
          # -------------------------------
          #  when T <= cluster variance, stop.

        if (T < T_final):
            flag_stop = True

        #log(T, 'T')
        #log(lamda1, 'lamda1')
        #log(lamda2, 'lamda2')



        # Display:
        # -------- 
        it_total = it_total + 1
        #if (disp_flag == 1) | (flag_stop == 1) | (disp_flag ==2 & mod(it_total,10)==0) (it_total == 1)
        #figure(1)  clf
        #cMIX_plot_simple (2, x, y, z, vx, m, 1/xmax, T, trans_type, c_tps, d_tps, w, sigma, m_method)  
        #pause(0.5)
        #end # end of annealing.
    vx = ctps_wrap_pts (x, c_tps, d_tps)
    
    plt.imshow(m)
    plt.show()
    
    plt.figure(figsize=(10, 10))
    plt.scatter(x[:, 0], x[:,1], label='x')
    plt.scatter(y[:, 0]+disp, y[:,1], label='y')
    plt.scatter(vx[:, 0]-disp, vx[:,1], label='vx')
    
    
    if(dispGrid):
        gridPoints = makeGridPts(x, c=None, d=None, gridLineCount=10)
        drawGrids(plt, gridPoints, label='o', color='b')
        
        gridPoints = makeGridPts(x, c_tps, d_tps, gridLineCount=10)
        drawGrids(plt, gridPoints, label='m', color='g')
    
    plt.legend()
    plt.show()
    
    
    
    return c_tps, d_tps



def leastSquares(A, B):
    #pairing, R, rms = computeTransform(B, A)
    R, res, rank, s = np.linalg.lstsq(A, B, rcond=None)
    
    return R, res, rank, s
