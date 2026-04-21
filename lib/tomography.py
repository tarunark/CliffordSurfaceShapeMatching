import numpy as np
import matplotlib.pyplot as plt
#%matplotlib inline

from sklearn.neighbors import NearestNeighbors
np.set_printoptions(formatter={'float': '{: 0.6f}'.format})

from numpy.linalg import *
from matplotlib.patches import *
from scipy.io import *

import imageio as iio
 
    
from scipy import ndimage as ndi
from scipy.interpolate import interpn
from scipy import fft as fft
from scipy.signal import windows as windows


from scipy.special import gamma, factorial


from skimage.data import shepp_logan_phantom
from skimage.transform import radon, rescale
from skimage.transform import iradon


    
def smooth(img, σ=1.0):
    
    smoothImage = ndi.gaussian_filter(img, σ)
    return smoothImage
    