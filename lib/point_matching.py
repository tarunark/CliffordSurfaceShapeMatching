import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors


def log(obj, name=''):
    if isinstance(obj, dict):
        for k in obj.keys():
            log(obj[k], k)
    else:
        sep = ': '
        st = str(obj)
        if '\n' in st:
            sep = ':\n'
        print(str(name) + sep + str(obj))


def createRandomTransform(numberOfDim, pertubution=0.00001):
    result = np.zeros((numberOfDim + 1, numberOfDim + 1), dtype=np.float32)
    for i in range(0, numberOfDim + 1):
        result[i, i] = 1.0

    for i in range(0, numberOfDim):
        for j in range(0, numberOfDim + 1):
            result[i, j] += np.random.normal(loc=0.0, scale=pertubution)

    return result


def createRandomSet(minv=0, maxv=1000, numberOfDim=2, count=1000):
    variables = []

    for i in range(0, numberOfDim):
        v = np.int32(np.round(np.random.uniform(minv, maxv, count)))
        variables.append(v)

    variables.append(np.ones(count))

    A = np.stack(variables, axis=1)
    return A


def computeRms(A, B):
    assert A.shape == B.shape
    sumOfSquaredDiff = np.sum((A - B) ** 2)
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
    c = 0
    for A in As:
        plt.scatter(A[:, 0], A[:, 1], color=colors[c])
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
    return np.sqrt(np.sum((a - b) ** 2))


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


def IterativeClosestPoint(A, B, maxIterations=20, rmsTolerance=10, noChangeTolerance=0.001):
    Ap = A.copy()
    R_total = np.eye(A.shape[1])
    t_total = np.zeros(A.shape[1])

    lastRms = None
    pairing = None
    for i in range(0, maxIterations):
        pairing, R, t, rms = Match(Ap, B)

        if rms < rmsTolerance:
            R_total = R_total @ R
            t_total = t_total @ R + t
            Ap = A @ R_total + t_total
            lastRms = rms
            break

        if lastRms is not None:
            if abs(rms - lastRms) < noChangeTolerance or lastRms < rms:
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
    return result


def TestAffineTransform(org, current, threshold=0.001):
    diff = current - org

    res = {}
    res['diff'] = diff
    res['highlight'] = diff > threshold

    return res


def TestPairing(orgOrder, newOrder):
    res = {}
    sameCount = 0
    diffCount = 0

    for i in range(0, len(orgOrder)):
        if orgOrder[i] == newOrder[i]:
            sameCount += 1
        else:
            diffCount += 1

    extraCount = len(newOrder) - len(orgOrder)

    res['sameCount'] = sameCount
    res['diffCount'] = diffCount
    res['extraCount'] = extraCount

    return res


def leastSquares(A, B):
    R, res, rank, s = np.linalg.lstsq(A, B, rcond=None)
    return R, res, rank, s
