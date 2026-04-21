import numpy as np
from numpy import e, pi

from clifford.g3c import *


# --- CGA Transformation Rotors ---

def R_euler(phi, theta, psi):
    Rphi = e ** (-phi / 2. * e12)
    Rtheta = e ** (-theta / 2. * e23)
    Rpsi = e ** (-psi / 2. * e13)
    return Rphi * Rtheta * Rpsi


def R_ijk(i, k, j):
    rjk = np.sqrt(j * j + k * k)
    a_rjk_i = np.arctan2(rjk, i)
    a_j_k = np.arctan2(j, k)
    R1 = e ** (-a_rjk_i / 2. * e12)
    R2 = e ** (-a_j_k / 2. * e23)
    return R2 * R1


def dialation(scale):
    g = -np.log(scale)
    return e ** (g * 0.5 * E0)


def translation(t):
    return e ** (-t * einf * 0.5)


# --- CGA Point Operations ---

def applyVersor(V, point):
    A = point[0] * e1 + point[1] * e2 + point[2] * e3
    A = up(A)
    B = V * A * ~V
    B = down(B)
    p, q, r = B.value[1], B.value[2], B.value[3]
    return (p, q, r)


def getV(desiredShift, desiredNormal, desiredScale):
    R = R_ijk(*desiredNormal)
    S = dialation(desiredScale)
    A = desiredShift[0] * e1 + desiredShift[1] * e2 + desiredShift[2] * e3
    T = translation(A)
    V = T * R * S
    return V


def getCircle(basis, desiredShift, desiredNormal, desiredScale):
    res = []
    V = getV(desiredShift, desiredNormal, desiredScale)
    for p in basis:
        p2 = applyVersor(V, p)
        res.append(p2)
    return res


# --- 3D Structure Generation ---

def markPolygon(arr, poly, mark_func):
    poly2 = poly.copy()
    poly2.append(poly[0])
    for i in range(0, len(poly2) - 1):
        p1 = poly2[i]
        p2 = poly2[i + 1]
        mark_func(arr, p1[0], p1[1], p1[2])
        mark_func(arr, p2[0], p2[1], p2[2])

        d = np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)
        si = (p1[0] - p2[0]) / d
        sj = (p1[1] - p2[1]) / d
        sk = (p1[2] - p2[2]) / d

        for j in range(0, int(round(d))):
            ci = int(round(p1[0] + j * si))
            cj = int(round(p1[1] + j * sj))
            ck = int(round(p1[2] + j * sk))
            mark_func(arr, ci, cj, ck)

    return


def _import_PackCommand():
    try:
        from rpc import PackCommand
    except ImportError:
        from lib.Display3D.rpc import PackCommand
    return PackCommand


def drawCylinder(basis, start, desiredNormal, desiredScale, length, server, arr=None, mark_func=None):
    PackCommand = _import_PackCommand()

    for i in range(0, length):
        tz = start[0] + desiredNormal[0] * i
        ty = start[1] + desiredNormal[1] * i
        tx = start[2] + desiredNormal[2] * i

        circle = getCircle(basis, (tz, ty, tx), desiredNormal, desiredScale)

        command = {}
        command['polygon'] = np.array(circle)
        command['color'] = [0, 0, 1, 1]
        command['objectName'] = 'cylinder'
        server.AddObjectCommand(PackCommand(command))

        if arr is not None and mark_func is not None:
            markPolygon(arr, circle, mark_func)

    return tz, ty, tx


def nextRand(sz):
    return sz * (np.random.random() * 2.0 - 1.0)


def MakePipeTree(numberOfPipes, basis, server, arr=None, mark_func=None):
    PackCommand = _import_PackCommand()

    cz, cy, cx = 0, 250, 250
    i, j, k = 1, 0, 0
    l = 100
    scale = 1 / 20

    nodeList = []
    nodeList.append((cz, cy, cx, i, j, k, l, scale))
    count = 0
    while len(nodeList) > 0 and count < numberOfPipes:
        cz, cy, cx, i, j, k, l, d = nodeList[0]
        del (nodeList[0])

        numberOfBranches = np.random.randint(2, 3)
        for i in range(numberOfBranches):
            ai = i + nextRand(0.15)
            aj = j + nextRand(0.35)
            ak = k + nextRand(0.35)

            al = l * (1 - nextRand(0.15))
            ad = d * (1 - nextRand(0.15))

            tz, ty, tx = drawCylinder(basis, (cz, cy, cx), (ai, aj, ak), ad, int(round(al)), server, arr, mark_func)

            count = count + 1
            if count >= numberOfPipes:
                break
            nodeList.append((tz, ty, tx, ai, aj, ak, al, ad))

    return


# --- Display3D Helpers ---

def labelFrame(server):
    PackCommand = _import_PackCommand()

    command = {}
    axLableDist = 200
    command['text'] = [('-x', 0, 0, -axLableDist), ('x', 0, 0, axLableDist),
                       ('-y', 0, -axLableDist, 0), ('y', 0, axLableDist, 0),
                       ('-z', -axLableDist / 2, 0, 0), ('z', axLableDist / 2, 0, 0)]
    command['color'] = [0.5, 0.5, 0.5, 1]
    command['objectName'] = 'x'
    server.AddObjectCommand(PackCommand(command))


# --- CGA Fitting ---

def cgaPoint(x, y, z):
    x2 = x * x + y * y + z * z
    print(x2)
    v = x * e1 + y * e2 + z * e3 + 0.5 * x2 * einf + eo
    return v


def leastSquareToPoints(ps):
    B = np.zeros(shape=(5, 5))
    cgaPs = []
    for p in ps:
        cp = cgaPoint(*p)
        print(cp.value[1:6])
        cgaPs.append(cp)
        cgaPs.append(cp)
        s = cp.value[1:6].copy()
        pi2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2]
        s[3] = -1
        s[4] = -0.5 * pi2
        B += np.outer(s, s)

    eig = np.linalg.eig(B)
    minEigIndex = np.argmin(eig[0])
    solution = eig[1][:, minEigIndex]

    return cgaPs, solution


# --- CGA Transform Estimation ---

def _rotation_matrix_to_rotor(R_mat):
    """Convert a 3x3 rotation matrix to a CGA rotor.

    Uses axis-angle extraction: R = cos(θ/2) - sin(θ/2) * B
    where B is the bivector dual to the rotation axis.
    """
    cos_theta = np.clip((np.trace(R_mat) - 1) / 2, -1, 1)
    theta = np.arccos(cos_theta)

    if theta < 1e-10:
        # Identity rotation
        return 1.0 + 0.0 * e12

    if abs(theta - np.pi) < 1e-6:
        # 180-degree rotation: extract axis from eigenvector with eigenvalue 1
        eigvals, eigvecs = np.linalg.eig(R_mat)
        idx = np.argmin(np.abs(eigvals - 1))
        axis = eigvecs[:, idx].real
        axis = axis / np.linalg.norm(axis)
    else:
        # Extract axis from antisymmetric part of R
        axis = np.array([
            R_mat[2, 1] - R_mat[1, 2],
            R_mat[0, 2] - R_mat[2, 0],
            R_mat[1, 0] - R_mat[0, 1]
        ])
        axis = axis / (2 * np.sin(theta))

    # Bivector for rotation plane (Hodge dual of axis in 3D)
    B = axis[0] * e23 - axis[1] * e13 + axis[2] * e12

    # Rotor: exp(-θ/2 * B)
    rotor = np.cos(theta / 2) - np.sin(theta / 2) * B
    return rotor


def computeTransformVersor(source_pts, target_pts):
    """Compute the CGA versor V that maps source points to target points.

    Given N >= 3 corresponding 3D point pairs, finds the optimal
    versor V = T_tgt * R * S * T_src^{-1} that encodes the combined
    translation, rotation, and uniform scaling such that:

        V * up(source_i) * ~V  ≈  up(target_i)

    The method:
      1. Centres both point sets at the origin.
      2. Computes the uniform scale ratio (RMS distances).
      3. Finds the optimal rotation via SVD (Procrustes).
      4. Converts the rotation matrix to a CGA rotor.
      5. Composes Translation * Rotation * Dilation * Translation^{-1}.

    Parameters
    ----------
    source_pts : array-like, shape (N, 3)
        Source triangle / point set in 3D (N >= 3).
    target_pts : array-like, shape (N, 3)
        Corresponding target points after transformation.

    Returns
    -------
    V : CGA multivector
        The composed versor.  Apply with  V * up(X) * ~V.
    components : dict
        Individual versors and scalar diagnostics:
        'T_src'            – translator that centres the source
        'S'                – dilator (uniform scale)
        'R'                – rotor (rotation)
        'T_tgt'            – translator to target centroid
        'scale'            – float, uniform scale factor
        'rotation_angle_deg' – float, rotation angle in degrees
        'rotation_axis'    – (3,) array, unit rotation axis
        'src_centroid'     – (3,) array
        'tgt_centroid'     – (3,) array
        'rms_error'        – float, RMS residual after applying V
    """
    source_pts = np.asarray(source_pts, dtype=float)
    target_pts = np.asarray(target_pts, dtype=float)

    if source_pts.shape != target_pts.shape or source_pts.shape[0] < 3:
        raise ValueError("Need >= 3 corresponding point pairs of shape (N, 3)")

    # ------ centroids ------
    src_c = np.mean(source_pts, axis=0)
    tgt_c = np.mean(target_pts, axis=0)

    src_centered = source_pts - src_c
    tgt_centered = target_pts - tgt_c

    # ------ uniform scale (RMS distance from centroid) ------
    src_rms = np.sqrt(np.mean(np.sum(src_centered ** 2, axis=1)))
    tgt_rms = np.sqrt(np.mean(np.sum(tgt_centered ** 2, axis=1)))

    if src_rms < 1e-10:
        raise ValueError("Source points are degenerate (all coincide)")

    scale_factor = tgt_rms / src_rms

    # ------ optimal rotation (Procrustes via SVD) ------
    src_norm = src_centered / src_rms
    tgt_norm = tgt_centered / tgt_rms

    H = src_norm.T @ tgt_norm
    U, _, Vt = np.linalg.svd(H)

    # ensure proper rotation (det = +1), not a reflection
    d = np.linalg.det(Vt.T @ U.T)
    R_matrix = Vt.T @ np.diag([1, 1, d]) @ U.T

    # ------ build CGA versors ------
    R_rotor = _rotation_matrix_to_rotor(R_matrix)
    S_versor = dialation(scale_factor)

    src_vec = src_c[0] * e1 + src_c[1] * e2 + src_c[2] * e3
    tgt_vec = tgt_c[0] * e1 + tgt_c[1] * e2 + tgt_c[2] * e3

    T_neg_src = translation(-src_vec)
    T_tgt = translation(tgt_vec)

    # compose: centre → scale → rotate → translate to target
    V = T_tgt * R_rotor * S_versor * T_neg_src

    # ------ extract rotation axis / angle for diagnostics ------
    cos_theta = np.clip((np.trace(R_matrix) - 1) / 2, -1, 1)
    rotation_angle = np.arccos(cos_theta)

    if rotation_angle > 1e-10 and abs(rotation_angle - np.pi) > 1e-6:
        rotation_axis = np.array([
            R_matrix[2, 1] - R_matrix[1, 2],
            R_matrix[0, 2] - R_matrix[2, 0],
            R_matrix[1, 0] - R_matrix[0, 1]
        ]) / (2 * np.sin(rotation_angle))
    else:
        rotation_axis = np.array([0.0, 0.0, 1.0])

    # ------ RMS residual ------
    rms_err = _versor_rms_error(V, source_pts, target_pts)

    components = {
        'T_src': T_neg_src,
        'S': S_versor,
        'R': R_rotor,
        'T_tgt': T_tgt,
        'scale': scale_factor,
        'rotation_angle_deg': np.degrees(rotation_angle),
        'rotation_axis': rotation_axis,
        'src_centroid': src_c,
        'tgt_centroid': tgt_c,
        'rms_error': rms_err,
    }

    return V, components


def _versor_rms_error(V, source_pts, target_pts):
    """RMS Euclidean error after applying versor V to source points."""
    total = 0.0
    for src, tgt in zip(source_pts, target_pts):
        mapped = np.array(applyVersor(V, src))
        total += np.sum((mapped - tgt) ** 2)
    return np.sqrt(total / len(source_pts))


def verifyTransform(V, source_pts, target_pts, label=''):
    """Print per-point verification of a CGA versor transform.

    For each source/target pair, prints the mapped point, the target,
    and the Euclidean error.

    Parameters
    ----------
    V : CGA multivector
        Versor to test.
    source_pts : array-like, shape (N, 3)
    target_pts : array-like, shape (N, 3)
    label : str, optional
        Header label for the printout.
    """
    source_pts = np.asarray(source_pts, dtype=float)
    target_pts = np.asarray(target_pts, dtype=float)

    if label:
        print(f'--- {label} ---')

    errors = []
    for i, (src, tgt) in enumerate(zip(source_pts, target_pts)):
        mapped = np.array(applyVersor(V, src))
        err = np.linalg.norm(mapped - tgt)
        errors.append(err)
        print(f'  P{i}: mapped={np.round(mapped, 4)}  target={np.round(tgt, 4)}  err={err:.6f}')

    rms = np.sqrt(np.mean(np.array(errors) ** 2))
    print(f'  RMS error: {rms:.6f}')
    return rms


# --- Line Drawing ---

def line(p1, p2, sx=1, sy=1, sz=1, steps=1000):
    res = []
    dz = float(p1[0] - p2[0]) * sz / steps
    dy = float(p1[1] - p2[1]) * sy / steps
    dx = float(p1[2] - p2[2]) * sx / steps

    for i in range(0, steps):
        res.append((p1[0] * sz + i * dz, p1[1] * sy + i * dy, p1[2] * sx + i * dx))

    return res
