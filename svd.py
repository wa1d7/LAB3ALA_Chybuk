import numpy as np


def extend_basis(U, m):
    vectors = list(U.T)
    for e in np.eye(m):
        if len(vectors) == m:
            break
        w = e.copy()
        for v in vectors:
            w -= (w @ v) * v
        if np.linalg.norm(w) > 1e-10:
            vectors.append(w / np.linalg.norm(w))
    return np.array(vectors).T


def svd(A):
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    # A^T = U S V^T  =>  A = V S^T U^T
    if m < n:
        U, S, Vt = svd(A.T)
        return Vt.T, S.T, U.T

    eigvals, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0, None)
    V = V[:, order]

    sigma = np.sqrt(eigvals)
    r = int(np.sum(eigvals > eigvals[0] * 1e-12))
    sigma[r:] = 0

    # sigma_i u_i = A v_i
    U = A @ V[:, :r] / sigma[:r]
    U = extend_basis(U, m)

    S = np.zeros((m, n))
    S[:n, :n] = np.diag(sigma)
    return U, S, V.T
