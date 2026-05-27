import numpy as np
from lda_functionals import calc_rs, exchange_energy, exchange_potential
from lda_functionals import correlation_energy, correlation_potential
from config import smoothing

"""
Kohn-Sham equation solver
"""


def calculate_hartree(n, x, dx):

    """Calculate Hartree potential"""

    N = len(x)
    V_H = np.zeros(N)
    
    for i in range(N):
        diff = np.sqrt((x[i] - x)**2 + smoothing)
        V_H[i] = np.sum(n * dx / diff)
    
    return V_H



def calculate_vxc(n):

    """Calculate exchange-correlation potential"""

    n_safe = np.where(n < 1e-12, 1e-12, n)
    rs_array = calc_rs(n_safe)
    
    vx = exchange_potential(n_safe)
    ec = correlation_energy(rs_array)
    vc = correlation_potential(rs_array, ec)
    
    vxc = vx + vc
    vxc = np.where(n < 1e-12, 0.0, vxc)
    return vxc



def build_kinetic_matrix(N, dx):

    """Build kinetic energy matrix"""

    T = np.zeros((N, N))
    
    for i in range(N):
        T[i, i] = 1.0 / dx**2
        T[i, (i - 1 + N) % N] = -0.5 / dx**2
        T[i, (i + 1) % N] = -0.5 / dx**2
    
    return T



def normalize_density(n, N_target, dx):

    """Normalize density"""

    if N_target == 0:
        return np.zeros_like(n)
    
    return n / (np.sum(n) * dx) * N_target



def solve_ks(T, V):

    """Solve Kohn-Sham eigenvalue equation"""

    H = T + np.diag(V)
    eps, psi = np.linalg.eigh(H)

    return eps, psi



def build_density(psi, N_occ, dx):

    """Build density from occupied wavefunctions"""

    N = psi.shape[0]
    n = np.zeros(N)
    
    for k in range(N_occ):
        phi = psi[:, k]
        phi /= np.sqrt(np.sum(phi**2) * dx)
        n += phi**2
    
    return n
