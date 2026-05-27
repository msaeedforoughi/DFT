import numpy as np
from ks_solver import (build_kinetic_matrix, calculate_hartree, calculate_vxc,
                       normalize_density, solve_ks, build_density)
from lda_functionals import calc_rs, exchange_energy, correlation_energy

"""
Self-consistent field (SCF) loop for spin-polarized calculations
"""


def compute_total_energy(n_up, n_down, V_H, eps_up, eps_down,
                        N_up, N_down, n_total, vxc_up, vxc_down, dx):
    
    """Calculate total system energy"""

    E_band = np.sum(eps_up[:N_up]) + np.sum(eps_down[:N_down])
    E_H = 0.5 * np.sum(n_total * V_H) * dx
    
    n_safe = np.maximum(n_total, 1e-12)
    rs = calc_rs(n_safe)
    exc = exchange_energy(n_safe) + correlation_energy(rs)
    exc = np.where(n_total < 1e-12, 0, exc)
    E_xc = np.sum(n_total * exc) * dx
    
    E_dc = np.sum(n_up * vxc_up + n_down * vxc_down) * dx

    return E_band - E_H + E_xc - E_dc

def scf_spin_polarized(x, dx, V_ext, N_up, N_down,
                      max_iter, mixing, tol):
    
    """SCF loop for spin-polarized calculations"""

    N = len(x)
    T = build_kinetic_matrix(N, dx)
    x0 = np.mean(x)
    
    # Initial guess
    g = np.exp(-((x - x0)**2) / 0.5)
    n_up = normalize_density(g.copy(), N_up, dx)
    n_down = normalize_density(g.copy(), N_down, dx)
    
    E_hist = []
    
    for it in range(max_iter):
        n = n_up + n_down
        V_H = calculate_hartree(n, x, dx)
        
        vxc_up = calculate_vxc(2*n_up)
        vxc_down = calculate_vxc(2*n_down)
        
        eps_up, psi_up = solve_ks(T, V_ext + V_H + vxc_up)
        eps_down, psi_down = solve_ks(T, V_ext + V_H + vxc_down)
        
        n_up_new = build_density(psi_up, N_up, dx)
        n_down_new = build_density(psi_down, N_down, dx)
        
        E_total = compute_total_energy(
            n_up, n_down, V_H, eps_up, eps_down,
            N_up, N_down, n, vxc_up, vxc_down, dx
        )
        E_hist.append(E_total)
        
        n_up = mixing*n_up_new + (1-mixing)*n_up
        n_down = mixing*n_down_new + (1-mixing)*n_down
        
        if it > 0:
            print(f"{it} ========== {abs(E_hist[-1] - E_hist[-2]):>25.10f}")
            if abs(E_hist[-1] - E_hist[-2]) < tol:
                print("converged")
                break
    
    return (n_up, n_down, n, n_up - n_down, eps_up, eps_down,
            psi_up, psi_down, V_ext + V_H + vxc_up, E_hist)
