import numpy as np
from config import x, dx, V_ext, N_electrons
from scf import scf_spin_polarized
from visualization import plot_results
from config import max_iter, mixing, tol

"""
Main DFT simulation program
"""


def main():

    """Run DFT calculations and display results"""
    
    # Automatic spin allocation
    N_up = (N_electrons + 1) // 2
    N_down = N_electrons // 2
    
    IS_SPIN_POLARIZED = (N_up != N_down)
    
    # Run SCF
    (n_up, n_down, n_total, spin_density,
     eps_up, eps_down, psi_up, psi_down,
     V_KS, energy_history) = scf_spin_polarized(x, dx, V_ext, N_up, N_down, max_iter, mixing, tol)
    
    # Plot results
    plot_results(x, n_total, n_up, n_down, spin_density, V_KS,
                psi_up, psi_down, eps_up, eps_down,
                N_up, N_down, N_electrons, energy_history,
                dx, IS_SPIN_POLARIZED)

if __name__ == "__main__":
    main()
