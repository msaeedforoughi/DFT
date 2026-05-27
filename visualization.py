import numpy as np
import matplotlib.pyplot as plt

"""
Plotting and visualization of results
"""


def plot_results(x, n_total, n_up, n_down, spin_density, V_KS,
                psi_up, psi_down, eps_up, eps_down,
                N_up, N_down, N_electrons, energy_history,
                dx, IS_SPIN_POLARIZED):
    
    """Plot DFT results"""
    
    fig = plt.figure(figsize=(24 if IS_SPIN_POLARIZED else 20, 6))
    
    # Density plot
    plt.subplot(1, 4 if IS_SPIN_POLARIZED else 3, 1)
    plt.plot(x, n_total, color='steelblue', lw=2.5, label=f'$n_{{total}}$ | N={N_electrons}')
    
    if IS_SPIN_POLARIZED:
        plt.plot(x, n_up, color='tomato', lw=1.8, ls='--', label='$n_\\uparrow$')
        plt.plot(x, n_down, color='mediumorchid', lw=1.8, ls='--', label='$n_\\downarrow$')
    
    ax2 = plt.gca().twinx()
    ax2.plot(x, V_KS, color='darkorange', lw=2, ls=':', label='$V_{KS}$')
    plt.xlabel('Position (Bohr)', fontsize=12)
    plt.ylabel('Electron Density $n(x)$', fontsize=12, color='steelblue')
    ax2.set_ylabel('$V_{KS}$ (Hartree)', fontsize=12, color='darkorange')
    plt.title(f'Ground-State Density ({N_electrons} electrons)', fontsize=13)
    
    lines1, lab1 = plt.gca().get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    plt.legend(lines1 + lines2, lab1 + lab2, fontsize=9)
    plt.grid(True, ls='--', alpha=0.4)
    
    # Occupied wavefunctions
    plt.subplot(1, 4 if IS_SPIN_POLARIZED else 3, 2)
    colors_up = plt.cm.Reds(np.linspace(0.4, 0.9, max(N_up, 1)))
    colors_down = plt.cm.Blues(np.linspace(0.4, 0.9, max(N_down, 1)))
    
    for k in range(N_up):
        psi_k = psi_up[:, k]
        norm_k = np.sum(psi_k**2) * dx
        plt.plot(x, (psi_k / np.sqrt(norm_k))**2, color=colors_up[k], lw=2, label=f'$|\\psi^\\uparrow_{k+1}|^2$ ε={eps_up[k]:.4f}')
    
    if IS_SPIN_POLARIZED:
        for k in range(N_down):
            psi_k = psi_down[:, k]
            norm_k = np.sum(psi_k**2) * dx
            plt.plot(x, (psi_k / np.sqrt(norm_k))**2, color=colors_down[k], lw=2, ls='--', label=f'$|\\psi^\\downarrow_{k+1}|^2$ ε={eps_down[k]:.4f}')
    
    plt.xlabel('Position (Bohr)', fontsize=12)
    plt.ylabel('$|\\psi_i(x)|^2$', fontsize=12)
    plt.title('Occupied KS Orbitals', fontsize=13)
    plt.legend(fontsize=8)
    plt.grid(True, ls='--', alpha=0.4)
    
    # Energy convergence
    plt.subplot(1, 4 if IS_SPIN_POLARIZED else 3, 3)
    delta_E_list = [abs(energy_history[j] - energy_history[j-1]) for j in range(1, len(energy_history))]
    plt.semilogy(range(2, len(energy_history)+1), delta_E_list, 's-', color='darkgreen', lw=2, ms=5, label='|ΔE|')
    plt.axhline(y=1e-7, color='red', ls='--', lw=1.5, label='Threshold = 1e-7')
    plt.xlabel('SCF Iteration', fontsize=12)
    plt.ylabel('|ΔE| (Hartree)', fontsize=12)
    plt.title('SCF Convergence', fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, which='both', ls=':', alpha=0.6)
    
    # Spin density
    if IS_SPIN_POLARIZED:
        plt.subplot(1, 4, 4)
        plt.plot(x, spin_density, color='crimson', lw=2.5, label='$m(x) = n_\\uparrow - n_\\downarrow$')
        plt.axhline(y=0, color='gray', ls='--', lw=1)
        plt.fill_between(x, spin_density, 0, where=(spin_density > 0), alpha=0.3, color='tomato')
        plt.fill_between(x, spin_density, 0, where=(spin_density < 0), alpha=0.3, color='steelblue')
        plt.xlabel('Position (Bohr)', fontsize=12)
        plt.ylabel('$m(x)$ (Bohr$^{-1}$)', fontsize=12)
        plt.title('Spin Density', fontsize=13)
        plt.legend(fontsize=10)
        plt.grid(True, ls='--', alpha=0.4)
    
    plt.tight_layout()
    fname = 'dft_spin_polarized.png' if IS_SPIN_POLARIZED else 'dft_multi_electron.png'
    plt.savefig(f"result_plotting_img/{fname}", dpi=200, bbox_inches='tight')
    plt.show()
    print(f"\n  Plot saved: {fname}")
