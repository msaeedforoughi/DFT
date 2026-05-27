import numpy as np

"""
Simulation parameters and physical constants
"""

# Simulation parameters
L = 40.0
N = 500
dx = L / N
x = np.linspace(0, L, N, endpoint=False)

N_electrons = 4  # 5 # 7 # 8

# External potential
x0 = L / 2
Z = N_electrons
V_ext = -Z / np.sqrt((x - x0)**2 + 0.5)

# LDA constants
A_CORR = -0.01554535
B_CORR = 20.4562557

# Avoiding singularity in hartree fuunction
smoothing = 1e-1  # 1e-2 # 1e-2 # 1e-2

# Self consistent loop parameters
max_iter = 500  # 1500
mixing = 0.1  # 0.01
tol = 1e-7
