import numpy as np
from config import A_CORR, B_CORR

"""
LDA exchange-correlation functionals
"""


def calc_rs(rho):

    """Calculate Wigner-Seitz radius"""

    rho_safe = np.maximum(rho, 1e-20)
    return (3.0 / (4.0 * np.pi * rho_safe))**(1.0/3.0)



def exchange_energy(rho):

    """Exchange energy in LDA approximation"""

    rho_safe = np.maximum(rho, 1e-20)
    factor = -(3.0 / 4.0) * (3.0 / np.pi)**(1.0/3.0)

    return factor * rho_safe**(1.0/3.0)



def exchange_potential(rho):

    """Exchange potential"""

    return (4.0 / 3.0) * exchange_energy(rho)



def correlation_energy(rs):

    """Correlation energy"""

    return A_CORR * np.log(1.0 + (B_CORR / rs) + (B_CORR / rs**2))



def correlation_potential(rs, ec):

    """Correlation potential"""

    derivative_term = (A_CORR * B_CORR * (rs + 2.0)) / (3.0 * (rs**2 + B_CORR * rs + B_CORR))
    return ec + derivative_term
