import numpy as np

# Bosch-Hale D-T reactivity <sigma v>(T), T in keV -> m^3/s
# Bosch & Hale (1992), Table VII; valid 0.2-100 keV
def reactivity_DT(T):
    BG = 34.3827
    mrc2 = 1.124656e6
    C1, C2, C3 = 1.17302e-9, 1.51361e-2, 7.51886e-2
    C4, C5 = 4.60643e-3, 1.35000e-2
    C6, C7 = -1.06750e-4, 1.36600e-5
    theta = T / (1 - T * (C2 + T * (C4 + T * C6)) / (1 + T * (C3 + T * (C5 + T * C7))))
    xi = (BG**2 / (4 * theta))**(1 / 3)
    sv = C1 * theta * np.sqrt(xi / (mrc2 * T**3)) * np.exp(-3 * xi)   # cm^3/s
    return sv * 1e-6                                                  # m^3/s


# SPARC geometry (Creely et al., 2020)
R0, a, KAPPA, V = 1.85, 0.57, 1.97, 20.0   # m, m, -, m^3
EPS = a / R0
M = 2.5                                      # D-T ion mass number
H98 = 1.0                                    # confinement enhancement factor
keV_J = 1.602176634e-16
E_DT = 17.6e6 * 1.602176634e-19             # J per D-T reaction
f_alpha = 3.52 / 17.6                        # alpha fraction of fusion energy


def solve(B, Ip, ne20, Paux_MW):
    """0-D self-consistent solve. Returns (T_keV, Pfus_MW, Q)."""
    ne = ne20 * 1e20
    T = 8.0
    for _ in range(200):
        sv = reactivity_DT(max(T, 0.3))
        Pfus = (ne / 2)**2 * sv * E_DT * V
        Ploss = Paux_MW * 1e6 + f_alpha * Pfus          # alpha self-heating
        ne19 = ne20 * 10
        tauE = (0.0562 * H98 * Ip**0.93 * B**0.15 * ne19**0.41 * (Ploss / 1e6)**-0.69
                * R0**1.97 * KAPPA**0.78 * EPS**0.58 * M**0.19)
        W = Ploss * tauE
        Tnew = W / (3 * ne * V * keV_J)
        if abs(Tnew - T) < 1e-5:
            T = Tnew
            break
        T = 0.6 * T + 0.4 * Tnew
    else:
        raise RuntimeError("Power-balance iteration did not converge.")
    # recompute fusion power at the converged temperature so T and Pfus match
    sv = reactivity_DT(max(T, 0.3))
    Pfus = (ne / 2)**2 * sv * E_DT * V
    return T, Pfus / 1e6, Pfus / (Paux_MW * 1e6)


if __name__ == "__main__":
    print("Bosch-Hale check (expect ~1.1e-22, ~4.3e-22, ~8.6e-22 m^3/s):")
    for T in (10, 20, 64):
        print(f"  T={T:>3} keV: <sv>={reactivity_DT(T):.2e} m^3/s")
    print("\nSPARC nominal (B=12.2, Ip=8.7, ne=3e20, Paux=11 MW):")
    T, Pf, Q = solve(12.2, 8.7, 3.0, 11.0)
    print(f"  T={T:.1f} keV, P_fus={Pf:.0f} MW, Q={Q:.1f}  (SPARC: <Te>~7 keV, P_fus~140 MW, Q~11)")
