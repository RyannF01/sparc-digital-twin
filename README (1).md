# sparc-digital-twin

A 0-D performance model of the SPARC tokamak with a fast machine-learning surrogate. It computes the fusion gain Q from the main operating parameters (toroidal field, plasma current, electron density, auxiliary heating), then trains a surrogate that reproduces the physics model about 80x faster, a small demonstration of the surrogate-model workflow used in plasma digital twins.

## Files

- `dt_physics.py` — the 0-D physics model: Bosch-Hale D-T reactivity, the IPB98(y,2) energy-confinement scaling law, and a self-consistent power-balance solve that returns the temperature, fusion power, and Q.
- `dt_surrogate.py` — samples the physics model across the operating space, trains a neural-network surrogate (R^2 = 0.999 on held-out data), and generates the figures.

## Running it

    python dt_physics.py      # prints the Bosch-Hale and SPARC-nominal validation checks
    python dt_surrogate.py    # trains the surrogate and writes the figures

Requires `numpy`, `scikit-learn`, and `matplotlib`.

## Model and limitations

This is an illustrative 0-D (volume-averaged) model, not a profile-resolved prediction. At SPARC's nominal point it gives T ~ 8 keV, P_fus ~ 87 MW, and Q ~ 8, the right order next to the published design (Q ~ 11). A 0-D model underpredicts fusion power because it has no density or temperature profile peaking, and the surrogate accelerates a calculation that is already cheap, so the speed-up is a demonstration of the method rather than a production acceleration.

## Sources

- SPARC parameters and geometry: A. J. Creely et al., "Overview of the SPARC tokamak," *J. Plasma Phys.* 86, 865860502 (2020).
- Energy-confinement scaling: IPB98(y,2), ITER Physics Basis, *Nucl. Fusion* 39, 2175 (1999).
- D-T reactivity: H.-S. Bosch & G. M. Hale, "Improved formulas for fusion cross-sections and thermal reactivities," *Nucl. Fusion* 32, 611 (1992).
- Predicted SPARC performance: P. Rodriguez-Fernandez et al., "Predictions of core plasma performance for the SPARC tokamak," *J. Plasma Phys.* 86, 865860503 (2020).
