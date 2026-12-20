# RARE: Reference-Anchored Ranking Estimator for atomic Configuration Interaction

RARE (Reference-Anchored Ranking Estimator for atomic Configuration Interaction) is a Python package for Relativistic Configuration-Interaction (RCI) calculations with GRASP2018. It uses a small neural network to rank configuration state functions (CSFs) and feeds only the dominant subset to GRASP, iterating until the level energies converge. The aim is to make large-scale RCI calculations with very large CSF expansions practical: instead of diagonalizing the full space at once, RARE starts from a small reference calculation, learns which CSFs matter most, and progressively adds the selected CSFs to the GRASP runs. It supports single-J and multi-(J, pi) calculations and can be used for energy-structure studies such as atomic clock candidates and other highly charged ions. Detailed description on related work, please reference toarxiV .

## Requirements

- Anaconda (recommended) for the Python environment; see the RARE manual for installation details
- Python 3.8+ with NumPy and TensorFlow 
- [GRASP2018](https://github.com/compas/grasp) (`rcsfgenerate`, `rcsfzerofirst`, `rmcdhf_mpi`, ...)

please see the [RARE manual](https://github.com/QuantumGuy/RARE/blob/main/manual/RARE_MANUAL.pdf) for installation details



## Install

To use RARE, first clone this Git repository

```bash
git clone git@github.com:QuantumGuy/RARE.git
```

Then please follow the next steps, 

```bash
cd RARE
make install        # creates ../bin/run_atom and adds it to PATH
```

For installation details, see the [RARE manual](https://github.com/QuantumGuy/RARE/blob/main/manual/RARE_MANUAL.pdf).

## Quick start

Run the Pr9+ example:

```bash
cd case_Pr9+
run_atom --rounds 3 --clean --trim
```

For another atom or ion, create a work directory containing `inputs/` (`smallgen`, `biggen`, `rwfn.prim.inp`, `run_grasp.sh`, `isodata`) and run:

```bash
run_atom 
```

For details on the interactive commands, see the [RARE manual](https://github.com/QuantumGuy/RARE/blob/main/manual/RARE_MANUAL.pdf`).

## Documentation

See the [RARE manual](https://github.com/QuantumGuy/RARE/blob/main/manual/RARE_MANUAL.pdf) for the full workflow, input files, parameters, and troubleshooting.
