# FEM-2D-Cantilever-Beam-Analysis
Python implementation of 2D finite element analysis for a cantilever beam under a uniformly distributed load using Q1 quadrilateral elements, with mesh refinement, stress evaluation, and deflection comparison against analytical beam theory.
# 2D Finite Element Analysis of a Cantilever Beam

## Overview

This repository provides a Python implementation of the finite
element method (FEM) for a cantilever beam subjected to a
uniformly distributed load.

The implementation is based on Problem 9.10 from
Fish and Belytschko (2007).

## Problem Configuration

- Beam length: 4.0 m
- Beam height: 0.4 m
- Young's modulus: 300 GPa
- Poisson's ratio: 0.3
- Uniformly distributed load: 1000 N/m
- Boundary condition: Fixed left edge
- Material model: Linear elasticity
- Formulation: Plane stress

## Numerical Features

- Four-node bilinear quadrilateral elements (Q1)
- Structured rectangular mesh generation
- Gaussian quadrature
- Global stiffness matrix assembly
- Dirichlet and Neumann boundary conditions
- Mesh refinement
- Maximum vertical deflection computation
- Stress evaluation at Gauss points
- Deformed and undeformed mesh visualization
- Comparison of FEM and analytical deflection profiles

## Mesh Configurations

| Case ID | Thickness x Length | Total Elements |
| --- | --- | --- |
| 0 | 2 x 5 | 10 |
| 1 | 4 x 10 | 40 |
| 2 | 8 x 20 | 160 |

The mesh configuration can be selected through the case_id parameter.
The default configuration uses 160 elements.

## Requirements

- Python
- NumPy
- Matplotlib

## How to Run

```bash
pip install numpy matplotlib
python fem_2d_cantilever_beam_mesh_refinement.py
```

## Current Limitations

The deflection results are compared with analytical beam theory.
The stress comparison requires further verification because
the current implementation evaluates the transverse stress
component rather than the longitudinal bending stress.

## Reference

Fish, J., & Belytschko, T. (2007).
*A First Course in Finite Elements*. John Wiley & Sons.
Chapter 9, Problem 9.10, Figure 9.20.

DOI: https://doi.org/10.1002/9780470510858

## Author

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
Email: mxr861@case.edu
