# PyEarthMesh

<p align="center">
  <img src="https://raw.githubusercontent.com/changliao1025/pyearthmesh/main/docs/source/_static/pyearthmesh_logo.png" alt="PyEarthMesh Logo" width="240">
</p>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24646121.svg)](https://doi.org/10.5281/zenodo.24646121)
[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue.svg)](https://github.com/changliao1025/pyearthmesh/blob/main/LICENSE)
[![PyPI version](https://badge.fury.io/py/pyearthmesh.svg)](https://badge.fury.io/py/pyearthmesh)
[![PyPI Downloads](https://static.pepy.tech/badge/pyearthmesh)](https://pepy.tech/project/pyearthmesh)
[![Conda Version](https://img.shields.io/conda/v/conda-forge/pyearthmesh.svg)](https://anaconda.org/conda-forge/pyearthmesh)
[![Conda Downloads](https://anaconda.org/conda-forge/pyearthmesh/badges/downloads.svg)](https://anaconda.org/conda-forge/pyearthmesh)
[![Documentation](https://readthedocs.org/projects/pyearthmesh/badge/?version=latest)](https://pyearthmesh.readthedocs.io)

> A lightweight mesh generation and manipulation package for Earth science applications.

## Overview

PyEarthMesh provides structured and unstructured mesh generation, coordinate handling, and reprojection tools for Earth system and hydrologic modeling.

**PyEarthSuite Ecosystem:**
PyEarthMesh is part of the modular **PyEarthSuite** ecosystem, allowing you to install only what you need while using all packages together:

- **[pyearth](https://github.com/changliao1025/pyearth)** - Core GIS operations, spatial toolbox, and system utilities
- **[pyearthviz](https://github.com/changliao1025/pyearthviz)** - 2D visualization utilities
- **[pyearthviz3d](https://github.com/changliao1025/pyearthviz3d)** - 3D visualization with GeoVista
- **[pyearthriver](https://github.com/changliao1025/pyearthriver)** - River network graph algorithms and data structures
- **[pyearthmesh](https://github.com/changliao1025/pyearthmesh)** (this package) - Mesh generation and manipulation tools
- **[pyearthbuffer](https://github.com/changliao1025/pyearthbuffer)** - Spatial buffering utilities
- **[pyearthhelp](https://github.com/changliao1025/pyearthhelp)** - Helper utilities for data access (NWIS, NLDI, GSIM) and HPC operations

## Installation

### Conda / Pip (Recommended)

The easiest way to install `PyEarthMesh` is via `conda`:

```bash
conda install -c conda-forge pyearthmesh
```

### Dependencies

**Required:**
- `pyearth` - core GIS operations and spatial utilities

**Optional (depending on mesh type):**
- `dggrid` - DGGRID mesh generation
- `dggal` - DGGS mesh manipulation
- `jigsaw` and `MPAS-tools` - MPAS mesh generation and manipulation

### Building from Source

```bash
git clone https://github.com/changliao1025/pyearthmesh.git
cd pyearthmesh
pip install -e .
```

## Quick Start

```python
import pyearthmesh
```

See the [documentation](https://pyearthmesh.readthedocs.io) for mesh generation workflows and examples.

## Key Features

- **Structured Meshes:**
  - **Square / LatLon / Hexagon / Triangular:** Grid generation, projected coordinate handling, and coordinate reprojection
  - **DGGRID & Healpix:** Discrete Global Grid System (DGGS) and Healpix grid generation and reprojection
- **Unstructured Meshes:**
  - **TIN:** Triangular Irregular Network generation, manipulation, and analysis
  - **MPAS:** Model for Prediction Across Scales mesh generation, manipulation, and analysis

## Documentation

Full documentation, API reference, and tutorials are available at [https://pyearthmesh.readthedocs.io](https://pyearthmesh.readthedocs.io).

## Citation

If you use `PyEarthMesh` in your work, please cite:

- Chang Liao. (2026). PyEarthmesh: A lightweight mesh generation and manipulation package for Earth science applications. (Software). Zenodo. https://doi.org/10.5281/zenodo.24646121
- Chang Liao. (2022). PyEarth: A lightweight Python package for Earth science (Software). Zenodo. https://doi.org/10.5281/zenodo.6109987

Related projects:
- Liao et al., (2023). pyflowline: a mesh-independent river network generator for hydrologic models. *Journal of Open Source Software*, 8(91), 5446. https://doi.org/10.21105/joss.05446
- Liao, C. (2022). HexWatershed: a mesh independent flow direction model for hydrologic models (0.1.1). Zenodo. https://doi.org/10.5281/zenodo.6425881

## Acknowledgments

This research was supported as part of the Next Generation Ecosystem Experiments-Tropics, funded by the U.S. Department of Energy, Office of Science, Office of Biological and Environmental Research at Pacific Northwest National Laboratory. The study was also partly supported by U.S. Department of Energy Office of Science Biological and Environmental Research through the Earth and Environmental System Modeling program as part of the Energy Exascale Earth System Model (E3SM) project.

A portion of this research was performed using `Earth System Numerical Simulation Facility` Research Computing at Institute of Atmospheric Physics, Chinese Academy of Sciences.

## License & Disclaimer

Copyright © 2026, Chang Liao.
Copyright © 2026, Institute of Atmospheric Physics, Chinese Academy of Sciences (IAP).
Licensed under the **BSD 3-Clause License** — see [LICENSE](https://github.com/changliao1025/pyearthmesh/blob/main/LICENSE) for the full terms and conditions.

**Disclaimer:**
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
