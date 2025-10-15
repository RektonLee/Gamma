# PS1 Protein Feature Extraction

This repository contains AlphaFold-predicted PS1 protein structures organised
by archaeal clade. The `analyze_ps1.py` script parses every PDB file,
performs a coarse alignment, converts each structure into a voxel grid with
seven feature channels, and projects the resulting representations into two
and three dimensions with PCA.

## Installation

The script depends on a small scientific Python stack:

```bash
pip install numpy scikit-learn matplotlib
```

If graphical dependencies such as `matplotlib` are unavailable in your
environment, the script still produces the feature tensors and PCA
coordinates; only the plot generation step is skipped.

## Usage

```bash
python analyze_ps1.py --data-root . --grid-size 24 --output-dir outputs
```

Key steps performed by the pipeline:

1. **Parsing and alignment** – PDB coordinates are read and aligned to their
   principal axes to remove orientation biases.
2. **Voxelisation** – Structures are embedded into a cubic grid. Each voxel
   stores counts for elements (C/N/O/S/others) and residue hydrophobicity
   classes (hydrophobic/polar) to emulate a multi-channel image.
3. **Dimensionality reduction** – The flattened voxel tensors are standardised
   and projected onto the first three principal components. The first
   component is flipped if necessary to follow the
   `Euryarchaeota → Bathyarchaeota → DPANN → Asgard` ordering.
4. **Outputs** – The script writes the raw voxel tensors, PCA coordinates, and
   (if matplotlib is installed) 2D/3D scatter plots into the chosen output
   directory.

Adjust the `--grid-size` flag to trade off spatial resolution against feature
dimensionality. A smaller grid accelerates the pipeline when experimenting
with new descriptors or alternative dimensionality-reduction strategies.

