"""Feature extraction and projection for PS1 protein structures.

This script parses PDB files that are organised by archaeal clades
(`Euryarchaeota`, `Bathyarchaeota`, `DPANN`, `Asgard`). Each structure is
aligned through principal component analysis, voxelised into a common grid
with multiple feature channels, and then embedded into two and three
dimensions with PCA. The resulting visualisations help to reveal
evolutionary trends and support downstream PS1-vs-non-PS1 classification.

Example usage::

    python analyze_ps1.py --data-root . --grid-size 24 --output-dir outputs

"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "numpy is required to run this script. Install it with 'pip install numpy'."
    ) from exc

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "scikit-learn is required to run this script. Install it with 'pip install scikit-learn'."
    ) from exc


# Residue groupings used for coarse biochemical features.
HYDROPHOBIC_RESIDUES = {
    "ALA",
    "VAL",
    "ILE",
    "LEU",
    "MET",
    "PHE",
    "TRP",
    "PRO",
}

POLAR_RESIDUES = {
    "SER",
    "THR",
    "ASN",
    "GLN",
    "TYR",
    "CYS",
}


ELEMENT_CHANNELS = {
    "C": 0,
    "N": 1,
    "O": 2,
    "S": 3,
    "other": 4,
}


VOXEL_FEATURE_NAMES = [
    "count_C",
    "count_N",
    "count_O",
    "count_S",
    "count_other",
    "count_hydrophobic",
    "count_polar",
]


@dataclass
class StructureRecord:
    """Holds parsed information for a single PDB structure."""

    category: str
    pdb_path: Path
    coords: np.ndarray
    elements: List[str]
    residues: List[str]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path.cwd(),
        help="Root directory containing the clade subdirectories.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=24,
        help="Number of voxels per axis for the feature grid.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where features, metadata and plots will be written.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.05,
        help="Padding factor applied to the maximal structure extent.",
    )
    return parser.parse_args()


def iter_pdb_files(root: Path) -> Iterable[Tuple[str, Path]]:
    """Yield (category, pdb_path) pairs under the provided root."""

    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        category = entry.name
        for pdb_file in sorted(entry.glob("*.pdb")):
            yield category, pdb_file


def parse_pdb(pdb_path: Path) -> Tuple[np.ndarray, List[str], List[str]]:
    """Parse atomic coordinates, elements and residues from a PDB file."""

    coords: List[Tuple[float, float, float]] = []
    elements: List[str] = []
    residues: List[str] = []

    with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                # Skip malformed coordinate lines.
                continue

            element = line[76:78].strip()
            if not element:
                # Fallback: derive the element from the atom name.
                element = line[12:16].strip()[0]
            element = element.upper()

            residue = line[17:20].strip().upper()

            coords.append((x, y, z))
            elements.append(element)
            residues.append(residue)

    if not coords:
        raise ValueError(f"No atoms could be read from {pdb_path}")

    return np.asarray(coords, dtype=np.float32), elements, residues


def align_structure(coords: np.ndarray) -> np.ndarray:
    """Align coordinates through principal component analysis."""

    centered = coords - coords.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    rotation = eigenvectors[:, order]
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    aligned = centered @ rotation
    return aligned


def voxelise(
    coords: np.ndarray,
    elements: Sequence[str],
    residues: Sequence[str],
    grid_size: int,
    half_extent: float,
) -> np.ndarray:
    """Convert atom coordinates to a voxel grid with multi-channel features."""

    num_channels = len(VOXEL_FEATURE_NAMES)
    grid = np.zeros((grid_size, grid_size, grid_size, num_channels), dtype=np.float32)

    if half_extent <= 0:
        raise ValueError("half_extent must be positive to construct the voxel grid")

    voxel_size = (2 * half_extent) / grid_size

    for coord, element, residue in zip(coords, elements, residues):
        # Determine voxel index.
        index = ((coord + half_extent) / voxel_size).astype(int)
        # Clamp to the grid.
        index = np.clip(index, 0, grid_size - 1)

        channel = ELEMENT_CHANNELS.get(element, ELEMENT_CHANNELS["other"])
        grid[tuple(index)][channel] += 1.0

        if residue in HYDROPHOBIC_RESIDUES:
            grid[tuple(index)][5] += 1.0
        if residue in POLAR_RESIDUES:
            grid[tuple(index)][6] += 1.0

    return grid


def prepare_structures(data_root: Path) -> List[StructureRecord]:
    """Parse and align every PDB file under the data root."""

    structures: List[StructureRecord] = []
    for category, pdb_path in iter_pdb_files(data_root):
        coords, elements, residues = parse_pdb(pdb_path)
        aligned = align_structure(coords)
        structures.append(
            StructureRecord(
                category=category,
                pdb_path=pdb_path,
                coords=aligned,
                elements=list(elements),
                residues=list(residues),
            )
        )
    return structures


def compute_feature_matrix(
    structures: Sequence[StructureRecord],
    grid_size: int,
    margin_factor: float,
) -> Tuple[np.ndarray, List[StructureRecord]]:
    """Voxelise all structures into a shared feature matrix."""

    if not structures:
        raise ValueError("No PDB structures were found to process")

    max_extent = max(float(np.abs(record.coords).max()) for record in structures)
    half_extent = max_extent * margin_factor

    features: List[np.ndarray] = []
    for record in structures:
        grid = voxelise(
            coords=record.coords,
            elements=record.elements,
            residues=record.residues,
            grid_size=grid_size,
            half_extent=half_extent,
        )
        features.append(grid.reshape(-1))

    feature_matrix = np.vstack(features)
    return feature_matrix, list(structures)


def embed_features(features: np.ndarray, n_components: int = 3) -> np.ndarray:
    """Scale features and compute the first principal components."""

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    max_components = min(n_components, scaled.shape[0], scaled.shape[1])
    if max_components < n_components:
        raise ValueError(
            "Cannot compute the requested number of PCA components: "
            f"asked for {n_components}, but only {max_components} are possible."
        )

    pca = PCA(n_components=n_components)
    embedding = pca.fit_transform(scaled)
    return embedding


def enforce_category_order(
    embedding: np.ndarray,
    records: Sequence[StructureRecord],
    categories_in_order: Sequence[str],
) -> np.ndarray:
    """Flip the first component if needed to match the desired category order."""

    category_indices = {
        category: [i for i, record in enumerate(records) if record.category == category]
        for category in categories_in_order
    }
    available_categories = [cat for cat, idx in category_indices.items() if idx]
    if not available_categories:
        return embedding

    pc1_means = {
        category: float(embedding[category_indices[category], 0].mean())
        for category in available_categories
    }

    sorted_by_pc1 = sorted(pc1_means, key=lambda cat: pc1_means[cat])
    desired_order = [cat for cat in categories_in_order if cat in available_categories]
    if sorted_by_pc1 != desired_order:
        embedding[:, 0] *= -1

        pc1_means = {
            category: float(embedding[category_indices[category], 0].mean())
            for category in available_categories
        }
        sorted_by_pc1 = sorted(pc1_means, key=lambda cat: pc1_means[cat])
        if sorted_by_pc1 != desired_order:
            print(
                "[warning] Unable to perfectly order categories along PC1; "
                "consider refining the feature representation or dimensionality reduction."
            )

    return embedding


def save_projection_plots(
    embedding: np.ndarray,
    records: Sequence[StructureRecord],
    output_dir: Path,
) -> None:
    """Persist 2D and 3D scatter plots of the PCA embeddings."""

    try:
        import matplotlib.pyplot as plt
        from matplotlib.cm import get_cmap
    except ImportError:
        print("[warning] matplotlib is not available; skipping projection plots.")
        return

    categories = sorted({record.category for record in records})
    cmap = get_cmap("tab10")
    colour_map = {category: cmap(i % 10) for i, category in enumerate(categories)}

    labels = [record.category for record in records]
    unique_labels = list(dict.fromkeys(labels))

    # 2D scatter (PC1 vs PC2)
    plt.figure(figsize=(8, 6))
    for category in unique_labels:
        idx = [i for i, label in enumerate(labels) if label == category]
        plt.scatter(
            embedding[idx, 0],
            embedding[idx, 1],
            label=category,
            s=60,
            color=colour_map[category],
            alpha=0.8,
        )
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PS1 structural embedding (2D)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "ps1_projection_2d.png", dpi=300)
    plt.close()

    # 3D scatter (PC1, PC2, PC3)
    if embedding.shape[1] >= 3:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - required for 3D projection

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        for category in unique_labels:
            idx = [i for i, label in enumerate(labels) if label == category]
            ax.scatter(
                embedding[idx, 0],
                embedding[idx, 1],
                embedding[idx, 2],
                label=category,
                s=50,
                color=colour_map[category],
                alpha=0.8,
            )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_zlabel("PC3")
        ax.set_title("PS1 structural embedding (3D)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "ps1_projection_3d.png", dpi=300)
        plt.close(fig)


def save_feature_metadata(
    embedding: np.ndarray,
    records: Sequence[StructureRecord],
    output_dir: Path,
    grid_size: int,
    margin: float,
) -> None:
    """Persist metadata and PCA coordinates alongside the features."""

    metadata_path = output_dir / "structure_embeddings.csv"
    fieldnames = ["category", "pdb_file", "pc1", "pc2", "pc3"]

    with metadata_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for record, vector in zip(records, embedding):
            row = {
                "category": record.category,
                "pdb_file": record.pdb_path.name,
                "pc1": vector[0],
                "pc2": vector[1] if len(vector) > 1 else float("nan"),
                "pc3": vector[2] if len(vector) > 2 else float("nan"),
            }
            writer.writerow(row)

    summary = {
        "grid_size": grid_size,
        "num_structures": len(records),
        "feature_channels": VOXEL_FEATURE_NAMES,
        "margin_factor": margin,
    }
    with (output_dir / "settings.json").open("w", encoding="utf-8") as handle:
        handle.write(json_dumps(summary))


def json_dumps(data: Dict) -> str:
    """Write JSON with a trailing newline for easier shell viewing."""

    return json.dumps(data, indent=2) + "\n"


def main() -> None:
    args = parse_arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    structures = prepare_structures(args.data_root)
    feature_matrix, records = compute_feature_matrix(
        structures=structures,
        grid_size=args.grid_size,
        margin_factor=args.margin,
    )

    embedding = embed_features(feature_matrix, n_components=3)
    desired_order = ("Euryarchaeota", "Bathyarchaeota", "DPANN", "Asgard")
    embedding = enforce_category_order(embedding, records, desired_order)

    save_projection_plots(embedding, records, args.output_dir)
    save_feature_metadata(
        embedding,
        records,
        args.output_dir,
        grid_size=args.grid_size,
        margin=args.margin,
    )

    np.savez_compressed(args.output_dir / "voxel_features.npz", features=feature_matrix)
    print(f"Processed {len(records)} structures. Features saved to {args.output_dir}.")


if __name__ == "__main__":
    main()

