"""Demonstrate within-group circular pooling on illustrative counts."""

import numpy as np
from scipy.sparse import csr_matrix

from chronoregnet_stage1.pool import (
    build_pooler,
    build_within_group_circular_knn,
    circular_pool_phase,
)


def main() -> None:
    cell_ids = np.array([f"cell_{index}" for index in range(8)])
    cell_types = np.array(["hepatocyte"] * 4 + ["endothelial"] * 4)
    conditions = np.array(["baseline"] * 8)
    groups = np.array(
        [f"{cell_type}:{condition}" for cell_type, condition in zip(cell_types, conditions)]
    )
    phase_hours = np.array([23.5, 0.5, 6.0, 12.0, 8.0, 9.0, 15.0, 16.0])
    phase_radians = phase_hours * (2.0 * np.pi / 24.0)
    rna_counts = csr_matrix(
        [[1, 0], [2, 1], [0, 3], [1, 2], [3, 0], [1, 1], [0, 2], [2, 0]],
        dtype=np.int64,
    )

    neighbors, _ = build_within_group_circular_knn(phase_radians, groups, k=1)
    pooled_counts = (build_pooler(neighbors) @ rna_counts).toarray().astype(np.int64)
    pooled_phase = circular_pool_phase(phase_radians, neighbors)
    pooled_hours = np.mod(pooled_phase * (24.0 / (2.0 * np.pi)), 24.0)

    if neighbors[0, 0] != 1 or neighbors[1, 0] != 0:
        raise RuntimeError("Circular neighbors must meet across the 24-hour boundary")
    if not np.array_equal(pooled_counts[0], [3, 1]):
        raise RuntimeError("The first pool must sum its center and one neighbor")

    print("cell_id\tneighbor\tpooled_phase_h\tgene_1\tgene_2")
    for index, cell_id in enumerate(cell_ids):
        gene_1, gene_2 = pooled_counts[index]
        print(
            f"{cell_id}\t{cell_ids[neighbors[index, 0]]}\t"
            f"{pooled_hours[index]:.2f}\t{gene_1}\t{gene_2}"
        )


if __name__ == "__main__":
    main()
