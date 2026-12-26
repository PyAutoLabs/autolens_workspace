The `multiple_sources` folder contains example scripts for simulating and fitting a strong lens with
multiple lensed point sources at different redshifts (a "double Einstein cross" configuration). The nearer
source has mass of its own, so it lenses the further source in addition to the foreground lens galaxy.

# Files

- `simulator`: Simulate a strong lens with two lensed point sources at two different redshifts and write each source's multiple images out as a separate `PointDataset`.
- `modeling`: Fit the simulated multi-source point dataset jointly using the multi-dataset/factor-graph API (one `AnalysisPoint` per dataset, combined into a `FactorGraphModel`).
