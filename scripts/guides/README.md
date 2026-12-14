The `guides` folder contains guides explaining how specific aspects of **PyAutoLens** work.

These scripts are intended to help users understand how **PyAutoLens** works.

# Files

The following files in the `guides` folder are important, providing a full overview of the core API fundamental to
most calculations.

- `data_structures`: How the NumPy arrays containing results are structured and the API for using them.
- `using_jax`: How JAX acceleration works — auto-enabled modeling, disabling it, and writing `@jax.jit` yourself.
- `advanced/auto_setup`: How `setup="auto"` picks JAX or numba, CPU or GPU and the number of cores for each model-fit, and how to override it.
- `tracer` Performing ray-tracing and lensing calculations.
- `galaxies` Creating and using galaxies and their mass and light profiles.
- `coolest_interop` Exporting / importing lens models via the COOLEST standard for exchange with other lens modeling codes.

# Folders

- `results`: How to use the results of a **PyAutoLens** model-fit (includes the `database`).
- `units`: Unit conversions (e.g. angles in arcseconds, flux units to ab magnitude, Cosmology) and sky orientation (north-up loading, WCS, position angles).
- `modeling`: How to customize model-fitting (e.g. non-linear search settings).
- `plot`: How to plot lensing quantities and results.
- `hpc`: How to run model-fits on high-performance computing clusters.
- `advanced`: Advanced guides for a variety of features.
- `point_solver`: Finding the multiple images of a point source and pairing them with the observed positions.
- `misc`: Guides which do not fit into the other folders (e.g. Witt-Wynne / SIEP projection).
