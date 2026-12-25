The `multi_dataset/features` folder contains example scripts showing how to analyse multiple datasets simultaneously.

This combines all dataset types, so it could be multple imaging datasets (e.g. multi wavelength) observations,
imaging and interferometry, combining point source modeling with extended source modeling of CCD imaging data, etc.

# Notes

The `multi_dataset` package extends other workspace packages and readers should refer to the relevent package for
descriptions of modeling and features. For example, if you are combining imaging and interferometer datasets,
refer to the `imaging` and `interferometer` packages first before reading their corresponding `multi_dataset` examples.

These scripts show how to perform lens modeling but only give a brief overview of how to analyse
and interpret the results a lens model fit. A full guide to result analysis is given at `autolens_workspace/*/guides/results`.The following example illustrate multi-dataset lens modeling with features that are specific to having multiple datasets:

- `dataset_offsets`: Datasets may have small offsets due to pointing errors, which can be accounted for in the model.
- `imaging_and_interferometer`: Imaging and interferometer datasets are fitted simultaneously.
- `imaging_and_point_source`: CCD imaging of a lensed quasar's extended arcs and its point-source observables (positions + time delays) are fitted simultaneously, on real HST data of RXJ1131-1231.
- `one_by_one`: Multiple datasets are fitted one-by-one in a sequence.
- `same_wavelength`: Multiple datasets that are observed at the same wavelength are fitted simultaneously, solving for one source from every exposure (also describes the shared source-mesh API, `shared_preloads=True`).
- `wavelength_dependence`: A model is fitted where parameters depend on wavelength following a functional form, or the source is reconstructed in every waveband with a colour regularization.
- `pixelization`: The source is reconstructed using an adaptive Voronoi mesh.
- `slam`: Using the Source, Light and Mass (SLAM) pipeline to perform lens modeling of multiple datasets simultaneously.
