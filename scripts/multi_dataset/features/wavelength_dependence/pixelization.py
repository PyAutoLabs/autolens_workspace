"""
Pixelization: Wavelength Dependence
===================================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/multi_dataset/features/wavelength_dependence/start_here.ipynb) for the shared concepts and a guide to the examples.

This script reconstructs the source of a strong lens in three wavebands at once. There is one reconstruction per band, all
on the same Delaunay mesh, and a colour regularization which prefers that they have the same shape.

A source is often bright in some bands and faint in others. The colour regularization uses the bright bands to decide
where the light of a faint band goes, unless the faint band's data disagree.

This is an advanced script and assumes previous knowledge of the core **PyAutoLens** API for lens modeling. In
particular, read `imaging/features/pixelization/delaunay.py` first, which describes the Delaunay mesh, and
`multi_dataset/features/same_wavelength/pixelization.py`, which describes joint fits.

__Contents__

- **Dataset & Mask:** Standard set up of the datasets and masks that are fitted.
- **Image Mesh:** Create the Delaunay mesh, which every band uses.
- **Colour Regularization:** How the reconstructions of different bands are linked.
- **Model:** Compose the lens model, with one source reconstruction per band.
- **Analysis:** Create the Analysis object that fits all bands together.
- **Fit:** Compare the reconstructions with and without the colour regularization, for the true lens model.
- **Search:** Configure the non-linear search used to fit the model.
- **Run Time:** How the time of a fit depends on the number of bands.
- **Result:** Overview of the results of the model-fit.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path
import autofit as af
import autolens as al
import autolens.plot as aplt
import numpy as np

"""
__Dataset__

Load and plot each waveband of the strong lens.

The source is brightest in the g band, half as bright in the r band and fourteen times fainter in the I band.
"""
waveband_list = ["g", "r", "I"]
pixel_scales_list = [0.08, 0.12, 0.12]

dataset_type = "multi_dataset"
dataset_label = "imaging"
dataset_name = "wavelength_dependence"

dataset_path = Path("dataset") / dataset_type / dataset_label / dataset_name

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running the corresponding
simulator script. This ensures that all example scripts can be run without manually simulating data first.
"""
al.util.dataset.simulate_if_needed(
    dataset_path,
    simulator="scripts/multi_dataset/features/wavelength_dependence/simulator.py",
)

dataset_list = [
    al.Imaging.from_fits(
        data_path=Path(dataset_path, f"{waveband}_data.fits"),
        psf_path=Path(dataset_path, f"{waveband}_psf.fits"),
        noise_map_path=Path(dataset_path, f"{waveband}_noise_map.fits"),
        pixel_scales=pixel_scales,
    )
    for waveband, pixel_scales in zip(waveband_list, pixel_scales_list)
]

"""
__Mask__

Define a 3.0" circular mask, which includes the emission of the lens and source galaxies, and apply it to every band.
"""
mask_radius = 3.0

dataset_list = [
    dataset.apply_mask(
        mask=al.Mask2D.circular(
            shape_native=dataset.shape_native,
            pixel_scales=dataset.pixel_scales,
            radius=mask_radius,
        )
    )
    for dataset in dataset_list
]

for dataset in dataset_list:
    aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Image Mesh__

The vertices of the Delaunay mesh are computed in the image-plane of the first band, which is the reference, and are
ray-traced to the source-plane once. Every band uses the resulting mesh, so source pixel 10 is the same place in the
source for all bands and the reconstructions can be compared pixel by pixel.

Choose a band where the source is bright and well resolved as the first.
"""
edge_pixels_total = 30

image_mesh = al.image_mesh.Overlay(shape=(22, 22), edge_pixels=edge_pixels_total)

image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(
    mask=dataset_list[0].mask,
)

mesh = al.mesh.Delaunay(
    pixels=image_plane_mesh_grid.shape[0] - edge_pixels_total,
    zeroed_pixels=edge_pixels_total,
)

"""
__Colour Regularization__

Each band's reconstruction is smoothed by its own regularization, as for a single dataset. The `ColourDifference` adds a
penalty on the difference between one band's reconstruction and the next, after dividing each by the `flux_scale` of its
band:

 - The `flux_scale_list` has one value per band. The first is fixed to 1.0, so the others are the brightness of the
   source relative to the first band: its colour.

 - The `coefficient` is the strength of the penalty. For a value of zero the bands are independent. For a very large
   value they all have the same shape, and differ only in brightness.

Both can be free parameters. The Bayesian evidence then decides how similar the bands are, in the same way that it
decides how smooth a source is. A source whose colour changes across it, such as a red bulge in a blue disk, is fitted by a
lower coefficient.

__Model__

We compose a lens model where:

 - The lens galaxy's light is a linear `Sersic` whose shape is fixed. Its `intensity` is solved for in every band.

 - The lens galaxy's total mass distribution is an `Isothermal`; the external shear is an
   `ExternalShear` held in a `MassField` [7 parameters].

 - The source galaxy's light uses the `Delaunay` mesh above, with a `ConstantSplit` regularization for each band
   [3 parameters].

 - The `ColourDifference` has a free coefficient and two free flux scales [3 parameters].

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=13.

The lens light's shape is fixed to its true value to keep this example simple. For real data it comes from an earlier fit,
as in `multi_dataset/features/slam/joint.py`.

There is one copy of the model per band, in `datasets`. They share the lens, and each has its own regularization, because
the bands differ in brightness and noise. The colour regularization is in `cross_regularization`, and has the name of the
galaxy whose source is reconstructed.
"""


def model_from(mass, shear, regularization_list, colour=None):
    base = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=0.5,
                bulge=al.lp_linear.Sersic(
                    centre=(0.0, 0.0),
                    ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
                    effective_radius=0.8,
                    sersic_index=4.0,
                ),
                mass=mass,
            ),
            source=af.Model(
                al.Galaxy,
                redshift=1.0,
                pixelization=af.Model(
                    al.Pixelization, mesh=mesh, regularization=al.reg.ConstantSplit
                ),
            ),
        ),
        fields=af.Model(al.MassField, redshift=0.5, shear=shear),
    )

    model_list = []

    for regularization in regularization_list:
        model_band = base.copy()
        model_band.galaxies.source.pixelization.regularization = regularization

        model_list.append(model_band)

    model = af.Collection(datasets=af.Collection(*model_list))

    if colour is not None:
        model.cross_regularization = af.Collection(source=colour)

    return model


"""
__Analysis__

One `AnalysisImagingJoint` fits every band. The `band_list` says which band each dataset belongs to: datasets of the same
band would share one reconstruction, which is how several exposures in several bands are fitted.

Only the first band needs `AdaptImages`, because it provides the mesh for them all.
"""
adapt_images = al.AdaptImages(
    galaxy_name_image_plane_mesh_grid_dict={
        "('galaxies', 'source')": image_plane_mesh_grid
    }
)


def analysis_from(use_jax, **kwargs):
    return al.AnalysisImagingJoint(
        dataset_list=dataset_list,
        band_list=waveband_list,
        adapt_images_list=[adapt_images, None, None],
        use_jax=use_jax,
        **kwargs,
    )


"""
__Fit__

Before modeling, we fit the bands with the true lens model, to show what the colour regularization does.
"""
mass_true = al.mp.Isothermal(
    centre=(0.0, 0.0),
    einstein_radius=1.6,
    ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
)

shear_true = al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.05)

tracer_list = [
    al.from_json(file_path=Path(dataset_path, f"{waveband}_tracer.json"))
    for waveband in waveband_list
]

intensity_list = [tracer.galaxies[1].bulge.intensity for tracer in tracer_list]

flux_scale_list = [intensity / intensity_list[0] for intensity in intensity_list]


def fit_from(colour):
    model = model_from(
        mass=mass_true,
        shear=shear_true,
        regularization_list=[al.reg.ConstantSplit(coefficient=1.0)] * 3,
        colour=colour,
    )

    analysis = analysis_from(use_jax=False)

    return analysis.fit_from(instance=model.instance_from_prior_medians())


fit_independent = fit_from(colour=None)

fit_colour = fit_from(
    colour=al.reg.ColourDifference(coefficient=30.0, flux_scale_list=flux_scale_list)
)

"""
The evidence is higher with the colour regularization, because all bands of the simulated source have the same shape.
"""
print(f"Log evidence, independent bands: {fit_independent.log_evidence}")
print(f"Log evidence, colour regularization: {fit_colour.log_evidence}")

"""
The bands should all still fit their data to the noise.
"""
for waveband, fit_band in zip(waveband_list, fit_colour.fit_list):
    aplt.subplot_fit_imaging(fit=fit_band)

    chi_squared = np.sum(np.array(fit_band.chi_squared_map.array))

    print(
        f"Chi-squared per pixel, {waveband} band: "
        f"{chi_squared / fit_band.mask.pixels_in_mask}"
    )

"""
We compare each reconstruction to the true source, leaving out the edge pixels, which are fixed to zero.

The g band barely changes, because its own data already constrain it well. The I band improves by the largest factor.
"""


def source_error_from(fit, index):
    inversion = fit.fit_list[index].inversion
    mapper = inversion.cls_list_from(cls=al.Mapper)[0]

    source = np.array(inversion.reconstruction_dict[mapper])
    source_true = np.array(
        tracer_list[index]
        .galaxies[1]
        .bulge.image_2d_from(
            grid=al.Grid2DIrregular(mapper.source_plane_mesh_grid.array)
        )
    )

    residuals = (source - source_true)[:-edge_pixels_total]

    return np.sqrt(np.mean(residuals**2)) / intensity_list[index]


for i, waveband in enumerate(waveband_list):
    print(
        f"Source error, {waveband} band: {source_error_from(fit_independent, i):.3f} (independent), "
        f"{source_error_from(fit_colour, i):.3f} (colour regularization)"
    )

"""
__Position Likelihood__

A pixelized source can fit the data with an unphysical lens model which barely deflects the light. As in
`imaging/features/pixelization/modeling.py`, we prevent this by penalizing models where the multiple images of the source
do not trace close to one another.
"""
positions = al.PointSolver.for_grid(
    grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.1),
    pixel_scale_precision=0.001,
    magnification_threshold=0.1,
).solve(tracer=tracer_list[0], source_plane_coordinate=(0.0, 0.0))

positions_likelihood = al.PositionsLH(positions=positions, threshold=0.3)

"""
__Search__

The lens model is now fitted with all of its parameters free.

The flux scales have priors which are uniform in their logarithm, because a source can be much brighter or fainter in one
band than in another.

The model is fitted to the data using the nested sampling algorithm Nautilus (see `start_here.py` for a
full description).
"""
colour = af.Model(
    al.reg.ColourDifference,
    flux_scale_list=[
        1.0,
        af.LogUniformPrior(lower_limit=0.01, upper_limit=100.0),
        af.LogUniformPrior(lower_limit=0.01, upper_limit=100.0),
    ],
)

model = model_from(
    mass=af.Model(al.mp.Isothermal),
    shear=af.Model(al.mp.ExternalShear),
    regularization_list=[af.Model(al.reg.ConstantSplit) for _ in waveband_list],
    colour=colour,
)

print(model.info)

search = af.Nautilus(
    path_prefix=Path("multi_dataset", "features"),
    name="wavelength_dependence_pixelization",
    unique_tag=dataset_name,
    n_live=100,
    n_batch=20,  # GPU lens model fits are batched and run simultaneously, see VRAM section of `imaging/modeling.py`.
    live_visual_update=False,  # Set True to open a live matplotlib window (script) or refresh a Jupyter cell (notebook).
)

"""
__Run Time__

With a colour regularization the bands are solved as one system of equations, whose size is the number of source pixels
times the number of bands. The time to solve it grows with the cube of its size, so three bands take up to 27 times as
long to solve as one.

Two to four bands with a few hundred source pixels are practical. For more bands or a finer mesh, fit the lens model to
two or three bands first, then use a single fit like the one above to reconstruct the rest.

Without a `cross_regularization` the bands are solved one at a time, which is much faster.

__Model-Fit__
"""
result = search.fit(
    model=model,
    analysis=analysis_from(
        use_jax=True, positions_likelihood_list=[positions_likelihood]
    ),
)

"""
__Result__

The result has the source reconstruction of every band, on the one mesh.
"""
for waveband, reconstruction in result.source_reconstruction_dict.items():
    print(f"Brightest source pixel, {waveband} band: {np.max(reconstruction)}")

"""
The colour of the source is in the flux scales of the maximum log likelihood model.
"""
print(list(result.instance.cross_regularization.source.flux_scale_list))

aplt.corner_anesthetic(samples=result.samples)

"""
Figures of the joint fit are in the `image` folder of the search's output:

 - `fit_combined.png`: one row per band (data, model and residuals), ending with its source.
 - `source_colour.png`: the source in every band, above its ratio to the first band's. The ratio is a map of the source's
   colour, and is only drawn where both bands detect the source.
 - `inversion_joint.png`: the reconstruction of the first band, its errors, its regularization and the mesh.
 - `dataset_0/fit.png`, `dataset_1/fit.png`, ...: the fit to each band.

Checkout `autolens_workspace/*/guides/results` for a full description of analysing results.
"""
