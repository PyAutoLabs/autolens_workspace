"""
Pixelization: Same Wavelength
=============================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/multi_dataset/features/same_wavelength/start_here.ipynb) for the shared concepts and a guide to the examples.

This script reconstructs one source from three `Imaging` exposures of a strong lens observed at the same wavelength. The
source is reconstructed on a Delaunay mesh, and every exposure keeps its own PSF, noise-map, pointing offset and roll
angle.

Dithered exposures sample the lensed arcs at different sub-pixel positions, so together they constrain the source better
than any one of them.

This is an advanced script and assumes previous knowledge of the core **PyAutoLens** API for lens modeling. In
particular, read `imaging/features/pixelization/delaunay.py` first, which describes the Delaunay mesh.

__Contents__

- **Dataset & Mask:** Standard set up of the exposures and masks that are fitted.
- **Dataset Models:** Load the pointing offset and roll angle of each exposure.
- **Image Mesh:** Create the Delaunay mesh, in the frame of the first exposure.
- **Fit:** Fit all exposures with one source reconstruction, using a `FitImagingJoint`.
- **Reconstruction Noise:** Compare the reconstruction's errors to those from one exposure.
- **Model:** Compose the lens model fitted to the data.
- **Analysis:** Create the Analysis object that fits all exposures together.
- **Search:** Configure the non-linear search used to fit the model.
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

Load and plot each exposure of the strong lens.
"""
pixel_scales_list = [0.1, 0.1, 0.1]

dataset_type = "multi_dataset"
dataset_label = "imaging"
dataset_name = "same_wavelength_exposures"

dataset_path = Path("dataset") / dataset_type / dataset_label / dataset_name

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running the corresponding
simulator script. This ensures that all example scripts can be run without manually simulating data first.
"""
al.util.dataset.simulate_if_needed(
    dataset_path,
    simulator="scripts/multi_dataset/features/same_wavelength/simulator.py",
)

dataset_list = [
    al.Imaging.from_fits(
        data_path=Path(dataset_path, f"image_{i}.fits"),
        psf_path=Path(dataset_path, f"psf_{i}.fits"),
        noise_map_path=Path(dataset_path, f"noise_map_{i}.fits"),
        pixel_scales=pixel_scales,
    )
    for i, pixel_scales in enumerate(pixel_scales_list)
]

"""
__Mask__

Define a 3.0" circular mask, which includes the emission of the source galaxy, and apply it to every exposure.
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
__Dataset Models__

Each exposure's offset and rotation relative to the first are known, and are loaded as a `DatasetModel`. See `modeling.py` for the
sign of the offsets.

As in `modeling.py`, the exposures must share one zero point and be in units of surface brightness.
"""
dataset_model_list = [
    al.from_json(file_path=Path(dataset_path, f"dataset_model_{i}.json"))
    for i in range(len(dataset_list))
]

"""
__Image Mesh__

The vertices of the Delaunay mesh are computed in the image-plane of the first exposure, which is the reference.
They are ray-traced to the source-plane once, and every exposure uses the resulting mesh.

This is what makes a joint reconstruction possible: source pixel 10 is the same place in the source for all exposures.
"""
edge_pixels_total = 30

image_mesh = al.image_mesh.Overlay(shape=(26, 26), edge_pixels=edge_pixels_total)

image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(
    mask=dataset_list[0].mask,
)

mesh = al.mesh.Delaunay(
    pixels=image_plane_mesh_grid.shape[0] - edge_pixels_total,
    zeroed_pixels=edge_pixels_total,
)

"""
__Fit__

Before modeling, we fit the exposures with the true lens model, to show what a joint fit does.

Every exposure has the same tracer. Only the first needs `AdaptImages`, because it provides the mesh for them all.
"""
lens = al.Galaxy(
    redshift=0.5,
    mass=al.mp.Isothermal(
        centre=(0.0, 0.0),
        einstein_radius=1.6,
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
    ),
)

field = al.MassField(
    redshift=0.5,
    shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.05),
)

source = al.Galaxy(
    redshift=1.0,
    pixelization=al.Pixelization(
        mesh=mesh, regularization=al.reg.ConstantSplit(coefficient=1.0)
    ),
)

tracer = al.Tracer(galaxies=[lens, source], fields=[field])

adapt_images = al.AdaptImages(
    galaxy_image_plane_mesh_grid_dict={source: image_plane_mesh_grid}
)

fit = al.FitImagingJoint(
    dataset_list=dataset_list,
    tracer_list=[tracer] * len(dataset_list),
    dataset_model_list=dataset_model_list,
    adapt_images_list=[adapt_images, None, None],
)

"""
The joint fit has one `log_evidence`. It is not the sum of the evidence of separate fits, because there is only one source
reconstruction to regularize.
"""
print(f"Log evidence: {fit.log_evidence}")

"""
The fit to each exposure is in `fit_list`. All of them show the same source reconstruction, and all should fit their data
to the noise.
"""
for fit_exposure in fit.fit_list:
    aplt.subplot_fit_imaging(fit=fit_exposure)

    chi_squared = np.sum(np.array(fit_exposure.chi_squared_map.array))

    print(f"Chi-squared per pixel: {chi_squared / fit_exposure.mask.pixels_in_mask}")

"""
__Reconstruction Noise__

The reconstruction from all exposures is less noisy than the one from the first exposure alone. We compare the median
error of their source pixels, leaving out the edge pixels, which are fixed to zero.
"""


def median_error_from(inversion):
    mapper = inversion.cls_list_from(cls=al.Mapper)[0]
    error = np.array(inversion.reconstruction_noise_map_dict[mapper])

    return np.median(error[:-edge_pixels_total])


fit_single = al.FitImaging(
    dataset=dataset_list[0], tracer=tracer, adapt_images=adapt_images
)

print(f"Median error, one exposure: {median_error_from(fit_single.inversion)}")
print(
    f"Median error, all exposures: "
    f"{median_error_from(fit.inversion.group_inversion_list[0])}"
)

"""
__Model__

We compose a lens model where:

 - The lens galaxy's total mass distribution is an `Isothermal`; the external shear is an
   `ExternalShear` held in a `MassField` [7 parameters].

 - The source galaxy's light uses the `Delaunay` mesh above with a `ConstantSplit` regularization [1 parameter].

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=8.

As in `modeling.py`, there is one copy of the model per exposure. They share all free parameters and differ only in their
fixed `DatasetModel`.
"""
base = af.Collection(
    galaxies=af.Collection(
        lens=af.Model(al.Galaxy, redshift=0.5, mass=al.mp.Isothermal),
        source=af.Model(
            al.Galaxy,
            redshift=1.0,
            pixelization=af.Model(
                al.Pixelization, mesh=mesh, regularization=al.reg.ConstantSplit
            ),
        ),
    ),
    fields=af.Model(al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear)),
    dataset_model=af.Model(al.DatasetModel),
)

model_list = []

for dataset_model in dataset_model_list:
    model_dataset = base.copy()
    model_dataset.dataset_model.grid_offset = dataset_model.grid_offset
    model_dataset.dataset_model.grid_rotation_angle = dataset_model.grid_rotation_angle

    model_list.append(model_dataset)

model = af.Collection(datasets=af.Collection(*model_list))

print(model.info)

"""
__Position Likelihood__

A pixelized source can fit the data with an unphysical lens model which barely deflects the light. As in
`imaging/features/pixelization/modeling.py`, we prevent this by penalizing models where the multiple images of the source
do not trace close to one another. The positions are in the frame of the first exposure.
"""
positions = al.PointSolver.for_grid(
    grid=al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.1),
    pixel_scale_precision=0.001,
    magnification_threshold=0.1,
).solve(tracer=tracer, source_plane_coordinate=(0.0, 0.0))

positions_likelihood = al.PositionsLH(positions=positions, threshold=0.3)

"""
__Analysis__

The mesh is paired with the source galaxy by its name in the model of the first exposure.
"""
adapt_images = al.AdaptImages(
    galaxy_name_image_plane_mesh_grid_dict={
        "('galaxies', 'source')": image_plane_mesh_grid
    }
)

analysis = al.AnalysisImagingJoint(
    dataset_list=dataset_list,
    adapt_images_list=[adapt_images, None, None],
    positions_likelihood_list=[positions_likelihood],
    use_jax=True,
)

"""
__Search__

The model is fitted to the data using the nested sampling algorithm Nautilus (see `start_here.py` for a
full description).
"""
search = af.Nautilus(
    path_prefix=Path("multi_dataset", "features"),
    name="same_wavelength_pixelization",
    unique_tag=dataset_name,
    n_live=100,
    n_batch=20,  # GPU lens model fits are batched and run simultaneously, see VRAM section of `imaging/modeling.py`.
    live_visual_update=False,  # Set True to open a live matplotlib window (script) or refresh a Jupyter cell (notebook).
)

"""
__Model-Fit__
"""
result = search.fit(model=model, analysis=analysis)

"""
__Result__

The result has one source reconstruction, which is shown in the fit to every exposure.
"""
for fit_exposure in result.max_log_likelihood_fit.fit_list:
    aplt.subplot_fit_imaging(fit=fit_exposure)

aplt.corner_anesthetic(samples=result.samples)

"""
Figures of the joint fit are in the `image` folder of the search's output:

 - `fit_combined.png`: one row per exposure (data, model and residuals), with the one source they share at the top
   right.
 - `fit_stack.png`: the same panels for the stack of every exposure, with their shifts and rotations undone.
 - `footprints.png`: the outline of each exposure's mask, in the frame of the first.
 - `inversion_joint.png`: the reconstruction, its errors, its regularization and the mesh.
 - `dataset_0/fit.png`, `dataset_1/fit.png`, ...: the fit to each exposure.

Checkout `autolens_workspace/*/guides/results` for a full description of analysing results.
"""
