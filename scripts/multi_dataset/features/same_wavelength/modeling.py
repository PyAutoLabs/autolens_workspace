"""
Modeling: Same Wavelength
=========================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/multi_dataset/features/same_wavelength/start_here.ipynb) for the shared concepts and a guide to the examples.

This script fits three `Imaging` exposures of a 'galaxy-scale' strong lens, observed at the same wavelength, with one
model where:

 - The lens galaxy's light is omitted (and is not present in the simulated data).
 - The lens galaxy's total mass distribution is an `Isothermal`; the external shear is an
   `ExternalShear` held in a `MassField`.
 - The source galaxy's light is an MGE.

The source looks the same in every exposure, because the wavelength does not change. The exposures are therefore fitted
with `AnalysisImagingJoint`, which solves for one set of source intensities using all of them together.

An example use case is fitting dithered HST exposures directly, instead of the single image made by drizzling them
together. Drizzling correlates the noise of neighbouring pixels, which fitting the exposures avoids.

This is an advanced script and assumes previous knowledge of the core **PyAutoLens** API for lens modeling. Thus,
certain parts of code are not documented to ensure the script is concise.

__Contents__

- **Pixel Scales:** If observed at the same wavelength, it is likely the datasets have the same pixel-scale.
- **Dataset & Mask:** Standard set up of the dataset and mask that is fitted.
- **Units:** The exposures must share one zero point and be in units of surface brightness.
- **Dataset Models:** Load the pointing offset and roll angle of each exposure.
- **Model:** Compose the lens model fitted to the data.
- **Analysis:** Create the Analysis object that fits all exposures together.
- **Search:** Configure the non-linear search used to fit the model.
- **Result:** Overview of the results of the model-fit.
- **Shared Source Mesh (Pixelization):** When to use a factor graph with `shared_preloads=True` instead.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path
import autofit as af
import autolens as al
import autolens.plot as aplt

"""
__Pixel Scales__

If observed at the same wavelength, it is likely the datasets have the same pixel-scale.

Nevertheless, we specify this as a list as there could be an exception.
"""
pixel_scales_list = [0.1, 0.1, 0.1]

"""
__Dataset__

Load and plot each exposure of the strong lens.
"""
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

for dataset in dataset_list:
    aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Mask__

Define a 3.0" circular mask, which includes the emission of the lens and source galaxies.

We use the same mask for every exposure. This is not absolutely necessary, but provides a more reliable analysis.
"""
mask_radius = 3.0

mask_list = [
    al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=mask_radius,
    )
    for dataset in dataset_list
]

dataset_list = [
    dataset.apply_mask(mask=mask) for dataset, mask in zip(dataset_list, mask_list)
]

for dataset in dataset_list:
    aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Units__

One source is fitted to every exposure, so a given source brightness must mean the same thing in each of them. When you
load your own data, make sure that all exposures:

 - Have the same photometric zero point.
 - Are in units of surface brightness, i.e. flux divided by the area of the pixel. This matters if pixel areas differ
   between exposures, or across one exposure because of distortion.

__Dataset Models__

The exposures were taken with slightly different pointings and roll angles. Each exposure's offset and rotation relative
to the first are known, and are loaded as a `DatasetModel`.

The `grid_offset` is where the centre of the first exposure appears in this exposure's grid, which is opposite in sign to
the shift of the telescope's pointing. If the sign is wrong for your own data, the residuals of every exposure but the
first show it.
"""
dataset_model_list = [
    al.from_json(file_path=Path(dataset_path, f"dataset_model_{i}.json"))
    for i in range(len(dataset_list))
]

for dataset_model in dataset_model_list:
    print(dataset_model.grid_offset, dataset_model.grid_rotation_angle)

"""
__Model__

We compose a lens model where:

 - The lens galaxy's total mass distribution is an `Isothermal`; the external shear is an
   `ExternalShear` held in a `MassField` [7 parameters].

 - The source galaxy's light is an MGE with 1 x 20 Gaussians [4 parameters].

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=11.
"""
# Lens:

mass = af.Model(al.mp.Isothermal)
lens = af.Model(al.Galaxy, redshift=0.5, mass=mass)

# Source:

bulge = al.model_util.mge_model_from(
    mask_radius=mask_radius,
    total_gaussians=20,
    gaussian_per_basis=1,
    centre_prior_is_uniform=False,
)

source = af.Model(al.Galaxy, redshift=1.0, bulge=bulge)

# Overall Lens Model:

field = af.Model(al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear))

base = af.Collection(
    galaxies=af.Collection(lens=lens, source=source),
    fields=field,
    dataset_model=af.Model(al.DatasetModel),
)

"""
The joint fit uses one copy of this model per exposure, in a collection called `datasets`.

A copy keeps the priors of the original, so every exposure has the same lens and source and the model still has 11 free
parameters. Only the `DatasetModel` differs, and it is fixed to the values loaded above.

If the offsets of your data are not known well enough, they can instead be fitted by giving `grid_offset` priors, as
shown in `features/dataset_offsets`. The first exposure must stay fixed, because it defines the frame of the lens model.
"""
model_list = []

for dataset_model in dataset_model_list:
    model_dataset = base.copy()
    model_dataset.dataset_model.grid_offset = dataset_model.grid_offset
    model_dataset.dataset_model.grid_rotation_angle = dataset_model.grid_rotation_angle

    model_list.append(model_dataset)

model = af.Collection(datasets=af.Collection(*model_list))

"""
The `info` of the model shows one entry per exposure, which share their free parameters.
"""
print(model.info)

"""
The same model can also be visualized as a figure, making its structure easier to understand at a glance.

The figure shows how the model is organized: which parameters belong to each component, and whether they are free, 
fixed, shared, linked by an expression, solved during the fit, or not configured. `model.info` provides the 
corresponding numerical details, including the prior assigned to each free parameter and the value of each fixed 
parameter.
"""
af.ModelPlotter(model).figure()

"""
__Analysis__

`AnalysisImagingJoint` takes the list of exposures. Each exposure is compared to the lens model with its own PSF,
noise-map, offset and rotation, but the intensities of the MGE Gaussians are solved once, from all exposures.

This differs from a `FactorGraphModel` of `AnalysisImaging` objects (see `multi_dataset/modeling.py`), where every
dataset solves for its own intensities. That is the right choice at different wavelengths, where the source's brightness
changes. At one wavelength it would let the source differ between exposures for no physical reason.
"""
analysis = al.AnalysisImagingJoint(dataset_list=dataset_list, use_jax=True)

"""
__Search__

The model is fitted to the data using the nested sampling algorithm Nautilus (see `start_here.py` for a 
full description).
"""
search = af.Nautilus(
    path_prefix=Path("multi_dataset", "modeling"),
    name="same_wavelength",
    unique_tag=dataset_name,
    n_live=100,
    n_batch=50,  # GPU lens model fits are batched and run simultaneously, see VRAM section below.
    live_visual_update=False,  # Set True to open a live matplotlib window (script) or refresh a Jupyter cell (notebook).
)

"""
__Model-Fit__
"""
result = search.fit(model=model, analysis=analysis)

"""
__Result__

One analysis was fitted, so there is one `Result`. Its instance has an entry for every exposure, and the lens is the same in
all of them.
"""
instance = result.max_log_likelihood_instance

print(instance.datasets[0].galaxies.lens.mass.einstein_radius)
print(instance.datasets[1].galaxies.lens.mass.einstein_radius)

"""
The fit to each exposure is in `fit_list`. Inspect every one of them: an exposure with a bad offset, PSF or noise-map
shows residuals that the others do not.
"""
for fit in result.max_log_likelihood_fit.fit_list:
    aplt.subplot_fit_imaging(fit=fit)

"""
The tracer is in the frame of the first exposure, and its light profiles have the intensities solved from all of them.
"""
aplt.subplot_tracer(
    tracer=result.max_log_likelihood_tracer, grid=dataset_list[0].grids.lp
)

"""
The `Samples` object has the dimensions of the overall non-linear search (in this case N=11). 
"""
aplt.corner_anesthetic(samples=result.samples)

"""
__Shared Source Mesh (Pixelization)__

The example `features/same_wavelength/pixelization.py` reconstructs the source on a Delaunay mesh from all exposures
together. For exposures at the same wavelength, this is the recommended way to use a pixelization.

There is a second option, which gives every dataset its own reconstruction on one shared mesh. It is a factor graph of 
`AnalysisImaging` objects with `shared_preloads=True`:

    analysis_list = [
        al.AnalysisImaging(
            dataset=dataset,
            adapt_images=adapt_images,  # image-mesh pixelizations (e.g. `Overlay` + `Delaunay`) use adapt images
            shared_preloads=True,
        )
        for dataset in dataset_list
    ]

The first dataset ray-traces the mesh once per likelihood evaluation, and every other dataset uses that mesh. Without
`shared_preloads=True`, each dataset builds its own mesh, and their reconstructions cannot be compared pixel by pixel.

Use this option when the source is allowed to differ between datasets:

 - The datasets are at different wavelengths.
 - You want to check exposures against each other, because differences between their reconstructions reveal errors in the
   offsets or PSFs.

Each dataset still builds its own mapping, curvature and regularization matrices, because these depend on its own PSF,
pixel offsets and (for adaptive schemes) data.

In both options the mesh is defined in the frame of the first dataset, and offsets are given by each dataset's
`DatasetModel`. For precise work, the offsets of the other datasets can be free parameters with Gaussian priors, whose
width is the measured error of the alignment (typically ~0.1-0.3 pixels for HST/JWST).

Checkout `autolens_workspace/*/guides/results` for a full description of analysing results.
"""
