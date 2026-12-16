"""
Simulator: Mass Sheet Frame
===========================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/imaging/features/advanced/mass_stellar_dark/start_here.ipynb) for the shared concepts and a guide to the examples.

This script simulates a strong lens whose mass is made of stars and a dark matter halo with a free inner slope (a
gNFW profile). Half of the mass inside 1.2", close to the Einstein radius, is dark matter.

The lens is simulated in ordinary physical units. It is fitted by the example script
`autolens_workspace/scripts/imaging/features/advanced/mass_stellar_dark/mass_sheet_frame.py`, which uses a
`MassSheetFrame` and then converts its results back to physical units.

The source is bright and the pixels are small (0.05"), because the split between stars and dark matter comes from
small changes of the lensed images.

__Contents__

- **Model:** The lens and source which are simulated.
- **Dataset Paths:** The `dataset_type` describes the type of data being simulated and `dataset_name` gives it a name.
- **Simulate:** Simulate the image using a (y,x) grid with the adaptive over sampling scheme.
- **Ray Tracing:** Set up the lens galaxy's light and mass, the external shear and the source galaxy's light.
- **Output:** Output the simulated dataset to the dataset path as .fits files.
- **Visualize:** Output a subplot of the simulated dataset, the image and the tracer's quantities to the dataset path.
- **Tracer json:** Save the `Tracer` in the dataset folder as a .json file, so the true values can be checked later.

__Model__

This script simulates `Imaging` of a 'galaxy-scale' strong lens where:

 - The lens galaxy's light is a `Sersic`.
 - The lens galaxy's stellar mass is a `SersicApertureMass` with the same shape as its light.
 - The lens galaxy's dark matter is a `gNFWApertureMassSph` with an inner slope of 1.3.
 - The external shear is an `ExternalShear` held in a `MassField`.
 - The source galaxy's light is a `SersicCore`.

__Start Here Notebook__

If any code in this script is unclear, refer to the `imaging/simulator.ipynb` notebook.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path
import numpy as np
import autolens as al
import autolens.plot as aplt

"""
__Dataset Paths__

The `dataset_type` describes the type of data being simulated and `dataset_name` gives it a descriptive name.
"""
dataset_type = "imaging"
dataset_name = "mass_stellar_dark_frame"
dataset_path = Path("dataset", dataset_type, dataset_name)

"""
__Simulate__

Simulate the image using a (y,x) grid with the adaptive over sampling scheme.
"""
grid = al.Grid2D.uniform(
    shape_native=(140, 140),
    pixel_scales=0.05,
)

over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=grid,
    sub_size_list=[32, 8, 2],
    radial_list=[0.3, 0.6],
    centre_list=[(0.0, 0.0)],
)

grid = grid.apply_over_sampling(over_sample_size=over_sample_size)

"""
Simulate a simple Gaussian PSF for the image.
"""
psf = al.Convolver.from_gaussian(
    convolve_over_sample_size=1,
    shape_native=(11, 11),
    sigma=0.05,
    pixel_scales=grid.pixel_scales,
)

"""
Create the simulator for the imaging data, which defines the exposure time, background sky, noise levels and psf.

The `noise_seed` makes every run of this script produce the same noise.
"""
simulator = al.SimulatorImaging(
    exposure_time=2000.0,
    psf=psf,
    background_sky_level=0.1,
    add_poisson_noise_to_data=True,
    noise_seed=1,
)

"""
__Ray Tracing__

Set up the lens galaxy's light and mass, the external shear and the source galaxy's light.

The stars and the dark matter are each given by their projected mass inside a circle of radius `theta_ap`, in angular
units (arcsec^2). A lens with an Einstein radius of `theta_ap` has a total of `pi * theta_ap**2`, so `f_dm` is the
fraction of the mass inside `theta_ap` which is dark matter.
"""
theta_ap = 1.2
f_dm = 0.5

mass_ap_total = np.pi * theta_ap**2

light_shape = {
    "centre": (0.0, 0.0),
    "ell_comps": al.convert.ell_comps_from(axis_ratio=0.85, angle=45.0),
    "effective_radius": 0.8,
    "sersic_index": 4.0,
}

lens_galaxy = al.Galaxy(
    redshift=0.5,
    bulge=al.lp.Sersic(intensity=1.0, **light_shape),
    stars=al.mp.SersicApertureMass(
        mass_ap=(1.0 - f_dm) * mass_ap_total, theta_ap=theta_ap, **light_shape
    ),
    dark=al.mp.gNFWApertureMassSph(
        centre=(0.0, 0.0),
        mass_ap=f_dm * mass_ap_total,
        inner_slope=1.3,
        scale_radius=10.0,
        theta_ap=theta_ap,
    ),
)

field = al.MassField(
    redshift=0.5,
    shear=al.mp.ExternalShear(gamma_1=-0.02, gamma_2=0.03),
)

source_galaxy = al.Galaxy(
    redshift=1.0,
    bulge=al.lp.SersicCore(
        centre=(0.05, 0.08),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
        intensity=4.0,
        effective_radius=0.1,
        sersic_index=1.0,
    ),
)

"""
Use these galaxies to setup a tracer, which will generate the image for the simulated `Imaging` dataset.
"""
tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy], fields=[field])
aplt.plot_array(array=tracer.image_2d_from(grid=grid), title="Image")

"""
We can then pass this simulator a tracer, which uses the tracer to create a ray-traced image which is simulated as
imaging dataset following the setup of the dataset.
"""
dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

"""
Plot the simulated `Imaging` dataset before outputting it to fits.
"""
aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Output__

Output the simulated dataset to the dataset path as .fits files.
"""
aplt.fits_imaging(
    dataset=dataset,
    data_path=dataset_path / "data.fits",
    psf_path=dataset_path / "psf.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    overwrite=True,
)

"""
__Visualize__

Output a subplot of the simulated dataset, the image and the tracer's quantities to the dataset path as .png files.
"""
aplt.subplot_imaging_dataset(dataset=dataset)
aplt.plot_array(array=dataset.data, title="Data")

aplt.subplot_tracer(
    tracer=tracer, grid=grid, output_path=dataset_path, output_format="png"
)
aplt.subplot_galaxies_images(
    tracer=tracer, grid=grid, output_path=dataset_path, output_format="png"
)

"""
__Tracer json__

Save the `Tracer` in the dataset folder as a .json file, ensuring the true light profiles, mass profiles and galaxies
are safely stored and available to check how the dataset was simulated in the future. The modeling script loads it to
print the true values beside the fitted ones.

This can be loaded via the method `tracer = al.from_json()`.
"""
al.output_to_json(
    obj=tracer,
    file_path=Path(dataset_path, "tracer.json"),
)

"""
The dataset can be viewed in the folder `autolens_workspace/dataset/imaging/mass_stellar_dark_frame`.
"""
