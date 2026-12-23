"""
Simulator: Same Wavelength
==========================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/multi_dataset/features/same_wavelength/start_here.ipynb) for the shared concepts and a guide to the examples.

This script simulates multiple `Imaging` datasets of a 'galaxy-scale' strong lens where:

 - The lens galaxy's total mass distribution is an `Isothermal`; the external shear is an
   `ExternalShear` held in a `MassField`.
 - The source galaxy's light is a `SersicCore`.
 - Each exposure has its own pointing offset and roll angle.

Unlike other `multi_dataset` simulators, all datasets are at the same wavelength and therefore the source does not change
its appearance in each dataset.

This dataset demonstrates how PyAutoLens's multi-dataset modeling tools can also simultaneously analyse datasets
observed at the same wavelength.

An example use case might be analysing undithered HST images before they are combined via the multidrizzing process,
to remove correlated noise in the data.

__Contents__

- **Dataset Paths:** Overview of dataset paths for this example.
- **Exposures:** The pointing offset and roll angle of each exposure.
- **Simulate:** If observed at the same wavelength, it is likely the datasets have the same pixel-scale.
- **Ray Tracing:** Setup the lens galaxy's mass (SIE+Shear) for this simulated lens.
- **Output:** Output each simulated dataset to the dataset path as .fits files, with a tag giving the index of its exposure.
- **Visualize:** Output a subplot of the simulated dataset, the image and the tracer's quantities to the dataset.
- **Dataset Models:** Output the offset and roll angle of each exposure to .json files.
- **Tracer json:** Save the `Tracer` in the dataset folder as a .json file, ensuring the true light profiles, mass.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path
import autolens as al
import autolens.plot as aplt

"""
__Dataset Paths__
"""
dataset_type = "multi_dataset"
dataset_label = "imaging"
dataset_name = "same_wavelength_exposures"

dataset_path = Path("dataset") / dataset_type / dataset_label / dataset_name

"""
__Simulate__

If observed at the same wavelength, it is likely the datasets have the same pixel-scale.

Nevertheless, we specify this as a list as there could be an exception.
"""
pixel_scales_list = [0.1, 0.1, 0.1]

"""
__Exposures__

Telescopes shift their pointing by a fraction of a pixel between exposures ("dithering"), so that together the exposures
sample the image more finely than any one of them. The roll angle can also change slightly.

Each exposure's offset (in arc-seconds) and rotation (in degrees, counter-clockwise) are stored in a `DatasetModel`. The
first exposure is the reference, which has neither.

A position `p` in an exposure's own grid is at `R(p - grid_offset)` in the first exposure's grid, where `R` is the
rotation. `grid_offset` is therefore where the centre of the first exposure appears in this exposure's grid. This is
opposite in sign to the shift of the telescope's pointing.
"""
dataset_model_list = [
    al.DatasetModel(),
    al.DatasetModel(grid_offset=(0.05, -0.03), grid_rotation_angle=0.5),
    al.DatasetModel(grid_offset=(-0.03, 0.05), grid_rotation_angle=-0.5),
]

"""
The lens is simulated on a grid transformed by the exposure's `DatasetModel`. A fit applies the same transform, so the
two cannot disagree about its sign or the order of the offset and rotation.
"""
grid_list = []

for pixel_scales, dataset_model in zip(pixel_scales_list, dataset_model_list):
    grid = al.Grid2D.uniform(
        shape_native=(150, 150),
        pixel_scales=pixel_scales,
    )

    over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=grid,
        sub_size_list=[32, 8, 2],
        radial_list=[0.3, 0.6],
        centre_list=[(0.0, 0.0)],
    )

    grid = grid.apply_over_sampling(over_sample_size=over_sample_size)

    grid_list.append(dataset_model.transformed_grid_from(grid=grid))


"""
Simulate simple Gaussian PSFs for the images, which we assume slightly vary (e.g. due to different bserving conditions
for each image)
"""
sigma_list = [0.09, 0.11, 0.1]

psf_list = [
    al.Convolver.from_gaussian(
        convolve_over_sample_size=1,
        shape_native=(11, 11),
        sigma=sigma,
        pixel_scales=pixel_scales,
    )
    for pixel_scales, sigma in zip(pixel_scales_list, sigma_list)
]

"""
Create separate simulators for the images, which we will assume have slightly different exposure times and background
sky levels.
"""
exposure_time_list = [300.0, 350.0, 320.0]
background_sky_level_list = [0.1, 0.12, 0.11]

simulator_list = [
    al.SimulatorImaging(
        exposure_time=exposure_time,
        psf=psf,
        background_sky_level=background_sky_level,
        add_poisson_noise_to_data=True,
    )
    for psf, exposure_time, background_sky_level in zip(
        psf_list, exposure_time_list, background_sky_level_list
    )
]


"""
__Ray Tracing__

Setup the lens galaxy's mass (SIE+Shear) for this simulated lens.
"""
lens_galaxy = al.Galaxy(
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

"""
__Ray Tracing__

The source galaxy is observed at the same wavelength in each image thus its intensity does not vary across the datasets.
"""
source_galaxy = al.Galaxy(
    redshift=1.0,
    bulge=al.lp.SersicCore(
        centre=(0.0, 0.0),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
        intensity=4.0,
        effective_radius=0.1,
        sersic_index=1.0,
    ),
)

"""
Use these galaxies to setup tracers at each waveband, which will generate each image for the simulated `Imaging` 
dataset.
"""
tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy], fields=[field])

"""
Lets look at the tracer`s image, this is the image we'll be simulating.
"""
for grid in grid_list:
    aplt.plot_array(array=tracer.image_2d_from(grid=grid), title="Image")

"""
Pass the simulator a tracer, which creates the image which is simulated as an imaging dataset.
"""
dataset_list = [
    simulator.via_tracer_from(tracer=tracer, grid=grid)
    for grid, simulator in zip(grid_list, simulator_list)
]

"""
Plot the simulated `Imaging` dataset before outputting it to fits.
"""
for dataset in dataset_list:
    aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Output__

Output each simulated dataset to the dataset path as .fits files, with a tag giving the index of its exposure.
"""
for i, dataset in enumerate(dataset_list):
    aplt.fits_imaging(
        dataset=dataset,
        data_path=Path(dataset_path, f"image_{i}.fits"),
        psf_path=Path(dataset_path, f"psf_{i}.fits"),
        noise_map_path=Path(dataset_path, f"noise_map_{i}.fits"),
        overwrite=True,
    )

"""
__Visualize__

Output a subplot of the simulated dataset, the image and the tracer's quantities to the dataset path as .png files.
"""
for i, dataset in enumerate(dataset_list):
    aplt.subplot_imaging_dataset(dataset=dataset)
    aplt.plot_array(array=dataset.data, title="Data")

for i, grid in enumerate(grid_list):
    aplt.subplot_tracer(tracer=tracer, grid=grid)
    aplt.subplot_galaxies_images(tracer=tracer, grid=grid)

"""
__Dataset Models__

Output each exposure's `DatasetModel`, which the modeling scripts load. For real data the offsets and roll angles come from
the data reduction. Check their sign against the definition above.
"""
for i, dataset_model in enumerate(dataset_model_list):
    al.output_to_json(
        obj=dataset_model,
        file_path=Path(dataset_path, f"dataset_model_{i}.json"),
    )

"""
__Tracer json__

Save the `Tracer` in the dataset folder as a .json file, ensuring the true light profiles, mass profiles and galaxies
are safely stored and available to check how the dataset was simulated in the future. 

This can be loaded via the method `tracer = al.from_json()`.
"""
al.output_to_json(
    obj=tracer,
    file_path=Path(dataset_path, "tracer.json"),
)

"""
The dataset can be viewed in the folder `autolens_workspace/dataset/multi_dataset/imaging/same_wavelength_exposures`.
"""
