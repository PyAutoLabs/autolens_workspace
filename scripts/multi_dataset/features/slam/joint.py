"""
SLaM: Multi Wavelength Joint
============================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/multi_dataset/features/slam/start_here.ipynb) for the shared concepts and a guide to the examples.

This example shows how to use the SLaM pipeline to fit a lens at multiple wavelengths, with the source reconstructions of
the different wavebands linked by a colour regularization.

It fits the same data as `simultaneous.py`. There, every waveband has its own source reconstruction on its own mesh, and
only the lens model is shared. Here, every waveband's source is reconstructed on one mesh, in one joint fit, and the
reconstructions are drawn towards the same shape. This helps most when the source is much fainter in one waveband than in
another.

Read `multi_dataset/features/wavelength_dependence/pixelization.py` first, which describes the colour regularization.

The pipeline adapts the model to many datasets as follows:

- The first dataset is the astrometric reference and its sub-pixel offset is fixed at (0.0, 0.0). The sub-pixel offset of
  every other dataset is a free parameter in every stage.

- Each waveband has its own regularization, because the source's brightness and noise differ between them.

- The strength of the colour regularization and the flux scale of each waveband are free in the SOURCE PIX PIPELINE, and
  fixed to their inferred values in the LIGHT LP PIPELINE and MASS TOTAL PIPELINE.

__Contents__

- **Prerequisites:** Before reading this script, you should have familiarity with the following key concepts.
- **This Script:** The model and pipelines of this example.
- **Dataset:** Load, plot and mask the `Imaging` data.
- **Settings AutoFit:** The settings of autofit, which controls the output paths, parallelization, database use, etc.
- **Compute Setup:** One compute setup input, `"auto"`, passed to every stage, which picks its own fastest setup.
- **Redshifts:** The redshifts of the lens and source galaxies.
- **Joint Model:** Copy a model to every dataset, with an offset for each.
- **Adapt Images:** Adapt the source mesh and regularization to the result of an earlier stage.
- **SLaM Pipeline Functions:** Overview of slam pipeline functions for this example.
- **SLaM Pipeline:** Overview of slam pipeline for this example.
- **Result:** The source in every waveband.

__Prerequisites__

Before reading this script, you should have familiarity with the following key concepts:

- **SLaM**: The `guides/modeling/slam_start_here.ipynb` notebook describes the pipeline and its stages.
- **Joint fits**: `multi_dataset/features/same_wavelength/pixelization.py` describes the `AnalysisImagingJoint` object.

__This Script__

Using a SOURCE LP PIPELINE, SOURCE PIX PIPELINE, LIGHT LP PIPELINE and TOTAL MASS PIPELINE this SLaM modeling
script  fits `Imaging` datasets of a strong lens system where in the final model:

 - The lens galaxy's light is a bulge with Multiple Gaussian Expansion (MGE) light profile.
 - The lens galaxy's total mass distribution is a `PowerLaw`; the external shear is an
   `ExternalShear` held in a `MassField`.
 - The source galaxy's light is a `Pixelization` in every waveband, with a `ColourDifference` between them.

This modeling script uses the SLaM pipelines:

 `source_lp`
 `source_pix`
 `light_lp`
 `mass_total`

It does not include the SUBHALO PIPELINE, for which see `simultaneous.py`.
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

Load, plot and mask the `Imaging` data.

The first waveband is the reference. Its image is used to create the source mesh, so choose one where the source is
bright and well resolved.
"""
dataset_waveband_list = ["g", "r"]
pixel_scale_list = [0.12, 0.08]

dataset_name = "lens_sersic"
dataset_main_path = Path("dataset", "multi_dataset", "imaging", dataset_name)

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running the corresponding
simulator script. This ensures that all example scripts can be run without manually simulating data first.
"""
al.util.dataset.simulate_if_needed(
    dataset_main_path, simulator="scripts/multi_dataset/simulator.py"
)

mask_radius = 3.0

dataset_list = []

for dataset_waveband, pixel_scale in zip(dataset_waveband_list, pixel_scale_list):
    dataset = al.Imaging.from_fits(
        data_path=Path(dataset_main_path, f"{dataset_waveband}_data.fits"),
        noise_map_path=Path(dataset_main_path, f"{dataset_waveband}_noise_map.fits"),
        psf_path=Path(dataset_main_path, f"{dataset_waveband}_psf.fits"),
        pixel_scales=pixel_scale,
    )

    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=mask_radius,
    )

    dataset = dataset.apply_mask(mask=mask)

    over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=dataset.grid,
        sub_size_list=[4, 2, 2],
        radial_list=[0.3, 0.6],
        centre_list=[(0.0, 0.0)],
    )

    dataset = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)

    aplt.subplot_imaging_dataset(dataset=dataset)

    dataset_list.append(dataset)

"""
__Settings AutoFit__

The settings of autofit, which controls the output paths, parallelization, database use, etc.
"""
settings_search = af.SettingsSearch(
    path_prefix=Path("slam", "multi_dataset", "joint"),
    unique_tag=dataset_name,
    info=None,
    session=None,
    number_of_cores="auto",
)

"""
__Compute Setup__

The same compute setup input, `setup = "auto"`, is passed to the analysis of every stage below, and each stage picks the
fastest setup for its own model and your hardware. See `guides/advanced/auto_setup.py`.

`settings_search` also sets `number_of_cores="auto"`, so each stage runs as many parallel workers as its setup suits.
"""
setup = "auto"

"""
__Redshifts__

The redshifts of the lens and source galaxies.
"""
redshift_lens = 0.5
redshift_source = 1.0

"""
__Joint Model__

A joint fit has one copy of the model per dataset. This function makes them from the galaxies of each dataset, which
share the lens's mass by using the same model for it.

It also gives every dataset after the first a free offset, with a broad uniform prior which allows its grid to shift by
up to 1.0" in y and x relative to the first dataset. The first dataset's offset keeps its default of (0.0, 0.0), which is a
fixed value and not a free parameter.
"""


def joint_model_from(lens, source_list, fields, colour=None):
    model_list = []

    for i, source in enumerate(source_list):
        dataset_model = af.Model(al.DatasetModel)

        if i > 0:
            dataset_model.grid_offset.grid_offset_0 = af.UniformPrior(
                lower_limit=-1.0, upper_limit=1.0
            )
            dataset_model.grid_offset.grid_offset_1 = af.UniformPrior(
                lower_limit=-1.0, upper_limit=1.0
            )

        model_list.append(
            af.Collection(
                galaxies=af.Collection(lens=lens, source=source),
                fields=fields,
                dataset_model=dataset_model,
            )
        )

    model = af.Collection(datasets=af.Collection(*model_list))

    if colour is not None:
        model.cross_regularization = af.Collection(source=colour)

    return model


"""
__Adapt Images__

The source's mesh and regularization adapt to its signal-to-noise (S/N) map from an earlier stage: the data with the lens
light subtracted, divided by the noise map.

The first dataset provides the mesh for them all. The `HilbertSNR` image mesh places more source pixels where its S/N is
high (see `imaging/features/pixelization/delaunay.py`). The regularization of each waveband adapts to its own S/N map.
"""
edge_pixels_total = 30

image_mesh = al.image_mesh.HilbertSNR(pixels=500, edge_pixels=edge_pixels_total)

mesh = al.mesh.Delaunay(
    pixels=image_mesh.pixels,
    zeroed_pixels=edge_pixels_total,
)

source_key = "('galaxies', 'source')"


def adapt_images_list_from(result):
    fit_list = result.fit_list

    adapt_images_list = []

    for i, fit in enumerate(fit_list):
        source_galaxy = result.instance.datasets[i].galaxies.source

        snr_map = fit.subtracted_signal_to_noise_maps_of_galaxies_dict[source_galaxy]

        mesh_grid_dict = None

        if i == 0:
            mesh_grid_dict = {
                source_key: image_mesh.image_plane_mesh_grid_from(
                    mask=fit.dataset.mask, adapt_data=snr_map
                )
            }

        adapt_images_list.append(
            al.AdaptImages(
                galaxy_name_image_dict=al.soft_snr_maps_from({source_key: snr_map}),
                galaxy_name_image_plane_mesh_grid_dict=mesh_grid_dict,
            )
        )

    return adapt_images_list


"""
__SLaM Pipeline Functions__
"""


def analysis_from(**kwargs):
    return al.AnalysisImagingJoint(
        dataset_list=dataset_list,
        band_list=dataset_waveband_list,
        setup=setup,
        **kwargs,
    )


def lens_bulge_from():
    return al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=20,
        gaussian_per_basis=2,
        centre_prior_is_uniform=True,
        sigma_min=min(pixel_scale_list) / 10.0,
    )


def source_lp(n_batch=50):
    """
    SOURCE LP PIPELINE: fits an initial lens model using a parametric source, whose shape is the same in every waveband.
    The intensities of the lens and source are solved for in each waveband.
    """
    mass = af.Model(al.mp.Isothermal)
    mass.centre = (0.0, 0.0)

    lens = af.Model(
        al.Galaxy,
        redshift=redshift_lens,
        bulge=lens_bulge_from(),
        mass=mass,
    )

    source = af.Model(
        al.Galaxy,
        redshift=redshift_source,
        bulge=al.model_util.mge_model_from(
            mask_radius=mask_radius, total_gaussians=20, centre_prior_is_uniform=False
        ),
    )

    field = af.Model(
        al.MassField, redshift=redshift_lens, shear=af.Model(al.mp.ExternalShear)
    )

    model = joint_model_from(
        lens=lens,
        source_list=[source] * len(dataset_list),
        fields=field,
    )

    search = af.Nautilus(
        name="source_lp[1]",
        **settings_search.search_dict,
        n_live=200,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis_from())


def source_model_list_from():
    """
    A pixelized source for every waveband: the same mesh, with a regularization of its own.
    """
    return [
        af.Model(
            al.Galaxy,
            redshift=redshift_source,
            pixelization=af.Model(
                al.Pixelization, mesh=mesh, regularization=al.reg.AdaptSplit
            ),
        )
        for _ in dataset_list
    ]


def colour_model_from():
    """
    The colour regularization, with a free flux scale for every waveband after the first.
    """
    return af.Model(
        al.reg.ColourDifference,
        flux_scale_list=[1.0]
        + [
            af.LogUniformPrior(lower_limit=0.01, upper_limit=100.0)
            for _ in dataset_list[1:]
        ],
    )


def source_pix_1(source_lp_result, positions_likelihood, n_batch=20):
    """
    SOURCE PIX PIPELINE 1: fits the mass model with a pixelized source in every waveband, and the lens light fixed to the
    SOURCE LP PIPELINE.
    """
    lens_instance = source_lp_result.instance.datasets[0].galaxies.lens
    lens_model = source_lp_result.model.datasets[0].galaxies.lens

    lens = af.Model(
        al.Galaxy,
        redshift=redshift_lens,
        bulge=lens_instance.bulge,
        mass=al.util.chaining.mass_from(
            mass=lens_model.mass,
            mass_result=lens_model.mass,
            unfix_mass_centre=True,
        ),
    )

    model = joint_model_from(
        lens=lens,
        source_list=source_model_list_from(),
        fields=source_lp_result.model.datasets[0].fields,
        colour=colour_model_from(),
    )

    analysis = analysis_from(
        adapt_images_list=adapt_images_list_from(result=source_lp_result),
        positions_likelihood_list=[positions_likelihood],
    )

    search = af.Nautilus(
        name="source_pix[1]",
        **settings_search.search_dict,
        n_live=150,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis)


def source_pix_2(source_lp_result, source_pix_result_1, n_batch=20):
    """
    SOURCE PIX PIPELINE 2: fits the regularization of every waveband and the colour regularization again, with a mesh
    adapted to the first pixelized source and the lens fixed.
    """
    lens = af.Model(
        al.Galaxy,
        redshift=redshift_lens,
        bulge=source_lp_result.instance.datasets[0].galaxies.lens.bulge,
        mass=source_pix_result_1.instance.datasets[0].galaxies.lens.mass,
    )

    model = joint_model_from(
        lens=lens,
        source_list=source_model_list_from(),
        fields=source_pix_result_1.instance.datasets[0].fields,
        colour=colour_model_from(),
    )

    analysis = analysis_from(
        adapt_images_list=adapt_images_list_from(result=source_pix_result_1),
        raise_inversion_positions_likelihood_exception=False,
    )

    search = af.Nautilus(
        name="source_pix[2]",
        **settings_search.search_dict,
        n_live=75,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis)


def light_lp(source_pix_result_1, source_pix_result_2, n_batch=20):
    """
    LIGHT LP PIPELINE: fits the lens galaxy's light, with the mass and source fixed from the SOURCE PIX PIPELINE.
    """
    lens = af.Model(
        al.Galaxy,
        redshift=redshift_lens,
        bulge=lens_bulge_from(),
        mass=source_pix_result_1.instance.datasets[0].galaxies.lens.mass,
    )

    model = joint_model_from(
        lens=lens,
        source_list=[
            dataset.galaxies.source for dataset in source_pix_result_2.instance.datasets
        ],
        fields=source_pix_result_1.instance.datasets[0].fields,
        colour=source_pix_result_2.instance.cross_regularization.source,
    )

    analysis = analysis_from(
        adapt_images_list=adapt_images_list_from(result=source_pix_result_1),
        raise_inversion_positions_likelihood_exception=False,
    )

    search = af.Nautilus(
        name="light[1]",
        **settings_search.search_dict,
        n_live=250,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis)


def mass_total(
    source_pix_result_1,
    source_pix_result_2,
    light_result,
    positions_likelihood,
    n_batch=20,
):
    """
    MASS TOTAL PIPELINE: fits a PowerLaw total mass model using priors from the SOURCE PIX PIPELINE, with the lens light
    fixed from the LIGHT LP PIPELINE.
    """
    lens = af.Model(
        al.Galaxy,
        redshift=redshift_lens,
        bulge=light_result.instance.datasets[0].galaxies.lens.bulge,
        mass=al.util.chaining.mass_from(
            mass=af.Model(al.mp.PowerLaw),
            mass_result=source_pix_result_1.model.datasets[0].galaxies.lens.mass,
            unfix_mass_centre=True,
        ),
    )

    model = joint_model_from(
        lens=lens,
        source_list=[
            dataset.galaxies.source for dataset in source_pix_result_2.instance.datasets
        ],
        fields=source_pix_result_1.model.datasets[0].fields,
        colour=source_pix_result_2.instance.cross_regularization.source,
    )

    analysis = analysis_from(
        adapt_images_list=adapt_images_list_from(result=source_pix_result_1),
        positions_likelihood_list=[positions_likelihood],
    )

    search = af.Nautilus(
        name="mass_total[1]",
        **settings_search.search_dict,
        n_live=150,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis)


"""
__SLaM Pipeline__

The time of the pixelized stages grows quickly with the number of wavebands and source pixels, because the wavebands are
solved together (see `wavelength_dependence/pixelization.py`).
"""
source_lp_result = source_lp()

source_pix_result_1 = source_pix_1(
    source_lp_result=source_lp_result,
    positions_likelihood=source_lp_result.positions_likelihood_from(
        factor=3.0, minimum_threshold=0.2
    ),
)

source_pix_result_2 = source_pix_2(
    source_lp_result=source_lp_result,
    source_pix_result_1=source_pix_result_1,
)

light_result = light_lp(
    source_pix_result_1=source_pix_result_1,
    source_pix_result_2=source_pix_result_2,
)

mass_result = mass_total(
    source_pix_result_1=source_pix_result_1,
    source_pix_result_2=source_pix_result_2,
    light_result=light_result,
    positions_likelihood=source_pix_result_1.positions_likelihood_from(
        factor=3.0, minimum_threshold=0.2
    ),
)

"""
__Result__

The result has the source reconstruction of every waveband on the same mesh, and the flux scales give its colour. The
`image` folder of each pixelized stage has a figure of them, `source_colour.png`.
"""
for waveband, reconstruction in mass_result.source_reconstruction_dict.items():
    print(f"Brightest source pixel, {waveband} band: {np.max(reconstruction)}")

print(list(source_pix_result_2.instance.cross_regularization.source.flux_scale_list))

for fit in mass_result.fit_list:
    aplt.subplot_fit_imaging(fit=fit)
