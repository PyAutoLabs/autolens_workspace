"""
Subhalo Detection: Group
========================

Search for a dark matter halo through its effect on lensed emission, rather than through visible starlight. Compare a carefully constructed smooth lens/source model with alternatives containing a perturber, then assess whether a candidate survives changes to the baseline model.

__Scientific Use Cases__

- Investigate localized arc anomalies using an explicit model comparison.
- Infer a candidate halo position and mass under the chosen profile and redshift assumptions.
- Build a detection sample that can later be combined with sensitivity calibration for population studies.

__This Dataset and Lens Regime__

All relevant group members belong in the baseline comparison. An omitted member, an unsuitable mass
allocation or an unmodeled group-scale contribution can mimic the benefit of adding a perturber. The search
region should be chosen for the actual arc coverage and scientific question, not widened solely because the
system is called a group.

![subhalo — detect](../../../../../../images/features/subhalo_detection_illustration.png)

Conceptual illustration. The local perturbation is exaggerated, and the marker indicates an inferred halo position rather than light emitted by dark matter. The schematic illustrates the feature; retain all deflectors in this group example.

__Contents__

- **SLaM Pipelines:** The Source, (lens) Light and Mass (SLaM) pipelines are advanced lens modeling pipelines.
- **Grid Search:** The second stage uses a grid-search of non-linear searches.
- **Group Adaptation:** The lens model includes all group galaxies.
- **Dataset & Mask:** Standard set up of the dataset and mask that is fitted.
- **Centres:** Load galaxy centres from JSON files.
- **Over Sampling:** Set up the adaptive over-sampling grid.
- **Compute Setup:** One compute setup input, `"auto"`, passed to every stage, which picks its own fastest setup.
- **SLaM Pipeline Functions:** The pipeline functions adapted for group-scale lenses.
- **Bayesian Evidence:** Determine if a DM subhalo was detected.
- **Grid Search Result:** Inspect the grid search results.

__SLaM Pipelines__

The Source, (lens) Light and Mass (SLaM) pipelines are used for all DM subhalo detection analyses. The SLaM
pipelines are extended with a SUBHALO PIPELINE which performs three chained non-linear searches:

 1) Fits the lens model without a DM subhalo to establish a Bayesian evidence baseline.
 2) Performs a grid-search where each cell includes a DM subhalo confined to a small 2D region.
 3) Refines the best-fit subhalo model initialized from the highest evidence grid cell.

The MASS TOTAL PIPELINE and all three subhalo searches use the same positions likelihood, so their Bayesian
evidences can be compared fairly.

__Group Adaptation__

For group-scale lenses, the key differences from galaxy-scale subhalo detection are:

 - The lens model includes all main lens galaxies and extra galaxies with their mass profiles.
 - The subhalo is added as an additional galaxy in the model alongside the group galaxies.
 - Choose the search area for the observed arcs and the scientific question; group membership alone
   does not prescribe a larger grid.

__Model__

Using SOURCE LP, SOURCE PIX, LIGHT LP, MASS TOTAL and SUBHALO PIPELINES this script fits ``Imaging`` of a
group-scale strong lens where in the final model:

 - The main lens galaxy's light is an MGE bulge.
 - The main lens galaxy's total mass distribution is a ``PowerLaw``.
 - Extra galaxies have MGE light and tidally truncated ``dPIEMassSph`` mass with fixed centres.
 - A dark matter subhalo near the lens galaxy mass is included as an ``NFWMCRLudlowSph``.
 - The source galaxy is an ``Inversion``.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

import numpy as np
from pathlib import Path
import autofit as af
import autolens as al
import autolens.plot as aplt


def n_main_from(result) -> int:
    """
    The number of main lens galaxies in a result's model.

    Every stage recovers this from the previous result rather than hard-coding `lens_0`, so the whole pipeline
    runs unchanged on any number of main lens galaxies. The `lens_` prefix is the convention the group package
    uses; `source` and `subhalo` do not match it and are therefore not counted.
    """
    return sum(1 for key in vars(result.instance.galaxies) if key.startswith("lens_"))


"""
__SOURCE LP PIPELINE__

Fits the group lens with parametric light profiles for the source, using MGE for all galaxies.
"""


def source_lp(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    mask_radius: float,
    main_lens_centres,
    extra_galaxies_centres,
    redshift_lens: float,
    redshift_source: float,
    n_batch: int = 50,
) -> af.Result:
    analysis = al.AnalysisImaging(dataset=dataset, setup=setup)

    # Main Lens Galaxies:

    lens_dict = {}

    for i, centre in enumerate(main_lens_centres):

        lens_bulge = al.model_util.mge_model_from(
            mask_radius=mask_radius,
            total_gaussians=30,
            gaussian_per_basis=2,
            centre_prior_is_uniform=True,
            sigma_min=dataset.pixel_scales[0] / 10.0,
        )

        lens = af.Model(
            al.Galaxy,
            redshift=redshift_lens,
            bulge=lens_bulge,
            mass=af.Model(al.mp.Isothermal),
        )

        lens_dict[f"lens_{i}"] = lens

    # External Shear (an `al.MassField`, in the model's `fields` slot below):

    field = af.Model(
        al.MassField, redshift=redshift_lens, shear=af.Model(al.mp.ExternalShear)
    )

    # Extra Galaxies:

    extra_galaxies_list = []

    for centre in extra_galaxies_centres:

        bulge = al.model_util.mge_model_from(
            mask_radius=mask_radius,
            total_gaussians=10,
            centre_fixed=centre,
            sigma_min=dataset.pixel_scales[0] / 10.0,
        )

        mass = af.Model(al.mp.dPIEMassSph)
        mass.centre = centre
        mass.sigma = af.UniformPrior(lower_limit=0.0, upper_limit=300.0)
        mass.r_core = 0.0  # vanishing core — fixed; the dPIE is analytic at r_core = 0
        mass.r_cut = 10.0  # truncation fixed at a fiducial radius
        mass.redshift_object = 0.5
        mass.redshift_source = 1.0
        mass.H0 = 67.66  # pinned: model constants, not parameters to sample
        mass.Om0 = 0.30966

        extra_galaxy = af.Model(
            al.Galaxy, redshift=redshift_lens, bulge=bulge, mass=mass
        )

        extra_galaxies_list.append(extra_galaxy)

    extra_galaxies = af.Collection(extra_galaxies_list)

    # Source:

    source_bulge = al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=20,
        gaussian_per_basis=1,
        centre_prior_is_uniform=False,
    )

    source = af.Model(al.Galaxy, redshift=redshift_source, bulge=source_bulge)

    # Overall Model:

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=field,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="source_lp[1]",
        **settings_search.search_dict,
        n_live=200,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__SOURCE PIX PIPELINE 1__

Fits a pixelized source reconstruction, using the lens model from the SOURCE LP PIPELINE.

__Adapt Image S/N Cap__

The source adapt image is capped at a signal-to-noise of 3.0 before it is used by the adaptive
image-mesh and the adaptive regularization. Without the cap the brightest peak dominates the
weights (they scale as a power of the adapt image), so fainter multiply-imaged features get too
few source pixels and too little regularization weight. Capping makes every feature above S/N 3.0
count equally. The cap is applied to an explicit copy so the raw S/N image is untouched.
"""


def source_pix_1(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    source_lp_result: af.Result,
    mesh_init,
    regularization_init,
    n_batch: int = 20,
) -> af.Result:
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=source_lp_result
    )

    # Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
    adapt_image_snr_cap = 3.0

    source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
    source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
    galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=[
            source_lp_result.positions_likelihood_from(
                factor=3.0, minimum_threshold=0.2
            )
        ],
        setup=setup,
    )

    # Use the lens model from the SOURCE LP result, fixing light and freeing mass.

    lens_dict = {}

    for i in range(n_main_from(source_lp_result)):

        lens_instance = getattr(source_lp_result.instance.galaxies, f"lens_{i}")
        lens_model = getattr(source_lp_result.model.galaxies, f"lens_{i}")

        mass = al.util.chaining.mass_from(
            mass=lens_model.mass,
            mass_result=lens_model.mass,
            unfix_mass_centre=True,
        )

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lens_instance.redshift,
            bulge=lens_instance.bulge,
            mass=mass,
        )

    # Fix extra galaxies to their best-fit values.

    extra_galaxies = source_lp_result.instance.extra_galaxies

    source = af.Model(
        al.Galaxy,
        redshift=source_lp_result.instance.galaxies.source.redshift,
        pixelization=af.Model(
            al.Pixelization,
            mesh=mesh_init,
            regularization=regularization_init,
        ),
    )

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=source_lp_result.model.fields,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="source_pix[1]",
        **settings_search.search_dict,
        n_live=150,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__SOURCE PIX PIPELINE 2__

Refines the pixelized source reconstruction with adaptive mesh.
"""


def source_pix_2(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    source_lp_result: af.Result,
    source_pix_result_1: af.Result,
    mesh,
    regularization,
    n_batch: int = 20,
) -> af.Result:
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=source_pix_result_1
    )

    # Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
    adapt_image_snr_cap = 3.0

    source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
    source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
    galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        setup=setup,
    )

    lens_dict = {}

    for i in range(n_main_from(source_pix_result_1)):

        lp_instance = getattr(source_lp_result.instance.galaxies, f"lens_{i}")
        pix_instance = getattr(source_pix_result_1.instance.galaxies, f"lens_{i}")

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lp_instance.redshift,
            bulge=lp_instance.bulge,
            mass=pix_instance.mass,
        )

    extra_galaxies = source_pix_result_1.instance.extra_galaxies

    source = af.Model(
        al.Galaxy,
        redshift=source_lp_result.instance.galaxies.source.redshift,
        pixelization=af.Model(
            al.Pixelization,
            mesh=mesh,
            regularization=regularization,
        ),
    )

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=source_pix_result_1.instance.fields,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="source_pix[2]",
        **settings_search.search_dict,
        n_live=75,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__LIGHT LP PIPELINE__

Refits the lens light using MGE, with the source pixelization fixed.
"""


def light_lp(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    mask_radius: float,
    source_result_for_lens: af.Result,
    source_result_for_source: af.Result,
    main_lens_centres,
    n_batch: int = 20,
) -> af.Result:
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=source_result_for_lens
    )

    # Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
    adapt_image_snr_cap = 3.0

    source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
    source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
    galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        setup=setup,
    )

    source = al.util.chaining.source_custom_model_from(
        result=source_result_for_source, source_is_model=False
    )

    lens_dict = {}

    for i in range(n_main_from(source_result_for_lens)):

        lens_instance = getattr(source_result_for_lens.instance.galaxies, f"lens_{i}")

        lens_bulge = al.model_util.mge_model_from(
            mask_radius=mask_radius,
            total_gaussians=30,
            gaussian_per_basis=2,
            centre_prior_is_uniform=True,
            sigma_min=dataset.pixel_scales[0] / 10.0,
        )

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lens_instance.redshift,
            bulge=lens_bulge,
            mass=lens_instance.mass,
        )

    extra_galaxies = source_result_for_lens.instance.extra_galaxies

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=source_result_for_lens.instance.fields,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="light[1]",
        **settings_search.search_dict,
        n_live=150,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__MASS TOTAL PIPELINE__

Fits the total mass distribution as a ``PowerLaw``.
"""


def mass_total(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    source_result_for_lens: af.Result,
    source_result_for_source: af.Result,
    light_result: af.Result,
    positions_likelihood,
    n_batch: int = 20,
) -> af.Result:
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=source_result_for_lens
    )

    # Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
    adapt_image_snr_cap = 3.0

    source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
    source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
    galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=[positions_likelihood],
        setup=setup,
    )

    source = al.util.chaining.source_from(result=source_result_for_source)

    lens_dict = {}

    for i in range(n_main_from(source_result_for_lens)):

        lens_instance = getattr(source_result_for_lens.instance.galaxies, f"lens_{i}")
        lens_model = getattr(source_result_for_lens.model.galaxies, f"lens_{i}")
        light_instance = getattr(light_result.instance.galaxies, f"lens_{i}")

        mass = al.util.chaining.mass_from(
            mass=af.Model(al.mp.PowerLaw),
            mass_result=lens_model.mass,
            unfix_mass_centre=True,
        )

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lens_instance.redshift,
            bulge=light_instance.bulge,
            mass=mass,
        )

    extra_galaxies = light_result.instance.extra_galaxies

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=source_result_for_lens.model.fields,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="mass_total[1]",
        **settings_search.search_dict,
        n_live=150,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__SUBHALO PIPELINE (no subhalo)__

Refits the lens model without a DM subhalo to establish a Bayesian evidence baseline. It uses the same positions
likelihood as the MASS TOTAL PIPELINE and the subhalo searches.
"""


def subhalo_no_subhalo(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    source_pix_result_1: af.Result,
    mass_result: af.Result,
    positions_likelihood,
    n_batch: int = 20,
) -> af.Result:
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=source_pix_result_1
    )

    # Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
    adapt_image_snr_cap = 3.0

    source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
    source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
    galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=[positions_likelihood],
        setup=setup,
    )

    source = al.util.chaining.source_from(result=mass_result)

    lens_dict = {
        f"lens_{i}": getattr(mass_result.model.galaxies, f"lens_{i}")
        for i in range(n_main_from(mass_result))
    }

    extra_galaxies = mass_result.instance.extra_galaxies

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=mass_result.model.fields,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="subhalo[1]",
        **settings_search.search_dict,
        n_live=200,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__SUBHALO PIPELINE (grid search)__

Performs a grid search where each cell includes a DM subhalo confined to a small 2D region of the image plane.

For group-scale lenses, the grid search area may need to be larger than galaxy-scale lenses because the
lensed source images can span a wider area due to the more complex mass distribution.
"""


def subhalo_grid_search(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    source_pix_result_1: af.Result,
    mass_result: af.Result,
    subhalo_no_subhalo_result: af.Result,
    subhalo_mass: af.Model,
    positions_likelihood,
    grid_dimension_arcsec: float = 5.0,
    number_of_steps: int = 2,
    n_batch: int = 20,
) -> af.Result:
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=source_pix_result_1
    )

    # Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
    adapt_image_snr_cap = 3.0

    source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
    source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
    galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=[positions_likelihood],
        setup=setup,
    )

    subhalo = af.Model(al.Galaxy, mass=subhalo_mass)

    subhalo.mass.mass_at_200 = af.LogUniformPrior(lower_limit=1.0e6, upper_limit=1.0e11)
    subhalo.mass.centre_0 = af.UniformPrior(
        lower_limit=-grid_dimension_arcsec, upper_limit=grid_dimension_arcsec
    )
    subhalo.mass.centre_1 = af.UniformPrior(
        lower_limit=-grid_dimension_arcsec, upper_limit=grid_dimension_arcsec
    )

    subhalo.redshift = subhalo_no_subhalo_result.instance.galaxies.lens_0.redshift
    subhalo.mass.redshift_object = (
        subhalo_no_subhalo_result.instance.galaxies.lens_0.redshift
    )
    subhalo.mass.redshift_source = (
        subhalo_no_subhalo_result.instance.galaxies.source.redshift
    )

    source = al.util.chaining.source_from(result=mass_result)

    lens_dict = {
        f"lens_{i}": getattr(mass_result.model.galaxies, f"lens_{i}")
        for i in range(n_main_from(mass_result))
    }
    lens_dict["subhalo"] = subhalo

    extra_galaxies = mass_result.instance.extra_galaxies

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=mass_result.model.fields,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="subhalo[2]_[search_lens_plane]",
        **settings_search.search_dict,
        n_live=200,
        n_batch=n_batch,
    )

    subhalo_grid_search = af.SearchGridSearch(
        search=search,
        number_of_steps=number_of_steps,
    )

    return subhalo_grid_search.fit(
        model=model,
        analysis=analysis,
        grid_priors=[
            model.galaxies.subhalo.mass.centre_1,
            model.galaxies.subhalo.mass.centre_0,
        ],
        info=settings_search.info,
    )


"""
__SUBHALO PIPELINE (refine)__

Refines the best-fit subhalo model, initializing the subhalo centre from the highest evidence grid cell.

The subhalo's `redshift_source` is fixed to the source redshift, as in the grid search. If it were left free, the
search could fit a subhalo that barely lenses the source.
"""


def subhalo_refine(
    settings_search: af.SettingsSearch,
    setup,
    dataset,
    source_pix_result_1: af.Result,
    mass_result: af.Result,
    subhalo_no_subhalo_result: af.Result,
    subhalo_grid_search_result: af.Result,
    subhalo_mass: af.Model,
    positions_likelihood,
    n_batch: int = 20,
) -> af.Result:
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
        result=source_pix_result_1
    )

    # Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
    adapt_image_snr_cap = 3.0

    source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
    source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
    galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

    adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=[positions_likelihood],
        setup=setup,
    )

    subhalo = af.Model(
        al.Galaxy,
        redshift=subhalo_no_subhalo_result.instance.galaxies.lens_0.redshift,
        mass=subhalo_mass,
    )

    subhalo.redshift = subhalo_no_subhalo_result.instance.galaxies.lens_0.redshift
    subhalo.mass.redshift_object = (
        subhalo_no_subhalo_result.instance.galaxies.lens_0.redshift
    )
    subhalo.mass.redshift_source = (
        subhalo_no_subhalo_result.instance.galaxies.source.redshift
    )
    subhalo.mass.mass_at_200 = af.LogUniformPrior(lower_limit=1.0e6, upper_limit=1.0e11)
    subhalo.mass.centre = subhalo_grid_search_result.model_centred_absolute(
        a=1.0
    ).galaxies.subhalo.mass.centre

    subhalo.redshift = subhalo_grid_search_result.model.galaxies.subhalo.redshift
    subhalo.mass.redshift_object = subhalo.redshift

    source = subhalo_grid_search_result.model.galaxies.source

    lens_dict = {
        f"lens_{i}": getattr(subhalo_grid_search_result.model.galaxies, f"lens_{i}")
        for i in range(n_main_from(subhalo_grid_search_result))
    }
    lens_dict["subhalo"] = subhalo

    extra_galaxies = mass_result.instance.extra_galaxies

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        fields=subhalo_grid_search_result.model.fields,
        extra_galaxies=extra_galaxies,
    )

    search = af.Nautilus(
        name="subhalo[3]_[single_plane_refine]",
        **settings_search.search_dict,
        n_live=600,
        n_batch=n_batch,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__Dataset + Masking__

Load, plot and mask the ``Imaging`` data.
"""
dataset_name = "dark_matter_subhalo"
dataset_path = Path("dataset") / "group" / dataset_name

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running the corresponding
simulator script.
"""
al.util.dataset.simulate_if_needed(
    dataset_path, simulator="scripts/group/features/advanced/subhalo/simulator.py"
)

dataset = al.Imaging.from_fits(
    data_path=dataset_path / "data.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    psf_path=dataset_path / "psf.fits",
    pixel_scales=0.1,
)

mask_radius = 7.5

mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=mask_radius,
)

dataset = dataset.apply_mask(mask=mask)

"""
__Centres__

Load the centres of the main lens galaxies and extra galaxies from JSON files.
"""
main_lens_centres = al.from_json(file_path=dataset_path / "main_lens_centres.json")
extra_galaxies_centres = al.from_json(
    file_path=dataset_path / "extra_galaxies_centres.json"
)

"""
__Over Sampling__

Over sampling at all galaxy centres.
"""
all_centres = list(main_lens_centres) + list(extra_galaxies_centres)

over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=dataset.grid,
    sub_size_list=[4, 2, 2],
    radial_list=[0.3, 0.6],
    centre_list=all_centres,
)

dataset = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)

aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Settings AutoFit__

The settings of autofit, which controls the output paths, parallelization, database use, etc.
"""
settings_search = af.SettingsSearch(
    path_prefix=Path("subhalo_detect_group"),
    unique_tag=dataset_name,
    info=None,
    session=None,
    number_of_cores="auto",
)

"""
__Compute Setup__

The same compute setup input, `setup = "auto"`, is passed to the analysis of every stage below, and each
stage picks the fastest setup for its own model and your hardware. On a CPU, the stages that fit a
light-profile source use JAX and the stages with a pixelized source use numba with a sparse operator; on a
GPU every stage uses JAX. Each stage prints the setup it chose when its fit starts. To override it, set
`setup` to a setup_id string (e.g. `"numba_cpu_sparse_fp64"`) or set the `PYAUTO_SETUP` environment
variable; see `guides/advanced/auto_setup.py`.

`settings_search` also sets `number_of_cores="auto"`, so each stage runs as many parallel workers as its
setup suits: every core for a numba stage and one for a JAX stage.
"""
setup = "auto"

"""
__Redshifts__

The redshifts of the lens and source galaxies.
"""
redshift_lens = 0.5
redshift_source = 1.0

"""
__Mesh Shape__

The mesh shape for the pixelized source reconstruction.
"""
mesh_pixels_yx = 28
mesh_shape = (mesh_pixels_yx, mesh_pixels_yx)

"""
__SLaM Pipeline__

The code below calls the full SLaM PIPELINE adapted for group-scale lenses.
"""
source_lp_result = source_lp(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    mask_radius=mask_radius,
    main_lens_centres=main_lens_centres,
    extra_galaxies_centres=extra_galaxies_centres,
    redshift_lens=redshift_lens,
    redshift_source=redshift_source,
)

source_pix_result_1 = source_pix_1(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    source_lp_result=source_lp_result,
    mesh_init=af.Model(al.mesh.RectangularBilinearAdaptDensity, shape=mesh_shape),
    regularization_init=al.reg.Adapt,
)

"""
__Adaptive Pixelization Over-Sampling__

From SOURCE PIX PIPELINE 2 onwards the pixelization grid is over-sampled adaptively. The source's
signal-to-noise map from the previous pixelized fit (the same map that becomes the adapt image, read before
the S/N 3.0 cap is applied) is thresholded at S/N 3.0: pixels above it, the bright lensed source, use a
sub-size of 4 and every other pixel uses a sub-size of 2. This concentrates the extra over-sampling where the
source is bright and the pixelization gains the most accuracy from it, and keeps the rest of the mask cheap.

The map returned by `galaxy_name_image_dict_via_result_from` is already signal divided by noise, so it is
thresholded directly.

SOURCE PIX PIPELINE 1 keeps the dataset's default uniform sub-size. Its adapt image comes from the parametric
source fit of the SOURCE LP PIPELINE, which does not yet trace the lensed source well enough to steer
over-sampling.
"""
galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(
    result=source_pix_result_1
)

# Bound before the cap: the over-sampling map below uses the raw (uncapped) S/N image.
source_image_raw = galaxy_image_name_dict["('galaxies', 'source')"]

# Cap the source adapt image at S/N 3.0 (see __Adapt Image S/N Cap__ above).
adapt_image_snr_cap = 3.0

source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

signal_to_noise_threshold = 3.0

over_sample_size_pixelization = al.Array2D(
    values=np.where(source_image_raw > signal_to_noise_threshold, 4, 2),
    mask=dataset.mask,
)

dataset = dataset.apply_over_sampling(
    over_sample_size_lp=over_sample_size,
    over_sample_size_pixelization=over_sample_size_pixelization,
)

source_pix_result_2 = source_pix_2(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    source_lp_result=source_lp_result,
    source_pix_result_1=source_pix_result_1,
    mesh=af.Model(al.mesh.RectangularBilinearAdaptImage, shape=mesh_shape),
    regularization=al.reg.Adapt,
)

light_result = light_lp(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    mask_radius=mask_radius,
    source_result_for_lens=source_pix_result_1,
    source_result_for_source=source_pix_result_2,
    main_lens_centres=main_lens_centres,
)

"""
__Positions Likelihood__

The MASS TOTAL PIPELINE and all subhalo searches use this one positions likelihood, so their Bayesian evidences can
be compared fairly.
"""
positions_likelihood = source_pix_result_2.positions_likelihood_from(
    factor=3.0, minimum_threshold=0.2
)

mass_result = mass_total(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    source_result_for_lens=source_pix_result_1,
    source_result_for_source=source_pix_result_2,
    light_result=light_result,
    positions_likelihood=positions_likelihood,
)

result_no_subhalo = subhalo_no_subhalo(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    source_pix_result_1=source_pix_result_1,
    mass_result=mass_result,
    positions_likelihood=positions_likelihood,
)

result_subhalo_grid_search = subhalo_grid_search(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    source_pix_result_1=source_pix_result_1,
    mass_result=mass_result,
    subhalo_no_subhalo_result=result_no_subhalo,
    subhalo_mass=af.Model(al.mp.NFWMCRLudlowSph),
    positions_likelihood=positions_likelihood,
    grid_dimension_arcsec=5.0,
    number_of_steps=2,
)

result_with_subhalo = subhalo_refine(
    settings_search=settings_search,
    setup=setup,
    dataset=dataset,
    source_pix_result_1=source_pix_result_1,
    mass_result=mass_result,
    subhalo_no_subhalo_result=result_no_subhalo,
    subhalo_grid_search_result=result_subhalo_grid_search,
    subhalo_mass=af.Model(al.mp.NFWMCRLudlowSph),
    positions_likelihood=positions_likelihood,
)

"""
__Bayesian Evidence__

To determine if a DM subhalo was detected by the pipeline, we compare the log of the Bayesian evidences of
the model-fits performed with and without a subhalo.

The following scale describes how different log evidence increases correspond to detection significances:

 - Negative log evidence increase: No detection.
 - Log evidence increase between 0 and 3: No detection.
 - Log evidence increase between 3 and 5: Weak evidence, should consider it a non-detection.
 - Log evidence increase between 5 and 10: Medium evidence, but still inconclusive.
 - Log evidence increase between 10 and 20: Strong evidence, consider it a detection.
 - Log evidence increase > 20: Very strong evidence, definitive detection.
"""
evidence_no_subhalo = result_no_subhalo.samples.log_evidence
evidence_with_subhalo = result_with_subhalo.samples.log_evidence

log_evidence_increase = evidence_with_subhalo - evidence_no_subhalo

print("Evidence Increase: ", log_evidence_increase)

"""
__Log Likelihood__

The log likelihood increase provides a simpler metric for how well the subhalo model fits the data.
"""
log_likelihood_no_subhalo = result_no_subhalo.samples.log_likelihood
log_likelihood_with_subhalo = result_with_subhalo.samples.log_likelihood

log_likelihood_increase = log_likelihood_with_subhalo - log_likelihood_no_subhalo

print("Log Likelihood Increase: ", log_likelihood_increase)

"""
__Grid Search Result__

The grid search results can be used to inspect where in the image plane a subhalo provides the best fit.
"""
subhalo_grid_search_result = al.subhalo.SubhaloGridSearchResult(
    result=result_subhalo_grid_search
)

log_evidence_array = subhalo_grid_search_result.figure_of_merit_array(
    use_log_evidences=True,
    relative_to_value=result_no_subhalo.samples.log_evidence,
)

print("Log Evidence Array: \n")
print(log_evidence_array)

aplt.plot_array(array=log_evidence_array, title="")

mass_array = subhalo_grid_search_result.subhalo_mass_array

print("Mass Array: \n")
print(mass_array)

subhalo_centres_grid = subhalo_grid_search_result.subhalo_centres_grid

print("Subhalo Centres Grid: \n")
print(subhalo_centres_grid)
