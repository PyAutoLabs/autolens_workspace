"""
Sensitivity Mapping: Group
==========================

**Where in a group-scale lens could a dark matter subhalo have been detected?**

Sensitivity mapping measures which dark matter halos a particular dataset and modeling procedure could detect.
It injects halos into simulated observations, fits each simulation with and without a halo, and compares the
Bayesian evidence. This calibrates the interpretation of both detections and non-detections.

This example adapts `imaging/features/advanced/subhalo/sensitivity/start_here.py` to a group-scale lens. Read that
example first: it explains sensitivity mapping, the `Sensitivity` object and each of its inputs in full. This script
explains only what changes when the lens is a group.

**Scientific context:** [Vegetti & Koopmans (2009), Statistics of mass substructure from strong gravitational
lensing](https://arxiv.org/abs/0903.4752) explains how detection limits and sample size enter inference of the
substructure mass fraction and mass function.

**What this script demonstrates:** nine injected halo positions spread across the group field, at one fixed mass of
`1e10` solar masses, with an MGE source. Each simulated dataset is fitted twice. It then computes a cheap injected-signal
S/N map, with and without the companion galaxies, to show that the companions change where a halo is detectable.
This is a small demonstration, not a converged sensitivity map or a dark matter population analysis.

__Group Adaptation__

A group-scale lens differs from a galaxy-scale lens in three ways that matter for sensitivity mapping:

 - **Every deflector is in the simulation.** Each simulated dataset is ray-traced through the main lens galaxy and
   the companion (extra) galaxies. A simulation that left out a companion would put the lensed arcs in the wrong
   place, and the map would calibrate a different lens.

 - **Every deflector is in both fits.** The base model and the perturbed model both include the companions. A
   companion missing from the base model leaves residuals that an injected halo could absorb, which would make the
   map report sensitivity that the real analysis does not have.

 - **The arcs cover a larger area.** A group lens has a larger Einstein radius, so its arcs spread over a wider field.
   The mapping grid spans that field (-6" to +6" here), not the ~3" used for a galaxy-scale lens. Choose the grid for
   the observed arcs and the scientific question; a larger grid is not automatically better.

The companions also bend light themselves, so they change where the arcs are and how strongly a halo perturbs them.
A halo is detectable only where it lies close to lensed emission. Moving the arcs therefore moves the regions of high
sensitivity. The `__Injected-Signal S/N Map__` section at the end measures this directly.

__Contents__

- **Group Adaptation:** What changes for a group-scale lens.
- **Dataset + Masking:** Load the group subhalo dataset and its galaxy centres.
- **Base Model:** Fit the smooth group lens and source used to initialize the simulations.
- **Perturb Model:** Define the injected halo and the extra fitted component.
- **Mapping Grid:** Inject one fixed halo mass at nine positions across the group field.
- **Perturb Model Prior Func:** Set the recovery-fit priors separately from injected values.
- **Simulation Instance:** Use the fitted group lens and source instance in the simulations.
- **Simulate Function Class:** Create mock observations with every group galaxy and the injected halo.
- **Base Fit:** Fit each simulated observation without a halo.
- **Perturb Fit:** Fit the same observation with an additional halo.
- **Results:** Inspect the evidence differences from the nine paired fits.
- **Injected-Signal S/N Map:** Measure how strongly each injected halo changes the image, with and without the
  companions.

__Related Examples__

- [imaging/features/advanced/subhalo/sensitivity/start_here.py](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/imaging/features/advanced/subhalo/sensitivity/start_here.ipynb) — The galaxy-scale version, which explains sensitivity mapping in full.
- [group/features/advanced/subhalo/detect/start_here.py](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/group/features/advanced/subhalo/detect/start_here.ipynb) — Search for a subhalo in the same group-scale dataset.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

import numpy as np
from pathlib import Path
import autofit as af
import autolens as al
import autolens.plot as aplt

"""
__Dataset + Masking__

Load, plot and mask the `Imaging` data. This is the group-scale subhalo dataset used by the `detect` example: a main
lens galaxy, two companion galaxies with `dPIEMassSph` mass and a dark matter subhalo near the lensed arcs.
"""
dataset_name = "dark_matter_subhalo"
dataset_path = Path("dataset") / "group" / dataset_name

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running the corresponding
simulator script. This ensures that all example scripts can be run without manually simulating data first.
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

"""
The group's arcs extend further from the centre than a galaxy-scale lens's, so the mask is larger (7.5" rather than
3.0").
"""
mask_radius = 7.5

mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=mask_radius,
)

dataset = dataset.apply_mask(mask=mask)

"""
__Centres__

Load the centres of the main lens galaxies and extra galaxies from JSON files. The extra galaxies' centres are fixed
in every model below, and every centre gets extra over sampling.
"""
main_lens_centres = al.from_json(file_path=dataset_path / "main_lens_centres.json")
extra_galaxies_centres = al.from_json(
    file_path=dataset_path / "extra_galaxies_centres.json"
)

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
__Model + Search + Analysis + Model-Fit (Base Search)__

As in the galaxy-scale example, we first fit the data with the model we will use for sensitivity mapping, so the
simulations can use its maximum likelihood model as the `simulation_instance`.

The model has every galaxy in the group:

 - Each main lens galaxy has MGE light and an `Isothermal` mass, keyed `lens_0`, `lens_1`, and so on.
 - Each extra galaxy has MGE light and a `dPIEMassSph` mass at its fixed centre, with only its velocity dispersion
   `sigma` free. The extra galaxies go in their own `extra_galaxies` collection, which the analysis adds to the
   tracer.
 - The source is an MGE.
"""
lens_dict = {}

for i, centre in enumerate(main_lens_centres):
    bulge = al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=20,
        gaussian_per_basis=1,
        centre_prior_is_uniform=True,
    )

    lens_dict[f"lens_{i}"] = af.Model(
        al.Galaxy, redshift=0.5, bulge=bulge, mass=al.mp.Isothermal
    )

extra_galaxies_list = []

for centre in extra_galaxies_centres:
    bulge = al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=10,
        centre_fixed=centre,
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

    extra_galaxies_list.append(
        af.Model(al.Galaxy, redshift=0.5, bulge=bulge, mass=mass)
    )

source_bulge = al.model_util.mge_model_from(
    mask_radius=mask_radius,
    total_gaussians=20,
    gaussian_per_basis=1,
    centre_prior_is_uniform=False,
)

base_model = af.Collection(
    galaxies=af.Collection(
        **lens_dict,
        source=af.Model(al.Galaxy, redshift=1.0, bulge=source_bulge),
    ),
    extra_galaxies=af.Collection(extra_galaxies_list),
)

search_base = af.Nautilus(
    path_prefix=Path("group", "advanced", "subhalo", "sensitivity"),
    name="sensitivity_mapping_base",
    unique_tag=dataset_name,
    n_live=150,
)

analysis = al.AnalysisImaging(dataset=dataset)

result = search_base.fit(model=base_model, analysis=analysis)

"""
__Base Model__

The `base_model` fitted to every simulated dataset is the model above, taken from the result so its priors are
initialized from the fit. It includes the extra galaxies, so the base fits and the perturbed fits treat the
companions in the same way.
"""
base_model = result.model

"""
__Perturb Model__

The `perturb_model` is the injected halo: an `NFWMCRLudlowSph` dark matter subhalo at the lens redshift. Many
instances of it are created, one per grid cell, to simulate the datasets. It is fitted only in the perturbed fits.

The analysis adds the `perturb` galaxy of each instance to the tracer, beside the main lens, extra and source
galaxies.
"""
perturb_model = af.Model(al.Galaxy, redshift=0.5, mass=al.mp.NFWMCRLudlowSph)

"""
__Mapping Grid__

This demonstration fixes the injected `mass_at_200` to `1e10` solar masses and varies both centre coordinates.
Each coordinate spans -6.0 to +6.0 arcsec, covering the group's arcs and both companions (at (3.5, 2.5) and
(-4.4, -5.0)). With `number_of_steps=3` below, the three bin centres per coordinate are -4.0, 0.0 and +4.0 arcsec,
giving nine injected (y,x) positions.

Each position generates one simulated dataset and two model fits: eighteen recovery fits in total, in addition to the
initial fit of the group. This coarse grid illustrates the workflow; it does not determine a minimum detectable halo
mass. That requires additional injected masses, finer spatial sampling and a detection criterion.
"""
grid_dimension_arcsec = 6.0
number_of_steps = 3

perturb_model.mass.mass_at_200 = 1e10
perturb_model.mass.centre.centre_0 = af.UniformPrior(
    lower_limit=-grid_dimension_arcsec, upper_limit=grid_dimension_arcsec
)
perturb_model.mass.centre.centre_1 = af.UniformPrior(
    lower_limit=-grid_dimension_arcsec, upper_limit=grid_dimension_arcsec
)
perturb_model.mass.redshift_object = 0.5
perturb_model.mass.redshift_source = 1.0

"""
__Perturb Model Prior Func__

As in the galaxy-scale example, the recovery fits use narrow position priors, 0.05" each side of the injected
halo, and free the `mass_at_200` with a `LogUniformPrior` from `1e6` to `1e12`.

These narrow position priors use the known injected location. This is a targeted recovery experiment, not a blind
search of the whole group field. Priors affect the Bayesian evidence, so its thresholds cannot automatically be
transferred to a detection search with broader position priors.
"""


def perturb_model_prior_func(perturb_instance, perturb_model):
    b = 0.05

    perturb_model.mass.centre.centre_0 = af.UniformPrior(
        lower_limit=perturb_instance.mass.centre[0] - b,
        upper_limit=perturb_instance.mass.centre[0] + b,
    )

    perturb_model.mass.centre.centre_1 = af.UniformPrior(
        lower_limit=perturb_instance.mass.centre[1] - b,
        upper_limit=perturb_instance.mass.centre[1] + b,
    )

    perturb_model.mass.mass_at_200 = af.LogUniformPrior(
        lower_limit=1e6, upper_limit=1e12
    )

    return perturb_model


"""
__Simulation Instance__

The `simulation_instance` is the maximum likelihood model of the fit above. It holds the main lens galaxies, the
source and the extra galaxies, so every simulated dataset is lensed by the whole group.
"""
simulation_instance = result.instance


def lens_galaxies_from(instance: af.ModelInstance):
    """
    The main lens galaxies of an instance: every galaxy in `instance.galaxies` except the source.

    Recovering them by name, rather than hard-coding `lens_0`, lets the script run unchanged on a group with any number
    of main lens galaxies.
    """
    return [
        galaxy
        for name, galaxy in vars(instance.galaxies).items()
        if name.startswith("lens_")
    ]


"""
__Linear Light Profiles__

Every MGE in the model uses linear light profiles, whose intensities are not parameters of the model. They are solved
for by linear algebra during each fit. A linear light profile in the instance therefore has no intensity, and a tracer
made from it draws no light, so a simulation from it would contain no lensed source.

The maximum likelihood fit converts each linear light profile into an ordinary light profile with the intensity that
fit solved for. We put these converted galaxies in the `simulation_instance`. The fit lists its galaxies in the
order the analysis built them: the main lens galaxies, then the source, then the extra galaxies.
"""
fit = result.max_log_likelihood_fit

converted_galaxies = fit.model_obj_linear_light_profiles_to_light_profiles.galaxies

total_main_lens = len(lens_galaxies_from(simulation_instance))

for i in range(total_main_lens):
    setattr(simulation_instance.galaxies, f"lens_{i}", converted_galaxies[i])

simulation_instance.galaxies.source = converted_galaxies[total_main_lens]
simulation_instance.extra_galaxies = list(converted_galaxies[total_main_lens + 1 :])


"""
__Simulate Function Class__

The `simulate_cls` simulates each dataset that is fitted. It follows the galaxy-scale version, with two group
changes:

 - The tracer includes every main lens galaxy, every extra galaxy (`instance.extra_galaxies`), the injected halo
   (`instance.perturb`) and the source.
 - The lens-plane over sampling is centred on every group galaxy, not only the origin.

The noise settings (300 s exposure, sky level 0.1) match the group simulator. Tune them to the data you are
performing sensitivity mapping on.
"""


class SimulateImaging:
    def __init__(self, mask, psf, centre_list):
        """
        Class used to simulate the group-scale strong lens imaging used for sensitivity mapping.

        Parameters
        ----------
        mask
            The mask applied to the real image data, which is applied to every simulated imaging.
        psf
           The PSF of the real image data, which is applied to every simulated imaging and used for each fit.
        centre_list
            The centres of every main lens galaxy and extra galaxy, which receive extra over sampling.
        """
        self.mask = mask
        self.psf = psf
        self.centre_list = centre_list

    def tracer_from(self, instance: af.ModelInstance) -> al.Tracer:
        """
        The tracer of a simulated dataset: every main lens galaxy, every extra galaxy, the injected halo and the
        source.
        """
        return al.Tracer(
            galaxies=[
                *lens_galaxies_from(instance),
                *instance.extra_galaxies,
                instance.perturb,
                instance.galaxies.source,
            ]
        )

    def over_sampled_from(self, dataset, tracer, instance):
        """
        Apply over sampling to a simulated dataset: high resolution where the image traces to the source centre, and
        moderate resolution at every group galaxy's centre, whichever is larger in each pixel.
        """
        traced_grid = tracer.traced_grid_2d_list_from(
            grid=dataset.grid,
        )[-1]

        source_centre = instance.galaxies.source.bulge.centre

        over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
            grid=traced_grid,
            sub_size_list=[16, 8, 2],
            radial_list=[0.1, 0.3],
            centre_list=[source_centre],
        )

        over_sample_size_lens = (
            al.util.over_sample.over_sample_size_via_radial_bins_from(
                grid=dataset.grid,
                sub_size_list=[4, 2, 2],
                radial_list=[0.3, 0.6],
                centre_list=self.centre_list,
            )
        )

        over_sample_size = np.where(
            over_sample_size > over_sample_size_lens,
            over_sample_size,
            over_sample_size_lens,
        )
        over_sample_size = al.Array2D(values=over_sample_size, mask=self.mask)

        return dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)

    def __call__(self, instance: af.ModelInstance, simulate_path: str):
        """
        The `simulate_function` called by the `Sensitivity` class which simulates each group-scale strong lens image
        fitted by the sensitivity mapper.

        The simulation procedure is as follows:

        1) Use every group galaxy and the injected halo of the sensitivity `instance` to set up a tracer, which
           generates the image-plane image of the strong lens system.

        2) Simulate this image using the input dataset noise (Poisson) and PSF.

        3) Apply the mask used in the analysis of the real image to the simulated image.

        4) Output information about the simulation to hard-disk.

        Parameters
        ----------
        instance
            The sensitivity instance, which includes the galaxies whose parameters are varied to perform sensitivity.
            The subhalo in this instance changes for every iteration of the sensitivity mapping.
        simulate_path
            The path where the simulated dataset is output, contained within each sub-folder of the sensitivity
            mapping.

        Returns
        -------
        A simulated image of a strong lens, which is input into the fits of the sensitivity mapper.
        """
        tracer = self.tracer_from(instance=instance)

        """
        __Resume Fit__

        If sensitivity mapping already began on this grid cell, the dataset will have been simulated already. Load it
        rather than resimulating it, so its noise does not change.
        """
        try:
            dataset = al.Imaging.from_fits(
                data_path=f"{simulate_path}/data.fits",
                psf_path=f"{simulate_path}/psf.fits",
                noise_map_path=f"{simulate_path}/noise_map.fits",
                pixel_scales=self.mask.pixel_scales,
                check_noise_map=False,
            )

            dataset = dataset.apply_mask(mask=self.mask)

            return self.over_sampled_from(
                dataset=dataset, tracer=tracer, instance=instance
            )

        except FileNotFoundError:
            pass

        """
        __Simulate__

        Set up the grid, PSF and simulator settings used to simulate imaging of the group.
        """
        grid = al.Grid2D.uniform(
            shape_native=self.mask.shape_native,
            pixel_scales=self.mask.pixel_scales,
        )

        over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
            grid=grid,
            sub_size_list=[32, 8, 2],
            radial_list=[0.3, 0.6],
            centre_list=self.centre_list,
        )

        grid = grid.apply_over_sampling(over_sample_size=over_sample_size)

        simulator = al.SimulatorImaging(
            exposure_time=300.0,
            psf=self.psf,
            background_sky_level=0.1,
            add_poisson_noise_to_data=True,
            noise_seed=1,
        )

        dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

        """
        __Masking__

        Apply the mask for the analysis before the simulated data is returned and fitted.
        """
        dataset = dataset.apply_mask(mask=self.mask)

        dataset = self.over_sampled_from(
            dataset=dataset, tracer=tracer, instance=instance
        )

        self.output_info(simulate_path=simulate_path, dataset=dataset, tracer=tracer)

        return dataset

    def output_info(self, simulate_path: str, dataset: al.Imaging, tracer: al.Tracer):
        """
        Output information about the data simulated for this iteration of sensitivity mapping: a subplot of the
        simulated imaging, a subplot of the tracer's lensed images and a .json file of the tracer's galaxies.

        Parameters
        ----------
        simulate_path
            The path where the simulated dataset is output, contained within each sub-folder of the sensitivity
            mapping.
        dataset
            The simulated imaging dataset which is visualized.
        tracer
            The tracer used to simulate the imaging dataset, which is visualized and output to a .json file.
        """
        aplt.subplot_imaging_dataset(dataset=dataset)

        aplt.subplot_lensed_images(
            tracer=tracer,
            grid=dataset.grid,
            output_path=simulate_path,
            output_format="png",
        )

        al.output_to_json(
            obj=tracer,
            file_path=Path(simulate_path) / "tracer.json",
        )


"""
__Base Fit__

The `BaseFit` class fits the `base_model` to each simulated dataset with a full non-linear search and returns its
result, whose `log_evidence` is compared with the perturbed fit. The base model includes the extra galaxies, taken
from `result.model`. It is the same as the galaxy-scale version.

The search uses more live points than the galaxy-scale version (75 rather than 50) because the group model has more
free parameters: the velocity dispersion of every companion.
"""


class BaseFit:
    def __init__(self, adapt_images, number_of_cores: int = 1):
        """
        Class used to fit every dataset used for sensitivity mapping with the base model (the model without the
        dark matter subhalo).

        Parameters
        ----------
        adapt_images
            Contains the adapt-images which are used to make a pixelization's mesh and regularization adapt to the
            reconstructed galaxy's morphology.
        number_of_cores
            The number of cores used to perform the non-linear search.
        """
        self.adapt_images = adapt_images
        self.number_of_cores = number_of_cores

    def __call__(self, dataset, model, paths, instance):
        """
        Fit a simulated dataset with the base model, returning the result whose `log_evidence` is the sensitivity
        map's figure of merit.

        Parameters
        ----------
        dataset
            The dataset which is simulated with the perturbed model and which is fitted.
        model
            The model which is fitted to the dataset, which does not include the dark matter subhalo.
        paths
            The `Paths` instance which contains the path to the folder where the results of the fit are written to.
        instance
            The simulation instance, which includes the dark matter subhalo used to simulate the dataset.
        """
        search = af.Nautilus(
            paths=paths,
            n_live=75,
            n_batch=50,
        )

        analysis = al.AnalysisImaging(dataset=dataset, adapt_images=self.adapt_images)

        return search.fit(model=model, analysis=analysis)


"""
__Perturb Fit__

The `PerturbFit` class fits the `base_model` plus the `perturb_model` to each simulated dataset. It is the same as
`BaseFit`, except that the model it receives also contains the halo.
"""


class PerturbFit:
    def __init__(self, adapt_images, number_of_cores: int = 1):
        """
        Class used to fit every dataset used for sensitivity mapping with the perturbed model (the model with the
        dark matter subhalo).

        Parameters
        ----------
        adapt_images
            Contains the adapt-images which are used to make a pixelization's mesh and regularization adapt to the
            reconstructed galaxy's morphology.
        number_of_cores
            The number of cores used to perform the non-linear search.
        """
        self.adapt_images = adapt_images
        self.number_of_cores = number_of_cores

    def __call__(self, dataset, model, paths, instance):
        """
        Fit a simulated dataset with the perturbed model, returning the result whose `log_evidence` is the
        sensitivity map's figure of merit.

        Parameters
        ----------
        dataset
            The dataset which is simulated with the perturbed model and which is fitted.
        model
            The model which is fitted to the dataset, which includes the dark matter subhalo.
        paths
            The `Paths` instance which contains the path to the folder where the results of the fit are written to.
        instance
            The simulation instance, which includes the dark matter subhalo used to simulate the dataset.
        """
        search = af.Nautilus(
            paths=paths,
            n_live=75,
            n_batch=50,
        )

        analysis = al.AnalysisImaging(dataset=dataset, adapt_images=self.adapt_images)

        return search.fit(model=model, analysis=analysis)


"""
__Sensitivity Mapping__

We combine the objects above and perform sensitivity mapping, exactly as in the galaxy-scale example. The galaxy
centres are passed to the `SimulateImaging` class for over sampling.

__Adapt Image S/N Cap__

The source adapt image is capped at a signal-to-noise of 3.0 before it is used by the adaptive
image-mesh and the adaptive regularization. Without the cap the brightest peak dominates the
weights (they scale as a power of the adapt image), so fainter multiply-imaged features get too
few source pixels and too little regularization weight. Capping makes every feature above S/N 3.0
count equally. The cap is applied to an explicit copy so the raw S/N image is untouched.
"""
paths = af.DirectoryPaths(
    path_prefix=Path("group", "features"),
    name="subhalo_sensitivity_mapping",
)

galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(result=result)

adapt_image_snr_cap = 3.0

source_adapt_image = galaxy_image_name_dict["('galaxies', 'source')"].copy()
source_adapt_image[source_adapt_image > adapt_image_snr_cap] = adapt_image_snr_cap
galaxy_image_name_dict["('galaxies', 'source')"] = source_adapt_image

adapt_images = al.AdaptImages(galaxy_name_image_dict=galaxy_image_name_dict)

sensitivity = af.Sensitivity(
    paths=paths,
    simulation_instance=simulation_instance,
    base_model=base_model,
    perturb_model=perturb_model,
    simulate_cls=SimulateImaging(mask=mask, psf=dataset.psf, centre_list=all_centres),
    base_fit_cls=BaseFit(adapt_images=adapt_images),
    perturb_fit_cls=PerturbFit(adapt_images=adapt_images),
    perturb_model_prior_func=perturb_model_prior_func,
    number_of_steps=number_of_steps,
    number_of_cores=2,
)

sensitivity_result = sensitivity.run()

"""
__Results__

The results are in the folder `output/group/features/subhalo_sensitivity_mapping`. Nine pairs of model-fits have been
performed, one pair for a halo injected at each of the nine (y,x) grid positions.

We print the `log_evidence_differences` of every cell of the sensitivity map. A large positive value means the data
favour the model with a halo, so a halo of this mass at this position would have been detected (once compared with
the chosen detection threshold).
"""
print("Log evidence differences (perturbed fit minus base fit):")
print(sensitivity_result.log_evidence_differences.native)

"""
__Injected-Signal S/N Map__

The evidence map above needs eighteen non-linear searches. A much cheaper quantity shows where the injected halos
change the data most: the signal-to-noise of the change each halo makes to the model image,

    S/N = sqrt( sum over the mask of ((image_with_halo - image_without_halo) / noise)^2 )

A halo whose S/N is far below one cannot be detected by any fit. A halo with a large S/N may be detectable, though
the full evidence map is still needed because the base model can partly absorb the change. The S/N map is therefore
an upper bound on sensitivity and a guide to where the expensive fits matter. It is not a replacement for them.

We compute it on the same nine grid positions, using the noise map of the data. The images are model images of
`FitImaging`, so they are convolved with the PSF and over sampled as in the fit.

We compute it twice: once with the companion galaxies in the tracer, and once without them. The difference between the
two maps shows how the companions' deflection moves the regions where a halo is detectable.

__Which Lens Model__

The S/N map needs only a lens model, not a fit. This dataset is simulated, so we use the lens that simulated it,
stored in `tracer.json` in the dataset folder: the main lens, the two companions and the source. Its main lens
also holds the subhalo the simulator put in the data, so we rebuild that galaxy without it.

The map then does not depend on how well the base fit converged. For real data, use the galaxies of the
`simulation_instance` above instead.
"""
step = 2.0 * grid_dimension_arcsec / number_of_steps
grid_centres = -grid_dimension_arcsec + step * (np.arange(number_of_steps) + 0.5)

true_tracer = al.from_json(file_path=dataset_path / "tracer.json")

"""
The simulator lists its galaxies as the main lens, the companions and then the source.
"""
true_main_lens = true_tracer.galaxies[0]

lens_galaxies = [
    al.Galaxy(
        redshift=true_main_lens.redshift,
        bulge=true_main_lens.bulge,
        mass=true_main_lens.mass,
    )
]
extra_galaxies = list(true_tracer.galaxies[1:-1])
source_galaxy = true_tracer.galaxies[-1]


def injected_snr_map_from(deflector_galaxies):
    """
    The injected-signal S/N of a `1e10` solar mass halo at every grid position, for a lens made of the input
    deflector galaxies.

    Row 0 of the returned map is the largest y (the top of the image) and column 0 is the smallest x (the left), so
    the map has the same orientation as the plotted data.
    """
    tracer_no_halo = al.Tracer(galaxies=[*deflector_galaxies, source_galaxy])

    model_image_no_halo = al.FitImaging(
        dataset=dataset, tracer=tracer_no_halo
    ).model_data

    snr_map = np.zeros((number_of_steps, number_of_steps))

    for i, centre_y in enumerate(grid_centres[::-1]):
        for j, centre_x in enumerate(grid_centres):
            halo = al.Galaxy(
                redshift=0.5,
                mass=al.mp.NFWMCRLudlowSph(
                    centre=(centre_y, centre_x),
                    mass_at_200=1e10,
                    redshift_object=0.5,
                    redshift_source=1.0,
                ),
            )

            tracer_halo = al.Tracer(galaxies=[*deflector_galaxies, halo, source_galaxy])

            model_image_halo = al.FitImaging(
                dataset=dataset, tracer=tracer_halo
            ).model_data

            residual = (model_image_halo - model_image_no_halo) / dataset.noise_map

            snr_map[i, j] = np.sqrt(np.sum(np.square(residual)))

    return snr_map


snr_map_with_companions = injected_snr_map_from(
    deflector_galaxies=[*lens_galaxies, *extra_galaxies]
)
snr_map_without_companions = injected_snr_map_from(deflector_galaxies=lens_galaxies)

snr_map_difference = snr_map_with_companions - snr_map_without_companions

print("Grid centres (arcsec):", grid_centres)
print("Injected-signal S/N map, with companions (row 0 = top):")
print(np.round(snr_map_with_companions, 3))
print("Injected-signal S/N map, without companions (row 0 = top):")
print(np.round(snr_map_without_companions, 3))
print("Difference (with minus without):")
print(np.round(snr_map_difference, 3))
print(
    "S/N map spread with companions (max - min):",
    np.round(np.ptp(snr_map_with_companions), 3),
)
print(
    "Largest change from the companions (max |difference|):",
    np.round(np.max(np.abs(snr_map_difference)), 3),
)

"""
Plot the three maps. Each map pixel is one grid cell, `step` arcsec across, so the maps line up with the data.
"""
for snr_map, title in [
    (snr_map_with_companions, "Injected-Signal S/N (With Companions)"),
    (snr_map_without_companions, "Injected-Signal S/N (Without Companions)"),
    (snr_map_difference, "Injected-Signal S/N Difference (With - Without)"),
]:
    aplt.plot_array(
        array=al.Array2D.no_mask(values=snr_map, pixel_scales=step),
        title=title,
    )

"""
__Interpreting The Maps__

The S/N map is not spatially constant: how much a halo changes the image depends on where it sits relative to the
lensed emission. The map with companions also differs from the map without them (for this dataset, in every cell). Two things
cause this:

 - The companions add their own deflection, which moves and reshapes the arcs. A halo injected at a fixed position
   is then nearer to, or further from, the lensed emission, and the emission it overlaps is brighter or fainter.
 - Near a companion, the halo's deflection adds to a steep local deflection field, which changes how strongly it
   distorts the arcs that pass close by.

A sensitivity map of a group-scale lens must therefore be simulated with every group member in the lens model. A map
made with the main lens alone would put the regions of high sensitivity in the wrong places.

> **🤖 Ask AI:** In a group-scale strong lens, why would adding companion galaxies to the lens model change where a
> 1e10 solar mass dark matter subhalo is detectable, and when could it make a subhalo harder rather than easier to
> detect?
"""
