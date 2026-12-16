"""
Modeling Features: Mass Sheet Frame
===================================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/imaging/features/advanced/mass_stellar_dark/start_here.ipynb) for the shared concepts and a guide to the examples.

This script fits a lens whose mass is made of stars and a dark matter halo with a free inner slope (a gNFW profile).
It measures the fraction of dark matter, the inner slope of the halo, the stellar mass and the halo mass.

Lensed images measure the mass inside the Einstein radius well. They fix its radial shape only up to the mass-sheet
degeneracy: a change in the shape of the mass can be hidden by making the source plane larger or smaller. In ordinary
units the inner slope is therefore correlated with the size and position of the source and with the external shear,
which can bias the fit.

A `MassSheetFrame` takes a list of mass profiles and fits them in units where the size of the source plane stays
nearly the same when the shape of the mass changes. It describes the same physical lens, and the results are
converted back to physical units at the end.

__When To Use It__

Use the frame when you want the inner slope of the dark matter, or the split between stars and dark matter. If you
only want a total mass model, you do not need it: fit an `Isothermal` or `PowerLaw` as in `imaging/modeling.py`.

The frame removes a bias. It adds no information, so the errors on the slope remain as large as the data make them.
In the study behind this example, on simulated Euclid-like data with the lens light fixed to its true shape and
`scale_radius` fixed, the input slope was recovered acceptably in 27 of 27 fits in the frame and in 24 of 27 fits in
ordinary units. The mean offset of the slope was -0.12 in the frame and +0.32 in ordinary units.

Things to know before you use it:

 - **Units:** The external shear and the source plane are in frame units, which are the physical values divided by a
 number called `lambda0`. Fitted magnifications are `lambda0**2` times the physical ones.
 - **Time delays:** Compute them from `frame.physical`, with the shear and source position in physical units. Those
 from the frame itself are too large by `1 / lambda0`.
 - **External convergence:** The frame is not extra mass. Mass along the line of sight is still a `MassSheet`.
 - **Positions:** The threshold of a `PositionsLH` is given in physical units and converted for you.
 - **Lens light:** This script fixes the shape of the lens light in the second search. Fitting it at the same time as
 the frame is untested.
 - **Scale radius:** The `scale_radius` of the halo is fixed, because the arcs are far inside it. The halo mass `M200`
 extrapolates far beyond the arcs, so it depends on the value you choose.

__Contents__

- **When To Use It:** What the frame is for, and what it does not do.
- **Model:** The lens model fitted by each of the two searches.
- **Dataset & Mask:** Standard set up of the dataset and mask that is fitted.
- **Over Sampling:** Set up the adaptive over-sampling grid for accurate light profile evaluation.
- **Paths:** The path the results of both searches are output to.
- **Model (Search 1):** Compose a model of the lens light, a simple total mass and the source.
- **Search + Analysis + Model-Fit (Search 1):** Fit the first model.
- **Model (Search 2):** Compose the stars and dark matter in a `MassSheetFrame`.
- **Search + Analysis + Model-Fit (Search 2):** Fit the second model.
- **Run Time:** How long the two searches take.
- **Result (Search 2):** Overview of the results of the model-fit, in frame units.
- **Physical Units:** Convert the best fit to physical units.
- **Errors:** Medians and 95% intervals of the physical quantities, beside the values used to simulate the lens.
- **Wrap Up:** Summary of the script and next steps.

__Model__

This script fits an `Imaging` dataset of a 'galaxy-scale' strong lens in two searches:

 1) The lens light is a linear `Sersic`, the mass is an `Isothermal` with an `ExternalShear`, and the source is a
 Multi Gaussian Expansion. This measures the shape of the lens light.

 2) The shape of the lens light is fixed to the result of search 1. The mass is a `MassSheetFrame` holding a
 `SersicApertureMass` (the stars, with the shape of the light) and a `gNFWApertureMassSph` (the dark matter).

__Start Here Notebook__

If any code in this script is unclear, refer to the `imaging/start_here.ipynb` notebook. Chaining two searches is
described in `guides/modeling/chaining.ipynb`.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path
import numpy as np
from scipy.special import gamma
import autofit as af
import autolens as al
import autolens.plot as aplt

"""
__Dataset__

Load and plot the strong lens dataset `mass_stellar_dark_frame` via .fits files.
"""
dataset_name = "mass_stellar_dark_frame"
dataset_path = Path("dataset") / "imaging" / dataset_name

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running the corresponding
simulator script. This ensures that all example scripts can be run without manually simulating data first.
"""
al.util.dataset.simulate_if_needed(
    dataset_path,
    simulator="scripts/imaging/features/advanced/mass_stellar_dark/mass_sheet_frame_simulator.py",
)

dataset = al.Imaging.from_fits(
    data_path=dataset_path / "data.fits",
    psf_path=dataset_path / "psf.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    pixel_scales=0.05,
)

"""
__Mask__

Define a 2.8" circular mask, which includes the emission of the lens and source galaxies.
"""
mask_radius = 2.8

mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=mask_radius,
)

dataset = dataset.apply_mask(mask=mask)

"""
__Over Sampling__

Apply adaptive over sampling to ensure the lens galaxy light calculation is accurate, you can read up on over-sampling 
in more detail via the `autolens_workspace/*/guides/advanced/over_sampling.ipynb` notebook.
"""
over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=dataset.grid,
    sub_size_list=[8, 4, 2],
    radial_list=[0.3, 0.6],
    centre_list=[(0.0, 0.0)],
)

dataset = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)

aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Paths__

The path the results of both searches are output to:
"""
path_prefix = Path("imaging") / "features" / "mass_sheet_frame"

redshift_lens = 0.5
redshift_source = 1.0

"""
__Model (Search 1)__

Search 1 fits a lens model where:

 - The lens galaxy's light is a linear `Sersic` [6 parameters].

 - The lens galaxy's total mass is an `Isothermal` whose centre is that of the light [3 parameters].

 - The system's external shear is an `ExternalShear` held in a `MassField` [2 parameters].

 - The source galaxy's light is a Multi Gaussian Expansion [4 parameters].

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=15.

The arcs show that the Einstein radius is near 1.2", so its prior covers 0.8" to 1.6".
"""
bulge = af.Model(al.lp_linear.Sersic)

mass = af.Model(al.mp.Isothermal)
mass.centre = bulge.centre
mass.einstein_radius = af.UniformPrior(lower_limit=0.8, upper_limit=1.6)

lens = af.Model(al.Galaxy, redshift=redshift_lens, bulge=bulge, mass=mass)

field = af.Model(
    al.MassField, redshift=redshift_lens, shear=af.Model(al.mp.ExternalShear)
)

source_bulge = al.model_util.mge_model_from(
    mask_radius=1.5,
    total_gaussians=20,
    gaussian_per_basis=1,
    centre_prior_is_uniform=False,
)

source = af.Model(al.Galaxy, redshift=redshift_source, bulge=source_bulge)

model_1 = af.Collection(
    galaxies=af.Collection(lens=lens, source=source),
    fields=field,
)

"""
The `info` attribute shows the model in a readable format.
"""
print(model_1.info)

"""
The same model can also be visualized as a figure, making its structure easier to understand at a glance.
"""
af.ModelPlotter(model_1).figure()

"""
__Search + Analysis + Model-Fit (Search 1)__

We fit the first model with the nested sampling algorithm Nautilus.
"""
search_1 = af.Nautilus(
    path_prefix=path_prefix,
    name="search[1]__lens_light",
    unique_tag=dataset_name,
    n_live=100,
    n_batch=50,  # GPU lens model fits are batched and run simultaneously, see VRAM section below.
)

analysis_1 = al.AnalysisImaging(dataset=dataset)

result_1 = search_1.fit(model=model_1, analysis=analysis_1)

print(result_1.info)

aplt.subplot_fit_imaging(fit=result_1.max_log_likelihood_fit)

"""
__Model (Search 2)__

We take the shape of the lens light from the best fit of search 1. It is fixed in search 2, where it gives the shape
of both the light and the stellar mass. The brightness of the light is still solved for, because the profile is
linear.
"""
bulge_1 = result_1.max_log_likelihood_instance.galaxies.lens.bulge

light_shape = {
    "centre": tuple(bulge_1.centre),
    "ell_comps": tuple(bulge_1.ell_comps),
    "effective_radius": bulge_1.effective_radius,
    "sersic_index": bulge_1.sersic_index,
}

print(light_shape)

"""
The stars and the dark matter are each given by their mass inside a circle of radius `theta_ap`. Two things are fixed
by hand:

 - `theta_ap` is fixed to 1.2", near the Einstein radius. It is a choice of units, not a parameter to fit.

 - The two masses sum to 1. The overall mass of the profiles cancels in the frame, so one amplitude must be fixed.
 We do this by sharing one prior, `f_dm`, between the two: the dark matter has a mass of `f_dm` and the stars have
 `1.0 - f_dm`.

The `intensity` of the stars has no effect on their mass, so it is fixed to 1.0.

The inner slope of the gNFW has a uniform prior from 0.0 to 2.5 (an NFW has a slope of 1.0). Its
`scale_radius` is fixed to 10.0", the value used to simulate the lens. For a real lens you must choose this value, for
example from a mass-concentration relation, and it is worth repeating the fit with another.
"""
theta_ap = 1.2

f_dm = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)

stars = af.Model(
    al.mp.SersicApertureMass,
    intensity=1.0,
    mass_ap=1.0 - f_dm,
    theta_ap=theta_ap,
    **light_shape,
)

dark = af.Model(
    al.mp.gNFWApertureMassSph,
    centre=light_shape["centre"],
    mass_ap=f_dm,
    inner_slope=af.UniformPrior(lower_limit=0.0, upper_limit=2.5),
    scale_radius=10.0,
    theta_ap=theta_ap,
)

"""
The `MassSheetFrame` holds both profiles in its `profile_list`. Its `mass_offset` is the only parameter which sets the
total mass, and is close to zero when the Einstein radius is close to `theta_ap`. Its default prior is uniform from
-1.0 to 1.0.
"""
frame = af.Model(
    al.mp.MassSheetFrame,
    profile_list=[stars, dark],
    theta_ap=theta_ap,
)

lens = af.Model(
    al.Galaxy,
    redshift=redshift_lens,
    bulge=al.lp_linear.Sersic(**light_shape),
    mass=frame,
)

"""
The shear stays outside the `profile_list`, where it would be multiplied by the mass of the lens.

The shear and the source plane are in frame units, which are larger than physical units (by a factor of about 1.9 for
this lens). We therefore widen the prior on each component of the shear from its default of -0.3 to 0.3, and give the
source larger Gaussians and a wider prior on its centre than in search 1.

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=9.
"""
shear = af.Model(al.mp.ExternalShear)
shear.gamma_1 = af.UniformPrior(lower_limit=-0.6, upper_limit=0.6)
shear.gamma_2 = af.UniformPrior(lower_limit=-0.6, upper_limit=0.6)

field = af.Model(al.MassField, redshift=redshift_lens, shear=shear)

source_bulge = al.model_util.mge_model_from(
    mask_radius=3.0,
    total_gaussians=20,
    gaussian_per_basis=1,
    centre_prior_is_uniform=False,
    centre_sigma=1.0,
)

source = af.Model(al.Galaxy, redshift=redshift_source, bulge=source_bulge)

model_2 = af.Collection(
    galaxies=af.Collection(lens=lens, source=source),
    fields=field,
)

"""
The `info` attribute shows the model, including the masses of the stars and dark matter which share `f_dm`.
"""
print(model_2.info)

"""
The figure shows the same model, with the stars and dark matter inside the frame and the shear outside it.
"""
af.ModelPlotter(model_2).figure()

"""
__Search + Analysis + Model-Fit (Search 2)__

We now fit the second model.
"""
search_2 = af.Nautilus(
    path_prefix=path_prefix,
    name="search[2]__stars_dark_frame",
    unique_tag=dataset_name,
    n_live=150,
    n_batch=50,
)

analysis_2 = al.AnalysisImaging(dataset=dataset)

"""
__VRAM__

The `modeling` example explains how VRAM is used during GPU-based fitting and how to print the estimated VRAM
required by a model.

The method below prints the VRAM usage estimate for the analysis and model with the specified batch size,
it takes about 20-30 seconds to run so you may want to comment it out once you are familiar with your GPU's VRAM limits.
"""
analysis_2.print_vram_use(model=model_2, batch_size=search_2.batch_size)

"""
__Run Time__

On a laptop CPU with 12 cores, search 1 takes about 25 minutes and search 2 takes 30 to 40 minutes.

About 11 minutes of search 2 come after the sampling, when JAX compiles the calculation of the effective Einstein
radius, which is slow to compile for a `Sersic` mass profile. Your fit has not stalled. If you do not need this
quantity, set `effective_einstein_radius: false` in `config/latent.yaml` to skip it.
"""
result_2 = search_2.fit(model=model_2, analysis=analysis_2)

"""
__Result (Search 2)__

The `info` attribute summarises the fit. The shear and everything in the source plane are in frame units here.
"""
print(result_2.info)

aplt.subplot_tracer(tracer=result_2.max_log_likelihood_tracer, grid=result_2.grids.lp)

aplt.subplot_fit_imaging(fit=result_2.max_log_likelihood_fit)

aplt.corner_anesthetic(samples=result_2.samples)

"""
__Physical Units__

The frame converts its own results. For the best fit:

 - `lambda0` multiplies the shear, and lengths in the source plane, to give physical values.

 - `mass_scale` multiplies the mass-to-light ratio or `kappa_s` of a profile in `profile_list`.

 - `m_ap_physical` is the physical mass inside `theta_ap`, in angular units (arcsec^2).

 - `physical` is the physical lens, as a mass profile. Use it for any other calculation, such as a convergence map or
 time delays.
"""
instance = result_2.max_log_likelihood_instance

frame = instance.galaxies.lens.mass

print(f"lambda0 = {frame.lambda0:.4f}")
print(f"mass_scale = {frame.mass_scale:.4f}")
print(f"m_ap_physical = {frame.m_ap_physical:.4f} arcsec^2")

mass_within_circle = frame.physical.mass_angular_within_circle_from(radius=theta_ap)

print(f"Mass of `physical` inside theta_ap = {mass_within_circle:.4f} arcsec^2")

"""
Masses in angular units become solar masses when multiplied by the critical surface density of the lens, here in
solar masses per square arc-second.
"""
cosmology = al.cosmo.Planck15()

kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=redshift_lens)

critical_surface_density = (
    cosmology.critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
        redshift_0=redshift_lens, redshift_1=redshift_source
    )
    * kpc_per_arcsec**2
)

"""
The function below computes three masses from the stars and dark matter of a lens, in solar masses:

 - The total stellar mass, which is the mass-to-light ratio times the total light of the Sersic profile.

 - The dark matter mass inside `theta_ap`.

 - `M200`, the mass of the whole halo. We make an ordinary `gNFWSph` with the physical `kappa_s` and use its
 `mass_at_200_solar_masses` method.
"""


def masses_from(stars, dark, mass_scale):
    n = stars.sersic_index
    b = stars.sersic_constant

    total_light = (
        stars.intensity
        * 2.0
        * np.pi
        * n
        * stars.effective_radius**2
        * np.exp(b)
        * b ** (-2.0 * n)
        * gamma(2.0 * n)
    )

    stellar_mass = stars.mass_to_light_ratio * mass_scale * total_light

    dark_mass_within_theta_ap = dark.mass_ap * mass_scale

    halo = al.mp.gNFWSph(
        centre=dark.centre,
        kappa_s=dark.kappa_s * mass_scale,
        inner_slope=dark.inner_slope,
        scale_radius=dark.scale_radius,
    )

    m200 = halo.mass_at_200_solar_masses(
        redshift_object=redshift_lens,
        redshift_source=redshift_source,
        cosmology=cosmology,
    )

    return {
        "Stellar mass (total) [Msun]": stellar_mass * critical_surface_density,
        "Dark mass (< theta_ap) [Msun]": dark_mass_within_theta_ap
        * critical_surface_density,
        "M200 [Msun]": m200,
    }


"""
__Errors__

Each posterior sample has its own `lambda0` and `mass_scale`, so we convert many samples rather than the best fit
alone. Below we draw 300 samples in proportion to their weights and convert each one.

The position of the source is given relative to the centre of the frame, which is the centre of the lens.
"""


def physical_quantities_from(instance):
    frame = instance.galaxies.lens.mass
    stars, dark = frame.profile_list

    lambda0 = frame.lambda0
    shear = instance.fields.shear
    source_centre = instance.galaxies.source.bulge.profile_list[0].centre

    return {
        "f_dm (< theta_ap)": dark.mass_ap,
        "Inner slope": dark.inner_slope,
        "lambda0": lambda0,
        "Shear gamma_1": shear.gamma_1 * lambda0,
        "Shear gamma_2": shear.gamma_2 * lambda0,
        "Source centre y [arcsec]": (source_centre[0] - frame.centre[0]) * lambda0,
        "Source centre x [arcsec]": (source_centre[1] - frame.centre[1]) * lambda0,
        **masses_from(stars=stars, dark=dark, mass_scale=frame.mass_scale),
    }


np.random.seed(1)

draws = [
    physical_quantities_from(instance=result_2.samples.draw_randomly_via_pdf())
    for _ in range(300)
]

"""
The simulator saved the true lens in `tracer.json`. Its profiles are already in physical units, so their masses need
no scaling. To find its `lambda0` we put the true profiles in a frame.
"""
tracer_true = al.from_json(file_path=dataset_path / "tracer.json")

lens_true, source_true = tracer_true.galaxies
stars_true, dark_true = lens_true.stars, lens_true.dark
shear_true = tracer_true.fields[0].shear

truth = {
    "f_dm (< theta_ap)": dark_true.mass_ap / (stars_true.mass_ap + dark_true.mass_ap),
    "Inner slope": dark_true.inner_slope,
    "lambda0": al.mp.MassSheetFrame(
        profile_list=[stars_true, dark_true], theta_ap=theta_ap
    ).lambda0,
    "Shear gamma_1": shear_true.gamma_1,
    "Shear gamma_2": shear_true.gamma_2,
    "Source centre y [arcsec]": source_true.bulge.centre[0] - lens_true.bulge.centre[0],
    "Source centre x [arcsec]": source_true.bulge.centre[1] - lens_true.bulge.centre[1],
    **masses_from(stars=stars_true, dark=dark_true, mass_scale=1.0),
}

"""
We print the median and 95% interval of every quantity beside its input value.
"""
print(f"{'Quantity':<32}{'Input':>12}{'Median':>12}{'95% low':>12}{'95% high':>12}")

for name, value_true in truth.items():
    lower, median, upper = np.percentile(
        [draw[name] for draw in draws], [2.5, 50, 97.5]
    )

    print(f"{name:<32}{value_true:>12.4g}{median:>12.4g}{lower:>12.4g}{upper:>12.4g}")

"""
In our run, every input value was inside its 95% interval:

 - The dark matter fraction was 0.51 (0.48 to 0.53), for an input of 0.50.
 - The inner slope was 1.23 (1.10 to 1.37), for an input of 1.30.
 - The total stellar mass was 4.3e11 (4.1e11 to 4.5e11) solar masses, for an input of 4.4e11.
 - `M200` was 1.3e13 (0.9e13 to 1.8e13) solar masses, for an input of 1.1e13. Its interval is the widest because it
 extrapolates far beyond the arcs, and it does not include the uncertainty in the fixed `scale_radius`.

This is one simulated lens with one realisation of the noise, so your numbers may differ slightly.

__Wrap Up__

You have fitted stars and a gNFW halo in a `MassSheetFrame` and converted the result to physical units.

To use this on your own lens, set `theta_ap` near its Einstein radius, choose a `scale_radius` for the halo and check
that the first search describes the lens light well. The stellar mass takes its shape from that light, so an error in
the light becomes an error in the dark matter.
"""
