"""
Modeling: Cosmology
===================

This guide shows how to choose the cosmology of a lens model and how to fit its parameters.

A lens model depends on cosmology in three places:

 - The `Tracer` uses it to scale deflection angles between planes.
 - Mass profiles defined by physical quantities use it to convert them to lensing units. Examples are the NFW
   profiles set by a mass `M200` and the dPIE profiles set by a velocity dispersion.
 - Relations such as `Ludlow16` use it to predict the concentration of a dark matter halo from its mass.

You choose the cosmology once and all three use it. You never have to input it to a mass profile.

__Contents__

- **Default:** The cosmology used when you do not choose one.
- **Choosing A Cosmology:** The cosmologies available and how to change their parameters.
- **Mass Profiles:** How the mass profiles of a `Tracer` follow its cosmology.
- **Dataset:** Simulate a double source plane lens whose lens galaxy has an NFW halo.
- **Fixed Cosmology:** Fit a dataset assuming a cosmology.
- **Free Cosmology:** Make cosmological parameters free parameters of the lens model.
- **Likelihood:** Check that the likelihood responds to the matter density.
- **Search:** Fit the model.
- **One Profile:** Give a single mass profile a cosmology of its own.
- **Wrap Up:** Summary of the script and next steps.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path

import autofit as af
import autolens as al

"""
__Default__

If you do not choose a cosmology, everything uses `Planck18`: a flat Universe with the parameters of the Planck 2018
results.
"""
cosmology = al.cosmo.default_cosmology()

print(type(cosmology).__name__, cosmology.H0, cosmology.Om0)

"""
__Choosing A Cosmology__

These cosmologies are available:

 - `Planck18` and `Planck15`: the Planck 2018 and 2015 results.
 - `FlatLambdaCDM`: a flat Universe with a cosmological constant.
 - `FlatwCDM`: a flat Universe whose dark energy has a constant equation of state `w0`.

Any parameter can be changed, including those of the Planck cosmologies.
"""
planck_15 = al.cosmo.Planck15()
planck_18_high_h0 = al.cosmo.Planck18(H0=73.0)
lambda_cdm = al.cosmo.FlatLambdaCDM(H0=70.0, Om0=0.3)
w_cdm = al.cosmo.FlatwCDM(w0=-0.9)

"""
__Mass Profiles__

Below, the lens galaxy has an NFW halo set by its mass `M200`, with its concentration given by the `Ludlow16`
relation. We do not input a cosmology to it.
"""
lens = al.Galaxy(
    redshift=0.5,
    mass=al.mp.NFWM200Sph(
        centre=(0.0, 0.0),
        mass_at_200=3.0e14,
        c200=al.mp.Ludlow16(),
        redshift_object=0.5,
        redshift_source=2.0,
    ),
)

source_0 = al.Galaxy(
    redshift=1.0,
    bulge=al.lp.ExponentialSph(centre=(0.15, 0.1), intensity=0.5, effective_radius=0.2),
)

source_1 = al.Galaxy(
    redshift=2.0,
    bulge=al.lp.ExponentialSph(
        centre=(-0.1, 0.05), intensity=0.5, effective_radius=0.2
    ),
)

galaxies = [lens, source_0, source_1]

"""
The halo follows the cosmology of its `Tracer`. The same mass `M200` gives a different `kappa_s` in each cosmology.
"""
for cosmology in [al.cosmo.Planck18(), al.cosmo.Planck15(), lambda_cdm]:
    tracer = al.Tracer(galaxies=galaxies, cosmology=cosmology)

    print(type(cosmology).__name__, tracer.galaxies[0].mass.kappa_s)

"""
The galaxies we input are not changed: `lens.mass` still uses the default cosmology. To inspect the halo in the
cosmology of the `Tracer`, use `tracer.galaxies`, as we did above.

__Dataset__

We simulate imaging of this lens using the default cosmology. With two sources behind the lens, the image depends on
the ratio of their distances, and therefore on the matter density `Om0`.
"""
grid = al.Grid2D.uniform(shape_native=(80, 80), pixel_scales=0.1, over_sample_size=4)

psf = al.Convolver.from_gaussian(
    shape_native=(11, 11), sigma=0.1, pixel_scales=grid.pixel_scales
)

simulator = al.SimulatorImaging(
    exposure_time=300.0,
    psf=psf,
    background_sky_level=5.0,
    add_poisson_noise_to_data=True,
    noise_seed=1,
)

dataset = simulator.via_tracer_from(tracer=al.Tracer(galaxies=galaxies), grid=grid)

mask = al.Mask2D.circular(
    shape_native=dataset.shape_native, pixel_scales=dataset.pixel_scales, radius=3.5
)

dataset = dataset.apply_mask(mask=mask)

"""
__Fixed Cosmology__

To fit a dataset assuming a cosmology, input it to the `Analysis`. The `Tracer` of every model it fits, and the mass
profiles inside it, use this cosmology.
"""
analysis = al.AnalysisImaging(dataset=dataset, cosmology=al.cosmo.Planck15())

"""
__Free Cosmology__

To fit cosmological parameters, add a cosmology to the model beside its `galaxies`. This takes priority over the
cosmology of the `Analysis`.

Every parameter of the cosmology starts fixed to its default value. We make the matter density `Om0` free.

The halo needs nothing extra. For every `Om0` the fit samples, its `M200`, its concentration and the ray-tracing all
use that same `Om0`.
"""
halo = af.Model(al.mp.NFWM200Sph)
halo.centre = (0.0, 0.0)
halo.mass_at_200 = af.LogUniformPrior(lower_limit=1.0e14, upper_limit=1.0e15)
halo.c200 = al.mp.Ludlow16()
halo.redshift_object = 0.5
halo.redshift_source = 2.0

cosmology = af.Model(al.cosmo.FlatLambdaCDM)
cosmology.Om0 = af.UniformPrior(lower_limit=0.1, upper_limit=0.6)

model = af.Collection(
    galaxies=af.Collection(
        lens=af.Model(al.Galaxy, redshift=0.5, mass=halo),
        source_0=source_0,
        source_1=source_1,
    ),
    cosmology=cosmology,
)

"""
The `info` shows a model with two free parameters: the mass of the halo and the matter density. The sources are fixed
to their true values to keep this guide fast. A real analysis would fit them too.
"""
print(model.info)

"""
__Likelihood__

Before running a search, we check that the likelihood depends on `Om0`. We compute it for three values, with the mass
of the halo at its true value. It is highest at the `Om0` used to simulate the data.
"""
analysis = al.AnalysisImaging(dataset=dataset, use_jax=False)

Om0_true = al.cosmo.default_cosmology().Om0

for Om0 in [0.2, Om0_true, 0.4]:
    instance = model.instance_from_vector(vector=[3.0e14, Om0])

    log_likelihood = analysis.log_likelihood_function(instance=instance)

    print(f"Om0 = {Om0}: log likelihood = {log_likelihood:.2f}")

"""
__Search__

The model is fitted like any other lens model.
"""
search = af.Nautilus(
    path_prefix=Path("guides") / "modeling",
    name="cosmology",
    n_live=100,
)

result = search.fit(model=model, analysis=al.AnalysisImaging(dataset=dataset))

print(result.info)

"""
The cosmology of the best-fit model is available from its `Tracer`.
"""
print(result.max_log_likelihood_tracer.cosmology.Om0)

"""
__One Profile__

Mass profiles that depend on cosmology have an optional `cosmology` input. Use it when you study a profile on its own,
without a `Tracer`.
"""
halo_alone = al.mp.NFWM200Sph(
    mass_at_200=3.0e14,
    c200=al.mp.Ludlow16(),
    redshift_object=0.5,
    redshift_source=2.0,
    cosmology=lambda_cdm,
)

print(halo_alone.kappa_s)

"""
A profile with its own cosmology keeps it. Putting it in a `Tracer` with a different cosmology raises an error, because
the lens model would then assume two cosmologies.
"""
try:
    al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=halo_alone), source_1],
        cosmology=al.cosmo.Planck18(),
    )
except al.exc.ProfileException as e:
    print(e)

"""
__Wrap Up__

You can now choose a cosmology for a `Tracer` or a fit, and make its parameters free.

 - `guides/units/cosmology`: use a cosmology to convert lensing quantities to physical units.
 - `point_source/features/time_delays`: measure the Hubble constant from time delays.
 - `imaging/features/advanced/double_source_plane_lens`: model a double source plane lens.
 - `guides/modeling/advanced/graphical`: fit one cosmology to many lenses.
"""
