"""
Modeling Features (Group): Line-of-Sight Halos
==============================================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/group/features/advanced/los_halos/start_here.ipynb) for the shared concepts and a guide to the examples.

This script fits a group-scale strong lens whose field contains a galaxy at a different redshift from the group.
It extends `scripts/group/modeling.py` by one component, a line-of-sight (LOS) halo, and shows how its redshift puts
it on its own plane of the multi-plane ray tracing.

The galaxies in a group field divide into two kinds:

 - **Galaxies at the group redshift.** The main lens galaxy and the extra galaxies of `scripts/group/modeling.py`.
   They share one redshift, so the `Tracer` puts them on one plane and their deflections simply add. Every group
   example already models these.
 - **Galaxies at another redshift.** A galaxy that looks like one more companion but whose spectroscopic redshift
   says it is in front of or behind the group. It deflects the light at a different point along its path, so it
   has a plane of its own and its effect on the arcs is not the same as that of a member at the same position.

This example models one such galaxy, `los_halo_0` at z=0.3, explicitly. The dataset also contains a population of
dark LOS halos that the model leaves out; `start_here.py` explains why.

__Contents__

- **Dataset:** Load (auto-simulating if absent) the group LOS halos dataset.
- **Mask:** The same 7.5" circular mask as `scripts/group/modeling.py`.
- **Centres and Redshifts:** Load the centre of every galaxy and set the LOS halo's redshift.
- **Model:** The group model plus the LOS halo.
- **Where The LOS Halo Goes:** Why `los_halo_0` sits in the `galaxies` collection.
- **Planes:** Build a tracer from the model and check the LOS halo has its own plane.
- **Search and Analysis:** Fit the model with Nautilus.
- **Result:** Inspect the fit, including the residuals left by the unmodelled dark halos.

__Model__

The model fitted is:

 - The main lens galaxy's light is a `Sersic` and its total mass distribution is an `Isothermal` (z=0.5)
   [12 parameters].
 - The group's external shear is an `ExternalShear` held in a `MassField` (z=0.5) [2 parameters].
 - The two extra galaxies have `SersicSph` light and tidally truncated `dPIEMassSph` mass, centres fixed to their
   observed centres of light (z=0.5) [8 parameters].
 - The LOS halo has `SersicSph` light and `IsothermalSph` mass, centre fixed to its observed centre of light (z=0.3)
   [4 parameters].
 - The source galaxy's light is a `SersicCore` (z=1.0) [7 parameters].

The number of free parameters and non-linear parameter space is N=33.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path
import autofit as af
import autolens as al
import autolens.plot as aplt

"""
__Dataset__

Load the `los_halos` group dataset. If it does not exist yet, the simulator in this folder creates it.
"""
dataset_name = "los_halos"
dataset_path = Path("dataset", "group", dataset_name)

al.util.dataset.simulate_if_needed(
    dataset_path,
    simulator="scripts/group/features/advanced/los_halos/simulator.py",
)

dataset = al.Imaging.from_fits(
    data_path=dataset_path / "data.fits",
    psf_path=dataset_path / "psf.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    pixel_scales=0.1,
)

aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Mask__

The same 7.5" circular mask as `scripts/group/modeling.py`. It contains the LOS halo at (2.0", -4.5") as well as
the group galaxies.
"""
mask_radius = 7.5

mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=mask_radius,
)

dataset = dataset.apply_mask(mask=mask)

aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Centres and Redshifts__

The simulator wrote one JSON file of centres for each kind of galaxy. In a real analysis you measure the centres
from the image (for example with `imaging/data_preparation/gui/extra_galaxies_centres.py`) and sort the galaxies
into these files using their redshifts.

The redshifts come from spectroscopy. A galaxy whose redshift matches the group's goes in
`extra_galaxies_centres.json`; one at a clearly different redshift goes in `los_halo_centres.json`, with its
redshift in `los_halo_redshifts` below, in the same order. A galaxy with no redshift is usually treated as a group
member, which is only an assumption: if its redshift is later measured to differ, move it to the LOS list.
"""
z_group = 0.5
z_source = 1.0

main_lens_centres = al.from_json(file_path=dataset_path / "main_lens_centres.json")
extra_galaxies_centres = al.from_json(
    file_path=dataset_path / "extra_galaxies_centres.json"
)
los_halo_centres = al.from_json(file_path=dataset_path / "los_halo_centres.json")

los_halo_redshifts = [0.3]

"""
__Over Sampling__

Adaptive over sampling at the centre of every galaxy with light, the LOS halo included.
"""
all_centres = (
    list(main_lens_centres) + list(extra_galaxies_centres) + list(los_halo_centres)
)

over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=dataset.grid,
    sub_size_list=[4, 2, 2],
    radial_list=[0.3, 0.6],
    centre_list=all_centres,
)

dataset = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)

"""
__Model__

The main lens galaxy, the group's shear and the extra galaxies are composed as in `scripts/group/modeling.py`, all
at the group redshift. One difference: the extra galaxies' light centres, as well as their mass centres, are fixed
to their observed centres of light.
"""
lens_dict = {}

for i, centre in enumerate(main_lens_centres):

    bulge = af.Model(al.lp.Sersic)
    mass = af.Model(al.mp.Isothermal)

    lens_dict[f"lens_{i}"] = af.Model(
        al.Galaxy,
        redshift=z_group,
        bulge=bulge,
        mass=mass,
    )

field = af.Model(
    al.MassField, redshift=z_group, shear=af.Model(al.mp.ExternalShear)
)

extra_galaxies_list = []

for centre in extra_galaxies_centres:

    bulge = af.Model(al.lp.SersicSph)
    bulge.centre = centre

    mass = af.Model(al.mp.dPIEMassSph)
    mass.centre = centre
    mass.sigma = af.UniformPrior(lower_limit=0.0, upper_limit=300.0)
    mass.r_core = 0.0  # vanishing core: fixed; the dPIE is analytic at r_core = 0
    mass.r_cut = 10.0  # truncation fixed at a fiducial radius
    mass.redshift_object = z_group
    mass.redshift_source = z_source
    mass.H0 = 67.66  # pinned: model constants, not parameters to sample
    mass.Om0 = 0.30966

    extra_galaxies_list.append(
        af.Model(al.Galaxy, redshift=z_group, bulge=bulge, mass=mass)
    )

extra_galaxies = af.Collection(extra_galaxies_list)

"""
__LOS Halos__

Each LOS halo is a `Galaxy` with its own fixed redshift, which is all it takes to put it on its own plane. Its light
is a `SersicSph` and its mass an `IsothermalSph`, both centred on its observed centre of light, leaving four free
parameters: the light's intensity, effective radius and Sersic index, and the mass's Einstein radius.

Fixing the centre to the observed light is safe here because the halo is in front of the group, so nothing lenses
its light. For a luminous halo behind the group, the observed centre is deflected by the group and is not its true
centre: free its centre, or trace the observed centre back to the halo's plane, before fixing it.

As for every mass profile in a multi-plane model, the `einstein_radius` is the one the halo would have for a
source at the last plane; the `Tracer` rescales its deflection for the planes in between.
"""
los_halo_dict = {}

for i, (centre, redshift) in enumerate(zip(los_halo_centres, los_halo_redshifts)):

    bulge = af.Model(al.lp.SersicSph)
    bulge.centre = centre

    mass = af.Model(al.mp.IsothermalSph)
    mass.centre = centre
    mass.einstein_radius = af.UniformPrior(lower_limit=0.0, upper_limit=2.0)

    los_halo_dict[f"los_halo_{i}"] = af.Model(
        al.Galaxy, redshift=redshift, bulge=bulge, mass=mass
    )

"""
__Source__

The source is a `SersicCore` at z=1.0, as in `scripts/group/modeling.py`.
"""
source = af.Model(al.Galaxy, redshift=z_source, bulge=af.Model(al.lp.SersicCore))

"""
__Where The LOS Halo Goes__

The LOS halo sits in the `galaxies` collection beside `lens_0` and the source, under its own name `los_halo_0`.

`AnalysisImaging` builds its `Tracer` from three collections only: `galaxies`, `extra_galaxies` and
`scaling_galaxies` (plus the `fields`). A galaxy in a collection with any other name, for example a new
`los_galaxies=af.Collection(...)`, is never passed to the tracer. It would still appear in `model.info` and add
free parameters, but it would deflect no light, and the fit would give no error. Keep modelled LOS halos in
`galaxies` (or in `extra_galaxies`, if you prefer them grouped with the companions).
"""
model = af.Collection(
    galaxies=af.Collection(**lens_dict, **los_halo_dict, source=source),
    fields=field,
    extra_galaxies=extra_galaxies,
)

"""
The `info` attribute shows the model. Compare the `redshift` lines: `lens_0` and the extra galaxies are at 0.5,
`los_halo_0` at 0.3.
"""
print(model.info)

"""
__Planes__

The `Tracer` groups galaxies into planes by their redshifts. To see the planes this model produces, build a tracer
from the median of every prior (no fit is needed) and print its plane redshifts.

There are three: the LOS halo's plane at z=0.3, one shared plane at z=0.5 holding the main lens galaxy, both extra
galaxies and the shear, and the source plane at z=1.0. Light from the source is deflected at z=0.5 first and then
at z=0.3, which is what makes the LOS halo's effect differ from that of a member at the same position.
"""
analysis = al.AnalysisImaging(dataset=dataset)

instance = model.instance_from_prior_medians()
tracer = analysis.tracer_via_instance_from(instance=instance)

print(f"Plane redshifts: {[float(z) for z in tracer.plane_redshifts]}")
print(
    f"los_halo_0 is on plane {tracer.plane_index_via_redshift_from(redshift=los_halo_redshifts[0])}; "
    f"the group galaxies are on plane {tracer.plane_index_via_redshift_from(redshift=z_group)}."
)

"""
__Search__

A Nautilus search, as in `scripts/group/modeling.py`. With 33 free parameters the model is a little larger than
the group example's; see that script for the search settings and expected run times.
"""
search = af.Nautilus(
    path_prefix=Path("group") / "features",
    name="los_halos",
    unique_tag=dataset_name,
    n_live=150,
    n_batch=50,
    iterations_per_quick_update=10000,
)

"""
__Model-Fit__

Fit the model to the data.
"""
result = search.fit(model=model, analysis=analysis)

"""
__Result__

The result shows the inferred parameters of every galaxy, `los_halo_0` included.
"""
print(result.info)

aplt.subplot_tracer(tracer=result.max_log_likelihood_tracer, grid=result.grids.lp)
aplt.subplot_fit_imaging(fit=result.max_log_likelihood_fit)

"""
__Unmodelled Dark Halos__

The data was simulated with ~45 dark LOS halos that this model does not contain. Look at the normalized residual
map in the fit subplot: any structure left along the arcs is their imprint. The heavier dark halos near the arcs can
leave a clear residual; most halos are too light or too far from the arcs to show.

Absorbing these residuals into an explicit model, one halo at a time, is a halo detection problem (see
`group/features/advanced/subhalo`). Asking what population of halos they are consistent with is a statistical
problem, which is what the dark halo population in `simulator.py` is for.

__Wrap Up__

This example has shown:

 - A galaxy at a different redshift from the group goes on its own plane simply by being given its own redshift.
 - Its redshift, not just its position, sets its effect on the arcs.
 - Modelled LOS halos belong in `galaxies` (or `extra_galaxies`); any other collection is silently ignored.

To model several LOS galaxies, add their centres to `los_halo_centres.json` and their redshifts to
`los_halo_redshifts`; the loop above creates `los_halo_0`, `los_halo_1`, and so on.
"""
