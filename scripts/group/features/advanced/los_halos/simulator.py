"""
Simulator: Group Line-of-Sight Halos
====================================

Read the [feature introduction](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/group/features/advanced/los_halos/start_here.ipynb) for the shared concepts and a guide to the examples.

This script simulates a group-scale strong lens whose light passes through mass at three kinds of redshift:

 - The **group** itself: the main lens galaxy and two extra galaxies, all at the group redshift z=0.5. These are
   the same galaxies as `scripts/group/simulator.py` and they all sit on one lens plane.
 - A **luminous line-of-sight (LOS) halo**: a visible galaxy at z=0.3, in front of the group. Its redshift is
   different from the group's, so the ray tracing gives it a plane of its own.
 - A **dark LOS halo population**: many small truncated NFW halos with no light, sampled statistically from a
   halo mass function on redshift planes in front of, at and behind the group, each plane with a negative-kappa
   sheet that removes the population's mean density.

The modeling example in this folder fits the group and the luminous LOS halo explicitly. It does not fit the
dark population, which is why this simulator includes it: the dataset then contains structure that the model
treats only statistically, as real data does.

__Contents__

- **Dataset Paths:** The simulated dataset is output to the `dataset/group/los_halos` folder.
- **Grid:** Define the 2D grid on which the image is evaluated and simulated.
- **Galaxy Centres:** Define the centres of the main lens galaxy, the extra galaxies and the LOS halo.
- **Over Sampling:** Set up the adaptive over-sampling grid for accurate light profile evaluation.
- **PSF and Simulator:** The PSF and the simulator's exposure time, sky and noise.
- **Group Galaxies:** The main lens galaxy and extra galaxies at the group redshift.
- **Luminous LOS Halo:** One visible galaxy at a redshift in front of the group.
- **Source Galaxy:** The source galaxy whose lensed images we simulate.
- **Dark LOS Halo Population:** Sample the dark halos and their negative-kappa sheets with the `LOSSampler`.
- **Ray Tracing:** Combine every galaxy and field into one multi-plane `Tracer`.
- **Output:** Output the simulated dataset, the tracer and the centre files.

__Model__

This script simulates `Imaging` of a group-scale strong lens where:

 - The main lens galaxy's light is a `SersicSph` and its total mass distribution is an `IsothermalSph` (z=0.5).
 - The two extra galaxies have `SersicSph` light and tidally truncated `dPIEMassSph` mass (z=0.5).
 - The luminous LOS halo has `SersicSph` light and `IsothermalSph` mass (z=0.3).
 - The dark LOS halos are `NFWTruncatedSph` profiles on 7 redshift planes (3 in front of the group, the group
   plane itself and 3 behind), each plane carrying
   a `MassField` with a negative-kappa `MassSheet`.
 - The source galaxy's light is a `SersicCore` (z=1.0).
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path
import autolens as al
import autolens.plot as aplt

from autogalaxy.cosmology import Planck15
from autolens.lens.los import LOSSampler

"""
__Dataset Paths__

The simulated dataset is output to `autolens_workspace/dataset/group/los_halos`.
"""
dataset_type = "group"
dataset_name = "los_halos"

dataset_path = Path("dataset", dataset_type, dataset_name)

"""
__Grid__

The same 25" x 25" grid at 0.1" per pixel as `scripts/group/simulator.py`.
"""
grid = al.Grid2D.uniform(
    shape_native=(250, 250),
    pixel_scales=0.1,
)

"""
__Galaxy Centres__

The main lens galaxy and the two extra galaxies are where they are in `scripts/group/simulator.py`. The luminous
LOS halo sits at (2.0", -4.5"), close to the group's Einstein ring of radius ~4", where its deflection perturbs the
lensed arcs.

The three lists are written to separate JSON files below, so the modeling script can treat each kind of galaxy
differently.
"""
z_group = 0.5
z_source = 1.0
z_los_halo = 0.3

main_lens_centres = [(0.0, 0.0)]
extra_galaxies_centres = [(3.5, 2.5), (-4.4, -5.0)]
los_halo_centres = [(2.0, -4.5)]

"""
__Over Sampling__

Adaptive over sampling at the centre of every galaxy with light: the group members and the luminous LOS halo. The
dark halos have no light, so they need none.
"""
over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=grid,
    sub_size_list=[32, 8, 2],
    radial_list=[0.3, 0.6],
    centre_list=main_lens_centres + extra_galaxies_centres + los_halo_centres,
)

grid = grid.apply_over_sampling(over_sample_size=over_sample_size)

"""
__PSF and Simulator__

A Gaussian PSF and the same exposure time, sky and noise as `scripts/group/simulator.py`. A fixed `noise_seed`
keeps the image noise reproducible; the halo sampling has its own seed below, so the two can be varied
separately.
"""
psf = al.Convolver.from_gaussian(
    shape_native=(11, 11),
    sigma=0.1,
    pixel_scales=grid.pixel_scales,
    convolve_over_sample_size=1,
)

simulator = al.SimulatorImaging(
    exposure_time=300.0,
    psf=psf,
    background_sky_level=0.1,
    add_poisson_noise_to_data=True,
    noise_seed=1,
)

"""
__Group Galaxies__

The main lens galaxy (`lens_0`) and the two extra galaxies, all at the group redshift z=0.5. Because they share a
redshift, the `Tracer` puts all three on the same plane: their deflections simply add.
"""
lens_0 = al.Galaxy(
    redshift=z_group,
    bulge=al.lp.SersicSph(
        centre=(0.0, 0.0), intensity=0.7, effective_radius=2.0, sersic_index=4.0
    ),
    mass=al.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=4.0),
)

main_lens_galaxies = [lens_0]

extra_galaxy_0 = al.Galaxy(
    redshift=z_group,
    bulge=al.lp.SersicSph(
        centre=(3.5, 2.5), intensity=0.9, effective_radius=0.8, sersic_index=3.0
    ),
    mass=al.mp.dPIEMassSph(
        centre=(3.5, 2.5),
        sigma=212.0,
        r_core=0.0,
        r_cut=10.0,
        redshift_object=z_group,
        redshift_source=z_source,
    ),
)

extra_galaxy_1 = al.Galaxy(
    redshift=z_group,
    bulge=al.lp.SersicSph(
        centre=(-4.4, -5.0), intensity=0.9, effective_radius=0.8, sersic_index=3.0
    ),
    mass=al.mp.dPIEMassSph(
        centre=(-4.4, -5.0),
        sigma=239.0,
        r_core=0.0,
        r_cut=10.0,
        redshift_object=z_group,
        redshift_source=z_source,
    ),
)

extra_galaxies = [extra_galaxy_0, extra_galaxy_1]

"""
__Luminous LOS Halo__

A visible galaxy at z=0.3, in front of the group. In the image it looks like one more companion; only its redshift,
measured spectroscopically in a real analysis, says it is not a group member.

Its mass is an `IsothermalSph`. As for every mass profile in a multi-plane `Tracer`, the `einstein_radius` is the
one it would have for a source at the last plane (here the source at z=1.0); the `Tracer` rescales its deflection
for the planes in between.

Because the halo is in front of the group, nothing lenses its light: the centre we see is its true centre. A
luminous halo behind the group would appear deflected by the group, so its observed centre would not be its true
centre (see `start_here.py`).
"""
los_halo_0 = al.Galaxy(
    redshift=z_los_halo,
    bulge=al.lp.SersicSph(
        centre=(2.0, -4.5), intensity=0.6, effective_radius=0.6, sersic_index=2.5
    ),
    mass=al.mp.IsothermalSph(centre=(2.0, -4.5), einstein_radius=0.6),
)

los_halos = [los_halo_0]

"""
__Source Galaxy__

The same cored Sersic source as `scripts/group/simulator.py`.
"""
source_galaxy = al.Galaxy(
    redshift=z_source,
    bulge=al.lp.SersicCore(
        centre=(0.0, 0.1),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
        intensity=3.0,
        effective_radius=0.4,
        sersic_index=1.0,
    ),
)

"""
__Dark LOS Halo Population__

The `LOSSampler` draws dark halos from a halo mass function within a light cone, assigns concentrations, converts
each to an `NFWTruncatedSph` and computes one negative-kappa sheet per plane. See
`scripts/imaging/features/advanced/los_halos/simulator.py` for each input and the physics behind it.

Two choices differ from the galaxy-scale example:

 - `cone_radius_arcsec=8.0`: the cone must cover the group's ~7.5" mask, not a ~3" galaxy-scale one.
 - `m_min=1e9`: a group-sized cone holds many more halos. With `m_min=1e8` there are ~450 of them and one image
   takes ~2 minutes; raising `m_min` to 1e9 keeps ~10x fewer, the heaviest and so the most visible, and the example
   quick. Lower it for science work.

`colossus` computes the mass function and concentration fits; install it with `pip install colossus`.
"""
sampler = LOSSampler(
    z_lens=z_group,
    z_source=z_source,
    planes_before_lens=3,
    planes_after_lens=3,
    m_min=1e9,
    m_max=1e11,
    cone_radius_arcsec=8.0,
    c_scatter=0.15,
    truncation_factor=100.0,
    cosmology=Planck15(),
    cosmology_name_colossus="planck15",
    seed=42,
)

dark_halos, dark_halo_fields = sampler.galaxies_and_fields_from()

print(f"Sampled {len(dark_halos)} dark LOS halos.")

for los_field in dark_halo_fields:
    print(
        f"  Plane z={los_field.redshift:.4f}: kappa_neg = {los_field.mass_sheet.kappa:.6e}"
    )

"""
__Ray Tracing__

Every galaxy and field goes into one `Tracer`, which groups them by redshift into planes and ray-traces through all
of them in order. The group's external shear is set to zero here; it is still a `MassField` at the group redshift,
so the modeling script's shear has a true value to recover.

The printed plane redshifts show the distinction this example teaches: the three group galaxies share the z=0.5
plane, while the luminous LOS halo has its own z=0.3 plane among the dark-halo planes.
"""
group_field = al.MassField(
    redshift=z_group,
    shear=al.mp.ExternalShear(gamma_1=0.0, gamma_2=0.0),
)

tracer = al.Tracer(
    galaxies=main_lens_galaxies
    + extra_galaxies
    + los_halos
    + dark_halos
    + [source_galaxy],
    fields=dark_halo_fields + [group_field],
)

print(f"Plane redshifts: {[round(float(z), 4) for z in tracer.plane_redshifts]}")

aplt.plot_array(array=tracer.image_2d_from(grid=grid), title="Image")

"""
__Dataset__

Pass the simulator the tracer to create the `Imaging` dataset.
"""
dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Output__

Output the dataset to .fits files, the tracer to .json, and one JSON file of centres for each kind of galaxy the
modeling script composes: main lens galaxies, extra galaxies and LOS halos.
"""
aplt.fits_imaging(
    dataset=dataset,
    data_path=dataset_path / "data.fits",
    psf_path=dataset_path / "psf.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    overwrite=True,
)

aplt.subplot_imaging_dataset(dataset=dataset)
aplt.plot_array(array=dataset.data, title="Data")

al.output_to_json(
    obj=tracer,
    file_path=Path(dataset_path, "tracer.json"),
)

al.output_to_json(
    obj=al.Grid2DIrregular(main_lens_centres),
    file_path=Path(dataset_path, "main_lens_centres.json"),
)

al.output_to_json(
    obj=al.Grid2DIrregular(extra_galaxies_centres),
    file_path=Path(dataset_path, "extra_galaxies_centres.json"),
)

al.output_to_json(
    obj=al.Grid2DIrregular(los_halo_centres),
    file_path=Path(dataset_path, "los_halo_centres.json"),
)

"""
__Positions__

Solve for the lensed positions of the source centre, which the group modeling scripts can use to help the
non-linear search converge. The solver ray-traces through the full multi-plane tracer, LOS halos included.
"""
solver = al.PointSolver.for_grid(
    grid=al.Grid2D.uniform(shape_native=(500, 500), pixel_scales=0.1),
    pixel_scale_precision=0.001,
    magnification_threshold=0.01,
)

positions = solver.solve(
    tracer=tracer, source_plane_coordinate=source_galaxy.bulge.centre
)

al.output_to_json(
    obj=positions,
    file_path=dataset_path / "positions.json",
)

"""
The dataset can be viewed in the folder `autolens_workspace/dataset/group/los_halos`.
"""
