"""
Modeling: Cluster
=================

This script models the small multi-plane cluster lens simulated by ``cluster/simulator.py``: a Brightest
Cluster Galaxy (BCG) plus one satellite member at the lens redshift ``z = 0.5``, 10 lower-mass cluster
members modelled collectively via a luminosity-mass scaling relation, a standalone NFW host dark matter
halo *not* tied to any individual galaxy, and 2 background sources at *different* redshifts (``z = 1.0``
and ``z = 2.0``) which the cluster lenses into multiple images.

Cluster modeling almost always uses the *point source* API: rather than fitting the extended arc light
of each lensed source, only the image-plane positions of the brightest pixels of each multiple image are
fitted. Per-source positions, noise maps, and redshifts are loaded from a single hand-editable CSV that
the simulator writes (``point_datasets.csv``) via ``al.list_from_csv``. Cluster-member centres and
luminosities for the scaling tier are loaded from a second CSV (``scaling_galaxies.csv``) via
``al.galaxy_table_from_csv``.

__Contents__

- **Example:** What this script fits and the underlying simulator.
- **Simulation:** Overview of how the simulated dataset was generated.
- **Dataset:** Load the CCD image and the per-source point datasets from the combined CSV.
- **Model CSVs:** Load the named-galaxy mass + point CSVs written by the simulator.
- **Scaling Galaxies Table:** Load the scaling-tier centres + luminosities from the CSV.
- **Point Solver:** Set up the image-plane multiple-image solver.
- **Flagged Solves:** What happens in a fit when the solver cannot certify every image.
- **Memory:** How much memory a cluster fit needs.
- **Chi Squared:** Why this script uses an image-plane chi-squared.
- **Cluster Components:** The four categories of lensing object — main lens galaxies, scaling members, host halo, sources.
- **Redshifts:** Multi-plane redshift handling and the source-redshift / dataset-redshift pairing.
- **Model:** Compose the lens model fitted to the data.
- **Scaling Relation:** The shared two-parameter relation that ties every scaling member's mass to its luminosity.
- **Name Pairing:** How each ``Point`` model component is paired to its ``PointDataset``.
- **Search:** Configure the non-linear search used to fit the model.
- **Live Visual Update:** Push the quick-update image to a live display surface.
- **Analysis:** Create the ``AnalysisPoint`` objects, one per dataset, with ``AnalysisPoint.list_from``.
- **Factor Graph:** Combine per-dataset analyses into one global ``FactorGraphModel``.
- **Run Times:** Profiling the expected run time of the model-fit.
- **Output Folder Layout:** Description of the ``output`` folder structure.
- **Result:** Overview of the results of the model-fit.
- **Image-Plane Validation:** Check that the best-fit model reproduces every observed image.

__Example__

This script fits a ``PointDataset`` of a small multi-plane cluster where:

 - There are 2 main lens galaxies with ``dPIEMassSph`` total mass distributions, each with their centre
   fixed to the values written out by the simulator, free ``sigma`` and ``r_cut``, and a vanishing core
   (``r_core`` fixed at 0 — the standard convention for BCGs and members alike) [4 parameters].
 - There are 10 scaling-tier member galaxies. Each carries a ``dPIEMassSph`` mass with centre fixed,
   ``sigma`` / ``r_cut`` derived from the shared reference-anchored scaling relation and the per-member
   luminosity, and ``r_core`` fixed at 0 [1 parameter total for the entire tier].
 - There is 1 standalone ``NFWM200Sph`` host dark matter halo with its centre fixed and a free
   ``mass_at_200`` [1 parameter].
 - There are 2 source galaxies modeled as parameter-free ``PointSolved`` sources, each with its redshift
   pinned to the value in its ``PointDataset`` row; their source-plane centres are solved analytically
   by the fit rather than sampled [0 parameters].

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=6.

The ``dPIEMassSph`` profile is parameterized in Lenstool's native convention — ``sigma`` (fiducial
velocity dispersion ``v_disp`` in km/s), ``r_core`` and ``r_cut`` (arcsec) — so the
fitted posterior reads like a Lenstool results table (see ``cluster/simulator.py`` __dPIE Mass Profile__
for the conventions, and ``cluster/lenstool/`` for a published-model worked example).

The defining feature of cluster modeling is the scaling tier: 10 lower-mass members are fit jointly
with a *single free parameter* (``sigma_ref``, the fiducial velocity dispersion of a galaxy at the
reference magnitude; the relation's exponents are fixed at the Faber-Jackson values, following the
Lenstool convention). Adding more members to ``scaling_galaxies.csv`` in the future does not grow the
dimensionality of parameter space.

__Simulation__

This script fits the simulated cluster dataset produced by ``autolens_workspace/*/cluster/simulator.py``.
That simulator writes:

 - ``data.fits`` / ``noise_map.fits`` / ``psf.fits`` — CCD imaging of the cluster (used for visualization).
 - ``point_datasets.csv`` — one row per observed multiple image, grouped by source ``name``, with a
   ``redshift`` column per group. Loaded here with ``al.list_from_csv``.
 - ``mass.csv`` + ``light.csv`` + ``point.csv`` — named-galaxy CSVs carrying the full truth model
   (main galaxies + host halo + sources). Loaded here with ``al.galaxy_models_from_csv``. See
   ``scripts/cluster/csv_api.py`` for the schema walkthrough.
 - ``scaling_galaxies.csv`` — one row per scaling-tier member with columns ``y, x, luminosity``. Loaded
   here with ``al.galaxy_table_from_csv``.
 - ``tracer.json`` — true ``Tracer`` (used by visualization, not modeling).
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

import numpy as np
from pathlib import Path
import autofit as af
import autolens as al
import autolens.plot as aplt

"""
__Dataset__

Load the strong lens dataset ``cluster``, which is the dataset we will use to perform lens modeling.

We begin by loading a CCD image of the dataset. Although we perform point-source modeling and will not
use the imaging data in the model-fit, it is useful to load it for visualization.

The ``pixel_scales`` define the arc-second to pixel conversion factor of the image, which for the
dataset we are using is 0.1" / pixel.
"""
dataset_name = "simple"
dataset_path = Path("dataset", "cluster", dataset_name)

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running the corresponding
simulator script. This ensures that all example scripts can be run without manually simulating data first.
"""
al.util.dataset.simulate_if_needed(
    dataset_path, simulator="scripts/cluster/simulator.py"
)

data = al.Array2D.from_fits(file_path=dataset_path / "data.fits", pixel_scales=0.1)

"""
__Point Datasets__

We load the point datasets from the combined ``point_datasets.csv`` written by the simulator. This
returns a ``List[PointDataset]`` where each entry carries:

 - ``positions``: the image-plane (y, x) positions of that source's multiple images.
 - ``positions_noise_map``: the per-position positional uncertainty.
 - ``redshift``: the source redshift (different for each source — this is a multi-plane system).

The CSV is the recommended hand-editable input for cluster datasets: a user can edit positions, noise
values, or per-source redshifts directly in a spreadsheet rather than by writing Python.
"""
dataset_list = al.list_from_csv(file_path=dataset_path / "point_datasets.csv")

"""
We can print each dataset's name, positions, noise, and redshift.
"""
for dataset in dataset_list:

    print("Point Dataset Info:")
    print(dataset.info)
    print(f"Redshift: {dataset.redshift}")

"""
We can plot the cluster image with each source's positions overlaid.

Cluster-scale visualization (per-source colouring, per-image-group zoom panels, kpc scale bars) is
prototyped in ``autolens_workspace_test/scripts/cluster/visualization.py``; the default
``aplt`` helpers below are sufficient for this script.
"""
aplt.plot_array(array=data, title="")

for dataset in dataset_list:
    aplt.plot_grid(
        grid=al.Grid2DIrregular(np.atleast_2d(dataset.positions)),
        title=dataset.name,
    )

"""
__Model CSVs__

The simulator writes the truth model into three family-level CSVs — ``mass.csv`` (lens + halo mass
profiles), ``light.csv`` (lens + source light profiles), ``point.csv`` (source point components) — keyed
by a ``galaxy`` column with ``profile_class`` dispatch (see ``scripts/cluster/csv_api.py`` for the full
schema walkthrough). We load the mass and point families here; the light family is not needed for
point-source modeling (light profiles do not affect the lensing).

In a real analysis these CSVs come from upstream measurement: light-profile fits to the imaging data
populate ``light.csv``; the lens-galaxy centres in ``mass.csv`` are typically pinned to the light
centres (with their values then taken as ground truth). For cluster-scale point-source modeling the
observed centres remove a large block of degenerate parameters that the multiple-image positions alone
cannot constrain.
"""
mass_table = al.galaxy_models_from_csv(
    file_path=dataset_path / "mass.csv", family="mass"
)
point_table = al.galaxy_models_from_csv(
    file_path=dataset_path / "point.csv", family="point"
)

"""
__Scaling Galaxies Table__

The 10 scaling-tier cluster members live in ``scaling_galaxies.csv`` — one row per member with columns
``y, x, luminosity``. ``al.galaxy_table_from_csv`` returns a typed ``GalaxyTable`` carrying:

 - ``.centres`` — a ``Grid2DIrregular`` of per-member centres (y, x).
 - ``.luminosities`` — a list of per-member luminosities.

Both arrive in the same order as the CSV rows; the model loop below zips them together. Adding more
scaling members to a real cluster amounts to extending the CSV — no Python edits required.

In a real analysis the luminosities come from a prior light-only fit (e.g. an MGE bulge fit to the
imaging data, or a SLaM ``source_lp_0`` stage). See
``scripts/group/features/scaling_relation/modeling_for_luminosities.py`` for the standalone-fit
pattern, and ``scripts/group/features/scaling_relation/modeling.py`` for the full prose discussion.
"""
scaling_galaxies_table = al.galaxy_table_from_csv(
    file_path=dataset_path / "scaling_galaxies.csv"
)
scaling_galaxies_centres = scaling_galaxies_table.centres
scaling_galaxies_luminosity_list = scaling_galaxies_table.luminosities

print(f"Scaling galaxies centres: {scaling_galaxies_centres}")
print(f"Scaling galaxies luminosities: {scaling_galaxies_luminosity_list}")

"""
__Point Solver__

For point-source modeling we require a solver, which finds the multiple images of the mass model for a
point source at (y, x) in the source plane.

At cluster scale we use the ``CertifiedPointSolver``. It returns every image with ``|magnification|`` above
``magnification_threshold`` inside the field of the grid passed to ``for_grid``, or raises a flag when it
cannot be sure it has found them all. It never misses an image silently.

Clusters are where this matters. Grid-based image finders, including the triangle ``PointSolver``, lose
images that fall between their grid points: images split off beside a cluster member, and close pairs
straddling a critical curve, which are often the brightest images in the field. The galaxy-scale examples
in ``point_source`` use the same solver, because a coarse grid can also lose the faint image of a double.

The grid only sets the field (here its full 100" x 100" extent); the solver chooses its own search
resolution. Strong-lens mass models have a "central image" which is nearly always so demagnified it cannot
be observed. We discard it via ``magnification_threshold=0.1``; raise/lower this if your dataset does/does
not include a central image.

__Flagged Solves__

When a likelihood solves the lens equation (an image-plane chi-squared), a flagged solve gives a NaN log
likelihood instead of a score computed from an incomplete set of images. The search treats the NaN as a
failed sample and resamples that model.

A search that evaluates the likelihood on the host (Nautilus, emcee, dynesty and the other sampling
searches) first re-solves each flagged model with the solver's fallback settings (more search slots and a
finer stop scale), via ``AnalysisPoint.fallback_analysis``, and resamples only the models still flagged.
This holds for a single ``AnalysisPoint`` and for a factor graph of them fitted with an image-plane
chi-squared: the factor graph re-scores a flagged model through each factor's fallback
(``FactorGraphModel.fallback_analysis``). The summed likelihood cannot say which source's solve was
flagged, so the whole graph is re-scored, with every factor that has a fallback on its fallback solver.
Searches whose whole loop runs on the device (``NSS``, ``BlackJAXNUTS``, ``SMC``, the ``MultiStart*``
family) still resample flagged models.

__Memory__

Image-plane cluster fits need more memory than the likelihood alone suggests, because the solver and its
fallback are compiled functions of their own. For a factor graph the fallback is a second compiled copy of
the whole graph's likelihood. In a short image-plane fit of this dataset (3,000 likelihood evaluations on a
laptop CPU, with ``al.FitPositionsImagePairAllSolved`` in place of the solved source-plane fit) it raised
peak memory from 2.0 GB to 3.1 GB, and rescued 193 of the 266 flagged models. In the solver's testing, three
image-plane cluster fits ran out of memory after the search on 16 GB nodes. Give them 32 GB or more (64 GB
for catalogues of ~200 members). The solved source-plane search used below never calls the solver, so it
needs far less.

__Chi Squared__

For point-source modeling, the likelihood can be defined in the *image plane* (compare model
multiple-image positions to observed positions) or the *source plane* (collapse observed positions back
to a common source-plane location). This script searches with the solved source-plane chi-squared
(``al.FitPositionsSourceSolved``) — the recommended cluster search-stage fit — and reserves the
image-plane chi-squared, which requires the forward solve, for validating the
max-likelihood model; see ``autolens_workspace/*/cluster/likelihood_function`` for a full walkthrough.
The solver defined above is therefore used for visualization and validation rather than in every
likelihood evaluation.
"""
grid = al.Grid2D.uniform(
    shape_native=(100, 100),
    pixel_scales=1.0,  # The pixel-scale converts pixel units to arc-seconds.
    respect_small_datasets=False,  # The grid sets the solver's field, so it keeps its full size in smoke runs.
)

solver = al.CertifiedPointSolver.for_grid(grid=grid, magnification_threshold=0.1)

"""
__Cluster Components__

We organise the lensing objects into four distinct categories that map directly onto the simulator:

 - ``main_lens_galaxies``: The 2 individually-modelled cluster members (BCG + satellite). Each is fitted
   with a ``dPIEMassSph`` total mass profile whose centre is fixed to ``main_lens_centres[i]``.

 - ``scaling_galaxies``: The 10 scaling-tier cluster members. Each carries a ``dPIEMassSph`` mass with
   centre fixed (from the CSV), ``sigma`` / ``r_cut`` derived from the shared reference-anchored
   scaling relation (single free normalization ``sigma_ref``; exponents fixed and tied at
   ``alpha = 0.25`` for sigma and ``beta_cut = 1 + gamma - 2*alpha = 0.7`` for r_cut, with
   ``gamma = 0.2``) plus the per-member luminosity, and a vanishing unscaled core (``r_core = 0``).
   The whole tier contributes 1 free parameter to the model regardless of how many members are in
   the CSV.

 - ``host_halo``: A single standalone ``Galaxy`` carrying the cluster's ``NFWM200Sph`` dark matter
   halo. The halo is *not* tied to any individual member — it sits "on top of" the members and
   dominates the large-scale lensing.

 - ``source_galaxies``: 2 background sources, *at different redshifts* (so this is a genuine multi-plane
   lens). Each is modeled as a parameter-free ``PointSolved`` source whose redshift is pinned to the
   value in its ``PointDataset``; the solved source-plane fit computes each centre analytically.

The galaxy-scale analogue of the scaling-relation tier (with extended-light imaging modeling rather than
point-source) is demonstrated at
``scripts/group/features/scaling_relation/modeling.py``.

__Redshifts__

The two sources sit at *different* redshifts (``z = 1.0`` and ``z = 2.0``), so the ``Tracer`` ray-traces
through both planes when solving for the multiple images of the further source. The lens galaxies and
host halo all sit at ``z = 0.5``.

We pin each source's ``Galaxy.redshift`` to the redshift carried by its ``PointDataset`` — that's the
whole point of the CSV ``redshift`` column. Hardcoding ``redshift=1.0`` here would silently produce the
wrong multi-plane geometry.

For the host halo, ``NFWM200Sph`` requires ``redshift_object`` and ``redshift_source`` to evaluate
the Ludlow et al. (2016) concentration-mass relation. We anchor ``redshift_source`` to the *furthest*
source redshift (matching the convention used by the simulator), so the concentration is computed
against the deepest light cone in the system.

__Model__

We compose a lens model where:

 - The 2 main lens galaxies each have a ``dPIEMassSph`` mass profile with centre fixed, free
   ``sigma`` and ``r_cut``, and ``r_core`` fixed at 0 — 2 free parameters per galaxy [4 parameters].
 - The 10 scaling-tier members share a single free parameter: ``sigma_ref``, the fiducial velocity
   dispersion of a galaxy at the reference magnitude. Each member's parameters are computed as
   ``sigma_ref * (L / L_ref) ** 0.25`` and ``r_cut_ref * (L / L_ref) ** 0.7`` with the exponents fixed
   and tied; ``r_cut_ref`` (5.0") is held fixed at the simulator truth value and every member's
   ``r_core`` is fixed at 0 [1 parameter].
 - The host halo has an ``NFWM200Sph`` mass profile with centre fixed and a free ``mass_at_200``
   [1 parameter].
 - Each source has a parameter-free ``PointSolved`` model — the fit solves its source-plane centre
   analytically, so the sources contribute no free parameters [0 parameters].

The number of free parameters and therefore the dimensionality of non-linear parameter space is N=6.

__Scaling Relation__

The scaling relation is reference-anchored, the convention used by Lenstool and essentially every
published cluster strong-lensing analysis, in its modern (Bergamini et al. 2019) form:

    sigma_i  = sigma_ref * (L_i / L_ref) ** alpha       # alpha    = 0.25 (Faber-Jackson)
    r_cut_i  = r_cut_ref * (L_i / L_ref) ** beta_cut    # beta_cut = 1 + gamma - 2*alpha = 0.7
    r_core_i = 0                                        # vanishing core, NOT scaled

The reference luminosity ``L_ref`` is an **explicit fixed constant** (Lenstool's reference magnitude
``mag0``), *not* the maximum luminosity of the current sample. Anchoring to a fixed reference makes the
normalization invariant to which galaxies are placed in the scaling tier, and gives the single free
parameter ``sigma_ref`` a stable, interpretable meaning: the fiducial velocity dispersion (in km/s) of
a galaxy *at the reference magnitude*, for which a prior range is easy to motivate — unlike an abstract
multiplicative factor whose units depend on the (arbitrary) luminosity normalization. In a real analysis
set ``L_ref`` to the BCG magnitude (or a characteristic L*); here we use a fiducial ``L_ref = 1.0``. Only
luminosity *ratios* enter, so the CSV's luminosity units are irrelevant; magnitude catalogues convert via
``L_i / L_ref = 10 ** (0.4 * (m_ref - m_i))``.

The exponents are *fixed and tied* rather than fitted: Faber-Jackson gives sigma ∝ L^0.25, and
demanding a mass-to-light tilt M/L ∝ L^gamma for the member's total mass M ∝ sigma^2 * r_cut enforces
``2*alpha + beta_cut = 1 + gamma``, with ``gamma = 0.2`` universally fixed in the modern literature —
so ``beta_cut = 0.7``. (The older constant-M/L convention, gamma = 0 with radii ∝ L^0.5 and scaled
cores, matches the original Lenstool-era papers but is dated.) Member cores vanish: ``r_core`` is fixed
to zero — PyAutoLens's dPIE is analytic at ``r_core = 0`` — and is never scaled with luminosity. Since
the dPIE lens strength obeys b0 ∝ sigma^2, the sigma relation is equivalent to a b0 ∝ L^(2*alpha) =
L^0.5 scaling of the internal parameterization. Freeing an
exponent (or ``r_cut_ref``) is a one-line change described in the __Scaling Tier__ cell below —
useful as a systematics test, at the cost of the degeneracy between normalization and slope that the
fixed-exponent convention exists to avoid. When member velocity dispersions are available, the standard
refinement is to calibrate the exponents kinematically (Bergamini et al. 2019: sigma ∝ L^0.27-0.28 from
MUSE member kinematics, with the r_cut exponent from the fundamental plane).

The simulator's truth value is ``sigma_ref = 85.0`` km/s (at ``L_ref = 1.0``). The prior below is much
wider than the truth to give the search room.
"""
redshift_lens = 0.5
source_redshifts = [dataset.redshift for dataset in dataset_list]

"""
``al.galaxy_af_models_from_csv_tables`` builds ``af.Model(Galaxy)`` instances from the family CSVs.
Concrete CSV values become fixed ``af.Model`` defaults, which the cells below promote to priors
selectively. The dict is keyed by galaxy name (``lens_0``, ``lens_1``, ``host_halo``, ``source_0``,
``source_1``) — the same naming convention the simulator uses.
"""
galaxy_models = al.galaxy_af_models_from_csv_tables(mass_table, point_table)

"""
The main lens galaxies get free dPIE ``sigma`` / ``r_cut``; their centres and redshifts stay fixed at
the CSV values, and ``r_core`` stays fixed at the CSV's 0.0 — the vanishing-core standard for BCGs and
members alike (the dPIE is analytic at ``r_core = 0``). ``sigma`` is converted to a lens strength with
the cosmology of the lens model, which is input once to the analysis.
"""
for name in ("lens_0", "lens_1"):
    galaxy_models[name].mass.sigma = af.UniformPrior(
        lower_limit=50.0, upper_limit=600.0
    )
    galaxy_models[name].mass.r_cut = af.UniformPrior(lower_limit=2.0, upper_limit=40.0)

# Host Halo: free mass_at_200; centre + redshift_object + redshift_source stay fixed.
galaxy_models["host_halo"].dark.mass_at_200 = af.LogUniformPrior(
    lower_limit=10**14.5, upper_limit=10**16.0
)

"""
Each source's ``point_i`` component is swapped for the parameter-free ``al.ps.PointSolved``: the solved
source-plane fit computes each centre analytically (a precision-weighted mean of the back-traced
positions), so no centre priors are needed and each source contributes 0 free parameters. The centres
stored in ``point.csv`` become irrelevant to the fit — the CSV still supplies each source galaxy and
its redshift, but its centre values are just the truth record.
"""
for i, dataset in enumerate(dataset_list):
    setattr(galaxy_models[f"source_{i}"], f"point_{i}", af.Model(al.ps.PointSolved))

"""
__Scaling Tier__

The code below implements the relation. ``scaling_sigma_ref`` is defined once outside the loop — the
tier's only free parameter — and each member's ``sigma`` / ``r_cut`` derive from it and the fixed
reference values via that member's luminosity ratio, so the tier contributes 1 free parameter
regardless of how many members ``scaling_galaxies.csv`` holds. ``reference_luminosity`` is the
explicit fixed constant discussed above (Lenstool's ``mag0``); set it to the BCG magnitude in a real
analysis — here it is a fiducial L* = 1.0.

To free an exponent as a systematics test, replace its fixed value with a prior, e.g.
``scaling_sigma_exponent = af.UniformPrior(lower_limit=0.0, upper_limit=0.5)`` — every member's
``sigma`` then derives from two shared parameters, and the ``r_cut`` exponent follows automatically
through the ``1 + gamma - 2*alpha`` tie.
"""
reference_luminosity = 1.0

scaling_sigma_ref = af.UniformPrior(lower_limit=0.0, upper_limit=200.0)
scaling_sigma_exponent = 0.25  # alpha
scaling_gamma = 0.2
scaling_rcut_exponent = 1.0 + scaling_gamma - 2.0 * scaling_sigma_exponent  # 0.7

scaling_r_core_fixed = 0.0
scaling_r_cut_ref_fixed = 5.0

scaling_galaxies_list = []
for centre, luminosity in zip(
    scaling_galaxies_centres, scaling_galaxies_luminosity_list
):
    luminosity_ratio = luminosity / reference_luminosity

    mass = af.Model(al.mp.dPIEMassSph)
    mass.centre = tuple(centre)
    mass.sigma = scaling_sigma_ref * luminosity_ratio**scaling_sigma_exponent
    mass.r_core = scaling_r_core_fixed
    mass.r_cut = scaling_r_cut_ref_fixed * luminosity_ratio**scaling_rcut_exponent
    mass.redshift_object = redshift_lens
    mass.redshift_source = max(source_redshifts)

    scaling_galaxies_list.append(af.Model(al.Galaxy, redshift=redshift_lens, mass=mass))

scaling_galaxies = af.Collection(scaling_galaxies_list)

# Overall Lens Model:

model = af.Collection(
    galaxies=af.Collection(**galaxy_models),
    scaling_galaxies=scaling_galaxies,
)

"""
The ``info`` attribute shows the model in a readable format. This prints the main lens galaxies, the
host halo, and the source galaxies, each with its free / fixed parameters.

The ``info`` below may not display optimally on your computer screen — for example whitespace between
parameter names on the left and parameter priors on the right may break across multiple lines. The
``info_whitespace_length`` parameter in ``config/general.yaml`` controls this; reset the Jupyter
kernel after changing it.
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
__Name Pairing__

Every ``PointDataset`` has a ``name`` (e.g. ``point_0``, ``point_1``). This pairs the dataset to the
point model component with the same name. Above, the ``af.Model(al.ps.PointSolved)`` for source ``i``
is attached to its ``af.Model(al.Galaxy)`` under the key ``point_i``, so the pairing is unchanged by
the solved swap.

If a dataset has no matching point component in the model, that dataset is ignored. If a component
exists with no matching dataset, **PyAutoLens** raises an error.

In multi-source cluster lenses, this name pairing is what ensures every source's positions are fitted by
the correct model component.

A free-centre alternative exists for the sources: ``al.ps.Point`` with ``centre`` priors (e.g. a
``GaussianPrior`` initialised from the mean of each source's observed positions) paired with an
image-plane or free-centre source-plane fit — the demonstrated default of the galaxy-scale
``point_source`` examples. See ``guides/point_solver/pairing.py`` for the full profile/fit matrix.
"""
print(model)

"""
__Search__

The lens model is fitted to the data using the nested sampling algorithm Nautilus (see
``point_source/start_here.py`` for a full description).

Other data types fit their ``start_here.py`` with ``af.MultiStartProdigy``, a much faster multi-start gradient
optimizer, and reserve ``Nautilus`` for the ``modeling.py`` example where the full posterior is needed. Cluster
fits use ``Nautilus`` in both: cluster analyses report the full posterior, and the benchmarks found gradient
optimizers converge far below the truth on every cluster-scale objective tested (see the search-strategy note
below).

The folders ``autolens_workspace/*/guides/modeling/searches`` and ``customize`` give overviews of the
non-linear searches PyAutoLens supports and how to customize the fit, including the priors.

Results are output to::

    /autolens_workspace/output/cluster/simple/modeling/<unique_identifier>/

__Unique Identifier__

The ``unique_identifier`` is generated from the model, search, and dataset, so re-running with the same
configuration resumes the existing fit. Changing any of the three regenerates the identifier.

__Iterations Per Update__

Every N iterations the search prints the max-likelihood model and best-fit image. On GPU ~2500 keeps the
output cadence around once per minute; on CPU a similar cadence is reached at lower N.

__Live Visual Update__

By default the quick-update image is only written to disk. Set `live_visual_update=True` to also push it to a
live display surface:

- **Python script** — a matplotlib window opens automatically and refreshes with each quick update, so you can
  watch the fit converge without leaving your terminal.
- **Jupyter / Colab notebook** — the cell that ran `search.fit(...)` shows a single self-updating image that
  refreshes in place every `iterations_per_quick_update`.

The disk write (`fit.png`) always happens regardless of this flag. Set it to `False` (the default) if you just
want the on-disk output, or if you are running in a headless environment (e.g. an HPC cluster).
"""
search = af.Nautilus(
    path_prefix=Path("cluster"),
    name="modeling",
    unique_tag=dataset_name,
    n_live=100,
    n_batch=50,
    iterations_per_quick_update=10000,
    live_visual_update=False,  # Set True to open a live matplotlib window (script) or refresh a Jupyter cell (notebook).
)

"""
__Analysis__

We create one ``AnalysisPoint`` per dataset with ``al.AnalysisPoint.list_from``. Each defines the
``log_likelihood_function`` Nautilus uses to fit the model to that dataset's multiple-image positions.

``fit_positions_cls=al.FitPositionsSourceSolved`` selects the solved source-plane chi-squared: the
observed positions are back-traced to each source's plane, the source centre is solved analytically,
and the likelihood is marginalized over it — no lens-equation forward solve per evaluation. Its default
``weighting="jacobian"`` maps each image's position noise through the full lensing Jacobian; this
tensor weighting is what makes the source-plane chi-squared trustworthy — in truth-anchored benchmark
tests on this cluster configuration it gives the true model its highest likelihood, while the
traditional scalar magnification weighting ranks wrong models above the truth.

One thing the source-plane chi-squared *cannot* do is penalize a wrong image count: it never solves
the lens equation forwards, so a model that would produce extra images, or fail to produce an observed
one, is invisible to it. At cluster scale this matters — faint counter-images are routinely undetected,
and a mass model that under- or over-predicts multiplicities is exactly the failure you want to catch.
This is why the workflow is **search source-plane, validate image-plane**: after the fit, evaluate the
max-likelihood model with the image-plane chi-squared (the library default,
``al.FitPositionsImagePairAllSolved``), which penalizes a missing model image quadratically and extra
images via a mild Occam factor, and inspect its residuals per system. The full discussion of the
pairing schemes, their too-few/too-many-image penalties, and the benchmark evidence behind these
recommendations is in ``guides/point_solver/pairing.py`` (see also ``cluster/likelihood_function.py``
for the likelihood internals).

One search-strategy note from the same benchmarks: **use Nautilus at cluster scale.** Gradient
optimizers (e.g. ``af.MultiStartProdigy``) converged to basins far below the truth on *every*
cluster-scale objective benchmarked — source-plane tensor and solved, and the solved image-plane
chi-squared — while Nautilus recovered each of them. The solved positions do carry an exact
implicit gradient, so the objective is differentiable end to end; that is a statement about the
derivatives being correct, not about the optimizer finding the global basin, and at cluster scale
it does not. Gradient searches remain the right tool at galaxy scale with solved centres (see
``point_source/modeling.py``).

We then wrap each analysis in an ``AnalysisFactor`` pairing it to the *shared* lens model, and combine
all factors into a single ``FactorGraphModel``. The total log likelihood is the sum of the per-dataset
log likelihoods; each dataset gets its own output subdirectory for visualization.

__JAX__

One `AnalysisPoint` per dataset; the search driver wraps the
joint likelihood in `jax.vmap(jax.jit(...))`. Cluster point-source fits
get the largest speedup from JAX on GPU (the multi-plane deflection sum
over many members dominates runtime). Force NumPy with `use_jax=False`
when debugging.

Building the analyses with `list_from` lets them share their ray-tracing:
the lens model is traced once for every family's observed positions,
rather than once per family. The compiled likelihood therefore does not
grow with the number of families, which keeps JAX compilation short for
a cluster with many of them. Results and figures are still per family.
"""
analysis_list = al.AnalysisPoint.list_from(
    dataset_list=dataset_list,
    solver=solver,
    fit_positions_cls=al.FitPositionsSourceSolved,
)

"""
__Analysis Factor__

Each analysis is wrapped in an ``AnalysisFactor`` paired with the shared model. The factor-graph API is
used heavily for advanced multi-dataset lens modeling — multi-wavelength imaging, joint
imaging+interferometer fits, multiple-source cluster fits like this one.
"""
analysis_factor_list = [
    af.AnalysisFactor(prior_model=model, analysis=analysis)
    for analysis in analysis_list
]

"""
__Factor Graph__

All ``AnalysisFactor`` objects combine into one ``FactorGraphModel``. The per-dataset log likelihoods
are summed; results land in a unified directory with per-dataset visualization subdirs.
"""
factor_graph = af.FactorGraphModel(*analysis_factor_list, use_jax=True)

"""
Print the global model the factor graph fits.
"""
print(factor_graph.global_prior_model.info)

"""
Because the same `model` object was passed to every `AnalysisFactor`, every parameter is shared across the
datasets: they are fitted by one model rather than one model each.
"""
af.ModelPlotter(factor_graph.global_prior_model).figure()

"""
__Run Times__

Cluster lens modeling is computationally expensive — full Nautilus runs are typically hours on CPU,
minutes on GPU. Run times scale with (a) the log-likelihood evaluation time of a single sample and
(b) the number of iterations Nautilus needs to converge.

For this 2-main + halo + 2-source model the solved source-plane log-likelihood needs no lens-equation
solve, so a single evaluation is milliseconds on CPU. A converged fit typically takes a few thousand
iterations.

__Model-Fit__

Pass the factor-graph model and the factor graph itself (as the analysis) to ``search.fit``. Watch
``autolens_workspace/output`` for on-the-fly visualization while the fit runs.

**Run Time Error:** On certain operating systems and Python versions, the code below may produce an
error. If this occurs, see ``autolens_workspace/guides/modeling/bug_fix``.
"""
print("""
    The non-linear search has begun running.

    This Jupyter notebook cell will progress once the search has completed — this could take a few minutes!

    On-the-fly updates every iterations_per_quick_update are printed to the notebook.
    """)

result_list = search.fit(model=factor_graph.global_prior_model, analysis=factor_graph)

print("The search has finished run — you may now continue the notebook.")

"""
__Output Folder Layout__

Now the fit is running you should checkout the ``autolens_workspace/output`` folder. Results are written
to hard-disk on the fly in human-readable formats — ``.json``, ``.csv``, ``.fits``, ``.png`` and plain
text — using the highest-likelihood model found so far.

Each completed fit lives at::

    output/cluster/<dataset_name>/modeling/<unique_hash>/
        files/                         <- JSON + CSV: loadable Python objects
            tracer.json                <- max log likelihood Tracer
            model.json                 <- fitted af.Collection model
            samples.csv                <- full Nautilus samples
            samples_summary.json       <- max log likelihood parameter values + errors
            samples_info.json          <- metadata about the samples
            search.json                <- non-linear search configuration
            settings.json              <- search settings
            cosmology.json             <- cosmology used for the fit
            covariance.csv             <- parameter covariance matrix
        image/                         <- FITS + PNG: imaging + point-source products
            dataset.fits               <- data, noise-map and PSF
            fit.fits                   <- model image, residuals, chi-squared map
            tracer.fits                <- per-galaxy image-plane images
            source_plane_images.fits   <- source-plane reconstructions
            positions.png              <- observed vs model multiple-image positions
            dataset.png, fit.png, tracer.png   <- visualisations
        model.info                     <- human-readable model summary
        model.results                  <- human-readable fit summary
        search.summary                 <- search run summary
        search_internal/               <- files used to resume / visualise the search
        metadata                       <- run metadata

The ``<unique_hash>`` is a 32-character identifier derived from the model, search and dataset.

__Result__

``search.fit`` on a factor-graph returns a list of ``Result`` objects, one per ``AnalysisFactor`` (i.e.
one per dataset). Each carries the same ``max_log_likelihood_instance`` (since they share the global
model) but its own per-dataset visualization and ``FitPoint`` object.

[The ``info_whitespace_length`` config setting also controls whitespace in ``result.info``.]
"""
for result in result_list:
    print(result.max_log_likelihood_instance)

    aplt.subplot_tracer(
        tracer=result.max_log_likelihood_tracer,
        grid=grid,
    )

"""
The ``Samples`` are identical across results (the model is global), so a single corner plot from the
first result is enough.
"""
aplt.corner_anesthetic(samples=result_list[0].samples)

"""
__Image-Plane Validation__

The search used a source-plane chi-squared, which never solves the lens equation. A good likelihood therefore
does not prove that the best-fit model produces the images we observed. We check this here, by solving the lens
equation of the best-fit model for every source and comparing the images it predicts to the observed ones:

 1. ``source_plane_coordinate`` is the source centre which the fit solved for analytically.
 2. ``solver.solve_with_flag`` returns all images of that centre with ``|magnification|`` above 0.1, and a flag
    which is ``True`` if the solver cannot be sure it found them all.
 3. Each observed image is paired to one model image, such that the total distance of all pairs is smallest
    (``linear_sum_assignment``; see ``cluster/likelihood_function.py`` for a description of this pairing).
 4. An observed image is matched if its model image is within ``match_sigma`` times its positional noise.

The ``CertifiedPointSolver`` does not lose images between its grid points. If the flag is ``False``, an unmatched
observed image therefore tells you about the lens model, not about the solver. There are two cases, which the
``|magnification|`` column (the model's value at the observed position) tells apart:

 - Above 0.1: the model puts this image in the wrong place, or does not produce it at all.
 - Below 0.1: the model makes the image so faint that ``magnification_threshold`` removes it.

Model images with no observed counterpart are counted too. They are not always a problem, because the faint images
of a real cluster are often undetected, but a bright one should be looked for in the data.

The noise of this simulated dataset is 0.005" and the model can describe the cluster exactly, so 5 sigma is a fair
test. Models of real clusters usually reproduce images only to a few tenths of an arc-second, far above the
centroiding noise. For real data, replace the limit by the accuracy you need, e.g. 0.5".
"""
from scipy.optimize import linear_sum_assignment

match_sigma = 5.0

for dataset, result in zip(dataset_list, result_list):
    tracer = result.max_log_likelihood_tracer
    fit_positions = result.max_log_likelihood_fit.positions

    model_positions, flag, _ = solver.solve_with_flag(
        tracer=tracer,
        source_plane_coordinate=fit_positions.source_plane_coordinate,
        plane_redshift=dataset.redshift,
    )

    observed_positions = np.array(dataset.positions).reshape(-1, 2)
    model_positions = np.array(model_positions).reshape(-1, 2)

    # The solver returns an array of fixed size, whose unused rows are `inf`.

    model_positions = model_positions[np.isfinite(model_positions).all(axis=1)]

    magnifications = np.array(result.magnifications_at_positions)

    # The distance between every observed image (rows) and every model image (columns).

    distances = np.linalg.norm(
        observed_positions[:, None, :] - model_positions[None, :, :], axis=2
    )
    model_index_of = dict(zip(*linear_sum_assignment(distances)))

    print(f"\n{dataset.name} (redshift {dataset.redshift})")
    print(f"Solver flag (True = images may be missing): {bool(flag)}")
    print("observed (y, x)        distance to model image    |magnification|    matched")

    total_matched = 0

    for i, (y, x) in enumerate(observed_positions):
        # An observed image has no pair if the model predicts fewer images than are observed.

        distance = distances[i, model_index_of[i]] if i in model_index_of else np.inf
        matched = distance < match_sigma * dataset.positions_noise_map[i]
        total_matched += int(matched)

        print(
            f"({y:8.3f}, {x:8.3f})   {distance:17.4f}\"    {magnifications[i]:18.2f}    {matched}"
        )

    print(f"Observed images matched: {total_matched} of {len(observed_positions)}")
    print(
        f"Model images with no observed counterpart: {len(model_positions) - total_matched}"
    )

"""
This script gives a concise overview of the basic cluster modeling API for a small multi-plane cluster.

__Data Preparation__

If you are looking to fit your own point-source cluster data, see
``autolens_workspace/*/data_preparation/point_source/README.md`` for the input-data standards.

__HowToLens__

For a deeper understanding of how lens modeling, ray-tracing, and non-linear searches actually work, see
the **HowToLens** Jupyter notebook lectures at https://github.com/PyAutoLabs/HowToLens.
"""
