"""
Start Here: Cluster
===================

Cluster-scale strong lenses are made of:

 - One or more **Brightest Cluster Galaxies (BCGs)** and bright satellites, modelled individually with
   their own mass profiles (their observed light centres fix their positions).
 - **Tens to hundreds of lower-mass member galaxies**, whose collective mass perturbs the deflection
   field non-trivially but whose individual contributions are too weak to constrain on their own. These
   are modelled jointly on a luminosity-mass scaling relation, so the entire population shares a single
   free parameter regardless of how many members are in the catalogue.
 - **One or more cluster-scale dark matter halos** (``10^14 – 10^15`` M_sun), modelled with NFW-like
   profiles and not tied to any individual galaxy.
 - **Multiple background sources at different redshifts**, multiply imaged by the cluster — this makes
   cluster lensing a genuine multi-plane ray-tracing problem.

This script gets you fitting a real cluster-scale lens system in roughly 15 minutes. We model **real
data**: **Abell 2744** ("Pandora's Cluster", z = 0.308), a Hubble Frontier Fields cluster and one of
the most powerful gravitational lenses known. The multiple-image positions and spectroscopic
redshifts, and the cluster-member catalogue, come from the published lens-model inputs of Bergamini
et al. 2023 (A&A 670, A60): we fit the 7 "gold" source systems (24 multiple images, sources from
``z = 1.7`` to ``z = 5.7`` — a genuinely multi-plane problem) with 2 individually-modelled BCGs,
188 scaling-tier members, and an NFW host halo.

The gold systems are a subset of the **pre-JWST** spectroscopic catalogue, chosen by design: small enough to fit
quickly while remaining a genuine multi-plane problem. JWST-era models of Abell 2744 (e.g. Furtak et al.
2023; Bergamini et al. 2023b) use roughly 135–150 multiple images; the same workflow scales to them
by adding rows to ``point_datasets.csv``.

The cluster package shares its mass framework (host halo(s) plus truncated members on scaling relations)
with ``group/``. What sets clusters apart is the source strategy: with many sources over a wide redshift
range, the default fit uses multiple-image **positions** rather than pixel-level extended sources, and the
lens light is not modelled. Extended-source reconstruction of an individual arc is a specialised follow-up
analysis (see ``cluster/README.md``).

For galaxy-scale lenses (a single dominant lens and a single source), start with
``imaging/start_here.ipynb`` instead; for 2+ co-dominant lens galaxies with no host halo see
``multi_galaxy/start_here.ipynb``, and for group-scale systems (optional host halo, one extended source)
see ``group/start_here.ipynb``.

__Contents__

- **JAX:** GPU/CPU acceleration; cluster fits take ~10 minutes on a GPU.
- **Capabilities:** What cluster modeling supports, and practical tips for using it.
- **Google Colab Setup:** Bootstraps the environment when running on Colab.
- **Imports:** The libraries we'll use.
- **Dataset:** Load the CCD image and the per-source point datasets.
- **Model CSVs:** Load the named-galaxy mass + point CSVs written by the simulator.
- **Scaling Galaxies Table:** Load the 188 scaling-tier members' centres and luminosities from a CSV.
- **Point Solver:** Set up the image-plane multiple-image solver.
- **Cluster Components:** The four tiers of object that make up the model.
- **Model:** Compose the lens model fitted to the data.
- **Analysis + Factor Graph:** Combine the per-source analyses into one global fit.
- **Search:** Configure Nautilus, the non-linear search.
- **Model Fit:** Run the fit.
- **Live Visual Update:** Push the quick-update image to a live display surface.
- **Result:** Inspect the maximum-likelihood model.
- **Wrap Up:** Where to go next.

__JAX__

PyAutoLens runs cluster point-source fits on JAX by default, so
`al.AnalysisPoint` needs no JAX option and routes the likelihood
through `jax.vmap(jax.jit(...))`. Cluster fits benefit the most from
GPU acceleration: the multi-galaxy multi-plane deflection sum over
hundreds of members is the dominant cost of the solved source-plane
likelihood used below, and it vectorises cleanly on GPU.

For the broader JAX principles, see the top-level
`autolens_workspace/start_here.py` `__JAX__` section. The
`scripts/cluster/simulator.py` `__Point Solver__` section shows the
`CertifiedPointSolver`, which compiles its own JAX image search.

__Capabilities__

Cluster modeling with **PyAutoLens** offers:

 - JAX-accelerated point-source chi-squared (solved source-plane search, image-plane validation),
   over 50× faster than mainstream cluster modeling tools.
 - Multi-plane ray tracing of arbitrary complexity, supported natively.
 - Hand-editable CSV inputs (point datasets, scaling-galaxy catalogues) that make iterating on a real
   cluster straightforward.

Practical tip: the default ``aplt`` visualization is tuned for galaxy-scale lenses, so when inspecting
cluster fits you may prefer to build custom figures of the multiple-image positions and source planes.

__Google Colab Setup__

Run this cell to install PyAutoLens and download the files needed for this notebook on Google Colab.
If you’re running locally or in HTML, it leaves your installation unchanged.
"""

from autolens import setup_colab

setup_colab.for_autolens(raise_error_if_not_gpu=False)

"""
__Imports__
"""
from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

import os
import numpy as np
from pathlib import Path
import sys

import autofit as af
import autolens as al
import autolens.plot as aplt
from autolens.point.plot.multi_source_plots import plot_image_with_points

"""
__Dataset__

We load the real Abell 2744 dataset. The dataset folder contains:

 - ``point_datasets.csv`` — one row per observed multiple image, grouped by source ``name``, with a
   ``redshift`` column per source. These are the Bergamini et al. 2023 gold systems: 24 images with
   spectroscopic redshifts, as (y, x) arc-second offsets about the projected cluster core (the same
   centre used by the weak-lensing examples in ``scripts/weak/``, so strong- and weak-lensing
   constraints on this cluster share a coordinate frame).
 - ``scaling_galaxies.csv`` — one row per scaling-tier member with columns ``y, x, luminosity``:
   188 cluster members from the same paper's catalogue, with luminosities relative to the BCG
   (from their F160W magnitudes).
 - ``mass.csv`` / ``point.csv`` — named-galaxy CSVs defining the individually-modelled galaxies:
   the two brightest core members (the BCGs) as dPIE profiles, the NFW host halo centred on the
   BCG, and one point source per system (see ``csv_api.py`` for the schema, and the dataset
   folder's ``README.md`` + ``prep.py`` for full provenance).

For visualization we also download the gallery copy of the CDS hips2fits HST H-band cutout
on the first run (~1.4 MB, cached). The image is only used for plotting — the
model is fitted to the multiple-image positions. The download uses an explicit timeout because
``urlretrieve`` has none, so a stalled response would hang the script indefinitely (in CI
this blocked until the build-script timeout); on any failure the script simply continues without
the image.
"""
dataset_name = "a2744"
dataset_path = Path("dataset") / "cluster" / dataset_name

data_fits_path = dataset_path / "data.fits"

HST_CUTOUT_URL = (
    "https://raw.githubusercontent.com/PyAutoLabs/autolens_visualization/"
    "5d19bddcfe28af68d748e1079b031a7ae29c9e82/dataset/cluster/a2744/data.fits"
)

small_datasets = os.environ.get("PYAUTO_SMALL_DATASETS") == "1"

if not small_datasets and not data_fits_path.exists():
    import urllib.request

    print(
        "Downloading HST H-band image of Abell 2744 for visualization (one-off, ~1.4 MB) ..."
    )
    try:
        with urllib.request.urlopen(HST_CUTOUT_URL, timeout=30) as response:
            data_fits_path.write_bytes(response.read())
    except Exception as e:
        print(
            f"Image download failed ({e}) — continuing without it (visualization only)."
        )

data = None
if not small_datasets and data_fits_path.exists():
    sys.path.insert(0, str(dataset_path.resolve()))
    from pandora_image import image_from_fits

    data = image_from_fits(data_fits_path)

"""
__Point Datasets__

The per-source point datasets are loaded from a single hand-editable CSV. ``al.list_from_csv`` returns a
``List[PointDataset]`` where each entry carries the source's ``positions``, ``positions_noise_map``, and
``redshift`` (different per source — this is a multi-plane system).

In a real analysis you would replace ``point_datasets.csv`` with the multiple-image positions measured
from your own imaging (e.g. via PSF-fitting). The CSV is spreadsheet-editable: positions, noises, and
redshifts can be tweaked without touching Python.
"""
dataset_list = al.list_from_csv(file_path=dataset_path / "point_datasets.csv")

if data is not None:
    plot_image_with_points(image=data, datasets=dataset_list, title_prefix="Pandora")

for dataset in dataset_list:
    print("Point Dataset Info:")
    print(dataset.info)
    print(f"Redshift: {dataset.redshift}")

for dataset in dataset_list:
    aplt.plot_grid(
        grid=al.Grid2DIrregular(np.atleast_2d(dataset.positions)),
        title=dataset.name,
    )

"""
__Model CSVs__

The simulator writes the truth model into three family-level CSVs — ``mass.csv``, ``light.csv``,
``point.csv`` — keyed by a ``galaxy`` column with ``profile_class`` dispatch. See
``scripts/cluster/csv_api.py`` for the schema walkthrough.

Point-source modeling only needs the mass and point families (light profiles don't affect lensing).
Observed galaxy-light centres are treated as ground truth — they remove a large block of degenerate
parameters that the multiple-image positions alone cannot constrain. In a real analysis these centres
come from light-profile fits to the imaging data or external source catalogues.
"""
mass_table = al.galaxy_models_from_csv(
    file_path=dataset_path / "mass.csv", family="mass"
)
point_table = al.galaxy_models_from_csv(
    file_path=dataset_path / "point.csv", family="point"
)

"""
__Scaling Galaxies Table__

The 188 scaling-tier members come from ``scaling_galaxies.csv`` — one row per member with columns
``y, x, luminosity``. ``al.galaxy_table_from_csv`` returns a typed ``GalaxyTable`` with ``.centres``
(a ``Grid2DIrregular``) and ``.luminosities`` (a list). Adding more members to a real cluster is a
CSV-level edit: append rows, save, re-run. The number of free parameters in the model does not change.

In a real analysis the luminosities come from a prior light-only fit (e.g. an MGE bulge fit, or a SLaM
``source_lp_0`` stage). See ``scripts/group/features/scaling_relation/modeling_for_luminosities.py``
for the standalone-fit pattern.
"""
scaling_galaxies_table = al.galaxy_table_from_csv(
    file_path=dataset_path / "scaling_galaxies.csv"
)
scaling_galaxies_centres = scaling_galaxies_table.centres
scaling_galaxies_luminosity_list = scaling_galaxies_table.luminosities

print(f"Scaling galaxies: {len(scaling_galaxies_luminosity_list)} members")

"""
__Point Solver__

Point-source modeling needs a solver to find the image-plane multiple images of each source. At cluster
scale we use the ``CertifiedPointSolver``. It returns every image with ``|magnification|`` above
``magnification_threshold`` inside the grid's field, or raises a flag when it cannot be sure it has
found them all. It never misses an image silently.

That matters in clusters. Grid-based image finders, including the triangle ``PointSolver``, lose images
that fall between their grid points: images split off beside a cluster member, and close pairs straddling
a critical curve, which are often the brightest images in the field. The triangle ``PointSolver`` is still
a good, cheap choice for galaxy-scale lenses.

The solved source-plane fit used below does not call the solver in each likelihood evaluation; the solver
serves visualization and image-plane validation of the max-likelihood model. When a likelihood does solve
the lens equation, a flagged solve gives a NaN log likelihood; a host-driven search such as Nautilus
re-solves that model with the solver's fallback settings and resamples it only if it is still flagged (see
``cluster/modeling.py``).

The ``magnification_threshold`` of 0.1 discards the heavily-demagnified central image. The grid only sets
the field (its full 120" x 120" extent); the solver chooses its own search resolution.
"""
grid = al.Grid2D.uniform(
    shape_native=(120, 120), pixel_scales=1.0, respect_small_datasets=False
)

solver = al.CertifiedPointSolver.for_grid(grid=grid, magnification_threshold=0.1)

"""
__Cluster Components__

The model has four tiers, one per cluster component:

 - **Main lens galaxies (2):** the two brightest core members (the BCG region galaxies),
   individually-modelled ``dPIEMassSph`` profiles with centre fixed to the observed light centres,
   free ``sigma`` and ``r_cut``, and a vanishing core (``r_core`` fixed at 0 — the standard convention
   for BCGs and members alike; PyAutoLens's dPIE is analytic at ``r_core = 0``). These are Lenstool's
   native dPIE parameters, so the posterior reads like a Lenstool results table.
   **4 free parameters total.**

 - **Scaling-tier members (188):** ``dPIEMassSph`` profiles with centre fixed to the CSV centres.
   ``sigma`` and ``r_cut`` derive from the reference-anchored relation used by Lenstool and standard in
   published cluster analyses, in its modern (Bergamini et al. 2019) form:
   ``sigma = sigma_ref * (L / L_ref) ** alpha`` with ``alpha = 0.25`` (Faber-Jackson) and
   ``r_cut = r_cut_ref * (L / L_ref) ** beta_cut`` with ``beta_cut = 1 + gamma - 2*alpha = 0.7``
   (``gamma = 0.2``, the universally fixed mass-to-light tilt M/L ∝ L^gamma); every member's ``r_core``
   is fixed at 0 and never scaled. ``L_ref`` is an explicit fixed reference luminosity (Lenstool's
   ``mag0``), *not* the sample max — only the normalization ``sigma_ref``, the fiducial velocity
   dispersion of a reference-magnitude galaxy, is fitted. Our member luminosities are normalised to the
   BCG's F160W flux, so ``L_ref = 1.0`` anchors the relation to the BCG itself.
   **1 free parameter total for the whole tier — independent of the number of members.**

 - **Host dark matter halo:** a standalone ``Galaxy`` carrying an ``NFWMCRLudlowSph`` halo with
   centre fixed on the BCG and a free ``mass_at_200``. (Abell 2744 is a merging cluster — published
   models use several halos; one halo is the deliberately simple starting point, and adding a second
   is a CSV-level edit.) **1 free parameter.**

 - **Source galaxies (7):** parameter-free ``PointSolved`` models, redshift pinned to each source's
   per-dataset spectroscopic value. The solved source-plane fit computes each source centre
   analytically, so the sources contribute nothing to the non-linear parameter space.
   **0 free parameters.**

**Total: N = 6 free parameters.** Adding more rows to ``scaling_galaxies.csv`` does not grow N — that's
the defining feature of cluster-scale modeling on a scaling relation. See
``scripts/cluster/modeling.py`` for the full prose on the scaling-relation convention (why the
normalization anchors to a reference galaxy, why the exponent is fixed, and the kinematic calibrations
that refine it).

__Redshifts__

The seven sources sit at different spectroscopic redshifts (``z = 1.688`` to ``z = 5.662``); the
``Tracer`` automatically ray-traces through every source plane when solving the further sources.
Lens galaxies (main + scaling) and the host halo all sit at the cluster redshift ``z = 0.308``.
``NFWMCRLudlowSph`` needs ``redshift_source`` to evaluate the Ludlow et al. (2016)
concentration-mass relation — we anchor it to the *furthest* source.

__Model__

The model is composed below in four blocks: main-tier loop, host halo, source-tier loop, scaling-tier
loop (defining the shared ``sigma_ref`` normalization once outside the loop). The four blocks are then
bundled into a single ``af.Collection`` model that the analysis will receive.

Each source carries a parameter-free ``al.ps.PointSolved`` component: the solved source-plane fit
(``al.FitPositionsSourceSolved``, passed to the analyses below) computes each centre analytically,
the recommended cluster search-stage configuration. The free-centre alternative (``al.ps.Point`` with
sampled centre priors, the galaxy-scale default) is described in ``guides/point_solver/pairing.py``.
"""
redshift_lens = 0.308
source_redshifts = [dataset.redshift for dataset in dataset_list]

"""
``al.galaxy_af_models_from_csv_tables`` builds ``af.Model(Galaxy)`` instances directly from the
family CSVs. Concrete CSV values become fixed ``af.Model`` defaults, which the cells below promote to
priors selectively. Keys: ``lens_0``, ``lens_1``, ``host_halo``, ``source_0``, ``source_1``.
"""
galaxy_models = al.galaxy_af_models_from_csv_tables(mass_table, point_table)

"""
The main lens galaxies get free dPIE ``sigma`` / ``r_cut``; their centres and redshifts stay fixed at
the CSV values, and ``r_core`` stays fixed at the CSV's 0.0 — the vanishing-core standard for BCGs
and members alike (the dPIE is analytic at ``r_core = 0``). The cosmology constants ``H0`` / ``Om0``
are pinned: they are model *constants*, not parameters to sample — left unset they would inherit the
config's default priors and float.
"""
for name in ("lens_0", "lens_1"):
    galaxy_models[name].mass.sigma = af.UniformPrior(
        lower_limit=50.0, upper_limit=600.0
    )
    galaxy_models[name].mass.r_cut = af.UniformPrior(lower_limit=2.0, upper_limit=40.0)
    galaxy_models[name].mass.H0 = 67.66
    galaxy_models[name].mass.Om0 = 0.30966

# Host Halo: free mass_at_200; centre + redshift_object + redshift_source fixed.
galaxy_models["host_halo"].dark.mass_at_200 = af.LogUniformPrior(
    lower_limit=10**14.5, upper_limit=10**16.0
)

"""
Each source's ``point_i`` component is swapped for the parameter-free ``al.ps.PointSolved`` — the
solved fit computes each centre analytically, so no centre priors are needed. The ``point.csv``
centres still supply each source galaxy and its redshift but play no role in the fit.
"""
for i, dataset in enumerate(dataset_list):
    setattr(galaxy_models[f"source_{i}"], f"point_{i}", af.Model(al.ps.PointSolved))

"""
The scaling tier implements the reference-anchored relation described in __Cluster Components__:
``scaling_sigma_ref`` — the fiducial velocity dispersion of a reference-magnitude galaxy, in km/s —
is the single shared free parameter, defined once outside the loop; each member's ``sigma`` /
``r_cut`` derive from it and the fixed reference truncation via that member's luminosity ratio.
Since our member luminosities are normalised to the BCG's F160W flux, ``reference_luminosity = 1.0``
anchors the relation to the BCG itself.
"""
scaling_sigma_ref = af.UniformPrior(lower_limit=0.0, upper_limit=300.0)
scaling_sigma_exponent = 0.25  # alpha
scaling_gamma = 0.2
scaling_rcut_exponent = 1.0 + scaling_gamma - 2.0 * scaling_sigma_exponent  # 0.7

reference_luminosity = 1.0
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
    mass.H0 = 67.66
    mass.Om0 = 0.30966

    scaling_galaxies_list.append(af.Model(al.Galaxy, redshift=redshift_lens, mass=mass))

scaling_galaxies = af.Collection(scaling_galaxies_list)

# Overall Model

model = af.Collection(
    galaxies=af.Collection(**galaxy_models),
    scaling_galaxies=scaling_galaxies,
)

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
__Analysis + Factor Graph__

We create one ``AnalysisPoint`` per dataset with ``al.AnalysisPoint.list_from``. Each analysis owns its
dataset's log-likelihood; the factor graph combines them all into a single global model fit. The total
log likelihood is the sum of the per-dataset log likelihoods.

``list_from`` also lets the analyses share their ray-tracing: the lens model is traced once for every
family's observed positions, rather than once per family. The compiled likelihood therefore does not
grow with the number of families, which keeps JAX compilation short for a cluster with many of them.
The results and figures are still produced per family.

``fit_positions_cls=al.FitPositionsSourceSolved`` selects the solved source-plane chi-squared: observed
positions are back-traced to each source's plane and the source centre is solved analytically, with no
lens-equation forward solve per evaluation. Its tensor error weighting (``weighting="jacobian"``, the
default) is what makes this fast chi-squared trustworthy — truth-anchored benchmarks at cluster scale
show it ranks the true model first where the traditional scalar magnification weighting does not.
Because it never solves the lens equation forwards, the source-plane chi-squared cannot penalize a model
that predicts too many or too few multiple images — so the image-plane fit (whose mixture likelihood
penalizes a missing model image quadratically and extra images via a mild Occam factor) is the validation
diagnostic on the max-likelihood model. See ``guides/point_solver/pairing.py`` for the pairing schemes,
their image-count penalties and the benchmark evidence — it also records why this search uses Nautilus
(gradient optimizers underperform on cluster source-plane objectives).

The factor-graph API is what enables cluster-scale modeling with multiple sources at different
redshifts — every source's positions contribute to the same global model, and each family's
positions are traced to its own source redshift.
"""
analysis_list = al.AnalysisPoint.list_from(
    dataset_list=dataset_list,
    solver=solver,
    image=data,
    fit_positions_cls=al.FitPositionsSourceSolved,
)

analysis_factor_list = [
    af.AnalysisFactor(prior_model=model, analysis=analysis)
    for analysis in analysis_list
]

factor_graph = af.FactorGraphModel(*analysis_factor_list, use_jax=True)

"""
__Search__

We use Nautilus, a robust nested-sampling algorithm. ``n_live=150`` is generous for this 6-D model —
increase it for more complex clusters. ``n_batch=50`` batches the GPU log-likelihood evaluations for
throughput.

__Why Not MultiStartProdigy?__

The imaging and interferometer ``start_here.py`` examples fit with ``af.MultiStartProdigy``, a much
faster multi-start gradient optimizer. Cluster fits keep Nautilus: cluster analyses report the full
posterior (the corner plot at the end of this script is built from it), and the benchmarks found
gradient optimizers converge to basins far below the truth on every cluster-scale objective tested
— source-plane and solved image-plane alike — while Nautilus recovers each of them. See
``guides/point_solver/pairing.py`` for those numbers.

Results are written to ``autolens_workspace/output/cluster/a2744/start_here/<unique_hash>/``. The
``unique_hash`` is generated from the model, search settings, and dataset — re-running with the same
configuration resumes the existing fit.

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
    name="start_here",
    unique_tag=dataset_name,
    n_live=150,
    n_batch=50,
    iterations_per_quick_update=2500,
    live_visual_update=False,  # Set True to open a live matplotlib window (script) or refresh a Jupyter cell (notebook).
)

"""
__Model Fit__

The fit takes ~10 minutes on a GPU and 20–30 minutes on CPU. Watch ``autolens_workspace/output`` for
on-the-fly visualization of the best-fit model.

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
__Result__

``search.fit`` on a factor graph returns one ``Result`` per dataset. They share the same global
maximum-likelihood model but each carries its own per-dataset visualization and ``FitPoint`` object.
"""
for result in result_list:
    print(result.max_log_likelihood_instance)

    aplt.subplot_tracer(
        tracer=result.max_log_likelihood_tracer,
        grid=grid,
    )

aplt.corner_anesthetic(samples=result_list[0].samples)

"""
__Wrap Up__

You've now run an end-to-end cluster lens model on real data: Abell 2744 with 2 BCGs, 188
scaling-tier members, an NFW host halo and 7 spectroscopically-confirmed source systems.

Next steps:

- ``autolens_workspace/scripts/cluster/modeling.py``: deeper walkthrough of the same model with full
  prose on each piece.
- ``autolens_workspace/scripts/cluster/simulator.py``: how the dataset is generated end-to-end —
  including the scaling-relation truth values used here.
- ``autolens_workspace/scripts/group/features/scaling_relation/modeling.py``: galaxy-scale (extended
  imaging) counterpart of the scaling-relation tier.
- ``autolens_workspace/scripts/cluster/mass_parameterizations.py``: the standard Lenstool model, and
  how to go beyond it — e.g. swapping the dPIE host halo for an NFW or generalized NFW (gNFW) while
  keeping the dPIE members.
- ``autolens_workspace/scripts/cluster/README.md``: the literature behind this package and candidate
  benchmark clusters beyond Abell 2744 (AS1063, MACS J0416, SMACS J0723, MACS J1149, SDSS J1004+4112).
- ``autolens_workspace/guides``: API reference, lensing-calculation guides, results interpretation.

**Modeling your own cluster.** Replace the dataset files in
``autolens_workspace/dataset/cluster/<name>/``:

- ``data.fits`` / ``noise_map.fits`` / ``psf.fits`` — your imaging.
- ``point_datasets.csv`` — your measured multiple-image positions, with per-source redshifts.
- ``scaling_galaxies.csv`` — your scaling-tier members' centres and luminosities.
- ``mass.csv`` / ``point.csv`` — your individually-modelled galaxies (centres and profiles), in the
  named-galaxy CSV schema (see ``csv_api.py``).

Update ``dataset_name`` above to point at the new folder, and the rest of the script runs unchanged.
"""
