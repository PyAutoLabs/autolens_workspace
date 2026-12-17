"""
Data Preparation: HST WFC3/IR F160W
===================================

F160W is Hubble's most used near-infrared filter for strong lenses. This script takes a lens reduced with
**PyAutoReduce**, our package for turning archive exposures into a dataset, and fits a first lens model to it.

For this filter, model the **individual exposures**, not the mosaic made by combining them. The detector's pixels are
large compared with the PSF, and combining the exposures leaves a pattern of errors in sharp features such as the centre
of the lens. So we fit four exposures at once, with one lens model.

The lens is SDSS J1430+4105, from the SLACS survey.

__Contents__

- **Making The Dataset:** Where the files come from and how to make your own.
- **What We Know:** How far this kind of dataset has been tested with lens models.
- **Datasets:** Load the four exposures, each with its own noise, PSF and pixel scales.
- **Masks:** Keep the region around the lens, and leave out bad pixels.
- **Model:** One lens model, plus a small offset for each exposure.
- **Search:** Fit all four exposures together with Nautilus.
- **Result:** The Einstein radius and the offsets.
- **Check The Core:** How well the centre of the lens is fitted, compared with the mosaic.
- **Wrap Up:** Where to go next.

__Making The Dataset__

The files below were made with **PyAutoReduce** using its default settings for F160W, then cut down to the 10" around the
lens. The script that does this, with the evidence for using exposures, is:

https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/hst_wfc3_ir/start_here.py

To model your own lens, run that script with your lens's name and position, and point `dataset_path` below at the
`frames` folder it makes.

__What We Know__

- **Stars are fitted far better on the exposures**, in all three lens fields we tested. The script above shows this.
- **Lens cores are too, in the one lens we have tried.** That is the lens in this script.
- **No detailed lens model has been fitted to F160W exposures yet.** The fit here uses a simple model of the source.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

import json
from pathlib import Path

import numpy as np

import autofit as af
import autolens as al
import autolens.plot as aplt

"""
__Datasets__

`manifest.json` describes each exposure. We need two things from it:

- `pixel_scales_arcsec`: the pixels cover rectangles of sky, not squares, so there is one scale for y and one for x.
- `target_pixel`: where the lens falls on the cutout. The telescope moves between exposures, so this changes by a
  fraction of a pixel. We turn it into an offset in arcseconds.

`orientation="native"` keeps the pixels as the detector recorded them. Angles and positions in the model are therefore
in the detector's frame, not measured from north. The four exposures were taken at the same telescope angle, so they
share that frame.
"""
dataset_path = Path("dataset") / "imaging" / "slacs1430+4105_hst" / "f160w"

manifest = json.loads((dataset_path / "manifest.json").read_text())
centre_y, centre_x = ((size - 1) / 2 for size in manifest["frame_cutout_shape"])

dataset_list = []
offset_list = []

for frame in manifest["frames"]:
    pixel_scales = tuple(frame["pixel_scales_arcsec"])

    dataset = al.Imaging.from_fits(
        data_path=dataset_path / frame["dir"] / "data.fits",
        noise_map_path=dataset_path / frame["dir"] / "noise_map.fits",
        psf_path=dataset_path / frame["dir"] / "psf.fits",
        pixel_scales=pixel_scales,
        orientation="native",
    )

    x, y = frame["target_pixel"]
    offset = (-(y - centre_y) * pixel_scales[0], (x - centre_x) * pixel_scales[1])

    print(
        f"{frame['dir']}: pixel scales {pixel_scales[0]:.4f}\" by {pixel_scales[1]:.4f}\", "
        f"lens at ({offset[0]:+.3f}\", {offset[1]:+.3f}\")"
    )

    dataset_list.append(dataset)
    offset_list.append(offset)

aplt.subplot_imaging_dataset(dataset=dataset_list[0])

"""
__Masks__

Each mask is a 3.5" circle centred on the lens in that exposure. It holds all the light from the source, and no other
galaxy falls inside it.

A few dozen pixels near the lens are bad in each exposure, and **PyAutoReduce** gives them a huge noise. We mask them, so
they play no part in the fit. Different pixels are lost in each exposure, so together the four cover the lens well.

The PSF is only about one pixel wide, so light near the centre is evaluated on a much finer grid.
"""
mask_radius = 3.5
bad_noise = 0.1 * manifest["dq_semantics"]["masked_noise_value"]

for i, offset in enumerate(offset_list):
    dataset = dataset_list[i]

    circle = al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=mask_radius,
        centre=offset,
    )
    bad = np.array(dataset.noise_map.native) > bad_noise

    dataset = dataset.apply_mask(
        mask=al.Mask2D(mask=np.array(circle) | bad, pixel_scales=dataset.pixel_scales)
    )

    over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=dataset.grid,
        sub_size_list=[16, 8, 4],
        radial_list=[0.3, 0.8],
        centre_list=[offset],
    )

    dataset_list[i] = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)

aplt.subplot_imaging_dataset(dataset=dataset_list[0])

"""
__Model__

The lens model is shared by every exposure:

- The lens galaxy's light is 40 Gaussians in two groups, each with its own shape.
- Its mass is an isothermal ellipsoid, with external shear.
- The source galaxy's light is 20 Gaussians.
"""
info = json.loads((dataset_path / "info.json").read_text())

lens = af.Model(
    al.Galaxy,
    redshift=info["redshift_lens"],
    bulge=al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=20,
        gaussian_per_basis=2,
        centre_prior_is_uniform=True,
    ),
    mass=al.mp.Isothermal,
)

source = af.Model(
    al.Galaxy,
    redshift=info["redshift_source"],
    bulge=al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=20,
        centre_prior_is_uniform=False,
    ),
)

field = af.Model(
    al.MassField,
    redshift=info["redshift_lens"],
    shear=af.Model(al.mp.ExternalShear),
)

model = af.Collection(
    dataset_model=af.Model(al.DatasetModel),
    galaxies=af.Collection(lens=lens, source=source),
    fields=field,
)

"""
**Offsets.** The reduction aligns the exposures to a few hundredths of a pixel. That sounds small, but the centre of a
lens is sharp enough to notice, so each exposure's offset is adjusted by the fit. It starts at the value above and can
move by up to 0.06".

The first exposure's offset stays fixed. Moving the lens and moving every exposure together look the same to a model, so
one of them has to be held still.

**Positions.** `positions.json` holds the positions of two lensed images of the same part of the source. Models that
don't bring them within 0.4" of each other in the source plane are ruled out, which keeps the fit away from false
solutions. They must be measured on an exposure, not on the north-up mosaic, where the lens is turned and mirrored.

That gives 23 free parameters: 17 for the lens model and two for each of the last three exposures.
"""
positions = al.Grid2DIrregular(al.from_json(file_path=dataset_path / "positions.json"))

analysis_factor_list = []

for i, (dataset, offset) in enumerate(zip(dataset_list, offset_list)):
    analysis = al.AnalysisImaging(
        dataset=dataset,
        positions_likelihood_list=[al.PositionsLH(positions=positions, threshold=0.4)],
    )

    model_exposure = model.copy()
    grid_offset = model_exposure.dataset_model.grid_offset

    if i == 0:
        grid_offset.grid_offset_0, grid_offset.grid_offset_1 = offset
    else:
        grid_offset.grid_offset_0, grid_offset.grid_offset_1 = (
            af.TruncatedGaussianPrior(
                mean=value, sigma=0.02, lower_limit=value - 0.06, upper_limit=value + 0.06
            )
            for value in offset
        )

    analysis_factor_list.append(
        af.AnalysisFactor(prior_model=model_exposure, analysis=analysis)
    )

factor_graph = af.FactorGraphModel(*analysis_factor_list, use_jax=True)

print(factor_graph.global_prior_model.info)

"""
__Search__

We use `Nautilus`, which gives errors as well as a best fit.

The fit took us 48 minutes on an A100 GPU. Results are saved as it runs, so if you stop it, running the script again
carries on from where it was.
"""
search = af.Nautilus(
    path_prefix=Path("imaging") / "data_preparation",
    name="hst_wfc3_ir_f160w",
    unique_tag="slacs1430+4105",
    n_live=300,
    n_batch=50,  # Lower this if your GPU runs out of memory.
    iterations_per_quick_update=20000,
)

result_list = search.fit(
    model=factor_graph.global_prior_model, analysis=factor_graph
)

"""
__Result__

There is one result per exposure. They share the lens model, so we read it from the first.
"""
result = result_list[0]

print(result.info)

aplt.subplot_fit_imaging(fit=result.max_log_likelihood_fit)

einstein_radius = result.max_log_likelihood_instance.galaxies.lens.mass.einstein_radius

key = "galaxies.lens.mass.einstein_radius"
lower = result.samples.values_at_lower_sigma(sigma=3.0, as_dict=True)[key]
upper = result.samples.values_at_upper_sigma(sigma=3.0, as_dict=True)[key]

print(f"Einstein radius: {einstein_radius:.3f}\"")
print(f"3 sigma range:   {lower:.3f}\" to {upper:.3f}\"")

print("\nHow far each offset moved:")
for frame, offset, exposure in zip(manifest["frames"], offset_list, result_list):
    fitted = exposure.max_log_likelihood_instance.dataset_model.grid_offset
    moved = [1000 * (float(new) - old) for new, old in zip(fitted, offset)]
    print(f"  {frame['dir']}: y {moved[0]:+.1f}, x {moved[1]:+.1f} milliarcseconds")

"""
We found an Einstein radius of 1.453", with a 3 sigma range of 1.449" to 1.456". The same model fitted to the F160W
mosaic gives 1.455". In F814W, `hst_acs_f814w.py` gives 1.464". That difference is under 1%, but larger than the errors,
which only cover noise.

The offsets moved by 5 milliarcseconds at most, a few hundredths of a pixel.

__Check The Core__

The centre of the lens galaxy is where combining the exposures does its damage, so it is the place to check. We take the
residuals (data minus model) within 0.3" of the lens, and compare them with the brightest pixel and with the noise.
"""
print(f"\n{'exposure':<18} {'residual':>18} {'in units of the noise':>24}")
for frame, dataset, exposure in zip(manifest["frames"], dataset_list, result_list):
    fit = exposure.max_log_likelihood_fit
    centre = np.array(exposure.max_log_likelihood_instance.dataset_model.grid_offset)
    core = np.hypot(*(np.array(dataset.grid) - centre).T) < 0.3
    residual = np.array(fit.residual_map)[core]
    noise = np.array(dataset.noise_map)[core]
    rms = np.sqrt(np.mean(residual**2))
    print(
        f"{frame['dir']:<18} {100 * rms / np.max(np.array(dataset.data)):>8.2f}% of peak "
        f"{np.sqrt(np.mean((residual / noise) ** 2)):>18.1f}"
    )

"""
In our fit the residuals within 0.3" of the lens are 0.4% to 0.7% of the peak, and 1.3 to 2.2 times the noise. On the
mosaic, the same model leaves 1.4% of the peak.

The remaining residuals are mostly in the arcs, which the simple source model cannot follow.

__Wrap Up__

You have fitted four F160W exposures together, without resampling any of them.

Where to go next:

- `multi_dataset/features/same_wavelength/modeling.py`: more on fitting several datasets in one filter.
- `multi_dataset/features/dataset_offsets/modeling.py`: more on offsets between datasets, including rotations.
- `imaging/data_preparation/hst_acs_f814w.py`: a filter where the mosaic is the one to model.
- https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/hst_wfc3_ir/individual.py: what each file and
  manifest entry holds.

__Env__ (Developer Only)

ENV: full_datasets
"""
