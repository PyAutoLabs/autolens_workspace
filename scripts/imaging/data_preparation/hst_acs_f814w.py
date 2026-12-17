"""
Data Preparation: HST ACS F814W
===============================

F814W on the Advanced Camera for Surveys (ACS) is the filter most Hubble strong lenses were observed in. This
script takes a lens reduced with **PyAutoReduce**, our package for turning archive exposures into a dataset, and
fits a first lens model to it.

For this filter, model the **mosaic**: the single image made by combining the exposures. The lens is
SDSS J1430+4105, from the SLACS survey.

__Contents__

- **Making The Dataset:** Where the files come from and how to make your own.
- **What We Know:** How far this kind of dataset has been tested with lens models.
- **Dataset:** Load and plot the mosaic.
- **Mask:** Keep the region with light from the lens and source.
- **Model:** A simple lens model with 17 free parameters.
- **Search:** Fit it with Nautilus, which also gives errors.
- **Result:** The Einstein radius, and what we found.
- **Check The Core:** How well the centre of the lens is fitted, and what to expect.
- **Wrap Up:** Where to go next.

__Making The Dataset__

The files below were made with **PyAutoReduce** using its default settings for F814W, then cut down to the 8.5"
around the lens. The script that does this, with the evidence behind each setting, is:

https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/hst_acs/start_here.py

To model your own lens, run that script with your lens's name and position, and point `dataset_path` below at the
output folder.

__What We Know__

We have modeled three SLACS lenses on F814W mosaics with a much more detailed model than the one here:
SDSS J0252+0039, SDSS J0946+1006 and SDSS J1430+4105. Those mosaics came from a slightly earlier version of the
reduction.

- **Einstein radii are stable.** They agree with fits to the original SLACS reductions to within 0.7%.
- **A known dark subhalo is recovered.** It is the one in SDSS J0946+1006. No subhalo was found in the other two.
- **The mass slope can depend on the PSF.** In SDSS J0252+0039, changing the PSF moved the slope from 2.03 to 1.81,
  about two sigma. If the slope matters to you, fit with more than one PSF.
- **Lens cores fit slightly worse** than on the original SLACS images. We don't know why yet.

None of this has been repeated with the PSF that **PyAutoReduce** now makes by default. The fit in this script
uses that PSF, but with a simple model.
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
__Dataset__

`orientation="wcs"` uses the sky coordinates stored in the file to load the image with north up and east to the left.

Pixels are 0.05" across, the default for this filter. A reduction you make yourself records its pixel scale in
`reduction.json`.
"""
dataset_path = Path("dataset") / "imaging" / "slacs1430+4105_hst" / "f814w"
pixel_scale = 0.05

dataset = al.Imaging.from_fits(
    data_path=dataset_path / "data.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    psf_path=dataset_path / "psf.fits",
    pixel_scales=pixel_scale,
    orientation="wcs",
)

aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Mask__

The arcs reach about 2.3" from the centre, so a 3.5" circle holds all the light from the source with room to spare.
No other galaxy falls inside it. Check both on your own lens: look at the plot before you choose a radius.

The middle of the lens is much sharper than a pixel, so the light there is evaluated on a finer grid.
"""
mask_radius = 3.5

mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=dataset.pixel_scales,
    radius=mask_radius,
)

dataset = dataset.apply_mask(mask=mask)

over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
    grid=dataset.grid,
    sub_size_list=[8, 4, 2],
    radial_list=[0.2, 0.6],
    centre_list=[(0.0, 0.0)],
)

dataset = dataset.apply_over_sampling(over_sample_size_lp=over_sample_size)

aplt.subplot_imaging_dataset(dataset=dataset)

"""
__Model__

- The lens galaxy's light is 40 Gaussians in two groups, each with its own shape.
- Its mass is an isothermal ellipsoid, with external shear.
- The source galaxy's light is 20 Gaussians.

The brightness of each Gaussian is solved for directly, which leaves 17 free parameters.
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
        sigma_min=pixel_scale / 10.0,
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
    galaxies=af.Collection(lens=lens, source=source), fields=field
)

print(model.info)

"""
__Search__

`positions.json` holds the positions of two lensed images of the same part of the source. Models that don't bring
them within 0.4" of each other in the source plane are ruled out, which keeps the fit away from false solutions.
`data_preparation/gui/positions.py` lets you mark them on your own lens.

We use `Nautilus`, which gives errors as well as a best fit. On this lens the faster `MultiStartProdigy` search
used in `imaging/start_here.py` did not find the right answer for us.

The fit took us 16 minutes on an A100 GPU, and about an hour and three quarters on a laptop GPU. Results are saved
as it runs, so if you stop it, running the script again carries on from where it was.
"""
positions = al.Grid2DIrregular(al.from_json(file_path=dataset_path / "positions.json"))

analysis = al.AnalysisImaging(
    dataset=dataset,
    positions_likelihood_list=[al.PositionsLH(positions=positions, threshold=0.4)],
)

search = af.Nautilus(
    path_prefix=Path("imaging") / "data_preparation",
    name="hst_acs_f814w",
    unique_tag="slacs1430+4105",
    n_live=150,
    n_batch=50,  # Lower this if your GPU runs out of memory.
    iterations_per_quick_update=20000,
)

result = search.fit(model=model, analysis=analysis)

"""
__Result__
"""
print(result.info)

fit = result.max_log_likelihood_fit

aplt.subplot_fit_imaging(fit=fit)

einstein_radius = result.max_log_likelihood_instance.galaxies.lens.mass.einstein_radius

key = "galaxies.lens.mass.einstein_radius"
lower = result.samples.values_at_lower_sigma(sigma=3.0, as_dict=True)[key]
upper = result.samples.values_at_upper_sigma(sigma=3.0, as_dict=True)[key]

print(f"Einstein radius: {einstein_radius:.3f}\"")
print(f"3 sigma range:   {lower:.3f}\" to {upper:.3f}\"")

"""
We found an Einstein radius of 1.464", with a 3 sigma range of 1.460" to 1.470". The detailed model described at the top
gave 1.465" for this lens, so this first fit already measures it well.

The errors only cover noise. They don't include what would change with a different mass model or PSF.

__Check The Core__

The centre of the lens galaxy is the sharpest, brightest part of the image, so it is where a problem with the data or
the PSF shows first. Here we compare the residuals (data minus model) with the brightest pixel and with the noise, in
rings around the centre.
"""
radius = np.hypot(*np.array(dataset.grid).T)
residual = np.array(fit.residual_map)
noise = np.array(dataset.noise_map)
peak = np.max(np.array(dataset.data))

print(f"\n{'ring':<16} {'residual':>14} {'chi-squared per pixel':>24}")
for inner, outer in ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.5), (2.5, 3.5)):
    ring = (radius >= inner) & (radius < outer)
    rms = np.sqrt(np.mean(residual[ring] ** 2))
    chi_squared = np.mean((residual[ring] / noise[ring]) ** 2)
    print(
        f"{inner:.2f}\" to {outer:.2f}\"   {100 * rms / peak:>8.2f}% of peak {chi_squared:>18.1f}"
    )

"""
In our fit the residuals within 0.25" of the centre are 0.7% of the peak, with a chi-squared per pixel of 1.9. A
perfect fit would give about 1, so the core is close, but not down to the noise.

The arcs do worse, with a chi-squared per pixel of about 6 between 1" and 2.5". We expect that: the real source is clumpy,
and the model describes it with smooth Gaussians that share one centre and shape. Fitting the source in more detail is
the next step.

If your core is much worse than this, look for a checkerboard of positive and negative pixels in the residual map.
That points to the PSF rather than to the lens.

__Wrap Up__

You have fitted a lens model to an F814W mosaic and checked it where problems show first.

Where to go next:

- `imaging/features/pixelization/modeling.py`: reconstruct the source on a grid, which fits the arcs properly.
- `guides/modeling/slam_start_here.py`: the pipeline behind the detailed models described above.
- https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/hst_acs/psf.py: how the PSF is made, and the
  alternatives to try.

__Env__ (Developer Only)

ENV: full_datasets
"""
