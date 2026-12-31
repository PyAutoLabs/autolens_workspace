"""
Feature: Primary Beam (Interferometer)
======================================

Correct an interferometer fit for the primary beam of the antennas, so that the source's flux is not underestimated.

__Contents__

- **Primary Beam:** What the primary beam is and when it matters.
- **Simulate:** Simulate visibilities of a strong lens which include a Gaussian primary beam.
- **Fit With And Without The Beam:** Compare the source flux and log likelihood of the two fits.
- **Loading From Fits:** Save the beam to a .fits file and load it with the visibilities.
- **Wrap Up:** Lens modeling, pixelizations and further reading.

__Primary Beam__

Each antenna of an interferometer is most sensitive in the direction it points, and less sensitive away from it. This
sensitivity pattern is the primary beam, `P`. The visibilities are therefore those of the apparent sky, `P x I`, and not
of the true sky, `I`.

For a dish of diameter `D` observing at frequency `nu`, the beam is close to a Gaussian with a full width at half
maximum (FWHM) of about `1.13 * c / (nu * D)`. An ALMA 12m antenna has a FWHM of about 17" at 345 GHz (Band 7) and about
8" at 690 GHz (Band 9).

A galaxy-scale lens at the centre of the beam is only slightly affected at low frequencies. The primary beam matters
more at high frequencies, for lenses with a large Einstein radius and for lenses which are not at the pointing centre.

If the beam is not included in the fit, the lens model fits the apparent sky. The source is then too faint, and because
the beam varies over the lensed images, the lens model can be biased too.

Do not include the beam if the visibilities themselves were already corrected for it, as the correction would then be
applied twice. A primary beam corrected image from CASA (the `pbcor` option) does not mean this: CASA divides the image by
the beam and does not change the visibilities, so the fit still needs the beam.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

from pathlib import Path

import autoarray as aa
import autolens as al
import autolens.plot as aplt

"""
__Simulate__

We simulate a dataset, because we then know the true flux of the source.

The primary beam is an image on the real-space grid. The function `aa.primary_beam_gaussian_from` makes a Gaussian one
from the frequency and the dish diameter. Its optional `centre` input is the pointing centre, in arcseconds.

We use the frequency and dish of an ALMA Band 9 observation. The baselines are the small `sma.fits` set used by the
other interferometer examples, so that this script runs quickly.
"""
real_space_mask = al.Mask2D.circular(
    shape_native=(100, 100), pixel_scales=0.1, radius=3.5
)

primary_beam = aa.primary_beam_gaussian_from(
    mask=real_space_mask, frequency_hz=690.0e9, dish_diameter_m=12.0
)

aplt.plot_array(array=primary_beam, title="Primary Beam")

"""
The beam is input to the simulator, which multiplies the image of the strong lens by it before the Fourier transform.
"""
uv_wavelengths = al.ndarray_via_fits_from(
    file_path=Path("dataset", "interferometer", "uv_wavelengths", "sma.fits"), hdu=0
)

simulator = al.SimulatorInterferometer(
    uv_wavelengths=uv_wavelengths,
    exposure_time=300.0,
    noise_sigma=10.0,
    noise_seed=1,
    transformer_class=al.TransformerNUFFT,
    primary_beam=primary_beam,
)

lens_galaxy = al.Galaxy(
    redshift=0.5,
    mass=al.mp.Isothermal(
        centre=(0.0, 0.0),
        einstein_radius=1.6,
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
    ),
)

field = al.MassField(
    redshift=0.5,
    shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.05),
)

source_galaxy = al.Galaxy(
    redshift=1.0,
    bulge=al.lp.Gaussian(
        centre=(0.0, 0.0),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
        intensity=10.0,
        sigma=0.2,
    ),
)

tracer = al.Tracer(galaxies=[lens_galaxy, source_galaxy], fields=[field])

dataset = simulator.via_tracer_from(
    tracer=tracer, grid=al.Grid2D.from_mask(mask=real_space_mask)
)

aplt.subplot_interferometer_dirty_images(dataset=dataset)

"""
__Fit With And Without The Beam__

We now fit these visibilities twice: with the beam, and without it.

To include the beam in a fit, pass it to the `Interferometer` dataset. Nothing else changes: the fit multiplies every
model image by the beam before the Fourier transform, so the light profiles describe the true sky.

The lens and the shape of the source are fixed to their true values. The source is a linear light profile, so each fit
solves for its `intensity`. The source's flux is proportional to this value, whose true value is 10.0.
"""
source_linear = al.Galaxy(
    redshift=1.0,
    bulge=al.lp_linear.Gaussian(
        centre=(0.0, 0.0),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
        sigma=0.2,
    ),
)

tracer_linear = al.Tracer(galaxies=[lens_galaxy, source_linear], fields=[field])


def fit_from(primary_beam):
    """
    Fit the simulated visibilities, with the primary beam that is input (or `None` for no beam).
    """
    return al.FitInterferometer(
        dataset=al.Interferometer(
            data=dataset.data,
            noise_map=dataset.noise_map,
            uv_wavelengths=dataset.uv_wavelengths,
            real_space_mask=real_space_mask,
            transformer_class=al.TransformerNUFFT,
            primary_beam=primary_beam,
        ),
        tracer=tracer_linear,
    )


fit_with_beam = fit_from(primary_beam=primary_beam)
fit_without_beam = fit_from(primary_beam=None)

for name, fit in [
    ("With primary beam", fit_with_beam),
    ("Without primary beam", fit_without_beam),
]:
    source = fit.tracer_linear_light_profiles_to_light_profiles.galaxies[1]

    print(
        f"{name}: source intensity = {source.bulge.intensity:.2f}, "
        f"log likelihood = {fit.log_likelihood:.1f}"
    )

"""
The fit with the beam recovers the true intensity. The fit without it gives a source which is about 10% too faint, and
it has a lower log likelihood.

The log likelihood is lower because the beam is not the same for every lensed image, so a fainter source cannot
fully account for it. This leaves residuals in the dirty images:
"""
aplt.subplot_fit_interferometer_dirty_images(fit=fit_with_beam)
aplt.subplot_fit_interferometer_dirty_images(fit=fit_without_beam)

"""
__Loading From Fits__

For real data, you may have an image of the primary beam. It must be on the same real-space grid as your mask, with the
same shape and pixel scale, and have a value at every unmasked pixel. You load it with the visibilities, using
`primary_beam_path`.

The .fits file must contain a 2D image. If you make the image with CASA's `tclean`, the beam is the output with the
extension `.pb`. Export it with `dropdeg=True`, which removes the Stokes and frequency axes. A file which still has these
axes cannot be loaded:

    exportfits(imagename="my_image.pb", fitsimage="primary_beam.fits", dropdeg=True)

Below, we write our dataset and beam to .fits files and load them again. The log likelihood of the fit is unchanged.
"""
dataset_path = Path("dataset", "interferometer", "primary_beam")

aplt.fits_interferometer(
    dataset=dataset,
    data_path=dataset_path / "data.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    uv_wavelengths_path=dataset_path / "uv_wavelengths.fits",
    overwrite=True,
)

aplt.fits_array(
    array=primary_beam, file_path=dataset_path / "primary_beam.fits", overwrite=True
)

dataset_loaded = al.Interferometer.from_fits(
    data_path=dataset_path / "data.fits",
    noise_map_path=dataset_path / "noise_map.fits",
    uv_wavelengths_path=dataset_path / "uv_wavelengths.fits",
    real_space_mask=real_space_mask,
    transformer_class=al.TransformerNUFFT,
    primary_beam_path=dataset_path / "primary_beam.fits",
)

fit_loaded = al.FitInterferometer(dataset=dataset_loaded, tracer=tracer_linear)

print(f"Loaded from .fits: log likelihood = {fit_loaded.log_likelihood:.1f}")

"""
__Wrap Up__

For lens modeling, pass a dataset which has a primary beam to `AnalysisInterferometer` as usual, see
`interferometer/modeling.py`.

Pixelized source reconstructions include the beam too, with or without `apply_sparse_operator`. The sparse operator has
a `numba` calculation which cannot include a beam. It is skipped for a dataset with a beam, and the standard sparse
calculation is used instead.
"""
