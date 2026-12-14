"""
Units: Sky Orientation and WCS
==============================

A question we are asked a lot: "Which way is north in my PyAutoLens image, and which way does my model's angle
point on the sky?"

This guide answers it. It explains what a FITS World Coordinate System (WCS) is, how **PyAutoLens** uses it to load
every `.fits` image north-up, how an interferometer's visibilities end up in the same frame, and how to convert a
model's centres and angles into the RA, Dec and position angles astronomers quote.

Since version 2026.12.14.1 there is one frame for everything: +y is north and +x is west, so east is to the left.
That is how astronomers draw the sky, so an image in PyAutoLens looks like the same image in DS9.

__Contents__

- **WCS Basics:** What CRPIX, CRVAL and the CD matrix are, and how to read a cutout's orientation from them.
- **The PyAutoLens Frame:** (y, x) ordering, the arcsecond grid centred on the image, and north-up by default.
- **See It For Yourself:** A source 2" east and 1" north of centre lands at (y, x) = (+1, -2).
- **Native Loads And Old Datasets:** The `orientation="native"` escape hatch, the config line, the `PYROWS` card
  and why a file with no orientation information is refused.
- **Angles:** Angles counter-clockwise from +x, and the `ell_comps` and shear components.
- **Interferometer:** Visibilities follow the MeasurementSet convention, so the dirty image is north-up too.
- **Converting Results:** Position angles, east/north offsets and RA/Dec from a model.
- **Other Codes:** COOLEST, lenstronomy and herculens, with a COOLEST export cross-check.
- **Upgrading:** What to do with fits and datasets from earlier versions.
- **Where Next:** Guides that go further.

__WCS Basics__

A FITS image is a grid of pixels. On its own, it says nothing about where those pixels are on the sky. The World
Coordinate System (WCS) is a set of header cards that maps each pixel to a sky position, Right Ascension (RA) and
Declination (Dec).

Three groups of cards do most of the work:

 - `CRPIX1`, `CRPIX2`: a reference pixel, as (column, row). FITS counts pixels from 1, not 0.
 - `CRVAL1`, `CRVAL2`: the (RA, Dec) of that reference pixel, in degrees.
 - `CD1_1`, `CD1_2`, `CD2_1`, `CD2_2`: the CD matrix. It says how far, in degrees, one step along a column or a row
   moves you on the sky. `CD1_1` is the change in RA per column, `CD2_2` the change in Dec per row.

FITS axis 1 runs along the columns and axis 2 along the rows. FITS stores row 1 at the bottom of the image, so
rows count upwards.

The signs of the diagonal terms tell you the orientation:

 - `CD2_2 > 0`: Dec increases up the rows, so north is up.
 - `CD1_1 < 0`: RA decreases along the columns, so east is to the left.

This is the standard north-up, east-left layout of almost every survey cutout (HST, JWST, Euclid). The off-diagonal
terms `CD1_2` and `CD2_1` describe a rotation: when they are not zero, north is not straight up. The determinant of
the CD matrix gives the parity: negative for the usual east-left sky, positive for an image mirrored so that east is
to the right.

Some files use `PCi_j` with `CDELTi`, or `CROTA2`, instead of a CD matrix. They describe the same thing, and
**astropy** reads them all.

__The PyAutoLens Frame__

PyAutoLens holds an image as a 2D array whose first index is the row and second the column. Coordinates are
written (y, x), in that order, in arcseconds. The grid is centred on the image, so the centre of the image is
(0.0, 0.0). Row 0 in memory is the top (+y) edge of the image.

When you load a `.fits` image, PyAutoLens reads its WCS and puts north at the top. In the loaded image:

 - +y points north.
 - +x points west, so east is to the left (-x).

This is the library default, `orientation="wcs"`. PyAutoLens only accepts a WCS it can map without guessing: a
2D equatorial WCS with RA on axis 1 and Dec on axis 2, unrotated, with east to the left. A rotated WCS, one with
east to the right (`CD1_1 > 0`), or one with non-equatorial or swapped axes raises an `OrientationException`. If
your cutout is rotated, resample it north-up first (for example with the `reproject` package).

The mask, PSF and noise-map loaded with an image inside `Imaging.from_fits` follow it. If one of them has no WCS of
its own, it takes the row order of the data it belongs to.

__See It For Yourself__

Let's check this. We build a small north-up FITS image with a compact source 2" east and 1" north of the image
centre, load it with the default settings and find where the source lands.

We place the source by its RA and Dec, through the WCS, not by picking a pixel by hand. That way the test checks the
whole chain from sky position to (y, x).
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autolens import setup_notebook; setup_notebook()

import json
import os
from os import path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

import autolens as al

output_path = path.join("output", "sky_orientation")
os.makedirs(output_path, exist_ok=True)

"""
First the WCS. The image is 61 x 61 pixels of 0.1", the reference pixel is the central pixel and the reference
position is RA = 150 deg, Dec = 2 deg. The CD matrix is diagonal with `CD1_1 < 0` and `CD2_2 > 0`: north-up,
east-left.
"""
shape_native = (61, 61)
pixel_scale = 0.1  # arcseconds

ra_centre = 150.0
dec_centre = 2.0

header = fits.Header()
header["CTYPE1"] = "RA---TAN"
header["CTYPE2"] = "DEC--TAN"
header["CUNIT1"] = "deg"
header["CUNIT2"] = "deg"
header["CRPIX1"] = (shape_native[1] + 1) / 2  # FITS pixels count from 1.
header["CRPIX2"] = (shape_native[0] + 1) / 2
header["CRVAL1"] = ra_centre
header["CRVAL2"] = dec_centre
header["CD1_1"] = -pixel_scale / 3600.0
header["CD1_2"] = 0.0
header["CD2_1"] = 0.0
header["CD2_2"] = pixel_scale / 3600.0

wcs = WCS(header)

"""
The source sits 2" east and 1" north of the centre. Going east increases RA, and an RA step on the sky is smaller
than the same step in RA coordinate by a factor $\\cos({\\rm Dec})$, so we divide by it.

`world_to_pixel_values` returns 0-based (column, row) positions, with rows counting up from the bottom as FITS
stores them.
"""
east_true = 2.0  # arcseconds
north_true = 1.0  # arcseconds

ra_source = ra_centre + east_true / 3600.0 / np.cos(np.radians(dec_centre))
dec_source = dec_centre + north_true / 3600.0

column_source, row_source = wcs.world_to_pixel_values(ra_source, dec_source)

print(f"Source on disk: column = {column_source:.3f}, row = {row_source:.3f}")

"""
We draw a compact Gaussian at that pixel position and write it with the WCS header.
"""
rows, columns = np.mgrid[0 : shape_native[0], 0 : shape_native[1]]

image_on_disk = np.exp(
    -0.5 * ((columns - column_source) ** 2 + (rows - row_source) ** 2) / 1.5**2
)

image_file = path.join(output_path, "north_up_image.fits")

fits.PrimaryHDU(data=image_on_disk, header=header).writeto(
    image_file, overwrite=True
)

"""
Now load it the normal way, with no `orientation` argument, and find the brightest pixel.
"""
image = al.Array2D.from_fits(file_path=image_file, hdu=0, pixel_scales=pixel_scale)

print(f"Loaded sky frame: {image.header.sky_frame}")


def peak_yx_from(array):
    grid = array.mask.derive_grid.unmasked
    index = int(np.argmax(np.asarray(array.slim)))
    return tuple(float(value) for value in np.asarray(grid)[index])


peak_yx = peak_yx_from(image)

print(f"Peak of the loaded image (y, x) = {peak_yx}")

assert np.allclose(peak_yx, (1.0, -2.0), atol=0.5 * pixel_scale)

"""
The source is at (y, x) = (+1, -2): 1" up because it is north, and 2" to the left because it is east.

The file stores its first row at the bottom (south), while PyAutoLens keeps its first row at the top. Reading the
WCS, PyAutoLens saw north was up and flipped the rows on load. You never need to do this yourself.

__Native Loads And Old Datasets__

Sometimes you want the rows exactly as they are stored, for example to keep an old script working. Pass
`orientation="native"`:

    image = al.Array2D.from_fits(file_path=..., pixel_scales=0.1, orientation="native")

This is how every load behaved before 2026.12.14.1. The loaded image's sky orientation is then unknown to
PyAutoLens.

To make `native` the default for a whole project, add this line to your workspace's `config/general.yaml` yourself
(it is not there by default):

    fits:
      default_orientation: native

Files PyAutoLens writes, such as simulated datasets and fit outputs, carry a header card `PYROWS = 'NATIVE'`. It
says the rows are already in PyAutoLens's memory order, so such a file loads as stored, whatever WCS it carries.
Let's write the image we just loaded back out and look at the card.
"""
written_file = path.join(output_path, "written_by_pyautolens.fits")

al.output_to_fits(values=image.native, file_path=written_file, overwrite=True)

print(f"PYROWS card: {fits.getheader(written_file)['PYROWS']}")

image_reloaded = al.Array2D.from_fits(
    file_path=written_file, hdu=0, pixel_scales=pixel_scale
)

assert np.allclose(peak_yx_from(image_reloaded), (1.0, -2.0), atol=0.5 * pixel_scale)

"""
The written file reloads with the source in the same place.

A file with neither a WCS nor the `PYROWS` card gives PyAutoLens no way to know which way is north. Rather than
guess, the default load refuses it, with an error that points to `orientation="native"` and the config line. The
most common such file is a dataset simulated by an earlier version of PyAutoLens.
"""
no_orientation_file = path.join(output_path, "no_orientation.fits")

fits.PrimaryHDU(data=image_on_disk).writeto(no_orientation_file, overwrite=True)

try:
    al.Array2D.from_fits(
        file_path=no_orientation_file, hdu=0, pixel_scales=pixel_scale
    )
    refused = False
except al.exc.OrientationException:
    refused = True

print(f"File with no WCS and no PYROWS card refused: {refused}")

assert refused

image_native = al.Array2D.from_fits(
    file_path=no_orientation_file, hdu=0, pixel_scales=pixel_scale, orientation="native"
)

print(f"Same file loaded native: sky frame = {image_native.header.sky_frame}")

"""
There is also `orientation="north_up"`. It declares that a file is a standard north-up FITS image (row 1 on disk is
south) without reading its WCS, and flips the rows. It raises on a file carrying the `PYROWS` card, because
flipping that file would mirror it, and it cannot be the configured default.

__Angles__

Every angle in a PyAutoLens profile is measured in degrees counter-clockwise from the +x axis. In the north-up frame
+x is west, so:

 - angle 0 points west,
 - angle 90 points north,
 - angle 180 points east.

Elliptical profiles do not take the angle directly. They take two elliptical components, `ell_comps`, which avoid
the jump at 0 / 180 degrees that makes angles awkward to fit. With axis ratio $q$ and angle $\\phi$:

$f = (1 - q) / (1 + q)$

`ell_comps[0]` $= f \\sin(2\\phi)$ and `ell_comps[1]` $= f \\cos(2\\phi)$

`al.convert.ell_comps_from` and `al.convert.axis_ratio_and_angle_from` go between the two. The returned angle lies
between -45 and 135 degrees; an ellipse looks the same after a 180 degree turn.
"""
ell_comps = al.convert.ell_comps_from(axis_ratio=0.7, angle=120.0)

axis_ratio, angle = al.convert.axis_ratio_and_angle_from(ell_comps=ell_comps)

print(f"ell_comps = ({ell_comps[0]:.4f}, {ell_comps[1]:.4f})")
print(f"Back to axis_ratio = {axis_ratio:.3f}, angle = {angle:.3f}")

assert np.isclose(axis_ratio, 0.7) and np.isclose(angle, 120.0)

"""
External shear uses the same angle with the components

`gamma_1` $= \\gamma \\cos(2\\phi)$ and `gamma_2` $= \\gamma \\sin(2\\phi)$

where $\\gamma$ is the shear magnitude. Note the order: `gamma_1` goes with the cosine, while `ell_comps[0]` goes with
the sine. `al.convert.shear_gamma_1_2_from` and `al.convert.shear_magnitude_and_angle_from` convert.
"""
gamma_1, gamma_2 = al.convert.shear_gamma_1_2_from(magnitude=0.05, angle=120.0)

magnitude, shear_angle = al.convert.shear_magnitude_and_angle_from(
    gamma_1=gamma_1, gamma_2=gamma_2
)

print(f"gamma_1 = {gamma_1:.4f}, gamma_2 = {gamma_2:.4f}")
print(f"Back to magnitude = {magnitude:.3f}, angle = {shear_angle:.3f}")

assert np.isclose(magnitude, 0.05) and np.isclose(shear_angle, 120.0)

"""
__Interferometer__

An interferometer does not record an image. It records visibilities: samples of the Fourier transform of the sky at
the (u, v) baselines, measured in wavelengths.

PyAutoLens reads `uv_wavelengths` exactly as a radio MeasurementSet stores them (the CASA `UVW` column). In that
convention a point source of unit flux at sky offset (dRA, dDec), east and north positive and in radians, has
visibilities

$V(u, v) = \\exp(+2 \\pi i (u \\, {\\rm dRA} + v \\, {\\rm dDec}))$

Textbooks often write this phase with a minus sign, under the opposite baseline convention. If you export
visibilities with another tool, check which sign it uses.

Since version 2026.12.12.1 PyAutoLens's Fourier transforms follow this convention, so the dirty image comes out
north-up and east-left, the same frame as a loaded `.fits` image. An imaging fit and an interferometer fit of the
same lens report the same signs.

Let's check. We make visibilities of the same source, 2" east and 1" north, by writing down the formula above for
random baselines. Then we build an `Interferometer` dataset and take its dirty image.
"""
arcsec_to_radians = np.pi / 180.0 / 3600.0

rng = np.random.default_rng(seed=1)
uv_wavelengths = rng.uniform(low=-2.0e5, high=2.0e5, size=(1000, 2))

d_ra = east_true * arcsec_to_radians
d_dec = north_true * arcsec_to_radians

visibilities = np.exp(
    +2.0j * np.pi * (uv_wavelengths[:, 0] * d_ra + uv_wavelengths[:, 1] * d_dec)
)

real_space_mask = al.Mask2D.all_false(
    shape_native=shape_native, pixel_scales=pixel_scale
)

dataset = al.Interferometer(
    data=al.Visibilities(visibilities=visibilities),
    noise_map=al.VisibilitiesNoiseMap(
        visibilities=np.full(visibilities.shape, 1.0 + 1.0j)
    ),
    uv_wavelengths=uv_wavelengths,
    real_space_mask=real_space_mask,
    transformer_class=al.TransformerDFT,
)

dirty_peak_yx = peak_yx_from(dataset.dirty_image)

print(f"Peak of the dirty image (y, x) = {dirty_peak_yx}")

assert np.allclose(dirty_peak_yx, (1.0, -2.0), atol=0.5 * pixel_scale)

"""
The dirty image puts the source at (y, x) = (+1, -2), exactly where the `.fits` image did.

__Converting Results__

Astronomers quote orientations as a position angle (PA): degrees from north, turning towards east. In the north-up
frame north is model angle 90 and turning towards east is counter-clockwise, so

model angle = 90 + PA

`al.convert.model_angle_from_pa` and `al.convert.pa_from_model_angle` apply this. Because an ellipse looks the same
after a 180 degree turn, either angle may differ from yours by 180.
"""
model_angle = al.convert.model_angle_from_pa(pa=30.0)

print(f"PA 30 deg is model angle {model_angle} deg")
print(f"Model angle 120 deg is PA {al.convert.pa_from_model_angle(angle=120.0)} deg")

assert np.isclose(model_angle, 120.0)
assert np.isclose(al.convert.pa_from_model_angle(angle=model_angle), 30.0)

"""
For positions, `al.convert.east_north_from` turns a model (y, x) into (east, north) offsets, and
`al.convert.yx_from_east_north` goes back. They are just `north = y`, `east = -x`.
"""
y, x = al.convert.yx_from_east_north(east=east_true, north=north_true)

print(f"2 east, 1 north is (y, x) = ({y}, {x})")

assert np.allclose((y, x), (1.0, -2.0))

east, north = al.convert.east_north_from(y=y, x=x)

assert np.allclose((east, north), (east_true, north_true))

"""
To turn a model centre into RA and Dec, go through the WCS of the image you fitted. A model (y, x) in arcseconds is
a 0-based column `centre_column + x / pixel_scale`, and, counting rows up from the bottom as FITS does, a row
`centre_row + y / pixel_scale`. `pixel_to_world_values` then gives RA and Dec.

Here we feed in the peak we measured and recover the RA and Dec we placed the source at.
"""
centre_column = (shape_native[1] - 1) / 2
centre_row = (shape_native[0] - 1) / 2

ra_fit, dec_fit = wcs.pixel_to_world_values(
    centre_column + peak_yx[1] / pixel_scale, centre_row + peak_yx[0] / pixel_scale
)

print(f"Model centre (y, x) = {peak_yx} is RA = {ra_fit:.7f}, Dec = {dec_fit:.7f}")

assert np.isclose(ra_fit, ra_source, atol=0.5 * pixel_scale / 3600.0)
assert np.isclose(dec_fit, dec_source, atol=0.5 * pixel_scale / 3600.0)

"""
For small offsets you can skip the WCS: RA = RA_centre + east / cos(Dec), Dec = Dec_centre + north, with the offsets
converted from arcseconds to degrees. The WCS is exact and handles the projection, so prefer it.

__Other Codes__

How the PyAutoLens frame compares with other lens modeling codes:

 - **COOLEST** (https://coolest.readthedocs.io): the same frame. Its `center_x`, `center_y` are PyAutoLens's x and
   y, and its angle `phi`, measured east of north, equals the PA.

 - **lenstronomy** (https://lenstronomy.readthedocs.io): x is mirrored. Its x is the RA offset, positive to the east,
   so lenstronomy x = -PyAutoLens x. Its y is the same.

 - **herculens** (https://github.com/Herculens/herculens): the same frame as PyAutoLens's default grid.

We can check the COOLEST claim with PyAutoLens's COOLEST export (see `guides/coolest_interop.py`, which needs
`pip install autolens[coolest]`). We put a lens at our source position with a PA of 30 degrees, export it, and read
the template back.
"""
lens = al.Galaxy(
    redshift=0.5,
    mass=al.mp.Isothermal(
        centre=(y, x),
        ell_comps=al.convert.ell_comps_from(
            axis_ratio=0.7, angle=al.convert.model_angle_from_pa(pa=30.0)
        ),
        einstein_radius=1.0,
    ),
)

source = al.Galaxy(
    redshift=1.0,
    bulge=al.lp.Sersic(
        centre=(0.0, 0.0),
        intensity=1.0,
        effective_radius=0.3,
        sersic_index=1.0,
    ),
)

coolest_file = al.interop.coolest.to_coolest(
    galaxies=al.Tracer(galaxies=[lens, source]),
    file_path=path.join(output_path, "coolest_template"),
    shape_native=shape_native,
    pixel_size=pixel_scale,
)

with open(coolest_file) as f:
    coolest_mass = json.load(f)["lensing_entities"][0]["mass_model"][0]["parameters"]

phi = coolest_mass["phi"]["point_estimate"]["value"]
center_x = coolest_mass["center_x"]["point_estimate"]["value"]
center_y = coolest_mass["center_y"]["point_estimate"]["value"]

print(f"COOLEST phi = {phi:.3f}, center_x = {center_x}, center_y = {center_y}")

assert np.isclose(phi, 30.0)
assert np.isclose(center_x, x) and np.isclose(center_y, y)

"""
The exported `phi` is the PA we started from, and the centre keeps PyAutoLens's x and y. The guide, the `convert`
helpers and the COOLEST export agree.

__Upgrading__

If you used a version before 2026.12.14.1:

 - **Re-run your fits.** Images from survey `.fits` files used to load with their rows as stored, so north was down
   and fitted centres and angles were mirrored top to bottom. A fit from an earlier version is in that old frame.
   Interferometer fits from before 2026.12.12.1 had the same issue.

 - **Old datasets.** A dataset simulated by an earlier version has no WCS and no `PYROWS` card, so the default
   load refuses it. Load it with `orientation="native"`, add the config line above, or delete the simulated dataset
   folder and re-run its simulator, which writes the card.

__Where Next__

 - `guides/coolest_interop.py`: exporting and importing whole lens models with COOLEST.

 - `guides/units/cosmology.py`: converting arcseconds to kiloparsecs and other unit conversions.

 - `guides/units/redshifts_and_angles.py`: why PyAutoLens works in angles.

__Env__ (Developer Only)

Not user documentation: this section configures the automated test harness.
The ENV line declares the environment applied when this script runs in CI
(PyAutoHands docs/env_profile_redesign.md §10); this whole section is
stripped from generated notebooks and markdown.

This guide loads no committed dataset; it writes its own small FITS files
to output/sky_orientation.

ENV: full_datasets
"""
