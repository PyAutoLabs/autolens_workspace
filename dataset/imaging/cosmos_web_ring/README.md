# COSMOS-Web ring

## Frame

This dataset is **not north-up**. The images carry no WCS. They are stored in standard FITS row order (row 0 is
the southern edge of the cut-out) and the cut-out is rotated **about 20 degrees** from north-up. The top-level
files and the four bands in `wavebands/` (F115W, F150W, F277W, F444W) share this frame.

Every file carries the header card `PYROWS = 'NATIVE'`, so PyAutoLens loads it exactly as stored, with row 0 at
the +y edge, whatever `orientation` default is in use. Loaded this way the image is the sky mirrored top to
bottom and rotated about 20 degrees. Lens modelling does not depend on the orientation.

The rotation was measured by matching the F444W and F277W images against an independent north-up survey
cut-out at the same position and pixel scale, over rotation and row order (North-up dataset audit, 2026-12-13).
