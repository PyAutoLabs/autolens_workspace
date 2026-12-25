"""
Lenstool Users: Data Preparation (SMACS J0723)
==============================================

This script prepares everything needed to repeat a *published Lenstool cluster analysis* in
**PyAutoLens**: the strong-lensing model of the first JWST cluster, SMACS J0723.3-7327, by
Mahler et al. 2023 (ApJ 945, 49; arXiv:2207.07101).

Mahler et al. released their complete Lenstool workflow — the optimized parameter file
(``best.par``), the model definition (``input.par``), the multiple-image constraints
(``arcs.dat``) and the cluster-member catalogue (``galcat.cat``) — at
https://github.com/guillaumemahler/SMACS0723-mahler2022 (ICLv2 release). This script downloads
those files (plus a public RELICS HST image for visualization), translates them into the CSV
formats the PyAutoLens cluster workflow reads, and records every unit / sign convention involved,
so that ``modeling.py`` can (a) reconstruct the published best-fit model exactly and (b) refit it
from scratch.

If you are a Lenstool user: each output CSV corresponds to one input you already maintain —

 - ``arcs.dat``   → ``point_datasets.csv``  (multiple-image positions + redshifts + noise)
 - ``galcat.cat`` → ``members.csv``         (member catalogue: centres + shape/mag properties,
   the ``al.galaxy_table_from_csv`` schema)
 - ``best.par``   → ``mass.csv``            (every optimized ``potential`` section as one
   ``dPIEMass`` row of the canonical named-galaxy model CSV — **the .par file as a
   table**, read back with ``al.galaxy_models_from_csv`` like every other cluster dataset)

__Attribution__

The model files are © Mahler et al. (GPL-licensed repository) and are downloaded at runtime with
attribution rather than redistributed here. Cite Mahler et al. 2023 (and RELICS, Coe et al. 2019,
for the imaging) in any work that uses them.

__Contents__

- **Paths + URLs:** where the Mahler files and the RELICS image live.
- **Downloads:** cached downloads of the four Lenstool files and the F814W image.
- **Coordinate Convention:** Lenstool's relative-arcsec frame, verified against the data.
- **Parse arcs.dat:** the multiple-image constraints, with per-system redshifts.
- **Parse galcat.cat:** the 144 red-sequence cluster members.
- **Parse best.par:** all 149 optimized dPIE potentials + model-optimized source redshifts.
- **Image Cutout:** a field-sized cutout of the RELICS F814W image in the Lenstool frame.
- **Write CSVs:** the PyAutoLens-side data products.

__Coordinate Convention__

Lenstool works in a relative tangent-plane frame centred on the ``runmode`` ``reference``
coordinate (here RA0, Dec0 = 110.826989, -73.454723):

    x_lt = -(RA - RA0) * cos(Dec0) * 3600      [arcsec, positive toward WEST]
    y_lt = +(Dec - Dec0) * 3600                [arcsec, positive toward North]

This is verified against the data itself: member #1 of ``galcat.cat`` (RA = 110.8355945) maps to
x = -8.820", matching its ``potential`` section in ``best.par`` (x_centre = -8.822). Everything
this script writes uses (y, x) = (y_lt, x_lt), so all PyAutoLens positions, model centres and
critical curves live in Lenstool's own frame and can be compared number-for-number with the
``.par`` file. Only the *sign of x vs RA* differs from the usual sky convention — remember it if
you overlay results on a WCS-aligned image.

__Position Uncertainties__

Lenstool's positional likelihood uses a single ``sigposArcsec`` from ``input.par`` — here
0.44271887" — not the per-image shape columns of ``arcs.dat``. We propagate that value into the
``positions_noise`` column of ``point_datasets.csv`` so the PyAutoLens chi-squared is defined
identically.

__Source Redshifts__

Five systems have spectroscopic redshifts carried by ``arcs.dat`` (systems 1, 2, 5: MUSE grism
values 1.449, 1.3779, 1.425; system 3: MUSE 1.9914; system 7: JWST/NIRSpec 5.17). The other 16
systems were optimized by Lenstool (``z_m_limit``); their best-fit values are read from the
``best.par`` header and treated as *fixed* inputs here — the refit in ``modeling.py`` frees the
mass model but not the source redshifts, which keeps the comparison to the published mass
parameters clean (and the multi-plane solve tractable).
"""

# from autolens import setup_notebook; setup_notebook()

import os
import re
import urllib.request
from pathlib import Path

import numpy as np

import autolens as al

"""
__Paths + URLs__
"""
DATASET_PATH = Path("dataset") / "cluster" / "smacs0723"
LENSTOOL_PATH = DATASET_PATH / "lenstool_model"

MAHLER_BASE = (
    "https://raw.githubusercontent.com/guillaumemahler/SMACS0723-mahler2022/main/ICLv2"
)
MAHLER_FILES = ["arcs.dat", "galcat.cat", "input.par", "best.par", "README.txt"]

RELICS_F814W_URL = (
    "https://archive.stsci.edu/hlsps/relics/smacs0723m73/images/60mas-resolution/"
    "hlsp_relics_hst_acs-60mas_smacs0723m73_f814w_v1_drc.fits"
)

REFERENCE_RA = 110.826989
REFERENCE_DEC = -73.454723

MAG0 = 19.12  # potfile reference magnitude (input.par)
SIGPOS_ARCSEC = 0.44271887242357316  # input.par sigposArcsec

CUTOUT_ARCSEC = 220.0  # full width of the image cutout
PIXEL_SCALE = 0.06  # RELICS 60mas imaging

"""
__Downloads__

Each file is downloaded once and cached on disk; delete a file to force a re-download. The 96 MB
F814W mosaic is only fetched if the cutout does not already exist (and can be deleted afterwards —
set ``KEEP_FULL_MOSAIC = False``).
"""
KEEP_FULL_MOSAIC = False

LENSTOOL_PATH.mkdir(parents=True, exist_ok=True)

small_datasets = os.environ.get("PYAUTO_SMALL_DATASETS") == "1"

_SMALL_LENSTOOL_FILES = {
    "best.par": """#1.0 z:1.50 dlsds:0.7
potential O1
 profile 81
 x_centre 0.0
 y_centre 0.0
 ellipticity 0.15
 angle_pos 30.0
 core_radius 0.5
 cut_radius 80.0
 v_disp 850.0
 z_lens 0.39
 end
potential O2
 profile 81
 x_centre 0.5
 y_centre -0.5
 ellipticity 0.10
 angle_pos 10.0
 core_radius 0.3
 cut_radius 40.0
 v_disp 220.0
 z_lens 0.39
 end
potential O3
 profile 81
 x_centre 2.0
 y_centre -1.0
 ellipticity 0.10
 angle_pos -20.0
 core_radius 0.2
 cut_radius 30.0
 v_disp 90.0
 z_lens 0.39
 end
potential O4
 profile 81
 x_centre -3.0
 y_centre 4.0
 ellipticity 0.20
 angle_pos 15.0
 core_radius 1.0
 cut_radius 100.0
 v_disp 180.0
 z_lens 0.39
 end
potential O5
 profile 81
 x_centre 5.0
 y_centre 3.0
 ellipticity 0.05
 angle_pos 40.0
 core_radius 0.1
 cut_radius 20.0
 v_disp 100.0
 z_lens 0.39
 end
potential 1
 profile 81
 x_centre 6.0
 y_centre -4.0
 ellipticity 0.10
 angle_pos 5.0
 core_radius 0.0
 cut_radius 8.0
 v_disp 180.0
 z_lens 0.39
 end
""",
    "arcs.dat": """1.1 110.8275 -73.4538 1.0 0.8 0.0 1.50 24.0
1.2 110.8260 -73.4550 1.0 0.8 0.0 1.50 24.0
1.3 110.8280 -73.4554 1.0 0.8 0.0 1.50 24.0
""",
    "galcat.cat": """1 110.8272 -73.4544 1.2 0.9 20.0 19.12
2 110.8258 -73.4550 1.1 0.8 45.0 20.00
""",
    "input.par": "runmode\n reference 3 110.826989 -73.454723\n end\n",
    "README.txt": "Synthetic deterministic Lenstool fixture for PYAUTO_SMALL_DATASETS validation.\n",
}

for name in MAHLER_FILES:
    path = LENSTOOL_PATH / name
    if small_datasets:
        # Exercise the real parsers / CSV writers without depending on GitHub or
        # STScI. The fixtures are tiny but valid Lenstool-shaped inputs.
        path.write_text(_SMALL_LENSTOOL_FILES[name])
    elif not path.exists():
        print(f"Downloading {name} from the Mahler et al. repository...")
        # Explicit timeout so a stalled server fails fast instead of hanging
        # indefinitely (`urlretrieve` has no timeout).
        with urllib.request.urlopen(f"{MAHLER_BASE}/{name}", timeout=30) as response:
            path.write_bytes(response.read())

"""
__Coordinate Convention__ (see module docstring)
"""


def lenstool_yx_from(ra: float, dec: float) -> tuple:
    """Convert (RA, Dec) in degrees to Lenstool's relative (y, x) in arcsec."""
    x = -(ra - REFERENCE_RA) * np.cos(np.deg2rad(REFERENCE_DEC)) * 3600.0
    y = (dec - REFERENCE_DEC) * 3600.0
    return (y, x)


"""
__Parse best.par__

``best.par`` is Lenstool's optimized output: a header of comment lines carrying the per-system
optimized redshifts (``#<system> z:<value> dlsds:<...>``), then one ``potential`` section per mass
component. This cluster has 149: five individually-optimized halos (labelled O1-O5: the
cluster-scale halo, the BCG, two light-concentration clumps and one galaxy modelled outside the
scaling relation) and 144 cluster members whose parameters Lenstool derived from the scaling
relation. Every section carries the *same five numbers you would type into PyAutoLens*:

    Lenstool ``potential``            →  ``dPIEMass`` constructor argument
    ---------------------------------------------------------------------
    x_centre / y_centre  [arcsec]     →  centre=(y, x)
    ellipticity  (a²-b²)/(a²+b²)      →  ellipticity
    angle_pos  [deg]                  →  angle_pos
    core_radius / cut_radius [arcsec] →  r_core / r_cut
    v_disp  [km/s]  (sigma_LT!)       →  sigma
    z_lens                            →  redshift_object
"""


def parse_best_par(path: Path) -> tuple:
    """Return (halo_list, z_by_system) parsed from a Lenstool best.par file."""
    text = path.read_text()

    z_by_system = {}
    for match in re.finditer(r"^#(\d+)\.0 z:([\d.]+)", text, re.M):
        z_by_system[int(match.group(1))] = float(match.group(2))

    halos = []
    for section in re.finditer(r"^potential\s+(\S+)\n(.*?)^\s*end", text, re.M | re.S):
        label, body = section.group(1), section.group(2)
        params = dict(re.findall(r"^\s*(\S+)\s+(-?[\d.]+)", body, re.M))
        halos.append(
            {
                "label": label,
                "profile": int(float(params["profile"])),
                "x": float(params["x_centre"]),
                "y": float(params["y_centre"]),
                "ellipticity": float(params["ellipticity"]),
                "angle_pos": float(params["angle_pos"]),
                "r_core": float(params["core_radius"]),
                "r_cut": float(params["cut_radius"]),
                "sigma": float(params["v_disp"]),
                "z_lens": float(params["z_lens"]),
            }
        )
    return halos, z_by_system


halos, z_by_system = parse_best_par(LENSTOOL_PATH / "best.par")

named_halos = [h for h in halos if h["label"].startswith("O")]
member_halos = [h for h in halos if not h["label"].startswith("O")]

print(
    f"best.par: {len(halos)} potentials "
    f"({len(named_halos)} individually-optimized + {len(member_halos)} scaling members); "
    f"{len(z_by_system)} model-optimized source redshifts."
)
assert all(h["profile"] == 81 for h in halos), "expected dPIE (profile 81) throughout"

"""
__Parse arcs.dat__

One row per multiple image: ``id RA Dec a b theta z mag``. The id encodes ``system.image``. A z of
0.0 means "no spectroscopic redshift" — those systems take their model-optimized value from the
best.par header instead.
"""
image_rows = []
for line in (LENSTOOL_PATH / "arcs.dat").read_text().splitlines():
    parts = line.split()
    if len(parts) < 7 or parts[0].startswith("#"):
        continue
    system = int(parts[0].split(".")[0])
    y, x = lenstool_yx_from(ra=float(parts[1]), dec=float(parts[2]))
    z_spec = float(parts[6])
    redshift = z_spec if z_spec > 0 else z_by_system[system]
    image_rows.append((system, y, x, redshift, z_spec > 0))

systems = sorted({row[0] for row in image_rows})
n_spec = len({r[0] for r in image_rows if r[4]})
print(
    f"arcs.dat: {len(image_rows)} images across {len(systems)} systems "
    f"({n_spec} systems with spectroscopic redshifts)."
)

"""
__Parse galcat.cat__

One row per cluster member: ``id RA Dec a b theta mag [z]``. Commented rows (leading ``#``) were
excluded by Mahler et al. and are skipped here too. The shape columns give the light ellipse:
Lenstool converts (a, b) to its mass ellipticity as e = (a² - b²) / (a² + b²), and we store that
value so the refit can fix each member's geometry exactly as Lenstool did. The luminosity that
enters the scaling relation is *relative* to the potfile pivot mag0 = 19.12:

    L / L0 = 10 ** (0.4 * (mag0 - mag))
"""
member_rows = []
for line in (LENSTOOL_PATH / "galcat.cat").read_text().splitlines():
    parts = line.split()
    if len(parts) < 7 or parts[0].startswith("#"):
        continue
    y, x = lenstool_yx_from(ra=float(parts[1]), dec=float(parts[2]))
    a, b = float(parts[3]), float(parts[4])
    ellipticity = (a**2 - b**2) / (a**2 + b**2)
    angle_pos = float(parts[5])
    mag = float(parts[6])
    luminosity = 10.0 ** (0.4 * (MAG0 - mag))
    member_rows.append((y, x, ellipticity, angle_pos, mag, luminosity))

print(f"galcat.cat: {len(member_rows)} cluster members (relative to mag0 = {MAG0}).")

"""
__Write CSVs__
"""
with open(DATASET_PATH / "point_datasets.csv", "w") as f:
    f.write("name,y,x,positions_noise,redshift\n")
    for system, y, x, redshift, _ in image_rows:
        f.write(f"point_{system},{y:.6f},{x:.6f},{SIGPOS_ARCSEC},{redshift}\n")

al.galaxy_table_to_csv(
    centres=[(r[0], r[1]) for r in member_rows],
    luminosities=[r[5] for r in member_rows],
    file_path=DATASET_PATH / "members.csv",
    properties={
        "ellipticity": [r[2] for r in member_rows],
        "angle_pos": [r[3] for r in member_rows],
        "mag": [r[4] for r in member_rows],
    },
)

"""
__Mass CSV__

The whole optimized model — 5 named halos + 144 scaling members — becomes one canonical ``mass.csv``:
each ``potential`` section is a ``dPIEMass`` row whose columns are the ``.par`` keywords verbatim
(``sigma``, ``r_core``, ``r_cut``, ``ellipticity``, ``angle_pos``) plus the run's
redshifts as flat values. ``modeling.py`` reads it back with the same ``al.galaxy_models_from_csv``
call used throughout ``scripts/cluster/``.

Every profile is normalized against the tracer's *final* source plane (the multi-plane convention
``modeling.py`` explains). The run's own cosmology (H0=70, Om0=0.3) is not stored per profile: ``modeling.py``
inputs it once, to the ``Tracer`` and the analysis.
"""
Z_FINAL_PLANE = max(z_by_system.values())

profiles_by_galaxy = {}
for h in halos:
    name = h["label"] if h["label"].startswith("O") else f"member_{h['label']}"
    profiles_by_galaxy[name] = {
        "mass": al.mp.dPIEMass(
            centre=(h["y"], h["x"]),
            ellipticity=h["ellipticity"],
            angle_pos=h["angle_pos"],
            sigma=h["sigma"],
            r_core=h["r_core"],
            r_cut=h["r_cut"],
            redshift_object=h["z_lens"],
            redshift_source=Z_FINAL_PLANE,
        )
    }

al.galaxy_models_to_csv(
    profiles_by_galaxy,
    DATASET_PATH / "mass.csv",
    family="mass",
    redshifts={name: 0.39 for name in profiles_by_galaxy},
)

print("Wrote point_datasets.csv, members.csv, mass.csv (149 dPIEMass rows).")

"""
__Image Cutout__

A 220" cutout of the RELICS F814W mosaic centred on the Lenstool reference coordinate. The mosaic
is north-up (``ORIENTAT = 0``, ``CD1_1 < 0``): its columns already run toward West and its rows,
in FITS order, run toward North, so the cutout is written unflipped together with the mosaic's WCS
(``CRPIX`` shifted to the cutout). Loaded with ``orientation="wcs"`` (or ``"north_up"``) its array
coordinates match the Lenstool frame defined above (x positive toward West, y toward North). The
cutout exists purely for visualization — none of the modeling uses pixel data.
"""
cutout_path = DATASET_PATH / "data.fits"

if small_datasets:
    print(
        "PYAUTO_SMALL_DATASETS=1: skipping the 96 MB RELICS mosaic download / cutout "
        "(visualization-only product; the modeling data products above are complete)."
    )
elif not cutout_path.exists():
    from astropy.io import fits
    from astropy.wcs import WCS

    mosaic_path = DATASET_PATH / "f814w_mosaic.fits"
    if not mosaic_path.exists():
        print("Downloading the RELICS F814W mosaic (96 MB, one-off)...")
        # Per-socket-read timeout: a stalled server fails fast, a large-but-
        # progressing download is unaffected.
        with urllib.request.urlopen(RELICS_F814W_URL, timeout=60) as response:
            mosaic_path.write_bytes(response.read())

    with fits.open(mosaic_path) as hdul:
        data = hdul[0].data
        mosaic_header = hdul[0].header.copy()
        wcs = WCS(mosaic_header)

    x_pix, y_pix = wcs.world_to_pixel_values(REFERENCE_RA, REFERENCE_DEC)
    half = int(CUTOUT_ARCSEC / 2.0 / PIXEL_SCALE)
    y0, x0 = int(round(float(y_pix))), int(round(float(x_pix)))
    cutout = data[y0 - half : y0 + half, x0 - half : x0 + half]

    # No flip: the RELICS columns already run toward West. Keep the mosaic's WCS, with the
    # reference pixel moved to the cutout, so the file is self-describing.
    header = fits.Header()
    for key in (
        "WCSAXES",
        "CTYPE1",
        "CTYPE2",
        "CUNIT1",
        "CUNIT2",
        "CRVAL1",
        "CRVAL2",
        "CRPIX1",
        "CRPIX2",
        "CD1_1",
        "CD1_2",
        "CD2_1",
        "CD2_2",
        "RADESYS",
        "EQUINOX",
        "LONPOLE",
        "LATPOLE",
        "ORIENTAT",
    ):
        if key in mosaic_header:
            header[key] = mosaic_header[key]
    header["CRPIX1"] = mosaic_header["CRPIX1"] - (x0 - half)
    header["CRPIX2"] = mosaic_header["CRPIX2"] - (y0 - half)
    header["PIXSCALE"] = PIXEL_SCALE
    header["COMMENT"] = "RELICS F814W cutout, north-up FITS order (+x West, +y North)"
    fits.PrimaryHDU(cutout.astype(np.float32), header=header).writeto(
        cutout_path, overwrite=True
    )
    print(
        f'Wrote {cutout_path} ({cutout.shape[0]}x{cutout.shape[1]} @ {PIXEL_SCALE}"/px).'
    )

    if not KEEP_FULL_MOSAIC:
        mosaic_path.unlink()
        print("Deleted the full mosaic (set KEEP_FULL_MOSAIC = True to keep it).")

print("\nData preparation complete.")
