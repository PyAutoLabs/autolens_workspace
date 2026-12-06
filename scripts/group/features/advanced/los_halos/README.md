The `los_halos` folder contains example scripts for **group-scale** lenses whose field contains galaxies at a
different redshift from the group. These line-of-sight (LOS) galaxies and halos deflect the source's light on planes
of their own, not on the group's lens plane.

The scripts separate three kinds of mass in a group field:

- **Group members** at the group redshift: the main lens galaxies and extra galaxies every group example models,
  all on one plane.
- **Luminous LOS galaxies** at a known, different redshift: modelled explicitly, each on its own plane.
- **Dark LOS halos** at many redshifts: simulated statistically from a halo mass function, with negative-kappa
  sheets removing the population's mean density.

# Files

- `start_here`: The member-versus-LOS distinction, why redshift changes the deflection, and what is modelled
  explicitly versus statistically.
- `simulator`: Simulating the group of `group/simulator.py` with one luminous LOS galaxy at z=0.3 and a dark LOS
  halo population from the `LOSSampler`.
- `modeling`: Fitting the group and the luminous LOS galaxy. It prints the model and the tracer's plane redshifts,
  so the LOS galaxy's own plane is visible, and explains why modelled LOS galaxies must sit in the `galaxies` (or
  `extra_galaxies`) collection.

# Background

For the halo population, the negative-kappa sheets and multi-plane ray tracing at galaxy scale, see
`autolens_workspace/scripts/imaging/features/advanced/los_halos/`.

For the group `lens_dict` model-composition convention, see `autolens_workspace/scripts/group/start_here.py`.
