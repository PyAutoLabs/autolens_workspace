"""
Features: Line-of-Sight Halos (Group)
=====================================

A group-scale lens is seen through a crowded field. Some of the galaxies near the arcs belong to the group; others
only lie along the same line of sight, in front of or behind it. Both kinds deflect the light from the source, but
not in the same way. This folder shows how to tell them apart in a lens model and what changes when you do.

__Scientific Use Cases__

- Model a group whose field contains a galaxy with a spectroscopic redshift different from the group's.
- Check how much a foreground or background galaxy changes the inferred group mass, compared with treating it as a
  member.
- Simulate group-scale data that also contains a statistical population of dark line-of-sight halos, to test how a
  group model responds to structure it does not include.

For the galaxy-scale version, which explains the halo population and the multi-plane physics in more depth, see
`imaging/features/advanced/los_halos`.

__Three Kinds of Mass in a Group Field__

1. **Group members, at the group redshift.** The main lens galaxies and the extra galaxies that every group example
   models. They share one redshift, so the `Tracer` puts them all on one plane, where their deflections add. An extra
   galaxy is a member because of its redshift, not its position or brightness.
2. **Luminous LOS galaxies, at a known other redshift.** A galaxy that looks like one more companion, but whose
   spectroscopic redshift places it in front of or behind the group. It is modelled explicitly, like an extra
   galaxy, but with its own redshift, so the `Tracer` gives it a plane of its own.
3. **Dark LOS halos, at many redshifts.** Small halos with no visible light, everywhere along the line of sight. They
   cannot be located one by one, so they are simulated statistically: drawn from a halo mass function on a set of
   redshift planes, with a negative-kappa sheet on each plane removing the population's mean density (see
   `imaging/features/advanced/los_halos/start_here.py` for why the sheets are needed).

The group examples elsewhere in the workspace model only the first kind. This folder adds the second explicitly and
simulates the third.

__Why Redshift Changes the Deflection__

Multi-plane ray tracing follows each ray from the observer, deflecting it at every plane in redshift order. A
deflection at one plane changes where the ray crosses every later plane.

So light from the source passes a group at z=0.5 first and a galaxy at z=0.3 second (ray tracing, which starts at
the observer, meets them in the opposite order). The galaxy's lensing strength is also scaled by a different ratio
of distances. An otherwise identical galaxy placed at the group redshift would give different arcs. Modelling a
foreground or background galaxy as a group member therefore biases the inferred mass of the group, and in
particular the mass of the members near it.

The same reasoning applies to where you see a LOS galaxy. A galaxy in front of the group is not lensed by it, so its
observed centre is its true centre. A galaxy behind the group is seen through the group's deflection field, so its
observed centre is shifted, and in a strong-lensing region it can be magnified or even multiply imaged.

__What Is Modelled Explicitly and What Statistically__

The dataset in this folder contains all three kinds of mass. The modeling example fits the first two: the group
(one main lens galaxy, two extra galaxies and the shear) and one luminous LOS galaxy, `los_halo_0` at z=0.3. It does
not fit the dark halos, which stay in the data as small perturbations the model cannot remove.

That split is what real data allows. A luminous LOS galaxy with a measured redshift is one well-defined object with a
position and a redshift; adding it costs a few parameters. The dark population can only be described by its
statistics, so the right question about it is what population the residuals are consistent with, not what each halo
is.

__Choose An Example__

- [simulator.py](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/group/features/advanced/los_halos/simulator.ipynb) — Simulate the group with a luminous LOS galaxy at z=0.3 and a dark LOS halo population, and see the planes the tracer builds.
- [modeling.py](https://github.com/PyAutoLabs/autolens_workspace/blob/main/notebooks/group/features/advanced/los_halos/modeling.ipynb) — Fit the group and the luminous LOS galaxy, check that the galaxy has its own plane, and see where modelled LOS galaxies must go in the model.

The links open notebook versions. The corresponding Python scripts are in this folder; run them from the workspace
root.
"""
