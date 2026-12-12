# Subhalo (Group)

This folder contains scripts demonstrating dark matter subhalo detection in group-scale strong lenses.

## Files

- `simulator.py`: Simulates a group-scale lens dataset that includes a dark matter subhalo perturbing
  the lensed source emission.
- `detect/start_here.py`: Runs the full SLaM + SUBHALO pipeline for detecting a dark matter subhalo
  in a group-scale lens, including grid search and refinement.
- `sensitivity/start_here.py`: Performs dark matter subhalo sensitivity mapping on a group-scale lens,
  injecting subhalos across the group field and comparing an injected-signal S/N map with and without the
  companion galaxies.
- `detect/database.py`: Shows how to query the database of subhalo detection results for group-scale
  lenses.
