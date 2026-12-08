"""List RoboTwin demo_clean episodes whose arm joints (joint_action/vector dims except grippers 6, 13) leave [-pi, pi].
Same rule as lila/utils/calc_stat_remove_outlier.py, computed on the data actually downloaded.

    python scripts/find_outliers_robotwin.py <data_root> > outliers.tsv   # <task>/demo_clean/data/episodeN.hdf5<TAB>dims<TAB>max_abs
"""
import pathlib, sys
import h5py, numpy as np
root = pathlib.Path(sys.argv[1]); J = [i for i in range(14) if i not in (6, 13)]
for p in sorted(root.glob("*/demo_clean/data/episode*.hdf5")):
    with h5py.File(p, "r") as f:
        q = f["joint_action/vector"][:]
    dims = [j for j in J if np.abs(q[:, j]).max() > np.pi]
    if dims:
        print(f"{p.relative_to(root)}\tdims={dims}\tmax_abs={np.abs(q[:, J]).max():.3f}")
