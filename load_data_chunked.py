#!/usr/bin/env python3
"""
Même résultat que load_data.py (concat + id_sim + shuffle seed 42 + troncature),
mais par blocs et en parallèle : peu de RAM, progression affichée, pas de tableau géant.
"""

import os
import sys
import time

import numpy as np

from multiprocessing    import Pool
from numpy.lib          import recfunctions as rfn


##################
### PARAMETERS ###
##################

N_SAMPLES = -1  # SET TO -1 TO USE ALL SAMPLES
PATH = "/lustre/fsn1/projects/rech/rsk/usr18vl/Data/HRTEM_Data_defocus/" # Pour les données de defocus
#PATH = "/lustre/fsn1/projects/rech/rsk/usr18vl/Data/HRTEM_Data_noise/" # Pour les données de bruit
N_FILES = 4
N_WORKERS = int(os.environ.get("N_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", 8)))
BLOCK_BYTES = 256 * 1024**2  # taille visée d'un bloc en RAM, par worker

FILES = [os.path.join(PATH, f"dataset{k}.npy") for k in range(1, N_FILES + 1)]
# Pour les données de defocus
OUT = "all_data_defocus.npy"
META = "meta_defocus.npy"
# Pour les données de bruit
#OUT = "all_data_noise.npy"
#META = "meta_noise.npy"


###############
### WORKERS ###
###############

_state = {}


def _init(sel, bounds, out_path):
    _state["datasets"] = [np.load(f, mmap_mode="r") for f in FILES]
    _state["out"] = np.load(out_path, mmap_mode="r+")
    _state["sel"] = sel
    _state["bounds"] = bounds


def _work(span):
    start, end = span
    datasets, out, sel, bounds = (_state[k] for k in ("datasets", "out", "sel", "bounds"))
    idx = sel[start:end]
    which = np.searchsorted(bounds, idx, side="right") - 1  # 0..N_FILES-1
    local = idx - bounds[which]
    block = np.empty(end - start, dtype=out.dtype)
    for k, d in enumerate(datasets):
        m = which == k
        if m.any():
            block[m] = d[local[m]]
    # même formule que load_data.py
    id_sim = block["id_sim"].astype(np.int64)
    n_digits = np.floor(np.log10(np.maximum(id_sim, 1))).astype(np.int64) + 1
    block["id_sim"] = (which + 1).astype(np.int64) * 10**n_digits + id_sim
    out[start:end] = block
    names = [n for n in block.dtype.names if n != "image"]
    return start, rfn.repack_fields(block[names])


###############
### PROGRAM ###
###############

if __name__ == "__main__":
    t0 = time.time()
    datasets = [np.load(f, mmap_mode="r") for f in FILES]
    dtype = datasets[0].dtype
    assert all(d.dtype == dtype for d in datasets), "dtypes différents entre fichiers"
    lens = np.array([len(d) for d in datasets], dtype=np.int64)
    bounds = np.concatenate([[0], np.cumsum(lens)[:-1]])
    total = int(lens.sum())

    if N_SAMPLES > total:
        sys.exit(f"N_SAMPLES ({N_SAMPLES}) is greater than the number of samples in the dataset ({total})")
    n_out = N_SAMPLES if 0 <= N_SAMPLES < total else total

    # RandomState.permutation(n) == shuffle de arange(n) : même ordre que shuffle(data) en place
    sel = np.random.RandomState(seed=42).permutation(total)[:n_out]
    print(f"{total} lignes en entrée, {n_out} en sortie, {N_WORKERS} workers", flush=True)

    out = np.lib.format.open_memmap(OUT, mode="w+", dtype=dtype, shape=(n_out,))
    del out
    names = [n for n in dtype.names if n != "image"]
    meta = np.empty(n_out, dtype=rfn.repack_fields(np.empty(0, dtype=dtype)[names]).dtype)

    rows = max(1, BLOCK_BYTES // dtype.itemsize)
    spans = [(s, min(s + rows, n_out)) for s in range(0, n_out, rows)]
    print(f"{len(spans)} blocs de {rows} lignes", flush=True)

    done = 0
    with Pool(N_WORKERS, initializer=_init, initargs=(sel, bounds, OUT)) as pool:
        for start, m in pool.imap_unordered(_work, spans):
            meta[start:start + len(m)] = m
            done += 1
            if done % 10 == 0 or done == len(spans):
                print(f"{done}/{len(spans)} blocs ({time.time() - t0:.0f}s)", flush=True)

    np.save(META, meta)  # descripteurs seuls, même ordre que all_data.npy
    print("Time to load data: ", time.time() - t0, flush=True)
