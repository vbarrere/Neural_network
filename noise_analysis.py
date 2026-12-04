#!/usr/bin/env python3

import os
import pickle
import sys
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
#from scipy.stats import binned_statistic_2d
from matplotlib.lines import Line2D


##################
### PARAMETERS ###
##################

TRAINING_SIZE = 0.8
VALIDATION_SIZE = 0.1
TEST_SIZE = 0.1
BATCH_SIZE = 128
PARAMETERS = ["n_atoms", "composition", "coreshell_index"]
FIELDS = ["id_sim"] + PARAMETERS
CHUNK = 100000
DIR_NAME = "resnet50_muon"


tf.keras.mixed_precision.set_global_policy("mixed_float16") # float16 on the V100 tensor cores, weights kept in float32



###############
### CLASSES ###
###############

class Batches(tf.keras.utils.PyDataset):
    # Reads one batch at a time from the memory-mapped file; images stay uint8 until the Rescaling layer, on the GPU
    def __init__(self, images, y, idx, shuffle):
        super().__init__(workers=4)
        self.images, self.y, self.idx, self.shuffle = images, y, idx.copy(), shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.idx) / BATCH_SIZE))

    def __getitem__(self, i):
        idx = np.sort(self.idx[i * BATCH_SIZE:(i + 1) * BATCH_SIZE])
        return self.images[idx][..., np.newaxis], self.y[idx]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.idx)


@tf.keras.utils.register_keras_serializable(package="Neural_network")
class RandomTranspose(tf.keras.layers.Layer):
    # Swaps x and y in half of the images, during training only; with RandomFlip this gives the 8 symmetries of the square
    def call(self, x, training=None):
        if not training:
            return x
        swap = tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < 0.5
        return tf.where(swap, tf.transpose(x, [0, 2, 1, 3]), x)


@tf.keras.utils.register_keras_serializable(package="Neural_network")
class Denormalize(tf.keras.layers.Layer):
    # Min-max normalised outputs back to physical units; the parameters flagged in cube were fitted as their cube root
    def __init__(self, y_min, y_max, cube, **kwargs):
        super().__init__(**kwargs)
        self.y_min, self.y_max, self.cube = [float(v) for v in y_min], [float(v) for v in y_max], [bool(c) for c in cube]

    def call(self, y):
        y = y * (tf.constant(self.y_max) - tf.constant(self.y_min)) + tf.constant(self.y_min)
        return tf.where(tf.constant(self.cube), y ** 3, y)

    def get_config(self):
        return {**super().get_config(), "y_min": self.y_min, "y_max": self.y_max, "cube": self.cube}



############
### PLOT ###
############

def error_vs_noise(electronic_dose, readout_noise, err):
    dose_vals, di = np.unique(electronic_dose, return_inverse=True)
    readout_vals, ri = np.unique(readout_noise, return_inverse=True)
    total = np.zeros((len(readout_vals), len(dose_vals)))
    count = np.zeros_like(total)
    np.add.at(total, (ri, di), err[:, 2])
    np.add.at(count, (ri, di), 1)
    grid = np.full_like(total, np.nan)
    np.divide(total, count, out=grid, where=count > 0)
    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    mesh = ax.imshow(grid, cmap="viridis", aspect="auto", origin="lower",  interpolation="nearest")

    ax.set_xlabel("Electronic dose (e⁻/Å²)")
    ax.set_ylabel("Readout noise (e⁻)")
    plt.colorbar(mesh, ax=ax, pad=0.02, label=r"Mean error on core-shell index prediction $\left| \hat{y} - y \right|$")
    plt.savefig("error_vs_noise.png", dpi=300)
    plt.close()



###############
### PROGRAM ###
###############

def main():
    start_time = time.time()
    data_hrtem = np.load("all_data.npy", mmap_mode="r")
    meta = np.load("meta.npy")
    if len(meta) != len(data_hrtem):
        sys.exit(f"Error: meta.npy ({len(meta)} records) and all_data.npy ({len(data_hrtem)}) do not match; run load_data.py again")

    groups = meta["id_sim"] // 10
    train_groups, test_groups = train_test_split(np.unique(groups), train_size=TRAINING_SIZE, random_state=42)
    #val_groups, test_groups = train_test_split(test_groups, train_size=round(VALIDATION_SIZE / (VALIDATION_SIZE + TEST_SIZE), 2), random_state=42)
    #train_idx, val_idx, test_idx = (np.flatnonzero(np.isin(groups, g)) for g in (train_groups, val_groups, test_groups))
    train_idx = np.flatnonzero(np.isin(groups, train_groups))
    
    y = np.column_stack([meta[p] for p in PARAMETERS]).astype(np.float32)
    meta_noise = np.load("meta_noise.npy")
    y_noise = np.column_stack([meta_noise[p] for p in PARAMETERS]).astype(np.float32)
    if os.path.exists(f"{DIR_NAME}/predictions_noise.npy"):
        predictions_noise = np.load(f"{DIR_NAME}/predictions_noise.npy")
    else:
        data_noise = np.load("all_data_noise.npy", mmap_mode="r")
        y_fit_noise = np.column_stack([np.cbrt(y_noise[:, i]) if p == "n_atoms" else y_noise[:, i] for i, p in enumerate(PARAMETERS)]) # N^(1/3) scales like the particle size in the image 
        y_fit = np.column_stack([np.cbrt(y[:, i]) if p == "n_atoms" else y[:, i] for i, p in enumerate(PARAMETERS)]) # N^(1/3) scales like the particle size in the image
        y_min = np.min(y_fit[train_idx], axis=0)
        y_max = np.max(y_fit[train_idx], axis=0)       
        y_norm = (y_fit_noise - y_min) / (y_max - y_min)       

        images_noise = data_noise["image"]
        noise_gen = Batches(images_noise, y_norm, np.arange(len(images_noise)), shuffle=False)
        model = tf.keras.models.load_model(f"{DIR_NAME}/model.keras")
        predictions_noise = model.predict(noise_gen, verbose=1)
        np.save(f"{DIR_NAME}/predictions_noise.npy", predictions_noise)



    y_pred =  predictions_noise
    err = np.abs(y_pred - y_noise)
    electronic_dose = np.array(meta_noise["electronic_dose"])
    readout_noise = np.array(meta_noise["readout_noise"])

    error_vs_noise(electronic_dose, readout_noise, err)
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    
    
    
if __name__ == "__main__":
    main()