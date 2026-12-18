#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @author: jacopo

# %% [markdown]
# # GRINS: CPU vs GPU benchmark on Italian PM10
#
# This case study fits the same univariate low-rank state-space model
# ({class}`~geossm.stmodel.LRStateSpaceModel`) of daily $PM_{10}$ over
# Italy on the CPU and on the GPU, for three mesh sizes. It reports, for
# each combination, the time spent in the E-step and in the M-step of the
# EM algorithm and the fit quality (MSE and log-likelihood).
#
# The data come from the GRINS AQCLIM dataset (bundled with geossm):
# daily air-quality and climate variables at the Italian monitoring
# stations for 2023.
#
# ```{note}
# The script runs on the CPU alone when no GPU is detected, with its outputs
# stored as shown; the documentation build does not re-run it. Timings
# depend on the hardware. The source is the script
# [`case_studies/LRSSM_grins_PM10_benchmark.py`](https://github.com/jacopoRodeschini/geossm/blob/develop/case_studies/LRSSM_grins_PM10_benchmark.py).
# ```

# %% [markdown]
# ## Setup
#
# JAX options are process-wide and must be set **before** JAX is imported
# (see {doc}`/user_guide/jax_configuration`). Because this study runs on
# both CPU and GPU, it only switches GPU memory to on-demand allocation.
# Other useful settings:
#
# - **CPU only:** `os.environ["JAX_PLATFORMS"] = "cpu"` stops JAX from
#   starting its GPU backend at all (0 GB of GPU memory used). Without it,
#   JAX reserves GPU memory even for `backend="cpu"` models.
# - **GPU memory:** `os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"`
#   allocates memory on demand instead of reserving 75 % of it up front
#   (Agrimonia, `float32`: 1.3 GB after fitting, 9.0 GB peak with standard
#   errors, same speed). Alternatively,
#   `os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".30"` caps the
#   reserved fraction.
# - **Compilation cache:**
#   `os.environ["JAX_COMPILATION_CACHE_DIR"] = os.path.expanduser("~/.cache/jax")`
#   reuses compiled kernels across runs (the first fit is mostly
#   compilation).

# %%
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import numpy as np
import pandas as pd
import jax

# 64-bit mode must be enabled before any JAX array is created
# (geossm does not switch it on itself).
# jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from shapely import ops
import matplotlib.pyplot as plt
from pathlib import Path


import geossm.datasets as df
from geossm.covmodel import SPDEApproxCov as matern_spde
from geossm.stmodel import LRStateSpaceModel as lrssm
from geossm.stmodel import FitOptions
from geossm.covmodel import buildMesh2d

# Assert the presence of a GPU device
try:
    has_gpu = bool(jax.devices("gpu"))
except RuntimeError:
    has_gpu = False

# %% [markdown]
# ## Data
#
# {func}`geossm.datasets.load_dataset` returns the station observations
# and the boundary of Italy.

# %% import dataset
grins, shape = df.load_dataset("aqclim_points")

# project to meters (EPSG:32632) for distance-based operations
grins = grins.to_crs(epsg=32632)
shape = shape.to_crs(epsg=32632)


# %% [markdown]
# The boundary is stored as lines. Only the three longest rings of each
# multi-line are kept (mainland, Sicily and Sardinia, dropping the small
# islands), and the rings are turned into polygons that form the spatial
# domain of the model.

# %% get the largest Italian polygons
from shapely.geometry import MultiLineString
from shapely.ops import polygonize

shape["geometry"] = shape.geometry.apply(
    lambda geom: MultiLineString(
        sorted(geom.geoms, key=lambda g: g.length, reverse=True)[:3]
    )
    if geom.geom_type == "MultiLineString"
    else geom
)

# create the union of the polygons in the shape dataframe
italy_union = ops.unary_union(shape.geometry) # you can also simply the geometry using the simplify method, but this will not preserve the topology of the polygons

# List of polygons in the union of the polygons in the shape dataframe
polygons = list(polygonize(italy_union))

# %% [markdown]
# Only the stations that measure $PM_{10}$ at least once are kept. Their
# coordinates are the points the meshes are built from.

# %% get the PM10 stations
stpm10 = grins[np.isnan(grins["AQ_mean_PM10"]) == False]["AirQualityStation"].unique()

# extract the PM10 sub dataset
gdfpm10_train = grins[grins["AirQualityStation"].isin(stpm10)].copy()

# Station coordinates, shared by the meshes of both backends
points = np.array([geom.coords[0] for geom in gdfpm10_train.geometry.unique()])
print(f"{len(points)} PM10 stations")

# %% [markdown]
# ## Meshes
#
# The size of the latent state is set by the number of mesh vertices.
# {func}`~geossm.covmodel.buildMesh2d` with `lowrank=r` builds a mesh with
# about $r$ times as many vertices as there are stations. Three sizes are
# compared: 25 %, 50 % and 75 % of the number of stations. Each mesh gets
# an SPDE approximation of the Matérn covariance
# ({class}`~geossm.covmodel.SPDEApproxCov`) with smoothness $\nu = 1$.

# %% create meshes and covariance functions for different lowrank values
lowrank = [0.25, 0.5, 0.75]
cov_funcs = []
for lr in lowrank:
    mesh_io, poly = buildMesh2d(points, lowrank = lr, domain=polygons, offset=1e4,
                    eps=0.1, gradation=0.5, anchor_spacing=0.3,
                    min_angle=10, return_info=False)

    # Matérn SPDE covariance on the mesh (initial values: nu=1, var=1)
    cov_fun = matern_spde(latlon=False)
    cov_fun = cov_fun.setup(mesh_io, domain=polygons)
    cov_funcs.append(cov_fun)

# Plot the generated mesh and the observed points
fig, ax = plt.subplots(1, len(cov_funcs), figsize=(6 * len(cov_funcs), 6))

if len(cov_funcs) == 1:
    ax = [ax]

for i, cov_fun in enumerate(cov_funcs):
    cov_fun.fem_solver.plot_mesh(ax=ax[i])
    ax[i].plot(points[:, 0], points[:, 1], "x", markersize=3)
    ax[i].set_title(f"Mesh and points (lowrank={lowrank[i]})")
    ax[i].set_xlabel("Longitude")
    ax[i].set_ylabel("Latitude")
    ax[i].set_aspect('equal')
    ax[i].grid(True)

for i, cov_fun in enumerate(cov_funcs):
    print(cov_fun)

# %% [markdown]
# Extreme values (below the 0.1th or above the 99.9th percentile) are
# treated as outliers and set to missing.

# %% Remove the outliers
q999 = gdfpm10_train["AQ_mean_PM10"].quantile(0.999)
q001 = gdfpm10_train["AQ_mean_PM10"].quantile(0.001)

# Replace outlier values with nan
inx = (gdfpm10_train["AQ_mean_PM10"] > q999) | (gdfpm10_train["AQ_mean_PM10"] < q001)
gdfpm10_train.loc[inx, "AQ_mean_PM10"] = np.nan

# %% [markdown]
# ## Fitting on CPU and GPU
#
# Log-$PM_{10}$ is regressed on standardized temperature, wind speed and
# relative humidity. For every mesh size the model is built and fitted
# twice, once per backend, in single precision (`float32`) with the same
# {class}`~geossm.stmodel.FitOptions`: at most 50 EM iterations, stopping
# earlier once the change of the log-likelihood per observed value falls
# below $10^{-4}$. The first fit on each backend also includes the JAX
# compilation time.

# %% Benchmark the CPU and GPU backends for each mesh size

# Define the formula used to define the fixed effects in the LRSSM model.
# The formula is used to create the design matrices for the fixed effects.
formula = "np.log(AQ_mean_PM10) ~ 1 + standardize(CL_t2m) + standardize(CL_windspeed) + standardize(CL_rh)"

# Create the model
backends = ["cpu", "gpu"] if has_gpu else ["cpu"]

# Set the options for the fitting procedure
opt = FitOptions(max_iter=50, tol_relat=1e-4, verbose=False)

# run type 
rtype = ['first', 'warmup']

# Store the results in a dict of dictionaries, one for each lowrank and backend
records = {tp: {lr: {} for lr in lowrank} for tp in rtype}

for tp in rtype:
    for cov_fun, lr in zip(cov_funcs, lowrank):
        temp = {backend: {} for backend in backends}
        for backend in backends:

            # Create the LRSSM model with the specified backend and data
            #   df: dataframe with the data to fit the model
            #   formulas: list of formulas to define the fixed effects in the model
            #   domain: list of polygons defining the spatial domain of the model
            #   verbose: boolean to print the model summary
            #   backend: backend used for the fitting procedure (cpu or gpu)
            #   dtype: data type used for the fitting procedure (float32 or float64)

            # from a list of polygons to a multiploygon
            union = ops.unary_union(polygons)
            model = lrssm(
                df=gdfpm10_train,
                formulas=[formula],
                domain=[union],
                verbose=False, backend=backend, dtype=jnp.float32)


            # Set up the model cov.
            model = model.setup(cov_fun=[cov_fun])
            # print(model)

            # Fit the model using the EM algorithm with the specified options
            results = model.fit(options=opt)

            # Store the results in a dictionary
            temp[backend] = dict({
                    "backend": backend,
                    "lowrank": lr,
                    "tsim_estep": float(results.runtime_tot_estep),
                    "tsim_mstep": float(results.runtime_tot_mstep),
                    "ttot": float(results.runtime_tot_estep + results.runtime_tot_mstep),
                    "mse": float(results.mse()),
                    'llf': float(results.llf),
                    'params': results.params,
            })

            # Print the results of the fitting procedure for the current backend
            print(
                f"backend={backend:>3s}, mse: {results.mse():.4f} - "
                f"tsim_estep(s)={results.runtime_tot_estep:.4f} tsim_mstep(s)={results.runtime_tot_mstep:.4f}"
            )

        records[tp][lr] = temp

# Convert the dict of dicts to a pandas dataframe (one row per lowrank and backend)

results_first= pd.DataFrame([item for sublist in records['first'].values() 
                for item in sublist.values()])
results_first['rtype'] = 'first'


results_warmup= pd.DataFrame([item for sublist in records['warmup'].values() 
                for item in sublist.values()])
results_warmup['rtype'] = 'warmup'


timing_df = pd.concat([results_first, results_warmup], ignore_index=True)


# %% [markdown]
# ## Results
#
# One row per mesh size. Times are in seconds. The MSE and
# log-likelihood are on the log scale and should agree across backends
# for the same mesh, up to floating-point differences.

# %% results
temp = timing_df.drop(columns="params")
runtimes = temp.pivot(index=["lowrank"], columns=["backend", "rtype"], values=["ttot","mse", "llf"])
print(runtimes.to_latex(float_format="%.2f"))

# %% spped-up (CPU / GPU) for the first fit and for the warmup fit (after JAX compilation)
speedup_first = timing_df[timing_df['rtype'] == 'first'].pivot(index="lowrank", columns="backend", values="ttot")
if "gpu" in speedup_first:
    speedup_first["speed-up (cpu / gpu)"] = speedup_first["cpu"] / speedup_first["gpu"]

speedup_first


speedup_warmup = timing_df[timing_df['rtype'] == 'warmup'].pivot(index="lowrank", columns="backend", values="ttot")
if "gpu" in speedup_warmup:
    speedup_warmup["speed-up (cpu / gpu)"] = speedup_warmup["cpu"] / speedup_warmup["gpu"]

speedup_warmup

