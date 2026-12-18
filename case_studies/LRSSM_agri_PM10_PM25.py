#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @author: jacopo

# %% [markdown]
# # Agrimonia: bivariate PM10 / PM2.5 model for Lombardy
#
# This case study fits a bivariate low-rank state-space model
# ({class}`~geossm.stmodel.LRStateSpaceModel`) to daily $PM_{10}$ and
# $PM_{2.5}$ concentrations measured by the air-quality stations of the
# Lombardy region (Italy), and then uses the fitted model to map $PM_{10}$
# on a regular grid covering the region.
#
# The workflow covers every step of a typical analysis:
#
# 1. load the station data (bundled with geossm) and a gridded dataset of
#    covariates (downloaded from Zenodo);
# 2. prepare the covariates and filter the observations;
# 3. define one regression formula per pollutant and build the model;
# 4. build one finite-element mesh per pollutant and attach an SPDE
#    Matérn covariance ({class}`~geossm.covmodel.SPDEApproxCov`) to each;
# 5. estimate the parameters with the EM algorithm, then their standard
#    errors;
# 6. predict at every grid cell and plot monthly $PM_{10}$ maps.
#
# ```{note}
# This notebook was executed on a GPU (`backend="gpu"`) and its outputs
# are stored as shown; the documentation build does not re-run it.
# The source is the script
# [`case_studies/LRSSM_agri_PM10_PM25.py`](https://github.com/jacopoRodeschini/geossm/blob/develop/case_studies/LRSSM_agri_PM10_PM25.py).
# To run it on a CPU-only machine, change `backend="gpu"` to
# `backend="cpu"` when the model is built.
# ```

# %% [markdown]
# ## Setup
#
# JAX options are process-wide and must be set **before** JAX is imported
# (see {doc}`/user_guide/jax_configuration`). Here GPU memory is allocated
# on demand instead of being reserved up front, and compiled kernels are
# cached on disk so later runs skip most of the compilation time.

# %%
import os

# set environment variables for JAX
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR",

# [optional] reuse compiled kernels
os.path.expanduser("~/.cache/jax"))

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point

import pandas as pd
import geopandas as geodf
from geossm import datasets as df
from geossm.stmodel import LRStateSpaceModel as lrssm
from geossm.covmodel import SPDEApproxCov


# %% [markdown]
# ## Data
#
# ### Gridded covariates (for prediction)
#
# Predictions are made on the grid of the Agrimonia gridded dataset, which
# is too large to ship with the package. Download
# `AGC_Dataset_v_3_0_0.csv` from Zenodo
# (<https://zenodo.org/records/7956006>) and either save it as
# `~/Downloads/AGC_Dataset_v_3_0_0.csv` or point the `AGC_DATASET_PATH`
# environment variable at it.
#
# Non-numeric columns are dropped, since the prediction step only needs
# the numeric covariates. Each row is then turned into a point geometry
# (longitude, latitude in WGS 84).

# %%
# Set the path (override with the AGC_DATASET_PATH environment variable)
agri_path = Path(
    os.environ.get("AGC_DATASET_PATH", "~/Downloads/AGC_Dataset_v_3_0_0.csv")
).expanduser()

# Load the file
agri_grid = pd.read_csv(agri_path, na_values=[
                            "      NaN", "        NA", "", "NA", "null", "-", '       NA'], low_memory=False)
agri_grid['time'] = pd.to_datetime(agri_grid['Time'], format="%Y-%m-%d")

# Remove columns with object type (non-numeric) to avoid issues during prediction
cols_to_remove = agri_grid.select_dtypes(include=["object"]).columns
agri_grid = agri_grid.drop(columns=cols_to_remove)

# Create Point(lat,lon) for each observation
ct = np.array([agri_grid.Longitude.to_numpy(), agri_grid.Latitude.to_numpy()]).T
agri_grid["geometry"] = [Point(p[0], p[1]) for p in ct]  # (x,y) = (lat,lon)

# Create the geopandas dataset
agri_grid = geodf.GeoDataFrame(agri_grid, crs=4326)

# import it from parquet file in the replication material 
# agri_grid = geodf.read_parquet("data/agri_grid.parquet")

# %% [markdown]
# ### Station data (for estimation)
#
# The station-level Agrimonia dataset is bundled with geossm and is loaded
# with {func}`geossm.datasets.load_dataset`, together with the boundary of
# Lombardy. Both are projected to UTM zone 32N (EPSG:32632), so distances,
# and therefore the mesh and the covariance range, are in metres.

# %%
# Import agrimonia dataset and its shape file
agri_points, shape = df.load_dataset("agrimonia")

# project to meters (EPSG:32632) for distance-based operations
agri_points = agri_points.to_crs(epsg=32632)
shape = shape.to_crs(epsg=32632)

# %% [markdown]
# ### Derived covariates and filtering
#
# A few categorical covariates are derived from the raw variables: the
# season (from the date), a two-level `rain` indicator (from the
# total precipitation code `WE_tot_precipitation`) and a coarse land-use
# class. The `urban` class is only used on the prediction grid.
#
# Stations above the 96th percentile of altitude (mountain stations,
# whose behaviour differs from the plain) are removed. The same altitude
# threshold `thr` is applied to the prediction grid later on.

# %% Add derived covariates and filter the stations
def get_season(date):
    month = date.month
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"

def urban(land_use):
    if land_use in [112, 141, 111, 121, 131]:
        return 'Urban'
    if land_use in [211, 242, 243, 231]:
        return 'Agriculture'
    if land_use in [311, 333]:
        return 'Forest'

def rain(precipitation):
    if precipitation > 1e-3:
        return 'Rain'
    else:
        return 'No Rain'

def mask_altitude(altitude, threshold):
    return altitude <= threshold

agri_points["season"] = agri_points["time"].apply(get_season)
agri_points["rain"] = agri_points["WE_tot_precipitation"].apply(rain)

thr = agri_points['Altitude'].quantile(0.96)
agri_points["mask_altitude"] = agri_points["Altitude"].apply(lambda x: mask_altitude(x, thr))

# drop stations with altitude above thr
agri_points = agri_points[agri_points["mask_altitude"]].copy()

# %% [markdown]
# The analysis is restricted to the two years 2019–2020. Concentrations
# of at most 1 µg/m³ are set to missing: these are below the detection
# limit and would become large negative outliers after the log transform.

# %%  Cut the dataset from 2019 to 2020
tmin = np.datetime64("2019-01-01")
tmax = np.datetime64("2020-12-31")
agri_points = agri_points[(agri_points["time"] >= tmin) & (agri_points["time"] <= tmax)].copy()

# Avoid problems with the log transformation: set values <= 1 µg/m³ to NaN
index = agri_points[agri_points["AQ_pm10"] <= 1].index
agri_points.loc[index, "AQ_pm10"] = np.nan

index_pm2_5 = agri_points[agri_points["AQ_pm25"] <= 1].index
agri_points.loc[index_pm2_5, "AQ_pm25"] = np.nan


# %% [markdown]
# The spatial domain of the model is the convex hull of the stations,
# enlarged by a 1 km buffer.

# %%
from shapely.ops import unary_union
domain = unary_union(agri_points["geometry"]).convex_hull.buffer(1e3)


# %% [markdown]
# ## Model
#
# Both pollutants are modelled on the log scale and share the same set of
# covariates: altitude, season, rain, and standardized meteorological
# (temperature, wind speed, boundary-layer height, relative humidity,
# precipitation type), land (leaf-area index of high vegetation) and
# emission (NH₃, NOₓ)
# variables. `standardize(...)` is applied inside the formula, so the
# same scaling is reused when the model predicts on new data.
#
# Passing two formulas creates a bivariate model, with two latent spatial
# fields. The model runs on the GPU in single precision
# (`float32`).

# %%
import jax.numpy as jnp

rhs = """1 + Altitude + season + rain + standardize(WE_temp_2m) + standardize(WE_wind_speed_10m_max) +
standardize(WE_blh_layer_max) + standardize(WE_rh_mean) + standardize(LA_hvi) +
standardize(EM_nh3_sum) + standardize(EM_nox_sum) + standardize(WE_tot_precipitation)"""

formulas = ["np.log(AQ_pm10) ~ " + rhs, "np.log(AQ_pm25) ~ " + rhs]

model = lrssm(
    agri_points, formulas,
    verbose=True, domain=[domain, domain], dtype=jnp.float32, backend="gpu")

print(model)

# %% [markdown]
# ### Meshes and covariance functions
#
# Each pollutant gets its own mesh, built by
# {func}`~geossm.covmodel.buildMesh2d` from the stations that observe it.
# `lowrank=0.75` sets the number of mesh vertices to 75 % of the number of
# stations, which is the dimension of the low-rank latent state. On each
# mesh an SPDE approximation of the Matérn covariance
# ({class}`~geossm.covmodel.SPDEApproxCov`) is set up.

# %% Build meshes and covariance functions
from geossm.covmodel import buildMesh2d

names = ["AQ_pm10", "AQ_pm25"]
cov_funs = {(name): None for name in names}

for pt, n in zip(model.points, names):
    points = pt
    mesh_io, poly = buildMesh2d(points, lowrank=0.75, gradation=1.5,
        domain = domain, offset=1e4, anchor_spacing=1.1, eps=0.05)

    # build the latent covariance function on the mesh, then attach it to the model
    cov_fun = SPDEApproxCov(latlon=False).setup(mesh_io, domain=[domain])
    cov_funs[n] = cov_fun

# %% [markdown]
# The prediction area is the set of grid pixels whose altitude is at or
# below the same threshold `thr` used for the stations. It is drawn on top
# of the meshes as the union of the (0.1° × 0.1°) grid cells, so the
# excluded Alpine valleys stay visible as holes/gaps.

# %% Prediction area: union of the grid cells below the altitude threshold
from shapely.geometry import box

# one row per pixel (the grid is repeated for every day)
grid_px = agri_grid.drop_duplicates(subset=["Longitude", "Latitude"])

# regular grid step (degrees) and integer cell indices, so that adjacent
# cells share exactly the same edges and merge without slivers
lon0, lat0 = grid_px["Longitude"].min(), grid_px["Latitude"].min()
dlon_g = np.median(np.diff(np.unique(grid_px["Longitude"].round(6))))
dlat_g = np.median(np.diff(np.unique(grid_px["Latitude"].round(6))))

grid_px = grid_px[grid_px["Altitude"].apply(lambda x: mask_altitude(x, thr))]
i_lon = np.rint((grid_px["Longitude"].to_numpy() - lon0) / dlon_g)
i_lat = np.rint((grid_px["Latitude"].to_numpy() - lat0) / dlat_g)

cells = [
    box(lon0 + (i - 0.5) * dlon_g, lat0 + (j - 0.5) * dlat_g,
        lon0 + (i + 0.5) * dlon_g, lat0 + (j + 0.5) * dlat_g)
    for i, j in zip(i_lon, i_lat)
]
# densify the edges before projecting, so they follow the lon/lat lines in UTM
pred_area = geodf.GeoSeries([unary_union(cells)], crs=4326).segmentize(dlon_g / 10).to_crs(epsg=32632)

pred_area = pred_area.intersection(shape.buffer(27000).union_all()).intersection(domain)
# %% plot the meshes with the prediction area (use the fem_solver utilities)
from matplotlib.patches import Patch

fig, ax = plt.subplots(1, 2, figsize=(16, 8))
titles = {"AQ_pm10": "Mesh for $PM_{10}$", "AQ_pm25": "Mesh for $PM_{2.5}$"}

for k, n in enumerate(names):
    cov_funs[n].fem_solver.plot_mesh(ax=ax[k])
    pred_area.plot(ax=ax[k], facecolor="tab:blue", edgecolor="tab:blue",
                   alpha=0.25, linewidth=1, zorder=1)
    ax[k].plot(model.points[k][:, 0], model.points[k][:, 1], "ro", label="Observation Points")
    shape.boundary.plot(ax=ax[k], color="black", linewidth=1)
    ax[k].set_title(titles[n])
    ax[k].set_aspect("equal")
    ax[k].grid(True, linestyle="--", alpha=0.8)

    # rebuild the legend: plot_mesh's legend misses the extra layers
    handles, labels = ax[k].get_legend_handles_labels()
    handles += [Patch(facecolor="tab:blue", edgecolor="tab:blue", alpha=0.25)]
    labels += [f"Prediction area (altitude ≤ {thr:.0f} m)"]
    ax[k].legend(handles, labels, loc="upper left", fontsize=9)

# %% [markdown]
# ## Estimation
#
# The covariance functions are attached with `model.setup(...)`, and the
# parameters are estimated by the EM algorithm. {class}`~geossm.stmodel.FitOptions`
# caps the run at 100 iterations and stops earlier once the change of the
# log-likelihood per observed value, $|\ell_k - \ell_{k-1}| / n_{obs}$,
# falls below $10^{-4}$.

# %% fit the model
from geossm.stmodel import FitOptions

# Setup the model with the covariance functions for each observed variable
model = model.setup(cov_fun=[cov_funs["AQ_pm10"], cov_funs["AQ_pm25"]])

# Set the options for the fitting procedure
opt = FitOptions(max_iter=100, tol_relat=1e-4)
results = model.fit(options=opt)
print(results)


# %% [markdown]
# ### Standard errors
#
# EM returns point estimates only. `compute_cov_params()` computes the
# covariance matrix of the estimates from the Hessian of the
# log-likelihood, which adds standard errors, *p*-values and confidence
# intervals to the summary. This step is optional and is the most
# expensive one in this notebook. `to_latex()` exports the same table for
# a paper.

# %%
# Optional since it requires the computation of the hessian
results.compute_cov_params()
print(results)  # results.summary()

# %% [markdown]
# ## Prediction on the grid
#
# The grid is prepared in the same way as the station data: the same
# projection, the same derived covariates and the same altitude mask.

# %%
# project to meters (EPSG:32632) for distance-based operations
agri_grid = agri_grid.to_crs(epsg=32632)
agri_grid['rain'] = agri_grid['WE_tot_precipitation'].apply(rain)
agri_grid['urban'] = agri_grid['LA_land_use'].apply(urban)
agri_grid['season'] = agri_grid['time'].apply(get_season)
agri_grid['mask_altitude'] = agri_grid['Altitude'].apply(lambda x: mask_altitude(x, thr))  # apply the altitude mask
agri_grid = agri_grid[agri_grid['mask_altitude']].copy()

# %% [markdown]
# `get_prediction` predicts at every grid cell and time step.
# `back_transform` then maps the predictions from the log scale back to
# µg/m³ by applying the inverse transform ($\exp$) to each pollutant.

# %%
import jax.numpy as jnp

# Compute the prediction at the agri_grid points (pixel level)
prediction = results.get_prediction(agri_grid, verbose=True)

# Back-transform the predicted values to the original scale (since we used log transformation)
prediction = prediction.back_transform(g_invs=[jnp.exp, jnp.exp])

# Back-transform the predicted values to the original scale (since we used log transformation)
results = results.back_transform(g_invs=[jnp.exp, jnp.exp])
print(prediction)

# Compute the RMSE in original units
rmse = [jnp.sqrt(jnp.nanmean(r**2))for r in results.residuals_back_list]
print(f'{names[0]} RMSE: {rmse[0]:.2f} µg/m³, {names[1]} RMSE: {rmse[1]:.2f} µg/m³')

# %% [markdown]
# ### Monthly PM10 maps
#
# The back-transformed $PM_{10}$ predictions are averaged by month over
# the first 365 days of the prediction period (2019) and drawn as a
# raster. Cells outside the model support, cells outside Lombardy, and
# the 0.1 % largest predictions (which are inflated by the exponential
# back-transform) are left blank.

# %%
from matplotlib.colors import Normalize
from pyproj import Transformer

# time length
T = len(prediction.timestamps[0])

# number of points
n0 = len(prediction.points[0])

# Get the mask of the points that are inside the domain for each time step
mask = np.tile(prediction.in_support[:n0], T)

# Apply the mask to the predicted values and reshape to (n_points, n_time_steps)
y_pred = prediction.y_pred_back_list[0].flatten(order='F')
y_pred[~mask] = np.nan
y_pred = y_pred.reshape(prediction.y_pred_list[0].shape, order='F')

# remove exp artefacts by replacing values above the 99.9th percentile with NaN
index = np.where(y_pred > np.nanquantile(y_pred, 0.999))
y_pred[index] = np.nan

month_ranges = [
    (0, 31, "January"),
    (31, 59, "February"),
    (59, 90, "March"),
    (90, 120, "April"),
    (120, 151, "May"),
    (151, 181, "June"),
    (181, 212, "July"),
    (212, 243, "August"),
    (243, 273, "September"),
    (273, 304, "October"),
    (304, 334, "November"),
    (334, 365, "December"),
]

# Calculate monthly averages
monthly_avg = []
month_names = []
for start, end, name in month_ranges:
    avg = np.nanmean(y_pred[:, start:end], axis=1)
    monthly_avg.append(avg)
    month_names.append(name)
# Plot
fig, axs = plt.subplots(3, 4, figsize=(14, 10))

# Create normalization for consistent coloring
vmin = np.nanmin([np.nanmin(m) for m in monthly_avg])
vmax = np.nanmax([np.nanquantile(m, 0.995) for m in monthly_avg])
norm = Normalize(vmin=vmin, vmax=vmax)


pred_crs = prediction.crs if prediction.crs is not None else agri_grid.crs
pts = np.asarray(prediction.points[0])
to_ll = Transformer.from_crs(pred_crs, 4326, always_xy=True)
to_xy = Transformer.from_crs(4326, pred_crs, always_xy=True)

lon, lat = to_ll.transform(pts[:, 0], pts[:, 1])
lon, lat = np.round(lon, 6), np.round(lat, 6)  # remove round-trip noise


def _regular_axis(c):
    """Regular axis (centres) covering c, step = median spacing of unique values."""
    u = np.unique(c)
    step = np.median(np.diff(u))
    n = int(np.rint((u[-1] - u[0]) / step)) + 1
    return u[0] + step * np.arange(n), step


lon_c, dlon = _regular_axis(lon)
lat_c, dlat = _regular_axis(lat)
col_idx = np.rint((lon - lon_c[0]) / dlon).astype(int)
row_idx = np.rint((lat - lat_c[0]) / dlat).astype(int)

# Cell corners in lon/lat, then projected to the plotting CRS
lon_e = np.append(lon_c - dlon / 2, lon_c[-1] + dlon / 2)
lat_e = np.append(lat_c - dlat / 2, lat_c[-1] + dlat / 2)
X_e, Y_e = to_xy.transform(*np.meshgrid(lon_e, lat_e))

# Mask of the pixels whose centre lies outside the domain. The test must be done
# in the same CRS as the shape: project the cell centres (lon/lat) to pred_crs.
import shapely

X_c, Y_c = to_xy.transform(*np.meshgrid(lon_c, lat_c))
domain_geom = shape.buffer(27000).to_crs(pred_crs).geometry.union_all()
outside = ~shapely.contains_xy(domain_geom, X_c, Y_c)  # shape (n_lat, n_lon)

# Plot with white background for NaN values
cmap = plt.cm.YlOrBr.copy()
cmap.set_bad(color='white')

for i, (avg_data, month_name) in enumerate(zip(monthly_avg, month_names)):
    ax = axs[i // 4, i % 4]

    # Fill the (lat, lon) raster
    Z = np.full((lat_c.size, lon_c.size), np.nan)
    Z[row_idx, col_idx] = avg_data

    Z[outside] = np.nan  # mask pixels outside the domain

    im = ax.pcolormesh(
        X_e, Y_e, np.ma.masked_invalid(Z),
        cmap=cmap,
        norm=norm,
        shading="flat",
    )
    shape.boundary.plot(ax=ax, color="black", linewidth=1)
    ax.set_aspect("equal")

    # Style
    ax.set_title(month_name, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.6)

# Add shared colorbar
fig.subplots_adjust(right=0.88)
cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
fig.colorbar(im, cax=cbar_ax, label="PM10 (µg/m³)")

plt.tight_layout(rect=[0, 0, 0.88, 1])
