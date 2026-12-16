#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: jacopo
"""

# %% [Imports]

import matplotlib.pyplot as plt
import numpy as np
import shapely

from geossm.covmodel.covmodels import FEMSolver
from geossm.covmodel.utils import buildMesh2d

# %% Create a set of observed locations with an inhomogeneous density:
# a dense cluster around (0.3, 0.3) plus a sparse background over [0, 1]^2

np.random.seed(0)

n_cluster = 250
n_background = 60

domain = shapely.geometry.box(0, 0, 1, 1)

pts_cluster = np.random.normal(loc=[0.3, 0.3], scale=0.06, size=(n_cluster, 2))
pts_background = np.random.uniform(0, 1, size=(n_background, 2))

points = np.clip(np.vstack([pts_cluster, pts_background]), 0, 1)

# %% Build a "full" mesh (one vertex density everywhere, like inla.mesh.2d
# without any thinning)

mesh_full, boundary_full = buildMesh2d(points, offset=0.2, 
    lowrank=1.0, anchor_spacing=0.3, gradation=1)
print(f"full mesh: {len(mesh_full.points)} vertices")


mesh_lr, _ = buildMesh2d(points, offset=0.2, 
    lowrank=0.3, anchor_spacing=0.3, gradation=1)
print(f"low-rank mesh: {len(mesh_lr.points)} vertices")

# Wrap the meshes in a FEMSolver
fem_full = FEMSolver(mesh_full, domain=domain)
fem_lr = FEMSolver(mesh_lr, domain=domain)


# %% Plot: observed points, full mesh and low-rank mesh

xb, yb = boundary_full.exterior.xy
xd, yd = domain.exterior.xy

fig, axs = plt.subplots(1, 3, figsize=(18, 6.5), sharex=True, sharey=True)

# Observed points, with the domain and the mesh boundary as reference
axs[0].plot(points[:, 0], points[:, 1], "x", color="tab:blue", markersize=3, label="Observed points")
axs[0].plot(xb, yb, "--r", alpha=0.5, label="Buffer boundary (offset=0.1)")
axs[0].plot(xd, yd, "-", color="orange", label="Domain")
axs[0].set_title(f"Observed points (n={len(points)})")
axs[0].set_xlabel("X-coordinate")
axs[0].set_ylabel("Y-coordinate")
axs[0].legend(loc="upper right")
axs[0].grid(True, linestyle=":", alpha=0.6)

for ax, fem, name in [
    (axs[1], fem_full, "Full mesh, lowrank=1.0"),
    (axs[2], fem_lr, "Low-rank mesh, lowrank=0.3"),
]:
    n_inner = int(np.sum(fem.inner))
    n_outer = int(np.sum(~fem.inner))
    fem.plot_mesh(
        ax=ax,
        title=f"{name}\n{n_inner} inner + {n_outer} outer vertices",
        alpha_vertex=0.8,
    )
    ax.legend(loc="upper right", fontsize="small")

for ax in axs:
    ax.set_aspect("equal")

plt.tight_layout()
plt.show()
plt.close()

# save it in png format
fig.savefig("example_mesh_lowrank.png", dpi=150)
