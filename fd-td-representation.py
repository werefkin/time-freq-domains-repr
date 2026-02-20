# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 15:28:39 2026

@author: r.zor
"""

import numpy as np
import matplotlib.pyplot as plt

# classic/LaTeX
plt.style.use("classic")
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
})


# spectral axis
k_min, k_max = -5.0, 5.0
k = np.linspace(k_min, k_max, 2001)

# gaussian
sigma_k = 1.6
S = np.exp(-0.5 * ((k - 0.0) / sigma_k) ** 2)
S /= S.max()

# components
M = 20
z_cm = np.linspace(0.1, 1.0, M)

# amplitudes
A0 = 0.3
mu = (M - 1) / 2
sigma = M / 5
idx = np.arange(M)
amps = A0 * np.exp(-0.5 * ((idx - mu) / sigma) ** 2)

# phases
phis = np.linspace(0.2, 2.2, M)

# dc
DC = 1.10

# interferogram
inte = (np.sum([a * np.cos(4 * np.pi * z * k + p) for a, z, p in zip(amps, z_cm, phis)], axis=0))
I_disp = inte / inte.max()

# fringes
components = np.array([(a * np.cos(4 * np.pi * z * k + p)) for a, z, p in zip(amps, z_cm, phis)])
components_disp = components / (np.max(np.abs(components)) + 1e-12) / 2 + 0.5

# Palette
color_main = "#1A365D"                 # Deep Midnight Navy for the main signal
color_comp = (0.76, 0.48, 0.22, 0.45)  # Translucent Copper for the components
color_stem = "#C37A3E"                 # Solid Copper/Bronze for the stems
color_axes = "#4A4A4A"                 # Charcoal (softer and more elegant than pure black)

# plot
fig = plt.figure(figsize=(9.2, 4.2), dpi=160)
ax = fig.add_subplot(111, projection="3d")

try:
    ax.set_box_aspect((1.2, 1.0, 0.7))
except Exception:
    pass

ax.set_axis_off()
ax.view_init(elev=36, azim=-36)

# interferogram
ax.plot(k, np.zeros_like(k), I_disp, color=color_main, lw=2.2)
ax.plot([k_min, k_max], [0, 0], [0, 0], color=color_axes, lw=1.2)

# components
for y_depth, comp in zip(z_cm, components_disp):
    ax.plot(k, np.full_like(k, y_depth), comp, color=color_comp, lw=2.2)

# stems
k_stem = k_max + 1.6
stem_heights = amps / amps.max()
for y_depth, h in zip(z_cm, stem_heights):
    ax.plot([k_stem, k_stem], [y_depth, y_depth], [0.0, h], color=color_stem, lw=4.0, solid_capstyle="butt")

# axes
z_axis = -0.10
ax.plot([k_min, k_max], [0, 0], [z_axis, z_axis], color=color_axes, lw=1.6)

y_offset = -0.1   # offset text
z_offset = -0.1  # offset text
ax.text((k_min + k_max) / 2, y_offset, z_axis + z_offset, r"Spatial (cm)", zdir="x", ha="center", va="top", color=color_axes)

depth_max = 1.2
ax.plot([k_stem, k_stem], [0.0, depth_max], [z_axis, z_axis], color=color_axes, lw=1.6)
ax.text(k_stem, depth_max / 2, z_axis, r"Spectral $k$ (cm$^{-1}$)", zdir="y", ha="center", va="top", color=color_axes)

for t in np.linspace(0.0, depth_max, 6):
    ax.plot([k_stem, k_stem], [t, t], [z_axis, z_axis + 0.03], color=color_axes, lw=1.0)

ax.plot([k_stem, k_stem], [0.0, depth_max], [0, 0], color=color_axes, lw=1.0)

# limits
ax.set_xlim(k_min, k_stem + 0.8)
ax.set_ylim(0.0, depth_max)
ax.set_zlim(-0.15, 1.25)

plt.tight_layout(pad=0)
plt.savefig("fd-td.png", dpi=300, bbox_inches="tight", pad_inches=0)
plt.show()
