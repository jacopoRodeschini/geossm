#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: jacopo
"""

# %% imports
import os

# set environment variables for JAX
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/.cache/jax"))

import gc
import threading

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import psutil
import jax

from geossm.ssm import StateSpaceModel as ssm




# %% Utils 
def _memory_baseline(device):
    """Snapshot current host RSS and device bytes-in-use.

    Meant to be taken right after a `gc.collect()` following the previous
    config's cleanup, so it reflects a clean floor rather than memory still
    resident from whatever ran before it.
    """
    rss = psutil.Process().memory_info().rss
    gpu = 0
    if device is not None:
        stats = device.memory_stats()
        if stats is not None:
            gpu = stats["bytes_in_use"]
    return rss, gpu


class _PeakSampler:
    """Background sampler capturing the peak host RSS and GPU memory reached
    while its `with` block runs, expressed as a delta above a baseline.

    JAX's own `device.memory_stats()['peak_bytes_in_use']` is cumulative over
    the process lifetime (there is no public per-call reset), so it cannot
    isolate the peak of a single benchmarked call once earlier, larger
    configurations have already run. Polling `bytes_in_use` at a short
    interval and keeping the running max sidesteps that, and subtracting a
    pre-run baseline (see `_memory_baseline`) isolates this call's own
    marginal cost from whatever the allocator is already holding.
    """

    def __init__(self, device=None, interval=0.005, baseline_rss=0, baseline_gpu=0):
        self._process = psutil.Process()
        self._device = device
        self._interval = interval
        self._stop = threading.Event()
        self._baseline_rss = baseline_rss
        self._baseline_gpu = baseline_gpu
        self._peak_rss = baseline_rss
        self._peak_gpu = baseline_gpu
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        rss = self._process.memory_info().rss
        self._peak_rss = max(self._peak_rss, rss)
        if self._device is not None:
            stats = self._device.memory_stats()
            if stats is not None:
                self._peak_gpu = max(self._peak_gpu, stats["bytes_in_use"])

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self._interval)

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()

    @property
    def peak_rss_delta_mb(self):
        return max(self._peak_rss - self._baseline_rss, 0) / (1024**2)

    @property
    def peak_gpu_delta_mb(self):
        if self._device is None:
            return np.nan
        return max(self._peak_gpu - self._baseline_gpu, 0) / (1024**2)



def _run_safely(model, y_t, label):
    """
    Run model.smoother(), skipping the current sweep point instead of crashing
    when the config doesn't fit in memory.

    Only helps for a GPU RESOURCE_EXHAUSTED: XLA raises that as a normal
    Python exception, so it can be caught and the process survives. A CPU
    (host RAM) OOM is a different beast - the Linux OOM-killer sends SIGKILL
    from outside the process, which nothing in Python can catch, so a config
    that's too large for the CPU backend still takes the whole run down.

    jax.clear_caches() is called after a hit to reduce (not guarantee) the
    chance that a fragmented/dirty allocator state causes a smaller, later
    config to spuriously fail too. If OOMs keep bleeding into later configs
    despite this, the robust fix is to isolate each config in its own
    subprocess so a blown-out run can't poison the ones after it.
    """
    try:
        return model.smoother(y_t)
    except jax.errors.JaxRuntimeError as e:
        if "RESOURCE_EXHAUSTED" in str(e):
            print(f"[SKIP] {label}: out of memory, skipping this configuration.")
            jax.clear_caches()
            return None
        raise


# %% Compare filterin using CPU and GPU backend

# Only benchmark backends that are actually available on this machine.
# jax.devices("gpu") raises a RuntimeError (rather than returning an empty
# list) when no GPU platform is registered, so this must be caught.

if __name__ == "__main__":

    try:
        has_gpu = bool(jax.devices("gpu"))
    except RuntimeError:
        has_gpu = False

    backends = ["cpu", "gpu"] if has_gpu else ["cpu"]
    if not has_gpu:
        print("No GPU device found: skipping the GPU backend in the timing comparison.")

    # number of Monte Carlo repetitions per configuration, used to average out
    # timing noise (JIT/dispatch overhead, OS scheduling, etc.)
    n_mc = 10
    rng = np.random.default_rng(42)


    def make_matrices(p, q, b, T, rng):
        """Build a random set of SSM matrices for a given (p, q, b, T)."""
        F = 0.85 * np.eye(q)
        H = np.hstack((np.ones((p, 1)), rng.binomial(1, 0.5, size=(p, q - 1))))
        R = 0.2 * np.eye(p)
        Q = 0.5 * np.eye(q)
        Xbeta = rng.normal(0, 1, size=(p, b, T))
        beta = np.ones(b)
        return F, H, R, Q, Xbeta, beta


    def time_model(model, n_mc, baseline_rss, baseline_gpu, seed0=1234):
        """Run `n_mc` simulations and return the (mean, std, raw) computation
        times, plus the peak host RSS and GPU memory (MB) observed across
        the whole batch of repetitions, each expressed as a delta above the
        supplied pre-run baseline."""
        y_sim, _, _, _ = model.sim(seed=seed0, stats=False)

        def run_model(y_sim):
            mdl = _run_safely(model, y_sim, label=f"p={model.p}, q={model.q}, b={model.b}, T={model.T}, backend={model.backend}")
            if mdl is None:
                return np.nan, np.nan, np.nan

            return mdl.time_filter, mdl.time_smoother, mdl.time_expectation

        with _PeakSampler(
            device=model.backend, baseline_rss=baseline_rss, baseline_gpu=baseline_gpu
        ) as sampler:
            times = np.array(
                [run_model(y_sim) for i in range(n_mc)]
            )

        return np.nanmean(times, axis=0), np.nanstd(times, axis=0), times, sampler.peak_rss_delta_mb, sampler.peak_gpu_delta_mb


    # Baseline dimensions, held fixed while sweeping one dimension at a time
    p_base, q_base, b_base, T_base = 500, 250, 3, 1000

    sweeps = {
        "T": {"values": [100, 200, 500, 1000, 2000, 5000, 10000], "fixed": {"p": p_base, "q": q_base, "b": b_base}},
        "p": {"values": [50, 100, 200, 500, 1000, 2000], "fixed": {"q": q_base, "b": b_base, "T": T_base}},
        "q": {"values": [50, 100, 200, 500, 1000], "fixed": {"p": p_base, "b": b_base, "T": T_base}},
    }


    records = []
    for sweep_name, cfg in sweeps.items():
        for value in cfg["values"]:
            dims = dict(cfg["fixed"])
            dims[sweep_name] = value

            # Same data/matrices for every backend -> a fair apples-to-apples comparison
            F, H, R, Q, Xbeta, beta = make_matrices(dims["p"], dims["q"], dims["b"], dims["T"], rng)

            for backend in backends:
                device = jax.devices(backend)[0]

                # Release the previous config's model/buffers before taking
                # this config's baseline, so the peak-vs-baseline delta below
                # isolates this run's own cost instead of carrying over
                # memory still resident from the last config.
                gc.collect()
                baseline_rss, baseline_gpu = _memory_baseline(device)

                model = ssm(H, R, F, Q, Xbeta=Xbeta, beta=beta, backend=backend)
                tmean, tstd, times, peak_rss_mb, peak_gpu_mb = time_model(
                    model, n_mc, baseline_rss=baseline_rss, baseline_gpu=baseline_gpu
                )
                del model

                records.append(
                    {
                        "sweep": sweep_name,
                        "value": value,
                        "backend": backend,
                        "p": dims["p"],
                        "q": dims["q"],
                        "b": dims["b"],
                        "T": dims["T"],
                        "tsim_mean": tmean,
                        "tsim_std": tstd,
                        "tsim_median": np.nanmedian(times.sum(axis=1)),
                        "peak_rss_delta_mb": peak_rss_mb,
                        "peak_gpu_delta_mb": peak_gpu_mb,
                    }
                )
                # tmean/tstd are 3-element arrays (filter, smoother, expectation);
                # report the total across the three for a single-line summary.
                print(
                    f"[sweep={sweep_name:<1s}], backend={backend:>3s},(n_mc={n_mc}) "
                    f"{sweep_name}={value:<5d} tsim_mean(s)={tmean} tsim_std(s)={tstd} "
                    f"peak_rss_delta(MB)={peak_rss_mb:.1f} peak_gpu_delta(MB)={peak_gpu_mb:.1f} "
                   )

            # Checkpoint after every value (i.e. after all backends for it have
            # run), so a crash on a later config (external GPU contention, OS
            # OOM-killer on the CPU backend, ...) doesn't lose everything done
            # so far in this run.
            pd.DataFrame.from_records(records).to_pickle("timing_filter.pkl")

    timing_df = pd.DataFrame.from_records(records)

# %% Plot runtime vs T, p and q for each backend
# try:
#     has_gpu = bool(jax.devices("gpu"))
# except RuntimeError:
#     has_gpu = False

# # Baseline dimensions, held fixed while sweeping one dimension at a time
# p_base, q_base, b_base, T_base = 500, 250, 3, 1000

# sweeps = {
#     "T": {"values": [100, 200, 500, 1000, 2000, 5000, 10000], "fixed": {"p": p_base, "q": q_base, "b": b_base}},
#     "p": {"values": [50, 100, 200, 500, 1000, 2000], "fixed": {"q": q_base, "b": b_base, "T": T_base}},
#     "q": {"values": [50, 100, 200, 500, 1000], "fixed": {"p": p_base, "b": b_base, "T": T_base}},
# }

# backends = ["cpu", "gpu"] if has_gpu else ["cpu"]
    
# n_mc = 10

# timing_df = pd.read_pickle("timing_filter.pkl")
# fig, axes = plt.subplots(1, 3, figsize=(18, 5))
# for ax, sweep_name in zip(axes, ["T", "p", "q"]):
#     sub = timing_df[timing_df["sweep"] == sweep_name]

#     for backend in backends:
#         s = sub[sub["backend"] == backend].sort_values("value")
#         ax.errorbar(
#             s["value"],
#             s["tsim_median"],
#             # yerr=s["tsim_std"],
#             marker="o",
#             capsize=3,
#             label=backend.upper(),
#         )
#     ax.set_xlabel(sweep_name)
#     ax.set_ylabel("Runtime (s)")
#     ax.set_title(f"Runtime vs {sweep_name}")
#     ax.set_yscale("log")
#     ax.grid(True, alpha=0.3)
#     ax.legend()

# fig.suptitle(f"CPU vs GPU .smoother() runtime; median over {n_mc} MC repetitions")
# fig.tight_layout()
# plt.show()

# fig.savefig("timing_comparison.pdf", dpi=300)
