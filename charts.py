import matplotlib
matplotlib.use("Agg")                      # no window, no files
import matplotlib.pyplot as plt
import pandas as pd

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    closed = _closed(tickets)
    means = closed[closed["city"].isin(METROS)].groupby("city")["resolution_hours"].mean()
    means = means.reindex(METROS)
    slowest = means.idxmax()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(means.index, means.values)
    ax.set_ylim(0, means.max() * 1.15)     # y-axis starts at exactly 0
    ax.set_ylabel("Mean resolution hours")
    ax.set_title("%s is slowest at %.1f mean hours" % (slowest, means.max()))
    return fig


def chart_resolution_hist(tickets):
    x = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(x, bins=30)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")
    ax.set_title("Median %.1f hours, with a long tail up to %.0f" % (x.median(), x.max()))
    return fig


def chart_corr_heatmap(features):
    corr = features.select_dtypes("number").corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)
    fig.colorbar(image, ax=ax)
    ax.set_title("Correlation of %d numeric features" % len(corr))
    fig.tight_layout()
    return fig