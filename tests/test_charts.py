import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_resolution_hist, chart_corr_heatmap


def tickets():
    return pd.read_csv("data/clean/tickets.csv")


def features():
    return pd.read_csv("outputs/subscriber_features.csv")


def has_digit(text):
    return any(ch.isdigit() for ch in text)


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(tickets())
    assert has_digit(fig.axes[0].get_title())
    plt.close(fig)


def test_city_bar_y_axis_starts_at_zero():
    fig = chart_city_bar(tickets())
    assert fig.axes[0].get_ylim()[0] == 0
    plt.close(fig)


def test_city_bar_has_no_legend():
    fig = chart_city_bar(tickets())
    assert fig.axes[0].get_legend() is None
    plt.close(fig)


def test_hist_title_has_a_digit():
    fig = chart_resolution_hist(tickets())
    assert has_digit(fig.axes[0].get_title())
    plt.close(fig)


def test_hist_has_more_than_five_bars():
    fig = chart_resolution_hist(tickets())
    assert len(fig.axes[0].patches) > 5
    plt.close(fig)


def test_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(features())
    assert has_digit(fig.axes[0].get_title())
    plt.close(fig)