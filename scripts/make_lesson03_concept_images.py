#!/usr/bin/env python3
"""Concept sheets for lesson 03 (probability distributions with multiple variables).

One page per notebook that summarizes its central idea. Every number is
computed here from the same data, matrices and random seeds the notebook uses,
and asserted against the value the notebook prints or states.
Images are written to coursera/03_probability_distribution_with_multiple_variables/img/
(next to the NN_exK_*.png exercise solutions, which make_lesson03_solution_images.py draws).

Run from anywhere:  python scripts/make_lesson03_concept_images.py
"""
from functools import partial

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, SEQ,
                       new_figure, grid, frac_label, heat, bars, panel, trapezoid, density_image)
from viz_style import save as _save

LESSON = REPO / "coursera" / "03_probability_distribution_with_multiple_variables"
save = partial(_save, folder=LESSON / "img")

# ---------------------------------------------------------------- shared data
# the 10 children of notebooks 01, 04 and 05: joint PMF of age (rows) and height (columns)
AGES = [7, 8, 9, 10]
HEIGHTS = [45, 46, 47, 48, 49, 50]
CHILDREN = np.array([[0.1, 0.2, 0.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.0, 0.0, 0.3, 0.1],
                     [0.0, 0.0, 0.0, 0.0, 0.0, 0.1]])
FACES = np.arange(1, 7)
SUMS = np.arange(2, 13)

# the ten children of notebooks 06, 08 and 09 (one per age 6..15)
AGE10 = np.array([6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
HEIGHT10 = np.array([50, 52, 55, 57, 60, 62, 64, 65, 67, 68])
GRADES10 = np.array([5, 7, 8, 3, 1, 1, 6, 10, 2, 7])
NAPS10 = np.array([8, 7, 6, 5, 4, 3, 2, 1, 1, 0])

# the betting games of notebooks 07, 08 and 09: (probability, x, y) outcomes
GAMES = {
    "game 1: win together": [(1 / 2, 1, 1), (1 / 2, -1, -1)],
    "game 2: zero-sum": [(1 / 2, 1, -1), (1 / 2, -1, 1)],
    "game 3: anything goes": [(1 / 4, 1, 1), (1 / 4, 1, -1), (1 / 4, -1, 1), (1 / 4, -1, -1)],
    "game 4: unequal odds": [(1 / 2, 1, 1), (1 / 3, -1, -1), (1 / 6, 0, 0)],
}

GRID_LINE = "#c9c8c1"
DIVERGING = LinearSegmentedColormap.from_list("div_blue_orange", [BLUE, "#f3f7fc", ORANGE])


# ================================================================ helpers
def make_customers(n, rng):
    """The call-center data of notebooks 03-05 and 07-09, drawn in the notebooks' order."""
    quick = rng.random(n) < 0.5
    wait = np.where(quick, rng.normal(2.4, 1.6, n), rng.normal(7.6, 1.6, n))
    rating = np.where(quick, rng.normal(8.0, 1.7, n), rng.normal(2.6, 1.7, n))
    return np.clip(wait, 0, 10), np.clip(rating, 0, 10)


def die_sum_joint():
    """Joint PMF with rows = sum 2..12 and columns = first die 1..6."""
    joint = np.zeros((11, 6))
    for d1 in FACES:
        for d2 in FACES:
            joint[d1 + d2 - 2, d1 - 1] += 1 / 36
    return joint


def cov(x, y):
    return np.mean((x - x.mean()) * (y - y.mean()))


def corr(x, y):
    return cov(x, y) / (x.std() * y.std())


def game_arrays(outcomes):
    p = np.array([o[0] for o in outcomes])
    x = np.array([o[1] for o in outcomes], dtype=float)
    y = np.array([o[2] for o in outcomes], dtype=float)
    return p, x, y


def game_stats(outcomes):
    p, x, y = game_arrays(outcomes)
    mu_x, mu_y = np.sum(p * x), np.sum(p * y)
    var_x = np.sum(p * (x - mu_x) ** 2)
    var_y = np.sum(p * (y - mu_y) ** 2)
    c = np.sum(p * (x - mu_x) * (y - mu_y))
    return mu_x, mu_y, var_x, var_y, c


def table_axes(ax, matrix, rows, cols, cmap=SEQ, vmin=0, vmax=None):
    """A colored table with ticks on the bottom/left (for joint-plus-marginals layouts)."""
    n_rows, n_cols = matrix.shape
    ax.pcolormesh(np.arange(n_cols + 1), np.arange(n_rows + 1), matrix, cmap=cmap, vmin=vmin,
                  vmax=vmax or matrix.max(), edgecolors=SURFACE, linewidth=2)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5, cols)
    ax.set_yticks(np.arange(n_rows) + 0.5, rows)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def joint_with_marginals(fig, cell, matrix, rows, cols, row_name, col_name, title,
                         annotate=True, label_fmt=lambda v: f"{v:.1f}", bar_fmt=None):
    """Joint table in the middle, column sums on top, row sums on the right."""
    sub = cell.subgridspec(2, 2, width_ratios=[4, 1.25], height_ratios=[1.25, 4], hspace=0.06, wspace=0.05)
    ax = fig.add_subplot(sub[1, 0])
    vmax = matrix.max()
    table_axes(ax, matrix, rows, cols, vmax=vmax)
    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix[i, j]
                if v > 0:
                    ax.text(j + 0.5, i + 0.5, label_fmt(v), ha="center", va="center", fontsize=10,
                            color="white" if v / vmax > 0.55 else INK)
    ax.set_xlabel(col_name)
    ax.set_ylabel(row_name)

    col_sums, row_sums = matrix.sum(axis=0), matrix.sum(axis=1)
    top = fig.add_subplot(sub[0, 0], sharex=ax)
    top.bar(np.arange(len(cols)) + 0.5, col_sums, width=0.7, color=ORANGE, zorder=2)
    top.set_ylim(0, col_sums.max() * 1.45)
    top.tick_params(labelbottom=False, labelsize=8.5)
    top.grid(axis="y", zorder=0)
    top.set_title(title)
    right = fig.add_subplot(sub[1, 1], sharey=ax)
    right.barh(np.arange(len(rows)) + 0.5, row_sums, height=0.7, color=AQUA, zorder=2)
    right.set_xlim(0, row_sums.max() * 1.6)
    right.tick_params(labelleft=False, labelsize=8.5)
    right.grid(axis="x", zorder=0)
    if bar_fmt is not None:
        for k, v in enumerate(col_sums):
            if v > 0:
                top.text(k + 0.5, v + col_sums.max() * 0.04, bar_fmt(v), ha="center", va="bottom", fontsize=8.5)
        for k, v in enumerate(row_sums):
            if v > 0:
                right.text(v + row_sums.max() * 0.05, k + 0.5, bar_fmt(v), va="center", fontsize=8.5)
    return ax, top, right


def signed_heat(ax, matrix, rows, cols, title, fmt="{:.2f}", fontsize=11, box_diagonal=True):
    """Annotated heatmap for signed values: orange positive, blue negative, diagonal boxed."""
    matrix = np.asarray(matrix, float)
    vmax = np.abs(matrix).max()
    n_rows, n_cols = matrix.shape
    ax.pcolormesh(np.arange(n_cols + 1), np.arange(n_rows + 1), matrix, cmap=DIVERGING, vmin=-vmax, vmax=vmax,
                  edgecolors=SURFACE, linewidth=2)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5, cols)
    ax.set_yticks(np.arange(n_rows) + 0.5, rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, pad=26)
    for i in range(n_rows):
        for j in range(n_cols):
            v = matrix[i, j]
            text = fmt(v) if callable(fmt) else fmt.format(v)
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=fontsize,
                    color="white" if abs(v) / vmax > 0.55 else INK)
    if box_diagonal:
        for k in range(min(n_rows, n_cols)):
            ax.add_patch(Rectangle((k, k), 1, 1, fill=False, edgecolor=INK, linewidth=2.2, clip_on=False))


def gaussian_grid(X1, X2, mu, sigma):
    inv = np.linalg.inv(sigma)
    det = np.linalg.det(sigma)
    d1, d2 = X1 - mu[0], X2 - mu[1]
    expo = -0.5 * (inv[0, 0] * d1 ** 2 + 2 * inv[0, 1] * d1 * d2 + inv[1, 1] * d2 ** 2)
    return np.exp(expo) / (2 * np.pi * np.sqrt(det))


def multivariate_gaussian_pdf(x, mu, sigma):
    diff = x - mu
    exponent = -0.5 * diff @ np.linalg.inv(sigma) @ diff
    return np.exp(exponent) / ((2 * np.pi) ** (len(mu) / 2) * np.sqrt(np.linalg.det(sigma)))


# ================================================================ notebook 01
def sheet_01_joint_distribution():
    ages = np.array([7, 7, 7, 8, 8, 9, 9, 9, 9, 10])
    heights = np.array([45, 46, 46, 47, 47, 49, 49, 49, 50, 50])
    counts = np.zeros((4, 6))
    for a, h in zip(ages, heights):
        counts[AGES.index(a), HEIGHTS.index(h)] += 1
    joint = counts / len(ages)
    age_pmf, height_pmf = joint.sum(axis=1), joint.sum(axis=0)
    # notebook prints: the joint PMF, P(9, 49) = 0.3, P(8, 48) = 0.0, P(7, 46) = 0.2, sum 1.0
    assert np.allclose(joint, CHILDREN) and np.isclose(joint.sum(), 1.0)
    assert np.isclose(joint[2, 4], 0.3) and joint[1, 3] == 0 and np.isclose(joint[0, 1], 0.2)
    assert np.allclose(age_pmf, [0.3, 0.2, 0.4, 0.1]) and np.allclose(height_pmf, [0.1, 0.2, 0.2, 0, 0.3, 0.2])

    rng = np.random.default_rng(42)
    rolls = rng.integers(1, 7, size=(100_000, 2))
    dice = np.zeros((6, 6))
    np.add.at(dice, (rolls[:, 0] - 1, rolls[:, 1] - 1), 1)
    dice /= len(rolls)
    # notebook prints the empirical table rounded to 4 places: 0.0279 top-left, extremes 0.0291 and 0.0270
    assert round(dice[0, 0], 4) == 0.0279 and round(dice[1, 3], 4) == 0.0291
    assert round(dice.max(), 4) == 0.0291 and round(dice.min(), 4) == 0.0270

    fig = new_figure("Joint distribution: one probability for every pair of values",
                     "Ten children, two features. Each PMF alone describes one column of the data; "
                     "the joint PMF describes them together.")
    gs = grid(fig, top=0.82, wspace=0.32, hspace=0.55)

    bars(fig.add_subplot(gs[0, 0]), AGES, age_pmf, "Age alone: P(age = 9) = 0.4", "age (years)",
         ylim=0.55, label_fmt=lambda v: f"{v:.1f}", highlight=2)
    bars(fig.add_subplot(gs[0, 1]), HEIGHTS, height_pmf, "Height alone (48 kept, though empty)",
         "height (inches)", color=AQUA, ylim=0.42, label_fmt=lambda v: f"{v:.1f}", highlight=4)

    panel(fig.add_subplot(gs[0, 2]), "What the two PMFs can't answer", [
        "What is the probability that a child is",
        "9 years old AND 49 inches tall?",
        "",
        "0.4 and 0.3 alone don't tell: you must",
        "count the children with both values.",
        "",
        r"Notation:  $P_{XY}(x, y) = P(X = x,\ Y = y)$",
        "Count each (age, height) cell, divide by 10.",
    ], spacing=0.092)

    labels = [[f"{v:.1f}" for v in row] for row in joint]
    heat(fig.add_subplot(gs[1, 0]), joint, AGES, HEIGHTS, "Joint PMF: P(9, 49) = 3/10", "age x",
         "height y (inches)", labels=labels, highlight_cells=[(2, 4)])

    dice_labels = [[f"{v:.4f}"[1:] for v in row] for row in dice]
    heat(fig.add_subplot(gs[1, 1]), dice, FACES, FACES, "Two dice, 100,000 throws: flat ≈ 1/36",
         "die 1", "die 2", labels=dice_labels, vmax=0.045, fontsize=8.5)

    panel(fig.add_subplot(gs[1, 2]), "Reading the table", [
        "P(9, 49) = 3/10 = 0.3: three children there",
        "P(8, 48) = 0: an empty cell is allowed",
        "P(7, 46) = 2/10 = 0.2",
        "",
        "All cells sum to (1+2+2+3+1+1)/10 = 1:",
        "each child lands in exactly one cell.",
        "",
        "Row sums give back the age PMF, column",
        "sums the height PMF (marginals, notebook 04).",
        "Two fair dice: every cell 1/36 = 0.0278.",
    ], spacing=0.082)
    save(fig, name="01_joint_distribution.png")


# ================================================================ notebook 02
def sheet_02_independent_variables():
    flat = np.outer(np.full(6, 1 / 6), np.full(6, 1 / 6))
    band = die_sum_joint()
    pmf_sum = band.sum(axis=1)

    def mismatches(joint):
        product = np.outer(joint.sum(axis=1), joint.sum(axis=0))
        return ~np.isclose(joint, product), product

    fail_flat, _ = mismatches(flat)
    fail_band, product_band = mismatches(band)
    # notebook prints: 0 of 36 cells fail; 60 of 66 fail; P(1, 2) = 0.0278 vs 0.0046; P(1, 7) coincides
    assert fail_flat.sum() == 0 and fail_band.sum() == 60 and band.size == 66
    assert np.isclose(band[5, 2], 1 / 36) and round(product_band[0, 0], 4) == 0.0046
    assert not fail_band[5, 0] and np.allclose(pmf_sum * 36, [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1])

    rng = np.random.default_rng(42)
    d1 = rng.integers(1, 7, size=100_000)
    d2 = rng.integers(1, 7, size=100_000)
    emp_flat = np.zeros((6, 6))
    np.add.at(emp_flat, (d1 - 1, d2 - 1), 1 / 100_000)
    emp_band = np.zeros((11, 6))
    np.add.at(emp_band, (d1 + d2 - 2, d1 - 1), 1 / 100_000)
    dev_flat = np.abs(emp_flat - 1 / 36).max()
    dev_band = np.abs(emp_band - band).max()
    # notebook prints 0.0012 for both
    assert round(dev_flat, 4) == 0.0012 and round(dev_band, 4) == 0.0012

    fig = new_figure("Independent variables: the joint PMF factors",
                     r"Independent:  $P_{XY}(x, y) = P_X(x)\,P_Y(y)$ in every cell.  "
                     "One failing cell proves dependence.")
    gs = grid(fig, top=0.80, wspace=0.32, hspace=0.42, bottom=0.07)

    cell = [["1/36"] * 6 for _ in range(6)]
    heat(fig.add_subplot(gs[0, 0]), flat, FACES, FACES, "X = die 1, Y = die 2: flat", "X (die 1)",
         "Y (die 2)", labels=cell, vmax=1 / 36 * 1.4, fontsize=9.5)

    ax = fig.add_subplot(gs[:, 1])
    band_labels = [["1/36" if v > 0 else "0" for v in row] for row in band]
    heat(ax, band, SUMS, FACES, "X = die 1, Y = sum: a diagonal band", "Y (sum)", "X (die 1)",
         labels=band_labels, vmax=1 / 36 * 1.4, fontsize=9.5)
    for i in range(11):
        for j in range(6):
            if fail_band[i, j]:
                ax.add_patch(Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, fill=False, edgecolor=ORANGE,
                                       linewidth=2))
    ax.text(3, 11.55, "orange outline: cell ≠ P(X)·P(Y)   (60 of 66 cells)", ha="center", va="top",
            fontsize=10, color=ORANGE, weight="bold")

    panel(fig.add_subplot(gs[0, 2]), "Product rule vs. the band", [
        "Two dice: P(2, 5) = (1/6)·(1/6) = 1/36,",
        "and the same in all 36 cells.",
        "",
        "Die and sum: P(X = 1, Y = 2) = 1/36,",
        "but P(X = 1)·P(Y = 2) = 1/216 ≈ 0.0046.",
        "P(X = 1, Y = 1) = 0: a structural zero.",
        "",
        "P(X = 1, Y = 7) = 1/36 = (1/6)·(6/36):",
        "a coincidence. Matches prove nothing;",
        "independence needs every cell.",
    ], spacing=0.082)

    bars(fig.add_subplot(gs[1, 0]), SUMS, pmf_sum, "Row sums: the sum's triangle", "sum of two dice",
         ylim=0.22, label_fmt=lambda v: f"{round(v * 36)}", highlight=5)
    fig.axes[-1].set_ylabel("probability (labels: out of 36)")

    panel(fig.add_subplot(gs[1, 2]), "Takeaways", [
        "Independent: knowing X tells nothing",
        "about Y, so the table is a flat carpet.",
        "",
        "Dependent: the sum must lie in X+1..X+6,",
        "so most cells are empty.",
        "",
        "100,000 simulated throws reproduce both",
        f"tables to within {dev_flat:.4f} per cell.",
    ], spacing=0.09)
    save(fig, name="02_independent_variables.png")


# ================================================================ notebook 03
def sheet_03_continuous_joint():
    rng = np.random.default_rng(42)
    waiting, rating = make_customers(1000, rng)
    mean_x, mean_y = waiting.mean(), rating.mean()
    e_x2, e_y2 = np.mean(waiting ** 2), np.mean(rating ** 2)
    var_x, var_y = e_x2 - mean_x ** 2, e_y2 - mean_y ** 2
    # notebook prints: 4.918, 5.279; 33.713, 37.539; Var 9.522, 9.666; sd 3.09, 3.11
    assert round(mean_x, 3) == 4.918 and round(mean_y, 3) == 5.279
    assert round(e_x2, 3) == 33.713 and round(e_y2, 3) == 37.539
    assert round(var_x, 3) == 9.522 and round(var_y, 3) == 9.666
    assert round(np.sqrt(var_x), 2) == 3.09 and round(np.sqrt(var_y), 2) == 3.11

    rng = np.random.default_rng(1)
    big_wait, big_rate = make_customers(100_000, rng)
    quick_happy = np.mean((big_wait <= 3) & (big_rate >= 7))
    slow_unhappy = np.mean((big_wait >= 7) & (big_rate <= 3))
    quick_unhappy = np.mean((big_wait <= 3) & (big_rate <= 3))
    # notebook prints 0.233, 0.191, 0.001
    assert (round(quick_happy, 3), round(slow_unhappy, 3), round(quick_unhappy, 3)) == (0.233, 0.191, 0.001)

    x = np.linspace(0, 10, 501)
    y = np.linspace(0, 10, 501)
    density = np.full((len(y), len(x)), 1 / 100)
    total = trapezoid(trapezoid(density, x, axis=1), y)
    corner_mask = (x <= 2)[None, :] & (y >= 8)[:, None]
    corner = trapezoid(trapezoid(np.where(corner_mask, density, 0), x, axis=1), y)
    # notebook prints 1.0000 and 0.0404 (theory 0.04)
    assert round(total, 4) == 1.0 and round(corner, 4) == 0.0404

    rng = np.random.default_rng(3)
    shuffled = rng.permutation(big_rate)
    hist, _, _ = np.histogram2d(big_wait, big_rate, bins=40, range=[[0, 10], [0, 10]], density=True)
    hist_shuffled, _, _ = np.histogram2d(big_wait, shuffled, bins=40, range=[[0, 10], [0, 10]], density=True)
    vmax = np.percentile(hist, 99.5)

    fig = new_figure("Continuous joint distribution: probability is volume under a density",
                     r"Joint PDF $f_{XY}(x, y) \geq 0$ with total volume 1.  "
                     "Call center: waiting time X and satisfaction rating Y, both in [0, 10].")
    gs = grid(fig, top=0.82, wspace=0.3, hspace=0.5)

    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(waiting, rating, s=7, alpha=0.35, color=BLUE, linewidths=0)
    ax.plot(mean_x, mean_y, "o", color=ORANGE, markersize=11, markeredgecolor="white",
            label=f"balance point ({mean_x:.2f}, {mean_y:.2f})")
    ax.set_xlim(-0.3, 10.3)
    ax.set_ylim(-0.3, 12.2)
    ax.set_yticks(range(0, 11, 2))
    ax.set_xlabel("waiting time (minutes)")
    ax.set_ylabel("rating")
    ax.legend(loc="upper right", fontsize=9.5)
    ax.grid(True)
    ax.set_title("1,000 customers: two corners")

    ax = fig.add_subplot(gs[0, 1])
    density_image(fig, ax, hist, "100,000 customers: the density", vmax, extent=(0, 10, 0, 10))
    for (x0, x1, y0, y1), p in [((0, 3, 7, 10), quick_happy), ((7, 10, 0, 3), slow_unhappy),
                                ((0, 3, 0, 3), quick_unhappy)]:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=ORANGE, linewidth=2))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{p:.3f}", ha="center", va="center", fontsize=11,
                weight="bold", color=ORANGE, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
    ax.set_xlabel("waiting time (minutes)")
    ax.set_ylabel("rating")

    panel(fig.add_subplot(gs[0, 2]), "From tables to densities", [
        "A single point has probability 0; a region",
        "has the volume under the surface:",
        r"$P((X, Y) \in R) = \iint_R f_{XY}(x, y)\,dx\,dy$",
        "",
        "From data: the fraction of points in R.",
        "Quick & happy (X ≤ 3, Y ≥ 7): about 0.23",
        "Slow & unhappy (X ≥ 7, Y ≤ 3): about 0.19",
        "Quick & unhappy: almost nobody.",
    ], spacing=0.092)

    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(0, 10, 31)
    ax.hist(waiting, bins=bins, color=BLUE, alpha=0.55, label="waiting time")
    ax.hist(rating, bins=bins, histtype="step", color=ORANGE, linewidth=2, label="rating")
    ax.set_xlabel("value (0 to 10)")
    ax.set_ylabel("count of 1,000")
    ax.legend(loc="upper center", fontsize=10)
    ax.grid(axis="y")
    ax.set_title("Each variable alone: no hint of the corners")

    ax = fig.add_subplot(gs[1, 1])
    density_image(fig, ax, hist_shuffled, "Ratings shuffled: four corners", vmax, extent=(0, 10, 0, 10))
    ax.set_xlabel("waiting time (minutes)")
    ax.set_ylabel("rating (shuffled)")

    panel(fig.add_subplot(gs[1, 2]), "Summaries and a check", [
        f"E[X] = {mean_x:.3f} min, E[Y] = {mean_y:.3f}",
        r"$\mathrm{Var}(X) = E[X^2] - E[X]^2$",
        f"= {e_x2:.3f} − {mean_x:.3f}² = {var_x:.3f}",
        f"Var(Y) = {e_y2:.3f} − {mean_y:.3f}² = {var_y:.3f}",
        "",
        "Uniform on [0, 10]²: f = 1/100, so",
        "P(X ≤ 2, Y ≥ 8) = 2·2·(1/100) = 0.04.",
        "",
        "Shuffling keeps both histograms but",
        "destroys the joint: the joint holds",
        "information the marginals lack.",
    ], spacing=0.08)
    save(fig, name="03_continuous_joint_distribution.png")


# ================================================================ notebook 04
def sheet_04_marginal_distribution():
    marginal_height, marginal_age = CHILDREN.sum(axis=0), CHILDREN.sum(axis=1)
    # notebook prints: height (0.1, 0.2, 0.2, 0, 0.3, 0.2), age (0.3, 0.2, 0.4, 0.1); P_Y(50) = 0.2, P_X(7) = 0.3
    assert np.allclose(marginal_height, [0.1, 0.2, 0.2, 0.0, 0.3, 0.2])
    assert np.allclose(marginal_age, [0.3, 0.2, 0.4, 0.1])
    band = die_sum_joint()
    marginal_sum = band.sum(axis=1)
    # notebook prints the sum marginal in 36ths and P_Y(10) = 0.0833 = 3/36
    assert np.allclose(marginal_sum * 36, [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]) and round(marginal_sum[8], 4) == 0.0833

    rng = np.random.default_rng(42)
    wait, rate = make_customers(200_000, rng)
    density, xe, ye = np.histogram2d(wait, rate, bins=50, range=[[0, 10], [0, 10]], density=True)
    dx, dy = xe[1] - xe[0], ye[1] - ye[0]
    f_wait = density.sum(axis=1) * dy
    f_rate = density.sum(axis=0) * dx
    # notebook prints both areas as 1.0000
    assert round((f_wait * dx).sum(), 4) == 1.0 and round((f_rate * dy).sum(), 4) == 1.0

    fig = new_figure("Marginal distribution: sum out the variable you don't care about",
                     r"$P_Y(y_j) = \sum_i P_{XY}(x_i, y_j)$  (column sums),   "
                     r"$P_X(x_i) = \sum_j P_{XY}(x_i, y_j)$  (row sums).   Continuous: integrate instead.")
    gs = grid(fig, top=0.84, wspace=0.32, hspace=0.38)

    joint_with_marginals(fig, gs[0, 0], CHILDREN, AGES, HEIGHTS, "age", "height (inches)",
                         "Children: height on top, age at right", bar_fmt=lambda v: f"{v:.1f}")

    sub = gs[0, 1].subgridspec(2, 2, width_ratios=[4, 1.25], height_ratios=[1.25, 4], hspace=0.06, wspace=0.05)
    ax = fig.add_subplot(sub[1, 0])
    ax.imshow(density.T, origin="lower", extent=(0, 10, 0, 10), cmap=SEQ, aspect="auto",
              vmax=np.percentile(density, 99.5))
    ax.set_xlabel("waiting time (minutes)")
    ax.set_ylabel("rating")
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    top = fig.add_subplot(sub[0, 0], sharex=ax)
    top.fill_between(xc, f_wait, color=ORANGE, alpha=0.35)
    top.plot(xc, f_wait, color=ORANGE, linewidth=2)
    top.set_ylim(0, f_wait.max() * 1.3)
    top.tick_params(labelbottom=False, labelsize=8.5)
    top.set_yticks([])
    top.set_title("Call center: flatten the mountain")
    right = fig.add_subplot(sub[1, 1], sharey=ax)
    right.fill_betweenx(yc, f_rate, color=AQUA, alpha=0.35)
    right.plot(f_rate, yc, color=AQUA, linewidth=2)
    right.set_xlim(0, f_rate.max() * 1.3)
    right.tick_params(labelleft=False, labelsize=8.5)
    right.set_xticks([])
    top.set_ylabel(r"$f_X$", fontsize=11)
    right.set_xlabel(r"$f_Y$", fontsize=11)

    panel(fig.add_subplot(gs[0, 2]), "Aggregate over the other variable", [
        "Children: don't care about age? Add each",
        "height column over all four ages:",
        "P_Y(50) = 0 + 0 + 0.1 + 0.1 = 0.2",
        "P_X(7) = 0.1 + 0.2 = 0.3",
        "",
        "A marginal is a genuine PMF: it sums to 1.",
        "",
        "Continuous: integrate the density along",
        "one axis; each curve has area 1:",
        r"$f_X(x) = \int f_{XY}(x, y)\,dy$",
    ], spacing=0.082)

    joint_with_marginals(fig, gs[1, 0], band, SUMS, FACES, "sum", "first die",
                         "Dice: row sums give the triangle",
                         label_fmt=lambda v: "1/36", bar_fmt=lambda v: f"{round(v * 36)}/36"
                         if v < 0.16 else f"{round(v * 6)}/6")

    rng = np.random.default_rng(7)
    kid_age = rng.integers(7, 12, size=50)
    kid_height = np.round(38 + 2.1 * kid_age + rng.normal(0, 1.6, 50)).astype(int)
    age_vals = np.unique(kid_age)
    height_vals = np.arange(kid_height.min(), kid_height.max() + 1)
    counts = np.zeros((len(age_vals), len(height_vals)))
    for a, h in zip(kid_age, kid_height):
        counts[np.searchsorted(age_vals, a), h - height_vals[0]] += 1
    assert counts.sum() == 50
    _, top, right = joint_with_marginals(fig, gs[1, 1], counts, age_vals, height_vals, "age", "height (inches)",
                                         "50 children: counts and their sums", annotate=False)
    ax = fig.axes[-3]
    ax.tick_params(axis="x", labelsize=8.5)
    for label in ax.get_xticklabels()[1::2]:
        label.set_visible(False)

    panel(fig.add_subplot(gs[1, 2]), "Takeaways", [
        "Marginal = ignore a variable by summing",
        "(or integrating) over all its values.",
        "",
        "Dice: the flat table gives back 1/6 per",
        "face; the band gives the sum's triangle,",
        "P_Y(10) = 3/36 (pairs 4+6, 5+5, 6+4).",
        "",
        "The marginals live in the joint, but the",
        "joint can't be rebuilt from them alone.",
    ], spacing=0.09)
    save(fig, name="04_marginal_distribution.png")


# ================================================================ notebook 05
def sheet_05_conditional_distribution():
    row = CHILDREN[2]
    conditional = row / row.sum()
    # notebook prints: slice (0,0,0,0,0.3,0.1) summing to 0.4; conditional (0,0,0,0,0.75,0.25)
    assert np.isclose(row.sum(), 0.4) and np.allclose(conditional, [0, 0, 0, 0, 0.75, 0.25])
    all_rows = CHILDREN / CHILDREN.sum(axis=1, keepdims=True)
    assert np.allclose(all_rows[0], [1 / 3, 2 / 3, 0, 0, 0, 0])

    band = die_sum_joint()                      # rows: sum, columns: first die
    s_given_x3 = band[:, 2] / band[:, 2].sum()
    x_given_s7 = band[5] / band[5].sum()
    x_given_s12 = band[10] / band[10].sum()
    # notebook prints: P(S | X=3) = 1/6 at sums 4..9; P(X | S=7) uniform; P(X | S=12) forces X = 6
    assert list(SUMS[s_given_x3 > 0]) == [4, 5, 6, 7, 8, 9] and np.isclose(s_given_x3.max(), 1 / 6)
    assert np.allclose(x_given_s7, 1 / 6) and np.allclose(x_given_s12, [0, 0, 0, 0, 0, 1])

    rng = np.random.default_rng(42)
    wait, rate = make_customers(400_000, rng)
    density, xe, ye = np.histogram2d(wait, rate, bins=50, range=[[0, 10], [0, 10]], density=True)
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2

    def slice_at(x0):
        s = density[np.argmin(np.abs(xc - x0))]
        area = trapezoid(s, yc)
        return s, area, s / area

    slice_4, f_x_4, cond_4 = slice_at(4.0)
    cond_mean_4 = trapezoid(yc * cond_4, yc)
    # notebook prints: raw slice area 0.0823, normalized area 1.0000, conditional mean 7.27
    assert round(f_x_4, 4) == 0.0823 and round(trapezoid(cond_4, yc), 4) == 1.0 and round(cond_mean_4, 2) == 7.27

    fig = new_figure("Conditional distribution: take a slice, then normalize it",
                     r"$P_{Y|X=x}(y) = \dfrac{P_{XY}(x, y)}{P_X(x)}$:  fix one variable, divide the slice by its sum.  "
                     "Continuous: divide by the slice's area.")
    gs = grid(fig, top=0.80, wspace=0.32, hspace=0.5)

    labels = [[f"{v:.1f}" for v in r] for r in CHILDREN]
    heat(fig.add_subplot(gs[0, 0]), CHILDREN, AGES, HEIGHTS, "Fix age X = 9: keep one row", "age x",
         "height y (inches)", labels=labels, highlight_rows=[2])

    ax = fig.add_subplot(gs[0, 1])
    positions = np.arange(6)
    ax.bar(positions - 0.19, row, width=0.36, color=MUTED, label="slice (sums to 0.4)", zorder=2)
    ax.bar(positions + 0.19, conditional, width=0.36, color=ORANGE, label="÷ 0.4: P(Y | X = 9)", zorder=2)
    for p, a, b in zip(positions, row, conditional):
        if a > 0:
            ax.text(p - 0.19, a + 0.02, f"{a:.1f}", ha="center", fontsize=9.5)
            ax.text(p + 0.19, b + 0.02, f"{b:.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(positions, HEIGHTS)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("height y (inches)")
    ax.set_ylabel("probability")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(axis="y", zorder=0)
    ax.set_title("Slice, then normalize")

    panel(fig.add_subplot(gs[0, 2]), "Heights of the 9-year-olds", [
        "Slice (0, 0, 0, 0, 0.3, 0.1) sums to",
        "P_X(9) = 0.4, not 1. Divide by it:",
        "P(Y = 49 | X = 9) = 0.3 / 0.4 = 0.75",
        "P(Y = 50 | X = 9) = 0.1 / 0.4 = 0.25",
        "",
        "Conditioning sharpened it: 49 had 0.3",
        "overall, but 0.75 among the 9-year-olds.",
        "",
        "Lesson 1's rule P(A | B) = P(A ∩ B) / P(B),",
        "applied to every value at once.",
    ], spacing=0.082)

    ax = fig.add_subplot(gs[1, 0])
    density_image(fig, ax, density, "Cut the call-center density at x = 4", np.percentile(density, 99.5),
                  extent=(0, 10, 0, 10))
    ax.axvline(4, color=ORANGE, linewidth=2.5)
    ax.set_xlabel("waiting time (minutes)")
    ax.set_ylabel("rating")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(yc, slice_4, color=MUTED, linewidth=2, linestyle="--", label=f"raw slice at x = 4 (area {f_x_4:.2f})")
    for x0, color in [(1, AQUA), (4, ORANGE), (9, BLUE)]:
        _, _, c = slice_at(x0)
        ax.plot(yc, c, color=color, linewidth=2.3, label=f"f(rating | wait = {x0} min)")
    ax.set_xlabel("rating y")
    ax.set_ylabel("density")
    ax.set_ylim(0, 1.25)
    ax.text(9.7, 0.84, "clipped\nratings\npile up at 10", ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.grid(True)
    ax.set_title("One conditional PDF per waiting time")

    panel(fig.add_subplot(gs[1, 2]), "Dice and density", [
        "Independent dice: P(Y | X = 4) = 1/6 each,",
        "the plain marginal. Nothing changes.",
        "",
        "First die and sum S:",
        "P(S | X = 3) = 1/6 on 4..9",
        "P(X | S = 7) = 1/6 each: 7 reveals nothing",
        "P(X | S = 12): X = 6 for sure",
        "",
        f"Density: slice area f_X(4) ≈ {f_x_4:.3f};",
        "after a 4-minute wait the mean rating",
        f"is about {cond_mean_4:.1f}.",
    ], spacing=0.077)
    save(fig, name="05_conditional_distribution.png")


# ================================================================ notebook 06
def sheet_06_covariance():
    datasets = [("height", HEIGHT10), ("grades", GRADES10), ("naps", NAPS10)]
    covs = [cov(AGE10, y) for _, y in datasets]
    products = [(AGE10 - AGE10.mean()) * (y - y.mean()) for _, y in datasets]
    signs = [(int((p > 0).sum()), int((p < 0).sum())) for p in products]
    # notebook prints: means 10.5, 60, 5, 3.7; Cov 17.00, 0.10, -7.45; sum of products 170;
    # signs 9/0, 5/4, 0/10; Cov(age, age) = 8.25; ddof=1 gives 18.89
    assert AGE10.mean() == 10.5 and HEIGHT10.mean() == 60 and GRADES10.mean() == 5 and np.isclose(NAPS10.mean(), 3.7)
    assert np.allclose(covs, [17.0, 0.1, -7.45]) and np.isclose(products[0].sum(), 170)
    assert signs == [(9, 0), (5, 4), (0, 10)]
    assert np.isclose(cov(AGE10, AGE10), 8.25) and round(np.cov(AGE10, HEIGHT10)[0, 1], 2) == 18.89

    fig = new_figure("Covariance: the average product of centered coordinates",
                     r"$\mathrm{Cov}(X, Y) = \frac{1}{n}\sum_i (x_i - \mu_x)(y_i - \mu_y)$.   "
                     "Same signs dominate: positive.  Opposite signs: negative.  A lawless cloud: near 0.")
    gs = grid(fig, top=0.82, wspace=0.3, hspace=0.5)

    for k, ((name, y), c, prod, (pos, neg)) in enumerate(zip(datasets, covs, products, signs)):
        ax = fig.add_subplot(gs[0, k])
        cx, cy = AGE10 - AGE10.mean(), y - y.mean()
        lim_x, lim_y = 5.6, np.abs(cy).max() * 1.3
        ax.fill_between([0, lim_x], 0, lim_y, color=BLUE_LIGHT, alpha=0.4, linewidth=0)
        ax.fill_between([-lim_x, 0], -lim_y, 0, color=BLUE_LIGHT, alpha=0.4, linewidth=0)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.axvline(0, color=MUTED, linewidth=1)
        colors = [BLUE if p > 0 else (ORANGE if p < 0 else MUTED) for p in prod]
        ax.scatter(cx, cy, s=60, c=colors, zorder=3)
        ax.set_xlim(-lim_x, lim_x)
        ax.set_ylim(-lim_y, lim_y)
        ax.set_xlabel("age − 10.5")
        ax.set_ylabel(f"{name} − {y.mean():g}")
        ax.text(0.03, 0.04, f"{pos} positive, {neg} negative products", transform=ax.transAxes, fontsize=9.5,
                color=INK2)
        ax.set_title(f"age vs {name}: Cov = {c:.2f}")

    ax = fig.add_subplot(gs[1, :2])
    width = 0.27
    for k, ((name, _), prod, color) in enumerate(zip(datasets, products, [BLUE, AQUA, ORANGE])):
        ax.bar(AGE10 + (k - 1) * width, prod, width=width - 0.03, color=color, zorder=2,
               label=f"{name}: average {prod.mean():.2f}")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(AGE10)
    ax.set_xlabel("age of the child")
    ax.set_ylabel("(x − μx)(y − μy)")
    ax.legend(loc="upper center", fontsize=10, ncol=3)
    ax.set_ylim(-28, 58)
    ax.grid(axis="y", zorder=0)
    ax.set_title("Each child's contribution: height pushes up, naps push down, grades cancel")

    panel(fig.add_subplot(gs[1, 2]), "The recipe, step by step", [
        "1. Center: subtract μx = 10.5 and μy.",
        "2. Multiply each point's coordinates.",
        "3. Average the products.",
        "",
        "Height: 45 + 28 + ... + 36 = 170, so",
        "Cov = 170 / 10 = 17.",
        "",
        "Cov(X, X) = Var(X): for the ages, 8.25.",
        "np.cov divides by n − 1 by default",
        "(18.89 here); pass ddof=0 for 17.",
    ], spacing=0.082)
    save(fig, name="06_covariance.png")


# ================================================================ notebook 07
def sheet_07_covariance_of_distribution():
    stats = {name: game_stats(o) for name, o in GAMES.items()}
    # notebook prints: games 1-3 E = 0, Var = 1, Cov = +1, -1, 0; game 4 E = 0.167, Var = Cov = 0.806 = 29/36
    for name, expected in zip(list(GAMES)[:3], [1, -1, 0]):
        mx, my, vx, vy, c = stats[name]
        assert np.allclose([mx, my, vx, vy, c], [0, 0, 1, 1, expected])
    mx4, _, vx4, _, c4 = stats["game 4: unequal odds"]
    assert np.isclose(mx4, 1 / 6) and np.isclose(vx4, 29 / 36) and np.isclose(c4, 29 / 36)
    p4, x4, y4 = game_arrays(GAMES["game 4: unequal odds"])
    e_xy4 = np.sum(p4 * x4 * y4)
    assert round(e_xy4, 3) == 0.833 and np.isclose(e_xy4 - mx4 ** 2, c4)

    rng = np.random.default_rng(42)
    wait, rate = make_customers(400_000, rng)
    e_x, e_y, e_xy = wait.mean(), rate.mean(), (wait * rate).mean()
    cc = e_xy - e_x * e_y
    # notebook prints E[X] 4.999, E[Y] 5.278, E[XY] 19.668, Cov -6.714
    assert (round(e_x, 3), round(e_y, 3), round(e_xy, 3), round(cc, 3)) == (4.999, 5.278, 19.668, -6.714)

    rng = np.random.default_rng(0)
    idx = rng.choice(3, p=p4, size=20_000)
    xs, ys = x4[idx], y4[idx]
    ns = np.arange(10, 20_001, 10)
    running = np.array([np.mean(xs[:k] * ys[:k]) - xs[:k].mean() * ys[:k].mean() for k in ns])

    fig = new_figure("Covariance of a distribution: weight each product by its probability",
                     r"$\mathrm{Cov}(X, Y) = \sum p_i\,(x_i - \mu_X)(y_i - \mu_Y) = E[XY] - E[X]\,E[Y]$.   "
                     "Each round pays each player +1 or −1 (game 4 also 0).")
    gs = grid(fig, top=0.82, wspace=0.3, hspace=0.55)

    four = gs[0, :2].subgridspec(1, 4, wspace=0.12)
    cov_labels = ["+1", "−1", "0", "+29/36"]
    for k, ((name, outcomes), label) in enumerate(zip(GAMES.items(), cov_labels)):
        ax = fig.add_subplot(four[k])
        ax.axhline(0, color=GRID_LINE, linewidth=0.8)
        ax.axvline(0, color=GRID_LINE, linewidth=0.8)
        for p, x, y in outcomes:
            ax.scatter(x, y, s=2600 * p, color=BLUE if x * y > 0 else (ORANGE if x * y < 0 else AQUA),
                       alpha=0.85, zorder=3)
            ax.text(x, y - 0.55 if y <= 0 else y + 0.42, frac_label(p), ha="center", va="center", fontsize=10)
        ax.set_xlim(-1.9, 1.9)
        ax.set_ylim(-1.9, 1.9)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("player Y wins")
        ax.set_xlabel("player X wins")
        ax.set_title(f"{name.split(': ')[0]}: {name.split(': ')[1]}\nCov = {label}", fontsize=11.5)

    panel(fig.add_subplot(gs[0, 2]), "Same players, different games", [
        "`game  E[X]  Var(X)  Cov`",
        "`1     0     1       +1`",
        "`2     0     1       −1`",
        "`3     0     1        0`",
        "`4     1/6   29/36   29/36`",
        "",
        "Means and variances can't tell games 1-3",
        "apart; only the covariance can.",
        "Game 4: Y always equals X, so Cov = Var.",
    ], spacing=0.085)

    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(wait[:4000], rate[:4000], s=5, alpha=0.3, color=BLUE, linewidths=0)
    ax.plot(e_x, e_y, "o", color=ORANGE, markersize=11, markeredgecolor="white",
            label=f"means ({e_x:.2f}, {e_y:.2f})")
    ax.set_xlabel("waiting time (minutes)")
    ax.set_ylabel("rating")
    ax.legend(loc="upper right", fontsize=9.5)
    ax.grid(True)
    ax.set_title(f"Call center: Cov = {cc:.2f} < 0")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(ns, running, color=BLUE, linewidth=1.2, label="sample covariance so far")
    ax.axhline(29 / 36, color=ORANGE, linestyle="--", linewidth=2, label="distribution: 29/36 ≈ 0.806")
    ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("plays of game 4")
    ax.set_ylabel("covariance")
    ax.legend(loc="upper right", fontsize=9.5)
    ax.grid(True)
    ax.set_title("Many plays recover the distribution's value")

    panel(fig.add_subplot(gs[1, 2]), "The shortcut, worked", [
        "Game 4:  μX = μY = 1/2 − 1/3 = 1/6",
        "E[XY] = 1/2·1 + 1/3·1 + 1/6·0 = 5/6",
        "Cov = 5/6 − (1/6)² = 29/36 ≈ 0.806",
        "",
        "Call center (400,000 customers):",
        f"E[XY] − E[X]E[Y] = {e_xy:.3f} − {e_x:.3f} · {e_y:.3f}",
        f"= {cc:.3f}: the longer the wait,",
        "the lower the rating.",
    ], spacing=0.092)
    save(fig, name="07_covariance_of_a_distribution.png")



# ================================================================ notebook 08
def sheet_08_covariance_matrix():
    names = ["age", "height", "grades", "naps"]
    variables = [AGE10, HEIGHT10, GRADES10, NAPS10]
    sigma = np.array([[cov(a, b) for b in variables] for a in variables])
    printed = np.array([[8.25, 17.0, 0.1, -7.45], [17.0, 35.6, -0.9, -15.5],
                        [0.1, -0.9, 8.8, -0.2], [-7.45, -15.5, -0.2, 6.81]])
    # notebook prints the 4x4 matrix rounded to 2 places; it is symmetric and matches np.cov(ddof=0)
    assert np.allclose(sigma.round(2), printed) and np.allclose(sigma, sigma.T)
    assert np.allclose(np.cov(np.vstack(variables), ddof=0), sigma)

    game_sigmas = []
    for name in list(GAMES)[:3]:
        _, _, vx, vy, c = game_stats(GAMES[name])
        game_sigmas.append(np.array([[vx, c], [c, vy]]))
    assert np.allclose(game_sigmas[0], [[1, 1], [1, 1]]) and np.allclose(game_sigmas[1], [[1, -1], [-1, 1]])
    assert np.allclose(game_sigmas[2], np.eye(2))

    rng = np.random.default_rng(42)
    wait, rate = make_customers(400_000, rng)
    sigma_cc = np.cov(wait, rate, ddof=0)
    # notebook prints [[8.796, -6.714], [-6.714, 9.355]]
    assert np.allclose(sigma_cc.round(3), [[8.796, -6.714], [-6.714, 9.355]])

    rng = np.random.default_rng(3)
    n = 50_000
    v = rng.normal(0, 1, n)
    w = 0.8 * v + rng.normal(0, 0.6, n)
    x = -0.5 * v + rng.normal(0, 1, n)
    y = rng.normal(0, 2, n)
    z = 0.5 * w + 0.5 * y + rng.normal(0, 0.4, n)
    sigma5 = np.cov(np.vstack([v, w, x, y, z]), ddof=0)
    printed5 = np.array([[0.99, 0.79, -0.50, -0.01, 0.39], [0.79, 0.99, -0.39, -0.01, 0.49],
                         [-0.50, -0.39, 1.25, 0.00, -0.20], [-0.01, -0.01, 0.00, 3.98, 1.99],
                         [0.39, 0.49, -0.20, 1.99, 1.40]])
    assert np.allclose(sigma5.round(2), printed5)

    fig = new_figure("The covariance matrix: every variance and covariance in one object",
                     r"$\Sigma_{ii} = \mathrm{Var}(X_i)$ on the diagonal (boxed),  "
                     r"$\Sigma_{ij} = \mathrm{Cov}(X_i, X_j)$ off it.  Always symmetric.  "
                     "Orange: positive, blue: negative.")
    gs = grid(fig, top=0.80, wspace=0.32, hspace=0.55)

    signed_heat(fig.add_subplot(gs[0, 0]), sigma, names, names, "Ten children, four variables")
    signed_heat(fig.add_subplot(gs[0, 1]), sigma5, list("VWXYZ"), list("VWXYZ"),
                "Five variables, 50,000 rows", fontsize=10)

    panel(fig.add_subplot(gs[0, 2]), "Reading the children's matrix", [
        "Diagonal: Var(age) = 8.25, Var(height) = 35.6,",
        "Var(grades) = 8.8, Var(naps) = 6.81.",
        "",
        "Cov(age, height) = 17: rise together",
        "Cov(age, naps) = −7.45: move oppositely",
        "Cov(age, grades) = 0.1: no linear relation",
        "",
        "n variables: n variances and n(n − 1)/2",
        "covariances (5 and 10 for V..Z).",
    ], spacing=0.088)

    trio = gs[1, 0].subgridspec(1, 3, wspace=0.35)
    for k, (s, label) in enumerate(zip(game_sigmas, ["game 1", "game 2", "game 3"])):
        ax = fig.add_subplot(trio[k])
        signed_heat(ax, s, ["X", "Y"], ["X", "Y"], label, fmt=lambda v: f"{v:+.0f}" if v else "0",
                    fontsize=12)
    fig.text(0.05 + (0.975 - 0.05) / 6 - 0.01, 0.445, "The three games: only the off-diagonal differs",
             ha="center", fontsize=13, weight="bold")

    ax = fig.add_subplot(gs[1, 1])
    signed_heat(ax, sigma_cc, ["wait", "rating"], ["wait", "rating"], "Call center (400,000 customers)",
                fmt="{:.3f}", fontsize=13)

    panel(fig.add_subplot(gs[1, 2]), "Why one matrix", [
        "2 × 2:  [[Var(X), Cov], [Cov, Var(Y)]]",
        "",
        "It is the complete second-order summary",
        "of a dataset, and the input of the",
        "multivariate Gaussian (notebook 10).",
        "",
        "np.cov(data, ddof=0) builds it in one call;",
        "the default ddof=1 divides by n − 1.",
    ], spacing=0.09)
    save(fig, name="08_covariance_matrix.png")


# ================================================================ notebook 09
def sheet_09_correlation():
    rhos = [corr(AGE10, y) for y in (HEIGHT10, GRADES10, NAPS10)]
    # notebook prints 0.992, 0.012, -0.994; mixed convention 0.893; cm Cov 43.18; rho unchanged
    assert [round(r, 3) for r in rhos] == [0.992, 0.012, -0.994]
    assert round(17 / (np.sqrt(9.17) * np.sqrt(39.56)), 3) == 0.893
    height_cm = HEIGHT10 * 2.54
    assert round(cov(AGE10, height_cm), 2) == 43.18 and np.isclose(corr(AGE10, height_cm), rhos[0])
    assert np.isclose(corr(AGE10, HEIGHT10 + 100), rhos[0]) and np.isclose(corr(AGE10, -HEIGHT10), -rhos[0])
    z_age = (AGE10 - AGE10.mean()) / AGE10.std()
    z_height = (HEIGHT10 - HEIGHT10.mean()) / HEIGHT10.std()
    z_naps = (NAPS10 - NAPS10.mean()) / NAPS10.std()
    assert round(np.mean(z_age * z_height), 4) == 0.9920

    rng = np.random.default_rng(42)
    game_rhos = []
    for name in list(GAMES)[:3]:
        p, gx, gy = game_arrays(GAMES[name])
        idx = rng.choice(len(p), p=p, size=200_000)
        game_rhos.append(corr(gx[idx], gy[idx]))
    wait, rate = make_customers(400_000, rng)
    rho_cc = corr(wait, rate)
    # notebook prints game rhos 1.000, -1.000, -0.003 and call center -0.740
    assert [round(r, 3) for r in game_rhos] == [1.0, -1.0, -0.003] and round(rho_cc, 3) == -0.740

    anscombe_x = [np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5])] * 3 + \
                 [np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8])]
    anscombe_y = [
        np.array([8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
        np.array([9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
        np.array([7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
        np.array([6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
    ]
    anscombe_rho = [corr(ax_, ay) for ax_, ay in zip(anscombe_x, anscombe_y)]
    # notebook states rho ≈ 0.816 for all four
    assert all(abs(r - 0.816) < 0.001 for r in anscombe_rho)

    fig = new_figure("The correlation coefficient: covariance on a unit-free scale from −1 to 1",
                     r"$\rho = \dfrac{\mathrm{Cov}(X, Y)}{\sigma_X\,\sigma_Y}$:  "
                     "−1 a falling line, +1 a rising line, 0 no linear relation.")
    gs = grid(fig, top=0.80, wspace=0.3, hspace=0.55)

    rng = np.random.default_rng(1)
    gallery = gs[0, :2].subgridspec(1, 7, wspace=0.08)
    for k, t in enumerate([-1, -0.9, -0.5, 0, 0.5, 0.9, 1]):
        gx = rng.standard_normal(300)
        gy = t * gx if abs(t) == 1 else t * gx + np.sqrt(1 - t ** 2) * rng.standard_normal(300)
        ax = fig.add_subplot(gallery[k])
        ax.scatter(gx, gy, s=4, alpha=0.6, color=ORANGE if t < 0 else (MUTED if t == 0 else BLUE), linewidths=0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-3.6, 3.6)
        ax.set_aspect("equal")
        ax.set_title(f"ρ = {corr(gx, gy):.2f}", fontsize=11.5)
    fig.text(0.05 + (0.975 - 0.05) / 3 - 0.01, 0.785, "A gallery: 300 points each, from perfect negative to perfect positive",
             ha="center", fontsize=13, weight="bold")

    panel(fig.add_subplot(gs[0, 2]), "The children, now comparable", [
        "age, height:  17 / √(8.25 · 35.6) = 0.992",
        "age, naps:  −7.45 / √(8.25 · 6.81) = −0.994",
        "age, grades:  0.1 / √(8.25 · 8.8) = 0.012",
        "",
        "Covariances 17 and −7.45 looked unequal;",
        "the correlations show two equally strong",
        "relations in opposite directions.",
        "",
        "Use one convention (ddof) top and bottom:",
        "mixing them gives 0.893 instead.",
    ], spacing=0.082)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot([-2, 2], [-2, 2], color=BLUE_LIGHT, linewidth=1.5, zorder=1)
    ax.plot([-2, 2], [2, -2], color="#f6c3ad", linewidth=1.5, zorder=1)
    ax.scatter(z_age, z_height, s=55, color=BLUE, zorder=3, label=f"height: mean of products {np.mean(z_age * z_height):.3f}")
    ax.scatter(z_age, z_naps, s=55, color=ORANGE, marker="s", zorder=3,
               label=f"naps: mean of products {np.mean(z_age * z_naps):.3f}")
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-2.3, 2.9)
    ax.set_xlabel("standardized age")
    ax.set_ylabel("standardized partner")
    ax.legend(loc="upper center", fontsize=9)
    ax.grid(True)
    ax.set_title("ρ = covariance of standardized variables")

    quartet = gs[1, 1].subgridspec(2, 2, hspace=0.12, wspace=0.12)
    for k, (qx, qy, r) in enumerate(zip(anscombe_x, anscombe_y, anscombe_rho)):
        ax = fig.add_subplot(quartet[k // 2, k % 2])
        ax.scatter(qx, qy, s=22, color=BLUE, zorder=3)
        ax.set_xlim(2, 21)
        ax.set_ylim(2, 16.5)
        ax.text(0.04, 0.9, f"set {k + 1}: ρ = {r:.3f}", transform=ax.transAxes, fontsize=9.5, va="top")
        ax.tick_params(labelsize=8)
        if k < 2:
            ax.tick_params(labelbottom=False)
        if k % 2:
            ax.tick_params(labelleft=False)
        ax.grid(True)
    fig.text(0.05 + (0.975 - 0.05) / 2 + 0.005, 0.37, "Anscombe's quartet: same ρ, different data",
             ha="center", fontsize=13, weight="bold")

    panel(fig.add_subplot(gs[1, 2]), "Immune to units and shifts", [
        "Heights in cm: Cov 17 → 43.18,",
        "ρ stays 0.992. Adding 100 too.",
        "Flipping a sign flips ρ: −0.992.",
        "",
        "Games 1, 2, 3 (σ = 1): ρ = Cov = +1, −1, 0;",
        "200,000 plays give about 1, −1, 0.",
        f"Call center: ρ ≈ {rho_cc:.2f}.",
        "",
        "ρ only measures linear relations:",
        "always look at the data too.",
    ], spacing=0.082)
    save(fig, name="09_correlation_coefficient.png")


# ================================================================ notebook 10
def sheet_10_multivariate_gaussian():
    mu0, identity = np.zeros(2), np.eye(2)
    sigma_c = np.array([[1.0, 0.8], [0.8, 1.0]])
    peak_std = multivariate_gaussian_pdf(mu0, mu0, identity)
    peak_c = multivariate_gaussian_pdf(mu0, mu0, sigma_c)
    # notebook prints 0.1592 (= 1/(2 pi)), det 0.36, peak 0.2653
    assert round(peak_std, 4) == 0.1592 and round(np.linalg.det(sigma_c), 2) == 0.36 and round(peak_c, 4) == 0.2653

    sigma_h, sigma_w = 3.0, 20.0
    mu = np.array([67.0, 150.0])
    sigma_diag = np.diag([sigma_h ** 2, sigma_w ** 2])
    point = np.array([70.0, 160.0])
    joint = multivariate_gaussian_pdf(point, mu, sigma_diag)
    product = (np.exp(-0.5 * (3 / 3) ** 2) / (3 * np.sqrt(2 * np.pi))
               * np.exp(-0.5 * (10 / 20) ** 2) / (20 * np.sqrt(2 * np.pi)))
    # notebook prints 0.00141983 for both
    assert round(joint, 8) == 0.00141983 and np.isclose(joint, product)

    cov_hw = 0.75 * sigma_h * sigma_w
    sigma_dep = np.array([[sigma_h ** 2, cov_hw], [cov_hw, sigma_w ** 2]])
    rng = np.random.default_rng(42)
    dep = rng.multivariate_normal(mu, sigma_dep, size=8000)
    indep = rng.multivariate_normal(mu, sigma_diag, size=8000)
    # notebook prints Sigma [[9, 45], [45, 400]]; determinants 1575 and 3600; sample mean about (67.04, 150.28)
    assert cov_hw == 45 and round(np.linalg.det(sigma_dep)) == 1575 and round(np.linalg.det(sigma_diag)) == 3600
    assert np.allclose(dep.mean(axis=0), mu, atol=0.5)
    assert np.allclose(np.cov(dep.T, ddof=0), sigma_dep, rtol=0.05)

    sweep = [0.0, 0.5, 0.9, 0.99]
    dets = [np.linalg.det(np.array([[1, r], [r, 1]])) for r in sweep]
    assert np.allclose(dets, [1, 0.75, 0.19, 0.0199])

    fig = new_figure("The multivariate Gaussian: a bell over the plane, shaped by Σ",
                     r"$f(\mathbf{x}) = \dfrac{1}{(2\pi)^{n/2}\,|\Sigma|^{1/2}}\,"
                     r"\exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T\,\Sigma^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$",)
    gs = grid(fig, top=0.80, wspace=0.3, hspace=0.55)

    h = np.linspace(57, 77, 160)
    w = np.linspace(80, 220, 160)
    H, W = np.meshgrid(h, w)
    for k, (sig, data, title) in enumerate([(sigma_diag, indep, "Independent: Σ diagonal, axis-aligned"),
                                            (sigma_dep, dep, "Cov = 45 (ρ = 0.75): a tilted ellipse")]):
        ax = fig.add_subplot(gs[0, k])
        ax.scatter(data[:, 0], data[:, 1], s=2, alpha=0.18, color=MUTED, linewidths=0)
        ax.contour(H, W, gaussian_grid(H, W, mu, sig), levels=6, cmap=SEQ, linewidths=1.8,
                   vmin=-gaussian_grid(H, W, mu, sig).max() * 0.4)
        ax.plot(*mu, "o", color=ORANGE, markersize=8)
        ax.set_xlim(57, 77)
        ax.set_ylim(80, 220)
        ax.set_xlabel("height (in)")
        ax.set_ylabel("weight (lb)")
        ax.grid(True)
        ax.set_title(title)
        ax.text(0.03, 0.04, f"|Σ| = {np.linalg.det(sig):.0f}", transform=ax.transAxes, fontsize=11,
                weight="bold", color=INK2)

    panel(fig.add_subplot(gs[0, 2]), "One variable → n variables", [
        "mean μ  →  mean vector μ = (67, 150)",
        "variance σ²  →  covariance matrix Σ",
        r"$((x - \mu)/\sigma)^2$  →  $(\mathbf{x}-\boldsymbol{\mu})^T\Sigma^{-1}(\mathbf{x}-\boldsymbol{\mu})$",
        r"$\sqrt{2\pi}\,\sigma$  →  $(2\pi)^{n/2}|\Sigma|^{1/2}$",
        "",
        "",
        "Diagonal Σ: the formula factors into the",
        "product of the marginals (both give",
        f"{joint:.8f} at (70, 160)).",
        "Σ = [[9, 45], [45, 400]]: both marginals",
        "stay Gaussian, N(67, 3²) and N(150, 20²).",
    ], spacing=0.077, fontsize=12)

    zg = np.linspace(-3.2, 3.2, 140)
    Z1, Z2 = np.meshgrid(zg, zg)
    sweep_row = gs[1, :2].subgridspec(1, 4, wspace=0.12)
    for k, (r, d) in enumerate(zip(sweep, dets)):
        ax = fig.add_subplot(sweep_row[k])
        sig = np.array([[1, r], [r, 1]])
        ax.contourf(Z1, Z2, gaussian_grid(Z1, Z2, mu0, sig), levels=12, cmap=SEQ)
        ax.set_aspect("equal")
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        if k:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("$x_1$")
        if not k:
            ax.set_ylabel("$x_2$")
        ax.set_title(f"ρ = {r}, |Σ| = {d:.2f}", fontsize=11.5)
    fig.text(0.05 + (0.975 - 0.05) / 3 - 0.01, 0.385,
             "Same unit marginals, growing ρ: the bell squeezes onto its ridge as |Σ| → 0",
             ha="center", fontsize=13, weight="bold")

    panel(fig.add_subplot(gs[1, 2]), "Peaks and determinants", [
        r"Standard ($\Sigma = I$):  f(0) = 1/(2π) ≈ 0.159",
        "Σ = [[1, 0.8], [0.8, 1]]:  |Σ| = 0.36,",
        "f(0) = 1/(2π · 0.6) ≈ 0.265: taller,",
        "because the spread volume |Σ| shrank.",
        "",
        "Height–weight: |Σ| = 3600 − 2025 = 1575",
        "vs 3600 when independent.",
        "",
        "rng.multivariate_normal(μ, Σ) samples it;",
        "8,000 draws give back μ and Σ closely.",
    ], spacing=0.082)
    save(fig, name="10_multivariate_gaussian.png")


if __name__ == "__main__":
    sheet_01_joint_distribution()
    sheet_02_independent_variables()
    sheet_03_continuous_joint()
    sheet_04_marginal_distribution()
    sheet_05_conditional_distribution()
    sheet_06_covariance()
    sheet_07_covariance_of_distribution()
    sheet_08_covariance_matrix()
    sheet_09_correlation()
    sheet_10_multivariate_gaussian()
