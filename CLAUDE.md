# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A personal learning project for probability. The primary workflow is transcribing the videos of Coursera's probability and statistics course into educational Jupyter notebooks, one notebook per video. There is no application code, build system, or test suite — the deliverables are notebooks.

## Structure

- `coursera/00_introduction_to_probability/` … `coursera/07_hypothesis_testing/` — the lesson notebooks, one numbered folder per lesson (the folder `02_discribing_distribution` keeps its misspelling: renaming it would break the links to it). Lesson folders are numbered from 00, while the notebooks' title cells count lessons from 1 ("the fifth video of Lesson 3" is in folder `02`).
- `coursera/labs/` — the course's own labs and assignments, kept as delivered; they do not follow GUIDELINES.md.
- `coursera/videos/` — the course videos, transcribed locally and never committed.
- `FORMULAS.md` / `PYTHON.md` — the course-wide formula reference and its implementation companion, linking to the notebooks; `./build_pdfs.sh` rebuilds `FORMULAS.pdf`, `FORMULAS-notes.pdf` and `PYTHON.pdf` from them (needs pandoc and xelatex). Update them when a notebook adds or changes a formula.
- `GUIDELINES.md` — the authoritative spec for how every notebook must be written. Read it before creating or editing a notebook.
- `scripts/` — matplotlib generators for the images embedded in notebooks (`make_lesson00_concept_images.py`, `make_lesson01_concept_images.py`, `make_lesson02_concept_images.py`, `make_lesson03_concept_images.py`, `make_lesson03_solution_images.py`, `make_lesson04_concept_images.py`, `make_lesson05_concept_images.py`, `make_lesson06_concept_images.py`, `make_lesson07_concept_images.py`, `make_lesson_gaps_concept_images.py`), sharing one look via `viz_style.py`. Each script computes every number from the notebook's own data and writes into that lesson's `img/` folder (`make_lesson03_solution_images.py` draws illustrated exercise solutions rather than concept sheets). Run with the Anaconda Python, e.g. `/opt/anaconda3/bin/python scripts/make_lesson00_concept_images.py`.

## Concept sheets

Every lesson notebook except the lesson overview embeds a one-page concept sheet (`<lesson>/img/<name>.png`, 1600x1000) in a
"### The whole story on one page" markdown cell right before the Exercises (or before the Summary/Conclusion
when there are none). The sheets come from the `scripts/make_lesson*_concept_images.py` generators above, which
rebuild each notebook's data with the same seeds and assert their numbers against the values the notebook prints, which
are copied into the scripts as constants (committed notebooks carry no outputs), so:

- if you change a notebook's data, parameters or the numbers/claims a sheet shows, rerun its script and fix any failing assert;
- a new notebook gets a sheet too when it makes sense: add a sheet function to its lesson's script and the embed cell.

## Creating notebooks

Follow GUIDELINES.md. The essentials:

- Standard section order: Introduction → Theory (markdown + LaTeX) → Worked Examples → Python Examples → Visualizations → Exercises (basic/intermediate/advanced) → Solutions → Conclusion.
- Explain each topic in layers: intuition first, then formal definition, worked examples, visuals, code, exercises.
- Default libraries: numpy, pandas, matplotlib, sympy. Keep notebooks self-contained with minimal dependencies.
- Code cells should run independently where practical; readable variable names, no dense one-liners.
- Plots use matplotlib with figsize, title, axis labels, grid, and legends.
- Before finishing: verify the notebook JSON is valid, all cells render, and code runs.

When transcribing a video, the goal is not a verbatim transcript — restructure the content into the notebook format above so the learner can understand, see, and apply the concept.

## Environment

Python 3 with Jupyter. Run notebooks with `jupyter notebook`.

Two Python environments touch the notebooks: Anaconda (numpy 1.x) executes them during authoring, and the user's PyCharm virtualenv (numpy 2.x) runs them interactively. Write numpy code that works in both — e.g. use `np.trapezoid` with the numpy<2 fallback shim `if not hasattr(np, "trapezoid"): np.trapezoid = np.trapz` in the imports cell, and avoid APIs removed in numpy 2.0 (`np.trapz`, `np.in1d`, `np.row_stack`).

## Git

Notebook outputs are stripped on commit via an nbstripout git filter (`.gitattributes` + local git config). In a fresh clone the filter must be re-registered once with `nbstripout --install --attributes .gitattributes`. Never commit notebooks with outputs; local working copies may keep them.
