# GUIDELINES.md

The specification every notebook in this repository follows. Read it before creating or editing a notebook.

The repository turns the videos of Coursera's probability and statistics course into educational notebooks, one notebook per video, in `coursera/`:

- `00_introduction_to_probability/` … `07_hypothesis_testing/` — the lessons, one numbered folder per lesson.
- `labs/` — the course's own labs and assignments, kept as delivered (they do not follow this spec).

A notebook is not a transcript: it restructures the video's content so the learner can **understand**, **see** and **apply** the concept.

---

## Golden Rule

Every notebook should help the learner **understand**, **see** and **apply** the concept — every idea is computed, simulated, plotted or checked, not only stated.

---

## Teaching Style

### Tone

- Clear, structured, precise.
- Beginner-friendly but not simplistic.
- Practical: probabilities are computed exactly *and* checked by simulation where possible.

### Explain concepts in layers

For each topic:

1. Intuition, usually from the video's own example
2. Formal definition
3. Worked examples, by hand
4. Python implementation
5. Visual explanation
6. Exercises with solutions
7. Summary

### Build on what came before

Refer to earlier notebooks explicitly and by name ("the binomial distribution of `03_binomial_distribution.ipynb`", "Bayes' formula from Lesson 1"), with relative links where it helps. Never promise a later topic as "coming soon": name and link the notebook, or leave the promise out.

---

## Notebook Structure

Every lesson notebook has these sections, in this order, with these numbered headings.

### Title cell

`# Title` and a paragraph describing what the notebook teaches, ending with the video it is based on: "It is based on the fifth video of Lesson 3 (Describing Distributions)."

### 1. Introduction

- A motivating example, usually the video's.
- **Why this matters** — bullets on why the topic matters and where it shows up.
- **After completing this notebook you will be able to** — concrete skills.

### 2. Theory

Markdown with LaTeX, in subsections. Definitions, properties and derivations, each motivated before it is stated.

### 3. Worked Examples

Small numerical examples (`### Example 1: …`), computed step by step by hand with every number shown. Section 4 reproduces them in code where possible.

### 4. Python Examples

Subsections, each a short markdown cell saying what the code does and why, followed by the code: exact computation, simulation, and a check that the two agree. Imports and setup come first.

### 5. Visualizations

Subsections, each with a markdown cell that says what the plot shows and what to look for. The section ends with the concept sheet (see *Concept Sheets*):

```markdown
### The whole story on one page

Everything above in a single sheet: …

<img src="img/NN_name.png" alt="Concept sheet for this notebook" width="900">
```

### 6. Exercises

Five or six exercises in three levels, under `### Basic`, `### Intermediate` and `### Advanced`:

- **Basic** — direct application.
- **Intermediate** — multi-step reasoning.
- **Advanced** — interpretation, proof, or building something new.

### 7. Solutions

A full solution for every exercise: an explanation in markdown — the reasoning and what the result shows — followed by the code that confirms it. A solution may embed an illustrated solution image (`img/NN_exK_*.png`).

### 8. Conclusion

A short bullet list of the key results, then a closing sentence that leads into the next notebook's topic.

Lesson overviews (`00_lesson_overview.ipynb`) and the closing survey of Lesson 1 (`15_probability_in_machine_learning.ipynb`) use a lighter structure; keep whatever numbered headings they have in this order.

---

## Libraries

```python
import numpy as np
import pandas as pd            # tables of results, when useful
import matplotlib.pyplot as plt
import sympy as sp             # exact fractions and symbolic derivations, when useful
```

- numpy, matplotlib, pandas and sympy, plus the standard library (`math`, `itertools`, `fractions`, `random`).
- No scipy in the lesson notebooks: critical values, CDFs and tests are computed from formulas or by simulation, so nothing is hidden (`PYTHON.md` collects how). Use other libraries only when the video does.

---

## Checking the Mathematics

A notebook does not only state a result; it checks it.

- **Exact vs simulated**: every probability, expectation or variance computed exactly is also estimated by simulation (with a seeded generator), and the two are compared.
- **Worked examples**: the numbers in section 3 are reproduced by code in section 4 where possible.
- **Identities and bounds**: when the theory promises one (the shortcut formula for the variance, Bayes' rule, a coverage rate), check it numerically.
- **Solutions**: when a solution claims to confirm something, the code must actually exercise it.

---

## Markdown Rules

- Use headings generously, numbered as above.
- Use bullet lists for clarity; keep paragraphs short.
- Use LaTeX for formulas: inline `$ax^2+bx+c$`, display

```markdown
$$
P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}
$$
```

- Use code spans for code, file names and amounts of money.

**Currency dollar signs**: never write a literal `$` (or `\$`, or `&#36;`) in markdown prose — PyCharm's renderer pairs it with the next math `$` and swallows the text between as LaTeX. Write amounts as code spans (`` `$1` ``, `` `$22,000` ``), and keep the `$` symbol out of LaTeX formulas entirely (write `= 5`, not `= \$5`; the surrounding prose carries the currency).

---

## Prose That Matches the Outputs

Every number and every claim in the prose must agree with what the code prints and plots.

- After changing code, re-execute and reread every sentence that describes its output.
- Seed every random generator (`np.random.default_rng(42)`), and quote simulated numbers only from seeded runs; where a different seed would change a digit, prefer "about 0.5".
- Check the direction of every comparison against the plot.

---

## Code Rules

- Every code cell should run independently where practical, given the imports cell.
- Prefer readable variable names; use comments sparingly but clearly.
- Avoid unnecessary abstraction and dense one-liners.

Good:

```python
x = np.linspace(-5, 5, 400)
y = x**2
```

Avoid:

```python
a=np.linspace(-5,5,400);b=a**2
```

### numpy 1.x and 2.x

The notebooks are executed under numpy 1.x (Anaconda) and run interactively under numpy 2.x (the PyCharm virtualenv). Write code that works in both:

- if the notebook uses `np.trapezoid`, keep the shim in the imports cell:

  ```python
  # numpy < 2 fallback: np.trapezoid was called np.trapz
  if not hasattr(np, "trapezoid"):
      np.trapezoid = np.trapz
  ```

- avoid APIs removed in numpy 2.0: `np.trapz`, `np.in1d`, `np.row_stack`.

---

## Visualization Rules

Use matplotlib.

- A readable figure size
- A title and axis labels
- A grid where it helps reading values
- A legend whenever there is more than one series
- Simulated and exact results in the same plot when both exist (a histogram against the exact pmf or pdf)

Template:

```python
plt.figure(figsize=(8, 5))
plt.plot(x, y, label="f(x)")
plt.title("Function Plot")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
```

---

## Concept Sheets

Every lesson notebook except the lesson overview embeds a one-page concept sheet, `<lesson>/img/<name>.png` (1600 × 1000). The sheets are generated by `scripts/make_lesson*_concept_images.py`, one script per lesson, with a shared style in `scripts/viz_style.py`. Each script recomputes every number on its sheets from the notebook's data and seeds and asserts it against the value the notebook prints. Committed notebooks carry no outputs, so those values are copied into the script as constants.

After changing a number or a phrase that a sheet shows, update those values in the script and rerun it.

---

## Formula References

`FORMULAS.md` (every formula of the course) and `PYTHON.md` (how each is computed in the notebooks) link to the notebooks that derive them. When a notebook adds or changes a formula, update the references and rebuild the PDFs with `./build_pdfs.sh`.

---

## Quality Checklist

Before finishing:

- The notebook JSON is valid (`nbformat.validate`).
- The notebook executes end to end without errors.
- All cells render; math formatting is correct; there are no literal `$` amounts in prose.
- Every number and claim in the prose matches the outputs.
- Exact results are checked by simulation, as described in *Checking the Mathematics*.
- Every internal reference ("Example 2", "section 4") points to the right place, and every link resolves.
- The title cell names the video; the Conclusion leads into the next notebook.
- Every solution has explanatory prose.
- The concept sheet is up to date, and `FORMULAS.md` / `PYTHON.md` if a formula changed.
- Outputs are not committed (an nbstripout filter strips them; see `README.md`).
