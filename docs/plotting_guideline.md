# Plotting Guidelines (Julia + Python)

This document defines the plotting standards for the project. It supersedes `docs_legacy/PLOTTING_GUIDE.md` while keeping the same best practices.

## Requirements (must follow)

1. Publication-quality plots.
2. Correct shape/aspect (no distortion).
3. No extra whitespace around figures.
4. All labels and titles use LaTeX and are adjustable.
5. Unified style across all plots.

## Canonical plotting framework

We standardize on Julia for the canonical style (CairoMakie). Python plots must match the same visual style when used.

### Canonical style spec (shared)

- Font: Computer Modern (or closest LaTeX-compatible font).
- Titles: 18-20 pt.
- Axis labels: 16-18 pt.
- Tick labels: 11-12 pt.
- Line width: 1.5-2.0.
- Colormap: plasma (heatmaps) or viridis (if a sequential alternative is needed).
- Grid: light, subtle (alpha <= 0.3).
- Output: vector PDF for publication; high-DPI PNG for previews.

## Julia (CairoMakie) guidelines

Use CairoMakie for publication plots. It handles layout and whitespace reliably.

```julia
using CairoMakie
using LaTeXStrings

function apply_theme()
    set_theme!(Theme(
        font = "Computer Modern",
        fontsize = 14,
        Axis = (
            titlesize = 20,
            xlabelsize = 18,
            ylabelsize = 18,
            xticklabelsize = 12,
            yticklabelsize = 12,
        )
    ))
end

function save_publication(fig, path_pdf; path_png=nothing)
    resize_to_layout!(fig) # remove whitespace
    save(path_pdf, fig)
    if path_png !== nothing
        save(path_png, fig, px_per_unit = 3)
    end
end
```

**Correct shape/aspect**
- For heatmaps: `Axis(..., aspect = DataAspect())`
- For line/scatter: set explicit limits and use `autolimits!(ax)` only after data is final.

**No whitespace**
- Always call `resize_to_layout!(fig)` before saving.

**LaTeX labels**
- Use `LaTeXStrings` and `L"..."` for all labels and titles:
  - `xlabel = L"\\alpha_c"` and `title = L"\\mathrm{Consumption}"`

## Julia (Plots.jl) fallback

Only if Makie is not available. Use explicit margins and fixed limits to avoid whitespace.

```julia
using Plots
using LaTeXStrings
gr()

default(
    fontfamily = "Computer Modern",
    framestyle = :box,
    dpi = 300,
    guidefontsize = 18,
    tickfontsize = 12,
    titlefontsize = 20,
    legendfontsize = 12,
    colorbar_tickfontsize = 10,
)
```

## Python (Matplotlib) guidelines

Python plots must match the Julia style spec.

```python
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "mathtext.fontset": "cm",
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "lines.linewidth": 1.5,
})
```

**Correct shape/aspect**
- Heatmaps: `ax.set_aspect("equal", adjustable="box")`
- Always set explicit `xlim/ylim` to data bounds.

**No whitespace**
- Use `fig.tight_layout(pad=0.1)`
- Save with `bbox_inches="tight", pad_inches=0`

**LaTeX labels**
- Use mathtext for portability: `ax.set_xlabel(r"$\\alpha_c$")`
- If full LaTeX is installed, you may enable `mpl.rcParams["text.usetex"] = True`.

## Layout rules (all languages)

- Multi-panel figures must align axes and use consistent limits.
- Use a single shared colorbar if panels share a scale; otherwise label each colorbar clearly.
- Titles should be short; put details in captions or file names.
- Output resolution: 300 DPI for PNG previews; PDF for publication.

## Output locations

- Diagnostics: `tutorials/runs/<date>/<experiment_id>/plots/`
- Publication-ready: `figures/paper/`
