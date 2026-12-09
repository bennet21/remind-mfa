"""Figure 3: a quantity of the reconciled model runs over time, for all scenarios.

Lines of the five SSPs and of the Ambitious / Pragmatic Circularity variants of SSP1 / SSP2 (dashed
in their parent SSP colour, with a light band between each SSP and its circularity variant). The
historical period is a black line; a vertical dashed line marks the last historical year.

Quantities (`helpers.QUANTITIES`, from `helpers.load_regional_series`): cement and clinker
production, cement demand (consumption-based, including construction losses) and process emissions
(attributed to the consuming region), each in total or per capita.

Region layouts (`LAYOUTS`, see region_layouts.py): "single" (one panel per region of
`SINGLE_REGIONS`: None for the World, an aggregated, H12 or model region, e.g. a country with the
GTAP 155 regions), "agg" (the World and the five aggregated regions; SSP2 and Ambitious
Circularity are labelled at their lines in the World panel), "h12" and "h12_world" (the World on
top, labelled at the line ends instead of a legend). The other layouts have a legend right of
the panels.

With `SHOW_VALIDATION`, the baseline projections of the validation data (literature) are added as
grey markers, for quantities that have validation data (cement demand, in total only).

Each figure is made once per build-up step of `STEPS` (e.g. for slides): SSP2 only, the five SSPs,
and all scenarios ("full", with the circularity variants and their bands). The axes are the same
in all steps; the file names of the first steps end in `_step<number>_<step>`.

Run from the repository root:
    uv run --no-sync python scritps_figures/03_scenario_timeseries.py
"""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import hex_to_rgb

from constants import (
    FIGURES_DIR,
    LAST_HISTORICAL_YEAR,
    MAIN_SCENARIO,
    REGION_MAPPING,
    SCENARIOS,
    SSP_COLORS,
    SSP_DASHES,
    SSP_LABELS,
    TRANSPARENT,
)
from helpers import QUANTITIES, Quantity, load_regional_series, model_to_h12_mapping
from region_layouts import (
    Region,
    RegionLayout,
    TimeRange,
    WorldOnTopLayout,
    make_layouts,
    member_regions,
)

# Quantities to plot (keys of QUANTITIES), and whether in total (False) and/or per capita (True).
QUANTITY_KEYS = ["cement_production", "clinker_production", "cement_demand", "process_emissions"]
PER_CAPITA = [False, True]
# Region layouts to plot (see region_layouts.LAYOUT_NAMES).
LAYOUTS = ["single", "agg", "h12", "h12_world"]
# Regions of the "single" layout: None for the World, or an aggregated, H12 or model region.
SINGLE_REGIONS: list[str | None] = [None]
# Whether to add the validation data (where the quantity has any).
SHOW_VALIDATION = True
# Shown period as (first year, last year); None keeps the default of the layout, e.g.
# (None, 2025) for the historical period only. Constrained figures get the period in their name.
TIME_RANGE: tuple[int | None, int | None] = (None, None)
# Build-up steps: scenarios shown in each step, and the steps to plot.
SCENARIO_STEPS = {
    "ssp2": ["SSP2"],
    "ssps": ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"],
    "full": SCENARIOS,
}
STEPS = ["ssp2", "ssps", "full"]
# Step whose figures keep the plain file name (without step suffix).
FULL_STEP = "full"
# Region resolution of the model runs: the global setting, replace it here to override.
RUN_REGION_MAPPING = REGION_MAPPING

GT_PER_T = 1e-9
GT_PER_MT = 1e-3
BAND_OPACITY = 0.15
LINE_WIDTH = 2
# Right margin (px) of the layouts with a legend, wide enough for its widest entry, so that the
# plot area is the same in all build-up steps.
LEGEND_MARGIN = 290
LEGEND_FONT_SIZE = 12
# "h12_world" layout: year and offset (px) of the label of the historical line, and minimum
# vertical distance of the scenario labels at the line ends (share of the y-axis range).
HISTORICAL_LABEL = (1960, (-40, -40))
LABEL_MIN_GAP = 0.085
# Scenarios labelled within the World panel, next to their line, instead of at its right end:
# label text, year and offset (px) of the label from the line, which connects them by a thin line.
# Without offset (None), the label is placed just above the line.
INLINE_LABELS: dict[str, tuple[str, int, tuple[int, int] | None]] = {"SSP2": ("SSP2", 2065, None)}
# "agg" layout: scenarios labelled in the World panel, with label text, year and offset (px) of
# the label from the line, which connects them by a thin line, and the font size of these labels.
AGG_INLINE_LABELS = {
    "SSP2": ("SSP2", 2062, (30, -55)),
    "SSP1_CE": ("Ambitious Circularity", 2040, (40, 95)),
}
AGG_LABEL_FONT_SIZE = 14
LABEL_LINE_COLOR = "rgba(0,0,0,0.35)"

# Validation data: baseline scenario, marker symbol and legend label of each source, the years
# marked (if available), and the sources whose projection is also drawn as a line.
VALIDATION_FILE = Path("data_in/validation/validation.mif")
VALIDATION_SOURCES = {
    "Arp et al 2026": ("SSP2 Baseline (BL)", "circle-open", "Arp et al. (2026), SSP2 Baseline"),
    "IEA WEO 2026": ("Stated Policies", "diamond-open", "IEA (2026), Stated Policies"),
    "WCA 2024": ("BAU", "square-open", "WCA (2024), Business as usual"),
}
VALIDATION_YEARS = [2035, 2050, 2100]
# Region resolution of the validation data (independent of the model runs).
VALIDATION_REGION_MAPPING = "gtap155"
VALIDATION_LINE_SOURCES = {"Arp et al 2026"}
VALIDATION_COLOR = "rgba(80,80,80,0.7)"
VALIDATION_MARKER_SIZE = 7


@cache
def regional_series(scenario: str) -> dict:
    return load_regional_series(scenario, RUN_REGION_MAPPING)


class ScenarioSeries:
    """A quantity of all scenarios in any region, in total (Gt) or per capita (t/cap)."""

    def __init__(self, quantity: Quantity, per_capita: bool):
        self.per_capita = per_capita
        self.h12_of = model_to_h12_mapping(RUN_REGION_MAPPING)
        self.values: dict[str, np.ndarray] = {}
        self.population: dict[str, np.ndarray] = {}
        for scenario in SCENARIOS:
            series = regional_series(scenario)
            values, population = series[quantity.key], series["population"]
            if values.dims.letters != ("t", "r") or population.dims != values.dims:
                raise ValueError(f"{quantity.key} and population must both have dims (t, r).")
            self.values[scenario] = values.values
            self.population[scenario] = population.values
        self.time = np.array(values.dims["t"].items)
        self.regions = np.array([str(region) for region in values.dims["r"].items])

    def __call__(self, scenario: str, region: Region = None) -> np.ndarray:
        members = np.isin(self.regions, member_regions(region, self.h12_of))
        total = self.values[scenario][:, members].sum(axis=1)
        if self.per_capita:
            return total / self.population[scenario][:, members].sum(axis=1)
        return total * GT_PER_T


@cache
def read_validation(variable: str) -> pd.DataFrame:
    """Baseline projections (Gt) of the validation sources for `variable`, indexed by source and
    region (regions of VALIDATION_REGION_MAPPING and the World), with one column per year."""
    data = pd.read_csv(VALIDATION_FILE, sep=";", na_values="N/A")
    is_baseline = pd.Series(
        [
            model in VALIDATION_SOURCES and scenario == VALIDATION_SOURCES[model][0]
            for model, scenario in zip(data["Model"], data["Scenario"])
        ],
        index=data.index,
    )
    data = data[(data["Variable"] == variable) & is_baseline]
    years = [column for column in data.columns if column.isdigit()]
    data = data.set_index(["Model", "Region"])[years] * GT_PER_MT
    data.columns = [int(year) for year in years]
    return data


def validation_values(variable: str, source: str, region: Region) -> pd.Series:
    """Projection of a validation source for a region: the sum over the source regions that make
    up `region`, in the years where all of them have a value. Empty if a region is missing."""
    data = read_validation(variable)
    if region is None:
        members = ["World"]
    else:
        members = member_regions(region, model_to_h12_mapping(VALIDATION_REGION_MAPPING))
    keys = [(source, member) for member in members]
    if not all(key in data.index for key in keys):
        return pd.Series(dtype=float)
    return data.loc[keys].sum(min_count=len(keys)).dropna()


def spread_labels(targets: list[float], min_gap: float) -> list[float]:
    """Label positions close to `targets` and at least `min_gap` apart."""
    order = sorted(range(len(targets)), key=lambda index: targets[index])
    positions = [targets[index] for index in order]
    for _ in range(200):
        moved = False
        for index in range(len(positions) - 1):
            overlap = min_gap - (positions[index + 1] - positions[index])
            if overlap > 1e-9:
                positions[index] -= overlap / 2
                positions[index + 1] += overlap / 2
                moved = True
        if not moved:
            break
    spread = [0.0] * len(targets)
    for position, index in zip(positions, order):
        spread[index] = position
    return spread


def save(fig: go.Figure, output_name: str, width: int, height: int):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = (FIGURES_DIR / output_name).with_suffix(".png")
    fig.write_image(png_path, width=width, height=height, scale=3)
    print(f"Saved figure to: {png_path}")


class ScenarioFigure:
    """Figures of one quantity, in total or per capita, in the layouts of `LAYOUTS`."""

    def __init__(self, quantity: Quantity, per_capita: bool, show_validation: bool):
        self.series = ScenarioSeries(quantity, per_capita)
        self.time = self.series.time
        self.ylabel = quantity.label(per_capita)
        self.file_stem = f"fig3_{quantity.key}" + ("_per_capita" if per_capita else "")
        has_validation = show_validation and not per_capita
        self.validation_variable = quantity.validation_variable if has_validation else None
        # validation variable of the figure being drawn (None if it ends before the projections)
        self.shown_validation = self.validation_variable
        self.step = FULL_STEP

    @property
    def shown(self) -> list[str]:
        """Scenarios drawn in the current build-up step."""
        return SCENARIO_STEPS[self.step]

    def output_name(self, layout_name: str) -> str:
        name = f"{self.file_stem}_{layout_name}"
        if self.step == FULL_STEP:
            return name
        return f"{name}_step{list(SCENARIO_STEPS).index(self.step) + 1}_{self.step}"

    # traces

    def add_traces(self, fig: go.Figure, region: Region, showlegend: bool, position: dict):
        """Bands, historical line, scenario lines and validation data of a region."""
        self.add_ce_bands(fig, region, position)
        historical = self.time <= LAST_HISTORICAL_YEAR
        future = self.time >= LAST_HISTORICAL_YEAR
        fig.add_trace(
            go.Scatter(
                x=self.time[historical],
                y=self.series(MAIN_SCENARIO, region)[historical],
                mode="lines",
                line={"color": "black", "width": LINE_WIDTH},
                name="Historical",
                showlegend=showlegend,
            ),
            **position,
        )
        for scenario in self.shown:
            fig.add_trace(
                go.Scatter(
                    x=self.time[future],
                    y=self.series(scenario, region)[future],
                    mode="lines",
                    line={
                        "color": SSP_COLORS[scenario],
                        "width": LINE_WIDTH,
                        "dash": SSP_DASHES[scenario],
                    },
                    name=SSP_LABELS[scenario],
                    legendgroup=scenario,
                    showlegend=showlegend,
                ),
                **position,
            )
        self.add_validation(fig, region, showlegend, position)

    def add_ce_bands(self, fig: go.Figure, region: Region, position: dict):
        """Light band between each shown SSP and its circularity variant, in the SSP colour."""
        for scenario in self.shown:
            ce_scenario = f"{scenario}_CE"
            if ce_scenario not in self.shown:
                continue
            base = self.series(scenario, region)
            circular = self.series(ce_scenario, region)
            red, green, blue = hex_to_rgb(SSP_COLORS[scenario])
            fig.add_trace(
                go.Scatter(
                    x=[*self.time, *self.time[::-1]],
                    y=[*base, *circular[::-1]],
                    mode="lines",
                    fill="toself",
                    fillcolor=f"rgba({red},{green},{blue},{BAND_OPACITY})",
                    line={"width": 0},
                    hoverinfo="skip",
                    legendgroup=ce_scenario,
                    showlegend=False,
                ),
                **position,
            )

    def add_validation(self, fig: go.Figure, region: Region, showlegend: bool, position: dict):
        """Grey markers of the validation projections in VALIDATION_YEARS; those of
        VALIDATION_LINE_SOURCES are also drawn as a thin line over all years they cover. The
        legend entries are marked by meta="validation legend"."""
        if self.shown_validation is None:
            return
        marker = {
            "size": VALIDATION_MARKER_SIZE,
            "color": VALIDATION_COLOR,
            "line": {"width": 1.2, "color": VALIDATION_COLOR},
        }
        line = {"color": VALIDATION_COLOR, "width": 1, "dash": "dot"}
        for source, (_, symbol, label) in VALIDATION_SOURCES.items():
            values = validation_values(self.shown_validation, source, region)
            if values.empty:
                continue
            marked = values[values.index.isin(VALIDATION_YEARS)]
            has_line = source in VALIDATION_LINE_SOURCES
            common = {"name": label, "legendgroup": f"validation {source}", "hoverinfo": "skip"}
            if has_line:
                fig.add_trace(
                    go.Scatter(
                        x=list(values.index),
                        y=values.values,
                        mode="lines",
                        line=line,
                        showlegend=False,
                        **common,
                    ),
                    **position,
                )
                # legend entry only, showing line and marker
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="lines+markers",
                        line=line,
                        marker=marker | {"symbol": symbol},
                        meta="validation legend",
                        showlegend=showlegend,
                        **common,
                    ),
                    **position,
                )
            fig.add_trace(
                go.Scatter(
                    x=list(marked.index),
                    y=marked.values,
                    mode="markers",
                    marker=marker | {"symbol": symbol},
                    # markers at the last year are not cut off at the edge of the panel
                    cliponaxis=False,
                    meta=None if has_line else "validation legend",
                    showlegend=showlegend and not has_line,
                    **common,
                ),
                **position,
            )

    def y_max(self, region: Region, years: tuple[int, int]) -> float:
        """Upper end of the y-axis of a panel showing `years` (first, last), covering all
        scenarios (also those not shown in the current step, so that the axes are the same in all
        steps) and the validation data."""
        shown = (self.time >= years[0]) & (self.time <= years[1])
        maxima = [float(self.series(scenario, region)[shown].max()) for scenario in SCENARIOS]
        if self.shown_validation is not None:
            for source in VALIDATION_SOURCES:
                values = validation_values(self.shown_validation, source, region)
                values = values[(values.index >= years[0]) & (values.index <= years[1])]
                if not values.empty:
                    maxima.append(float(values.max()))
        return 1.05 * max(maxima)

    # labels

    def value(self, scenario: str, year: int) -> float:
        """World value of a scenario in a year."""
        return float(self.series(scenario)[list(self.time).index(year)])

    def add_line_labels(self, fig: go.Figure, years: tuple[int, int], font_size: int):
        """Labels instead of a legend for the World panel (axes x, y) showing `years` (first,
        last): the historical line is labelled directly, the scenarios next to their line
        (INLINE_LABELS) or at the end of the shown period, connected by thin lines. Labels of
        years outside the shown period are left out."""
        first_year, last_year = years
        line_style = {"arrowhead": 0, "arrowwidth": 0.6, "arrowcolor": LABEL_LINE_COLOR}
        year, (offset_x, offset_y) = HISTORICAL_LABEL
        if first_year <= year <= min(last_year, LAST_HISTORICAL_YEAR):
            fig.add_annotation(
                x=year,
                y=self.value(MAIN_SCENARIO, year),
                ax=offset_x,
                ay=offset_y,
                text="Historical",
                showarrow=True,
                standoff=2,
                font={"size": font_size, "color": "black"},
                **line_style,
            )
        if last_year <= LAST_HISTORICAL_YEAR:
            return
        for scenario, (text, year, offset) in INLINE_LABELS.items():
            if scenario not in self.shown or not first_year <= year <= last_year:
                continue
            if offset is None:
                label_style = {"showarrow": False, "yanchor": "bottom", "yshift": 6}
            else:
                label_style = {
                    "showarrow": True,
                    "ax": offset[0],
                    "ay": offset[1],
                    "standoff": 2,
                    **line_style,
                }
            fig.add_annotation(
                x=year,
                y=self.value(scenario, year),
                text=text,
                font={"size": font_size, "color": SSP_COLORS[scenario]},
                **label_style,
            )
        end_year = last_year
        end_labelled = [scenario for scenario in self.shown if scenario not in INLINE_LABELS]
        targets = [self.value(scenario, end_year) for scenario in end_labelled]
        positions = spread_labels(targets, LABEL_MIN_GAP * self.y_max(None, years))
        label_x = end_year + 0.03 * (end_year - first_year)
        for scenario, target, label_y in zip(end_labelled, targets, positions):
            fig.add_annotation(
                x=end_year,
                y=target,
                ax=label_x,
                ay=label_y,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text=SSP_LABELS[scenario],
                xanchor="left",
                showarrow=True,
                standoff=2,
                font={"size": font_size, "color": SSP_COLORS[scenario]},
                **line_style,
            )

    def add_agg_inline_labels(self, fig: go.Figure, years: tuple[int, int]):
        """Labels of the shown scenarios of AGG_INLINE_LABELS in the World panel (axes x, y),
        if their year is within `years` (first, last)."""
        for scenario, (text, year, (offset_x, offset_y)) in AGG_INLINE_LABELS.items():
            if scenario not in self.shown or not years[0] <= year <= years[1]:
                continue
            fig.add_annotation(
                x=year,
                y=self.value(scenario, year),
                ax=offset_x,
                ay=offset_y,
                text=text,
                showarrow=True,
                arrowhead=0,
                arrowwidth=0.6,
                arrowcolor=LABEL_LINE_COLOR,
                standoff=2,
                font={"size": AGG_LABEL_FONT_SIZE, "color": SSP_COLORS[scenario]},
            )

    def add_validation_key(self, fig: go.Figure, font_size: int):
        """Legend of the validation data only, in the upper left corner of the World panel."""
        fig.for_each_trace(
            lambda trace: trace.update(showlegend=True),
            selector=lambda trace: trace.meta == "validation legend" and trace.xaxis == "x",
        )
        fig.update_layout(
            showlegend=self.shown_validation is not None,
            legend={
                "x": fig.layout.xaxis.domain[0] + 0.01,
                "xanchor": "left",
                "y": fig.layout.yaxis.domain[1] - 0.005,
                "yanchor": "top",
                "title": {"text": "Literature projections", "font": {"size": font_size}},
                "font": {"size": font_size, "color": "rgb(80,80,80)"},
                "bgcolor": TRANSPARENT,
            },
        )

    # figure

    def plot(self, layout: RegionLayout):
        """The figure in a region layout. The World panel of the "h12_world" layout is labelled at
        the line ends and holds the key of the validation data; the other layouts have a legend
        right of the panels."""
        fig = layout.make_figure()
        labelled_world = isinstance(layout, WorldOnTopLayout)
        # the validation data are projections, left out of figures of the historical period only
        has_future = layout.last_year > LAST_HISTORICAL_YEAR
        self.shown_validation = self.validation_variable if has_future else None
        for index, panel in enumerate(layout.panels):
            showlegend = index == 0 and not labelled_world
            self.add_traces(fig, panel.region, showlegend, panel.position)
            years = (layout.first_year(panel), layout.last_year)
            fig.update_yaxes(range=[0, self.y_max(panel.region, years)], **panel.position)
        world_years = (layout.first_year(layout.panels[0]), layout.last_year)
        margin = dict(layout.margin)
        if labelled_world:
            self.add_line_labels(fig, world_years, layout.fonts.label)
            self.add_validation_key(fig, layout.fonts.tick)
        else:
            margin["r"] = LEGEND_MARGIN
            # anchored at the top, so that the entries stay in place in the build-up steps
            fig.update_layout(
                legend={
                    "x": 1.01,
                    "xanchor": "left",
                    "y": 1,
                    "yanchor": "top",
                    "font": {"size": LEGEND_FONT_SIZE},
                }
            )
            if layout.framed_world:
                self.add_agg_inline_labels(fig, world_years)
        width, height = layout.finish(fig, self.ylabel, margin)
        save(fig, self.output_name(layout.name), width, height)


def main():
    layouts = make_layouts(LAYOUTS, SINGLE_REGIONS, TimeRange(*TIME_RANGE))
    for key in QUANTITY_KEYS:
        for per_capita in PER_CAPITA:
            figure = ScenarioFigure(QUANTITIES[key], per_capita, SHOW_VALIDATION)
            for step in STEPS:
                figure.step = step
                for layout in layouts:
                    figure.plot(layout)
    print("END")


if __name__ == "__main__":
    main()
