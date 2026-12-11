"""Figure 14: time series of the in-use stock per capita before and after the reconciliation.

The figure shows the concrete stock (product mass) in residential and commercial buildings, the
quantity compared by the reconciliation, as estimated by
- top-down, prior (input parameters; the previous REMIND-MFA) and reconciled: in-use stock of the
  stock-driven top-down MFA
- bottom-up, prior and reconciled: stock from the floorspace inflow (inflow-driven)
- combined: stock of the final MFA used by the model, which follows the reconciled top-down stock
  in the historical period and transitions to the reconciled bottom-up stock in the future.
In addition, it shows the top-down stock of the other uses (concrete in industrial buildings and
civil engineering, and all mortar; product mass), prior and reconciled. The final MFA uses its
reconciled estimate.

Colors follow figure 10 (top-down red, bottom-up blue), the other uses are grey. The combined
stock is a thick black line underneath the estimates. The prior estimates end in the last
historical year; the reconciled ones are extended into the future, dashed where the model does
not use them.

Region layouts (`LAYOUTS`, see region_layouts.py), with the regions of `SINGLE_REGIONS` for the
"single" layout. In the "single" layout, the lines are labelled at their right end, the other
layouts have a legend right of the panels.

Each figure is made once per build-up step of `STEPS` (e.g. for slides), all with the same axes:
first the prior estimates until the last historical year (bottom-up, other uses, top-down, then
the reconciled ones, with the prior ones faded), then the reconciled estimates extended into the
future step by step, with the combined stock. The last step ("full") keeps the plain file name,
the others end in `_step<number>_<step>`.

Uses the scenario MAIN_SCENARIO on the region level RUN_REGION_MAPPING. The data is extracted from
a model run that computes the top-down and bottom-up MFA once with the input and once with the
output parameters of the reconciliation. The reconciliation result is read from its cache
(`<export.path>/cache/cement_reconciliation_<region mapping>.pickle`) if possible.

Run from the repository root:
    uv run --no-sync python scritps_figures/14_stock_reconciliation_timeseries.py
"""

import copy
import pickle
from dataclasses import dataclass

import flodym as fd
import numpy as np
import plotly.graph_objects as go

from constants import (
    FIGURES_DIR,
    LAST_HISTORICAL_YEAR,
    MAIN_SCENARIO,
    PATH_CEMENT,
    figure_cache_dir,
)
from helpers import cache_is_valid, model_to_h12_mapping, save_pickle, with_short_item_names
from region_layouts import (
    Region,
    RegionLayout,
    SinglePanelLayout,
    TimeRange,
    make_layouts,
    member_regions,
)

from generate_data import build_cfg
from remind_mfa.common.common_model import CommonModel
from remind_mfa.common.helpers import init_model

# Region layouts to plot (see region_layouts.LAYOUT_NAMES).
LAYOUTS = ["single", "agg"]
# Regions of the "single" layout: None for the World, or an aggregated, H12 or model region.
SINGLE_REGIONS: list[str | None] = [None]
# Shown period as (first year, last year); None keeps the default of the layout.
TIME_RANGE: tuple[int | None, int | None] = (2000, 2100)
# Build-up steps to plot (names of BUILD_UP_STEPS).
STEPS = [
    "prior_bottom_up",
    "prior_other_uses",
    "prior_top_down",
    "reconciliation",
    "future_bottom_up",
    "future_top_down",
    "future_combined",
    "full",
]
# Region resolution of the model run. Overrides constants.REGION_MAPPING: the stock computation
# runs out of memory with the GTAP 155 regions. With "gtap155", single countries can be shown.
RUN_REGION_MAPPING = "h12"

# Residential and commercial building end uses on the top-down (u), extended (e) and bottom-up
# (b) end-use dimensions.
BUILDING_END_USES = {"u": ["Res", "Com"], "e": ["RS", "RM", "Com"], "b": ["RS", "RM", "Com"]}

# Colors of figure 10: red for top-down, blue for bottom-up; prior estimates are faded once the
# reconciled ones are shown.
TD_COLOR = (178, 24, 43)
BU_COLOR = (33, 102, 172)
OTHER_COLOR = (110, 110, 110)
FADED_ALPHA = 0.45
LINE_WIDTH = 2
COMBINED_NAME = "Combined"
COMBINED_COLOR = "black"
COMBINED_LINE_WIDTH = 4.5
YLABEL = "In-use stock (t/capita)"
Y_PADDING = 1.05

# "single" layout: line labels at the right end, minimum vertical distance between two labels
# (share of the y-axis range), font size, distance of the labels from the line ends (share of the
# shown period) and the right margin (px) that holds them.
LABEL_MIN_GAP = 0.07
LABEL_FONT_SIZE = 13
LABEL_OFFSET = 0.02
LABEL_MARGIN = 200
LABEL_LINE_COLOR = "rgba(0,0,0,0.4)"
# Other layouts: right margin (px) of the legend and its font size.
LEGEND_MARGIN = 230
LEGEND_FONT_SIZE = 12


@dataclass(frozen=True)
class Series:
    """An estimate of the stock.

    Attributes:
        name: Name in the labels and the legend.
        rgb: Colour.
        prior: Whether it is a prior (pre-reconciliation) estimate.
        used_in_future: Whether the final MFA uses it in the future (solid there, else dashed).
    """

    name: str
    rgb: tuple[int, int, int]
    prior: bool
    used_in_future: bool

    def color(self, faded: bool) -> str:
        alpha = FADED_ALPHA if faded and self.prior else 1.0
        red, green, blue = self.rgb
        return f"rgba({red},{green},{blue},{alpha:.3f})"


SERIES = {
    "td_pre": Series("Top-down, prior", TD_COLOR, prior=True, used_in_future=False),
    "bu_pre": Series("Bottom-up, prior", BU_COLOR, prior=True, used_in_future=False),
    "other_pre": Series("Other uses, prior", OTHER_COLOR, prior=True, used_in_future=False),
    "td_post": Series("Top-down, reconciled", TD_COLOR, prior=False, used_in_future=False),
    "bu_post": Series("Bottom-up, reconciled", BU_COLOR, prior=False, used_in_future=False),
    "other_post": Series("Other uses, reconciled", OTHER_COLOR, prior=False, used_in_future=True),
}
PRIOR_KEYS = ("bu_pre", "other_pre", "td_pre")
RECONCILED_KEYS = ("bu_post", "td_post", "other_post")
ALL_KEYS = (*PRIOR_KEYS, *RECONCILED_KEYS)


@dataclass(frozen=True)
class Step:
    """A build-up step: the parts of the figure that are drawn.

    Attributes:
        shown: Estimates that are drawn.
        labelled: Estimates (and "combined") that are labelled or in the legend.
        extended: Reconciled estimates drawn into the future; the others end in the last
            historical year.
        faded: Whether the prior estimates are faded.
        show_combined: Whether the combined stock (used by the model) is drawn.
    """

    shown: tuple[str, ...]
    labelled: tuple[str, ...]
    extended: tuple[str, ...] = ()
    faded: bool = False
    show_combined: bool = False


BUILD_UP_STEPS = {
    "prior_bottom_up": Step(("bu_pre",), ("bu_pre",)),
    "prior_other_uses": Step(("bu_pre", "other_pre"), ("bu_pre", "other_pre")),
    "prior_top_down": Step(PRIOR_KEYS, PRIOR_KEYS),
    "reconciliation": Step(ALL_KEYS, RECONCILED_KEYS, faded=True),
    "future_bottom_up": Step(ALL_KEYS, ("bu_post",), ("bu_post",), faded=True),
    "future_top_down": Step(
        ALL_KEYS, ("bu_post", "td_post"), ("bu_post", "td_post"), faded=True
    ),
    "future_combined": Step(
        ALL_KEYS,
        ("bu_post", "td_post", "combined"),
        ("bu_post", "td_post"),
        faded=True,
        show_combined=True,
    ),
    "full": Step(
        ALL_KEYS, (*RECONCILED_KEYS, "combined"), RECONCILED_KEYS, faded=True, show_combined=True
    ),
}
# Step whose figures keep the plain file name, and the step that sets the axes of all steps.
FULL_STEP = "full"


def reconciliation_cache():
    return PATH_CEMENT / "cache" / f"cement_reconciliation_{RUN_REGION_MAPPING}.pickle"


def figure_cache():
    # a dict of arrays rather than a StockTimeseriesData, so that loading the cache does not
    # depend on the name of this module
    return figure_cache_dir(MAIN_SCENARIO, RUN_REGION_MAPPING) / "stock_timeseries_arrays.pickle"


# data


@dataclass
class StockTimeseriesData:
    """In-use stocks (product mass, t), dims (t, r).

    Attributes:
        td_pre: Top-down concrete stock in residential and commercial buildings with the
            pre-reconciliation parameters.
        bu_pre: Bottom-up concrete stock with the pre-reconciliation parameters.
        td_post: Top-down concrete stock in residential and commercial buildings with the
            reconciled parameters.
        bu_post: Bottom-up concrete stock with the reconciled parameters.
        used: Concrete stock in residential and commercial buildings of the final (combined) MFA.
        other_pre: Other top-down stock with the pre-reconciliation parameters.
        other_post: Other top-down stock with the reconciled parameters.
        other_used: Other stock of the final (combined) MFA.
        population: Population, dims (t, r).
    """

    td_pre: fd.FlodymArray
    bu_pre: fd.FlodymArray
    td_post: fd.FlodymArray
    bu_post: fd.FlodymArray
    used: fd.FlodymArray
    other_pre: fd.FlodymArray
    other_post: fd.FlodymArray
    other_used: fd.FlodymArray
    population: fd.FlodymArray


def sum_items(array: fd.FlodymArray, letter: str, items: list[str]) -> fd.FlodymArray:
    """Sum an array over the given items of dimension `letter`, leaving dims (t, r)."""
    total = array[{letter: items[0]}].sum_to(("t", "r"))
    for item in items[1:]:
        total = total + array[{letter: item}].sum_to(("t", "r"))
    return total


def building_concrete(stock: fd.FlodymArray) -> fd.FlodymArray:
    """Concrete stock of an MFA stock array in residential and commercial buildings, dims (t, r)."""
    stock = with_short_item_names(stock)
    if "m" in stock.dims.letters:
        stock = stock[{"m": "concrete"}]
    letter = next(letter for letter in BUILDING_END_USES if letter in stock.dims.letters)
    return sum_items(stock, letter, BUILDING_END_USES[letter])


def other_stock(stock: fd.FlodymArray) -> fd.FlodymArray:
    """Stock of an MFA stock array outside of the concrete in residential and commercial
    buildings (product mass), dims (t, r)."""
    return stock.sum_to(("t", "r")) - building_concrete(stock)


def run_projection(model, parameters: dict[str, fd.Parameter]):
    """Top-down and bottom-up future MFA with the given historical parameters, following
    `CementModel.run_with_reconciliation`."""
    model.parameters = copy.deepcopy(parameters)
    model.calculate_derived_parameters()
    model.historical_mfa = model.make_mfa(historical=True)
    model.historical_mfa.compute()
    trade_set = model.historical_mfa.trade_set
    model.extrapolate_parameters()

    td_mfa = model.make_mfa(historical=False)
    td_mfa.compute(model.get_long_term_stock(), trade_set)
    bu_mfa = model.make_bottom_up_mfa()
    bu_mfa.compute(td_mfa.stocks["use"], trade_set)
    return td_mfa, bu_mfa


def extract_figure_data() -> StockTimeseriesData:
    """Run the cement model up to the reconciliation and project the stocks with the input and
    the output parameters of the reconciliation."""
    cfg = build_cfg(MAIN_SCENARIO, reconcile=True, region_mapping=RUN_REGION_MAPPING)
    model = init_model(cfg=cfg)
    CommonModel.run(model, future=False)
    model.parameters = model.historical_parameters
    model.reconcile_parameters()
    reconciliation = model.parameter_reconciliation

    td_pre, bu_pre = run_projection(model, reconciliation.input_prms)
    td_post, bu_post = run_projection(model, reconciliation.output_prms)
    return StockTimeseriesData(
        td_pre=building_concrete(td_pre.stocks["use"].stock),
        bu_pre=building_concrete(bu_pre.stocks["bu_use"].stock),
        td_post=building_concrete(td_post.stocks["use"].stock),
        bu_post=building_concrete(bu_post.stocks["bu_use"].stock),
        used=building_concrete(bu_post.stocks["use"].stock),
        other_pre=other_stock(td_pre.stocks["use"].stock),
        other_post=other_stock(td_post.stocks["use"].stock),
        other_used=other_stock(bu_post.stocks["use"].stock),
        population=bu_post.parameters["population"].sum_to(("t", "r")),
    )


def load_figure_data(force_refresh: bool = False) -> StockTimeseriesData:
    """Load the figure data from the figure cache, or extract it from a model run.

    The figure cache is used if it is newer than the reconciliation cache.
    """
    cache_path = figure_cache()
    if not force_refresh and cache_is_valid(reconciliation_cache(), {"cache": cache_path}):
        print(f"Loading figure data from cache: {cache_path}")
        with cache_path.open("rb") as file_handle:
            return StockTimeseriesData(**pickle.load(file_handle))

    print("Building figure data cache from a model run")
    figure_data = extract_figure_data()
    save_pickle(vars(figure_data), cache_path)
    return figure_data


class PerCapitaStocks:
    """Per-capita stocks (t/capita) of all estimates, for any region."""

    def __init__(self, data: StockTimeseriesData):
        self.time = np.array(data.used.dims["t"].items)
        self.regions = [str(region) for region in data.population.dims["r"].items]
        self.h12_of = model_to_h12_mapping(RUN_REGION_MAPPING)
        self.values = {
            key: self.time_and_region(getattr(data, key))
            for key in (*SERIES, "used", "population")
        }

    def time_and_region(self, array: fd.FlodymArray) -> np.ndarray:
        summed = array.sum_to(("t", "r"))
        if [str(region) for region in summed.dims["r"].items] != self.regions:
            raise ValueError(f"{array.name} has other regions than the population.")
        return summed.values

    def __call__(self, key: str, region: Region) -> np.ndarray:
        """Per-capita stock of an estimate (or "combined") in a region."""
        members = np.isin(self.regions, member_regions(region, self.h12_of))
        stock_key = "used" if key == "combined" else key
        stock = self.values[stock_key][:, members].sum(axis=1)
        return stock / self.values["population"][:, members].sum(axis=1)


def spread_labels(targets: list[float], min_gap: float, bounds: list[float]) -> list[float]:
    """Label positions close to `targets`, at least `min_gap` apart and within `bounds`."""
    order = np.argsort(targets)
    positions = np.array(targets, dtype=float)[order]
    for _ in range(200):
        moved = False
        for index in range(len(positions) - 1):
            overlap = min_gap - (positions[index + 1] - positions[index])
            if overlap > 1e-9:
                positions[index] -= overlap / 2
                positions[index + 1] += overlap / 2
                moved = True
        positions = np.clip(positions, bounds[0], bounds[1])
        if not moved:
            break
    spread = np.empty_like(positions)
    spread[order] = positions
    return list(spread)


def save(fig: go.Figure, output_name: str, width: int, height: int):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = (FIGURES_DIR / output_name).with_suffix(".png")
    fig.write_image(png_path, width=width, height=height, scale=3)
    print(f"Saved figure to: {png_path}")


# figure


class StockFigure:
    """The per-capita stocks in the region layouts, in the build-up steps."""

    def __init__(self, data: StockTimeseriesData):
        self.stocks = PerCapitaStocks(data)
        self.time = self.stocks.time
        self.step_name = FULL_STEP

    @property
    def step(self) -> Step:
        return BUILD_UP_STEPS[self.step_name]

    def output_name(self, layout_name: str) -> str:
        name = f"fig14_stock_reconciliation_{layout_name}"
        if self.step_name == FULL_STEP:
            return name
        number = list(BUILD_UP_STEPS).index(self.step_name) + 1
        return f"{name}_step{number}_{self.step_name}"

    def end_year(self, key: str, last_year: int) -> int:
        """Last year of a line in the current step."""
        if key == "combined" or key in self.step.extended:
            return last_year
        return min(LAST_HISTORICAL_YEAR, last_year)

    def y_max(self, region: Region, first_year: int, last_year: int) -> float:
        """Upper end of the y-axis of a panel: the maximum of all lines of the full step, so that
        the axes are the same in all steps."""
        full = BUILD_UP_STEPS[FULL_STEP]
        keys = (*full.shown, "combined") if full.show_combined else full.shown
        maxima = []
        for key in keys:
            last = last_year if key == "combined" or key in full.extended else LAST_HISTORICAL_YEAR
            shown = (self.time >= first_year) & (self.time <= min(last, last_year))
            maxima.append(float(self.stocks(key, region)[shown].max()))
        return Y_PADDING * max(maxima)

    def add_line(
        self, fig: go.Figure, key: str, region: Region, years: tuple[int, int], position: dict,
        showlegend: bool,
    ):
        """Line of an estimate within `years`, dashed in the future if the model does not use it
        there. Only the first part of a line has a legend entry."""
        series = SERIES[key]
        values = self.stocks(key, region)
        shown = (self.time >= years[0]) & (self.time <= self.end_year(key, years[1]))
        line = {"color": series.color(self.step.faded), "width": LINE_WIDTH}
        common = {"mode": "lines", "name": series.name, "legendgroup": key}
        # all drawn lines are in the legend, also the faded unlabelled ones
        legend = showlegend
        if series.used_in_future:
            parts = [(shown, line, legend)]
        else:
            historical = shown & (self.time <= LAST_HISTORICAL_YEAR)
            future = shown & (self.time >= LAST_HISTORICAL_YEAR)
            parts = [(historical, line, legend), (future, {**line, "dash": "dash"}, False)]
        for part, part_line, part_legend in parts:
            if not part.any():
                continue
            fig.add_trace(
                go.Scatter(
                    x=self.time[part],
                    y=values[part],
                    line=part_line,
                    showlegend=part_legend,
                    **common,
                ),
                **position,
            )

    def add_combined(
        self, fig: go.Figure, region: Region, years: tuple[int, int], position: dict,
        showlegend: bool,
    ):
        """The stock used by the model: a thick black line underneath the estimates."""
        shown = (self.time >= years[0]) & (self.time <= years[1])
        fig.add_trace(
            go.Scatter(
                x=self.time[shown],
                y=self.stocks("combined", region)[shown],
                mode="lines",
                line={"color": COMBINED_COLOR, "width": COMBINED_LINE_WIDTH},
                name=COMBINED_NAME,
                legendgroup="combined",
                showlegend=showlegend,
            ),
            **position,
        )

    def add_end_labels(self, fig: go.Figure, region: Region, years: tuple[int, int], y_max: float):
        """Label the labelled lines at their right end; lines that end in the same year are
        spread together, and connected to their labels by thin lines."""
        label_ends = {key: self.end_year(key, years[1]) for key in self.step.labelled}
        for end_year in sorted(set(label_ends.values())):
            keys = [key for key, end in label_ends.items() if end == end_year]
            index = list(self.time).index(end_year)
            targets = [float(self.stocks(key, region)[index]) for key in keys]
            positions = spread_labels(targets, LABEL_MIN_GAP * y_max, [0.0, y_max])
            label_x = end_year + LABEL_OFFSET * (years[1] - years[0])
            for key, target, position in zip(keys, targets, positions):
                if key == "combined":
                    text, color = f"<b>{COMBINED_NAME}</b>", COMBINED_COLOR
                else:
                    text, color = SERIES[key].name, SERIES[key].color(faded=False)
                fig.add_annotation(
                    x=end_year,
                    y=target,
                    ax=label_x,
                    ay=position,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    text=text,
                    xanchor="left",
                    showarrow=True,
                    arrowhead=0,
                    arrowwidth=0.8,
                    arrowcolor=LABEL_LINE_COLOR,
                    standoff=2,
                    font={"size": LABEL_FONT_SIZE, "color": color},
                )

    def plot(self, layout: RegionLayout):
        """The current step in a region layout: labelled at the line ends in the "single" layout,
        with a legend right of the panels otherwise."""
        fig = layout.make_figure()
        labelled = isinstance(layout, SinglePanelLayout)
        for index, panel in enumerate(layout.panels):
            years = (layout.first_year(panel), layout.last_year)
            showlegend = index == 0 and not labelled
            if self.step.show_combined:
                self.add_combined(fig, panel.region, years, panel.position, showlegend)
            for key in self.step.shown:
                self.add_line(fig, key, panel.region, years, panel.position, showlegend)
            y_max = self.y_max(panel.region, *years)
            fig.update_yaxes(range=[0, y_max], **panel.position)
            if labelled:
                self.add_end_labels(fig, panel.region, years, y_max)
        margin = dict(layout.margin)
        if labelled:
            margin["r"] = LABEL_MARGIN
            fig.update_layout(showlegend=False)
        else:
            margin["r"] = LEGEND_MARGIN
            fig.update_layout(
                legend={
                    "x": 1.01,
                    "xanchor": "left",
                    "y": 1,
                    "yanchor": "top",
                    "font": {"size": LEGEND_FONT_SIZE},
                }
            )
        width, height = layout.finish(fig, YLABEL, margin)
        save(fig, self.output_name(layout.name), width, height)


figure = StockFigure(load_figure_data())
for layout in make_layouts(LAYOUTS, SINGLE_REGIONS, TimeRange(*TIME_RANGE)):
    for step_name in STEPS:
        figure.step_name = step_name
        figure.plot(layout)

print("END")
