"""Figure 1: stacked areas of the reconciled results over time, for all scenarios.

Stacks (`STACKS`):
    - "structure": the cement demand of the bottom-up buildings by structure (colours) and end use
      (shades, dark to light: single-family, multi-family, commercial), with the uses not covered
      bottom-up (top-down, grey: res./com. mortar, industrial buildings, civil engineering) on top,
    - "end_use": the same, with the bottom-up buildings by end use only,
    - "region": the World split into the H12 or the aggregated regions (`REGION_LEVELS`), for the
      quantities of `REGION_QUANTITY_KEYS` (see `helpers.QUANTITIES`).
The cement demand is consumption-based and includes the construction losses (as in figure 3).
The "structure" and "end_use" stacks are drawn in the region layouts of `LAYOUTS` (see
region_layouts.py, with the regions of `SINGLE_REGIONS` for the "single" layout), the "region"
stack in a single World panel. One figure per scenario of `SCENARIO_KEYS`.

With `SHOW_LEGEND`, the "structure" and "end_use" stacks have a key below the panels, and the bands
of the "region" stack are labelled at their right end.

Run from the repository root:
    uv run --no-sync python scritps_figures/01_stacked_timeseries.py
"""

import re
from dataclasses import dataclass, field
from functools import cache

import numpy as np
import plotly.graph_objects as go

from constants import (
    AGG_REGION_COLORS_3,
    AGG_REGION_ORDER,
    AGG_REGIONS,
    FIGURES_DIR,
    H12_REGION_ORDER,
    OTHER_CIV_COLOR,
    OTHER_IND_COLOR,
    OTHER_RES_COM_MORTAR_COLOR,
    REGION_MAPPING,
    REGION_SHORT_NAMES,
    SCENARIOS,
    STOCK_TYPE_BASE_COLORS,
    STRUCTURE_BASE_COLORS,
)
from helpers import (
    H12_REGION_COLORS,
    QUANTITIES,
    Quantity,
    load_regional_series,
    model_to_h12_mapping,
    shade,
    shade_levels,
)
from region_layouts import (
    Region,
    RegionLayout,
    SinglePanelLayout,
    TimeRange,
    make_layouts,
    member_regions,
)

# Stacks to plot (see the module docstring).
STACKS = ["structure", "end_use", "region"]
# Scenarios to plot (keys of constants.SCENARIOS).
SCENARIO_KEYS = list(SCENARIOS)
# Region layouts of the "structure" and "end_use" stacks (see region_layouts.LAYOUT_NAMES).
LAYOUTS = ["single", "agg", "h12", "h12_world"]
# Regions of the "single" layout: None for the World, or an aggregated, H12 or model region.
SINGLE_REGIONS: list[str | None] = [None]
# Regions of the "region" stack: "h12" and/or "agg".
REGION_LEVELS = ["h12", "agg"]
# Quantities of the "region" stack: cement demand (consumption-based) and/or cement production
# (production-based), or another key of helpers.QUANTITIES. The "structure" and "end_use" stacks
# always show the demand, as only the demand is resolved by use.
REGION_QUANTITY_KEYS = ["cement_demand", "cement_production"]
# Whether to draw the key (or the band labels of the "region" stack).
SHOW_LEGEND = True
# Shown period as (first year, last year); None keeps the default of the layout, e.g.
# (None, 2025) for the historical period only. Constrained figures get the period in their name.
TIME_RANGE: tuple[int | None, int | None] = (None, None)
# Region resolution of the model runs: the global setting, replace it here to override.
RUN_REGION_MAPPING = REGION_MAPPING

GT_PER_T = 1e-9
DEMAND = QUANTITIES["cement_demand"]
BAND_LINE_WIDTH = 0.3
Y_PADDING = 1.05

# Bottom-up buildings: structures (short item names of helpers.SHORT_ITEM_NAMES) and end uses,
# from the bottom of the stack.
STRUCTURE_NAMES = {"C": "Concrete", "M": "Masonry", "T": "Timber", "S": "Steel"}
END_USE_NAMES = {"RS": "Single-family", "RM": "Multi-family", "Com": "Commercial"}
# Shade of each end use in the "structure" stack, dark to light.
END_USE_SHADES = dict(zip(END_USE_NAMES, shade_levels(len(END_USE_NAMES))))
# Colour of each end use in the "end_use" stack: shades of red for the residential types.
RESIDENTIAL_SHADES = dict(zip(("RS", "RM"), shade_levels(2)))
END_USE_COLORS = {
    "RS": shade(STOCK_TYPE_BASE_COLORS["Res"], RESIDENTIAL_SHADES["RS"]),
    "RM": shade(STOCK_TYPE_BASE_COLORS["Res"], RESIDENTIAL_SHADES["RM"]),
    "Com": shade(STOCK_TYPE_BASE_COLORS["Com"], 0.0),
}


@dataclass(frozen=True)
class Band:
    """A band of a stack: the sum of selections of the cement demand by use.

    Attributes:
        name: Name of the band.
        color: Fill colour.
        selections: Item selections of `cement_demand_by_use` (short item names).
    """

    name: str
    color: str
    selections: tuple[dict[str, str], ...]


TOP_DOWN_BANDS = (
    Band(
        "mortar",
        OTHER_RES_COM_MORTAR_COLOR,
        tuple({"m": "mortar", "e": end_use} for end_use in END_USE_NAMES),
    ),
    Band("industrial buildings", OTHER_IND_COLOR, ({"e": "Ind"},)),
    Band("civil engineering", OTHER_CIV_COLOR, ({"e": "Civ"},)),
)


def use_bands(stack: str) -> list[Band]:
    """Bands of the "structure" or "end_use" stack, from the bottom."""
    if stack == "structure":
        buildings = [
            Band(
                f"{STRUCTURE_NAMES[structure]}, {END_USE_NAMES[end_use]}",
                shade(STRUCTURE_BASE_COLORS[structure], END_USE_SHADES[end_use]),
                ({"s": structure, "e": end_use, "m": "concrete"},),
            )
            for structure in STRUCTURE_NAMES
            for end_use in END_USE_NAMES
        ]
    elif stack == "end_use":
        buildings = [
            Band(name, END_USE_COLORS[end_use], ({"e": end_use, "m": "concrete"},))
            for end_use, name in END_USE_NAMES.items()
        ]
    else:
        raise ValueError(f"Unknown stack of uses: {stack}")
    return [*buildings, *TOP_DOWN_BANDS]


@cache
def regional_series(scenario: str) -> dict:
    return load_regional_series(scenario, RUN_REGION_MAPPING)


def save(fig: go.Figure, output_name: str, width: int, height: int):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = (FIGURES_DIR / output_name).with_suffix(".png")
    fig.write_image(png_path, width=width, height=height, scale=3)
    print(f"Saved figure to: {png_path}")


# key of the "structure" and "end_use" stacks


@dataclass
class KeyRow:
    """A row of the key: a heading, colour swatches with labels, or a ramp of shades with a text.

    Attributes:
        heading: Text of a heading row (HTML).
        swatches: Colour and label of each swatch.
        shades: Colours of a ramp of shades, and the text after them.
        gap_before: Additional space (px) above the row.
    """

    heading: str | None = None
    swatches: list[tuple[str, str]] = field(default_factory=list)
    shades: tuple[list[str], str] | None = None
    gap_before: int = 0


class StackKey:
    """Key of a stack of uses below the panels, left-aligned with the plot area: the bottom-up
    buildings and the top-down uses, with black headings. Laid out in px."""

    ROW_HEIGHT = 28
    FONT_SIZE = 15
    SWATCH = 18
    CHAR_WIDTH = 8.3
    LABEL_GAP = 6
    ENTRY_GAP = 26
    SHADE_GAP = 2
    TOP_GAP = 10
    GROUP_GAP = 10

    def __init__(self, stack: str):
        middle_shade = END_USE_SHADES["RM"]
        if stack == "structure":
            ramp_base = STRUCTURE_BASE_COLORS["C"]
            self.rows = [
                KeyRow(heading="<b>Bottom-up</b> buildings, color = structure:"),
                KeyRow(
                    swatches=[
                        (shade(STRUCTURE_BASE_COLORS[structure], middle_shade), name)
                        for structure, name in STRUCTURE_NAMES.items()
                    ]
                ),
                KeyRow(
                    shades=(
                        [shade(ramp_base, level) for level in END_USE_SHADES.values()],
                        "dark → light: "
                        + ", ".join(name.lower() for name in END_USE_NAMES.values()),
                    )
                ),
            ]
        else:
            self.rows = [
                KeyRow(heading="<b>Bottom-up</b> buildings, color = end use:"),
                KeyRow(
                    swatches=[
                        (END_USE_COLORS[end_use], name.lower())
                        for end_use, name in END_USE_NAMES.items()
                    ]
                ),
            ]
        self.rows += [
            KeyRow(
                heading="<b>Top-down</b>: uses not covered bottom-up",
                gap_before=self.GROUP_GAP,
            ),
            KeyRow(swatches=[(band.color, band.name) for band in TOP_DOWN_BANDS]),
        ]

    @property
    def height(self) -> int:
        """Height (px) below the bottom margin of the layout."""
        gaps = sum(row.gap_before for row in self.rows)
        return self.TOP_GAP + len(self.rows) * self.ROW_HEIGHT + gaps

    def text_width(self, text: str) -> float:
        return len(re.sub(r"<[^>]+>", "", text)) * self.CHAR_WIDTH

    def add_to(self, fig: go.Figure, plot_width: int, plot_height: int, top: int):
        """Draw the key from `top` px below the plot area."""
        y_px = top + self.TOP_GAP
        for row in self.rows:
            y_px += row.gap_before
            middle = y_px + self.ROW_HEIGHT / 2
            x_px = 0.0
            if row.heading is not None:
                self.text(fig, row.heading, x_px, middle, plot_width, plot_height)
            for color, label in row.swatches:
                self.swatch(fig, color, x_px, middle, plot_width, plot_height)
                x_px += self.SWATCH + self.LABEL_GAP
                self.text(fig, label, x_px, middle, plot_width, plot_height)
                x_px += self.text_width(label) + self.ENTRY_GAP
            if row.shades is not None:
                colors, text = row.shades
                for color in colors:
                    self.swatch(fig, color, x_px, middle, plot_width, plot_height)
                    x_px += self.SWATCH + self.SHADE_GAP
                self.text(fig, text, x_px + self.LABEL_GAP, middle, plot_width, plot_height)
            y_px += self.ROW_HEIGHT

    def swatch(self, fig, color, x_px, middle_px, plot_width, plot_height):
        fig.add_shape(
            type="rect",
            xref="paper",
            yref="paper",
            x0=x_px / plot_width,
            x1=(x_px + self.SWATCH) / plot_width,
            y0=-(middle_px + self.SWATCH / 2) / plot_height,
            y1=-(middle_px - self.SWATCH / 2) / plot_height,
            fillcolor=color,
            line={"width": 0},
        )

    def text(self, fig, text, x_px, middle_px, plot_width, plot_height):
        fig.add_annotation(
            text=text,
            xref="paper",
            yref="paper",
            x=x_px / plot_width,
            y=-middle_px / plot_height,
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font={"size": self.FONT_SIZE, "color": "black"},
        )


# "structure" and "end_use" stacks


class UseStack:
    """Bands of the cement demand (Gt) of one scenario by use, for any region."""

    def __init__(self, scenario: str, bands: list[Band]):
        demand = regional_series(scenario)["cement_demand_by_use"]
        self.bands = bands
        self.time = np.array(demand.dims["t"].items)
        self.regions = np.array([str(region) for region in demand.dims["r"].items])
        self.h12_of = model_to_h12_mapping(RUN_REGION_MAPPING)
        self.values = {
            band.name: GT_PER_T * sum(self.time_and_region(demand[s]) for s in band.selections)
            for band in bands
        }
        total = GT_PER_T * self.time_and_region(demand)
        if not np.allclose(sum(self.values.values()), total, rtol=1e-6, atol=1e-12):
            raise ValueError("The bands do not add up to the total cement demand.")

    @staticmethod
    def time_and_region(array) -> np.ndarray:
        summed = array.sum_to(("t", "r"))
        if summed.dims.letters != ("t", "r"):
            raise ValueError(f"Expected dims (t, r), got {summed.dims.letters}.")
        return summed.values

    def __call__(self, band: Band, region: Region) -> np.ndarray:
        members = np.isin(self.regions, member_regions(region, self.h12_of))
        return self.values[band.name][:, members].sum(axis=1)


class UseStackFigure:
    """The "structure" or "end_use" stack of a scenario, in the region layouts."""

    def __init__(self, scenario: str, stack: str):
        self.scenario, self.stack = scenario, stack
        self.data = UseStack(scenario, use_bands(stack))

    def plot(self, layout: RegionLayout):
        fig = layout.make_figure()
        for index, panel in enumerate(layout.panels):
            values = [self.data(band, panel.region) for band in self.data.bands]
            for band, band_values in zip(self.data.bands, values):
                fig.add_trace(
                    go.Scatter(
                        x=self.data.time,
                        y=band_values,
                        mode="lines",
                        stackgroup=f"panel{index}",
                        line={"color": band.color, "width": BAND_LINE_WIDTH},
                        fillcolor=band.color,
                        name=band.name,
                        showlegend=False,
                    ),
                    **panel.position,
                )
            shown = layout.shown(self.data.time, panel)
            y_max = Y_PADDING * float(sum(values)[shown].max())
            fig.update_yaxes(range=[0, y_max], **panel.position)
        margin = dict(layout.margin)
        key = StackKey(self.stack) if SHOW_LEGEND else None
        if key is not None:
            margin["b"] += key.height
        width, height = layout.finish(fig, DEMAND.label(), margin)
        if key is not None:
            key.add_to(fig, layout.plot_width, layout.plot_height, layout.margin["b"])
        save(fig, f"fig1_demand_by_{self.stack}_{layout.name}_{self.scenario}", width, height)


# "region" stack


@dataclass
class BandLabel:
    """Label of a band of the "region" stack: title, optional lines below it, and its vertical
    position (px above the x-axis).

    Attributes:
        title: First line of the label.
        sublines: Further lines in a smaller font (the H12 regions of an aggregated region).
        color: Colour of the title.
        band_middle_px: Vertical middle of the band at the last year.
        label_middle_px: Vertical middle of the label, after spreading.
    """

    title: str
    sublines: list[str]
    color: str
    band_middle_px: float
    label_middle_px: float = 0.0


class RegionStackFigure:
    """The World split into regions (H12 or aggregated), for a quantity and a scenario. With
    SHOW_LEGEND, each band is labelled at its right end, connected by a thin line."""

    FONT_SIZES = {"label": 15, "sublabel": 12}
    # height (px) of a line of each font, the minimum gap between two labels, and the distance of
    # the labels from the end of the stack
    LINE_HEIGHTS = {"label": 22, "sublabel": 21}
    LABEL_GAP_PX = 5
    LABEL_OFFSET_PX = 30
    # estimated width (px) of a character of each font, to size the right margin
    CHAR_WIDTHS = {"label": 9.5, "sublabel": 6.8}
    LEADER_COLOR = "rgba(0,0,0,0.4)"
    SUBLABEL_COLOR = "rgb(90,90,90)"

    def __init__(self, scenario: str, quantity: Quantity, level: str):
        self.scenario, self.quantity, self.level = scenario, quantity, level
        values = regional_series(scenario)[quantity.key]
        self.time = np.array(values.dims["t"].items)
        regions = np.array([str(region) for region in values.dims["r"].items])
        h12_of = model_to_h12_mapping(RUN_REGION_MAPPING)

        def total(region: str) -> np.ndarray:
            members = np.isin(regions, member_regions(region, h12_of))
            return GT_PER_T * values.values[:, members].sum(axis=1)

        if level == "h12":
            self.bands = [
                (REGION_SHORT_NAMES[region], total(region), H12_REGION_COLORS[region], [])
                for region in H12_REGION_ORDER
            ]
        elif level == "agg":
            self.bands = []
            for agg_region in AGG_REGION_ORDER:
                members = [
                    region for region in H12_REGION_ORDER if AGG_REGIONS[region] == agg_region
                ]
                # a band that is a single H12 region needs no list of its members
                sublines = (
                    [REGION_SHORT_NAMES[region] for region in members] if len(members) > 1 else []
                )
                self.bands.append(
                    (agg_region, total(agg_region), AGG_REGION_COLORS_3[agg_region], sublines)
                )
        else:
            raise ValueError(f"Unknown region level: {level}")

    def label_height(self, label: BandLabel) -> float:
        return self.LINE_HEIGHTS["label"] + self.LINE_HEIGHTS["sublabel"] * len(label.sublines)

    def spread_labels(self, labels: list[BandLabel], upper_limit_px: float):
        """Set `label_middle_px` so that no labels overlap, staying close to the band middles."""
        ordered = sorted(labels, key=lambda label: label.band_middle_px)
        for label in ordered:
            label.label_middle_px = label.band_middle_px
        # push upwards from the bottom, then back down from the top
        previous_top = 0.0
        for label in ordered:
            half = self.label_height(label) / 2
            label.label_middle_px = max(label.label_middle_px, previous_top + half)
            previous_top = label.label_middle_px + half + self.LABEL_GAP_PX
        next_bottom = upper_limit_px
        for label in reversed(ordered):
            half = self.label_height(label) / 2
            label.label_middle_px = min(label.label_middle_px, next_bottom - half)
            next_bottom = label.label_middle_px - half - self.LABEL_GAP_PX

    def label_text(self, label: BandLabel) -> str:
        lines = [f"<b>{label.title}</b>"]
        lines += [
            f"<span style='font-size:{self.FONT_SIZES['sublabel']}px;"
            f"color:{self.SUBLABEL_COLOR}'>{line}</span>"
            for line in label.sublines
        ]
        return "<br>".join(lines)

    def label_margin(self) -> int:
        """Right margin (px) that holds the widest label."""
        widest = max(
            max(
                [
                    len(title) * self.CHAR_WIDTHS["label"],
                    *(len(line) * self.CHAR_WIDTHS["sublabel"] for line in sublines),
                ]
            )
            for title, _, _, sublines in self.bands
        )
        return round(self.LABEL_OFFSET_PX + widest + 15)

    def add_labels(self, fig: go.Figure, y_max: float, plot_height: int, last_year: int):
        """Labels of the bands at `last_year`, the end of the shown period."""
        px_per_unit = plot_height / y_max
        year_index = list(self.time).index(last_year)
        labels, cumulative = [], 0.0
        for title, values, color, sublines in self.bands:
            last = float(values[year_index])
            labels.append(BandLabel(title, sublines, color, (cumulative + last / 2) * px_per_unit))
            cumulative += last
        self.spread_labels(labels, upper_limit_px=plot_height)
        for label in labels:
            fig.add_annotation(
                x=last_year,
                y=label.band_middle_px / px_per_unit,
                text=self.label_text(label),
                showarrow=True,
                axref="pixel",
                ayref="pixel",
                ax=self.LABEL_OFFSET_PX,
                ay=-(label.label_middle_px - label.band_middle_px),
                arrowhead=0,
                arrowwidth=0.8,
                arrowcolor=self.LEADER_COLOR,
                xanchor="left",
                yanchor="middle",
                align="left",
                font={"size": self.FONT_SIZES["label"], "color": label.color},
            )

    def plot(self, time_range: TimeRange):
        layout = SinglePanelLayout(None, time_range)
        fig = layout.make_figure()
        for title, values, color, _ in self.bands:
            fig.add_trace(
                go.Scatter(
                    x=self.time,
                    y=values,
                    mode="lines",
                    stackgroup="region",
                    line={"color": color, "width": BAND_LINE_WIDTH},
                    fillcolor=color,
                    name=title,
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
        shown = layout.shown(self.time, layout.panels[0])
        total = sum(values for _, values, _, _ in self.bands)
        y_max = Y_PADDING * float(total[shown].max())
        fig.update_yaxes(range=[0, y_max], row=1, col=1)
        margin = dict(layout.margin)
        if SHOW_LEGEND:
            self.add_labels(fig, y_max, layout.plot_height, layout.last_year)
            margin["r"] = self.label_margin()
        width, height = layout.finish(fig, self.quantity.label(), margin)
        name = f"fig1_{self.quantity.key}_by_{self.level}_region_{layout.name}_{self.scenario}"
        save(fig, name, width, height)


def main():
    time_range = TimeRange(*TIME_RANGE)
    layouts = make_layouts(LAYOUTS, SINGLE_REGIONS, time_range)
    for scenario in SCENARIO_KEYS:
        for stack in STACKS:
            if stack == "region":
                for key in REGION_QUANTITY_KEYS:
                    for level in REGION_LEVELS:
                        RegionStackFigure(scenario, QUANTITIES[key], level).plot(time_range)
                continue
            figure = UseStackFigure(scenario, stack)
            for layout in layouts:
                figure.plot(layout)
    print("END")


if __name__ == "__main__":
    main()
