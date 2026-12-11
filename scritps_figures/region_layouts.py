"""Arrangements of region panels, shared by the figure scripts with time series per region.

A layout places one panel per region in a plotly figure: it titles the panels, sets the time axes,
marks the last historical year, frames the World panel and adds the y-axis title. The figure
scripts draw the panel contents and decide on legends and labels, for which they may widen the
margins. The size of the plot area is fixed per layout, the figure size is the plot area plus
the margins.

The shown period can be constrained (`TimeRange`); the figure names then end in
`_<first year>-<last year>`.

Layouts (`make_layout`):
    - "single": one panel for a region (None for the World),
    - "agg": the World (framed) and the five aggregated regions,
    - "h12": the twelve H12 regions,
    - "h12_world": a wide World panel on top of the twelve H12 regions.
"""

import math
from dataclasses import dataclass

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from constants import (
    AGG_REGION_ORDER,
    AGG_REGIONS,
    BACKGROUND,
    FIRST_MODEL_YEAR,
    FIRST_PLOT_YEAR,
    H12_REGION_ORDER,
    LAST_HISTORICAL_YEAR,
    REGION_SHORT_NAMES,
    TRANSPARENT,
)
from helpers import add_last_historical_line

LAST_PLOT_YEAR = 2100
LAYOUT_NAMES = ("single", "agg", "h12", "h12_world")
# Frame around the World panel of the "agg" layout (corner radius in px).
WORLD_FRAME = {"color": "rgba(0,0,0,0.8)", "width": 2, "radius": 12}
LAST_HISTORICAL_LABEL = "Last historical year"
# Minimum share of the shown period before the last historical year for its label to fit left of
# the line.
HISTORICAL_LABEL_MIN_SHARE = 0.4

type Region = str | None


@dataclass(frozen=True)
class TimeRange:
    """Constraint of the shown period; None keeps the default of the layout.

    Attributes:
        first: First year shown in all panels.
        last: Last year shown in all panels.
    """

    first: int | None = None
    last: int | None = None

    def __post_init__(self):
        if self.first is not None and self.last is not None and self.first >= self.last:
            raise ValueError(
                f"The first year ({self.first}) must be before the last ({self.last})."
            )

    @property
    def is_constrained(self) -> bool:
        return self.first is not None or self.last is not None


def member_regions(region: Region, h12_of: dict[str, str]) -> list[str]:
    """Regions of a region mapping that make up `region`.

    Args:
        region: None for the World, an aggregated region, an H12 region or a region of the
            mapping itself.
        h12_of: H12 region of each region of the mapping.
    """
    if region is None:
        return list(h12_of)
    if region in AGG_REGION_ORDER:
        return [member for member, h12 in h12_of.items() if AGG_REGIONS[h12] == region]
    if region in AGG_REGIONS:
        return [member for member, h12 in h12_of.items() if h12 == region]
    if region in h12_of:
        return [region]
    raise ValueError(f"Region {region} is not part of the region mapping.")


def region_title(region: Region) -> str:
    return "World" if region is None else REGION_SHORT_NAMES.get(region, region)


def rounded_rectangle_path(
    x0: float, x1: float, y0: float, y1: float, radius_x: float, radius_y: float
) -> str:
    """SVG path of a rectangle with rounded corners, in paper coordinates.

    Args:
        x0: Left edge.
        x1: Right edge.
        y0: Bottom edge.
        y1: Top edge.
        radius_x: Corner radius along x.
        radius_y: Corner radius along y.
    """
    return (
        f"M {x0 + radius_x},{y0} L {x1 - radius_x},{y0} Q {x1},{y0} {x1},{y0 + radius_y} "
        f"L {x1},{y1 - radius_y} Q {x1},{y1} {x1 - radius_x},{y1} "
        f"L {x0 + radius_x},{y1} Q {x0},{y1} {x0},{y1 - radius_y} "
        f"L {x0},{y0 + radius_y} Q {x0},{y0} {x0 + radius_x},{y0} Z"
    )


@dataclass(frozen=True)
class Panel:
    """A region panel and its cell in the figure."""

    region: Region
    row: int
    col: int

    @property
    def position(self) -> dict[str, int]:
        return {"row": self.row, "col": self.col}


@dataclass(frozen=True)
class FontSizes:
    """Font sizes of a layout: panel titles, ticks, y-axis title and the label of the last
    historical year."""

    title: int
    tick: int
    axis_title: int
    label: int


class RegionLayout:
    """Panels on a grid of subplots; subclasses define the arrangement.

    Attributes:
        base_name: Part of the file names, without the time range.
        time_range: Constraint of the shown period.
        panels: The panels, in drawing order.
        plot_width: Width (px) of the plot area (all panels, without margins).
        plot_height: Height (px) of the plot area.
        margin: Margins (px) without legends; figures may widen them.
        fonts: Font sizes.
        ylabel_offset: Distance (px) of the y-axis title from the left edge of the plot area.
    """

    base_name: str
    time_range: TimeRange = TimeRange()
    panels: list[Panel]
    plot_width: int
    plot_height: int
    margin: dict[str, int]
    fonts: FontSizes
    ylabel_offset: int

    def subplot_arguments(self) -> dict:
        """Arguments of `make_subplots` (without the subplot titles)."""
        raise NotImplementedError

    def default_first_year(self, panel: Panel) -> int:
        return FIRST_PLOT_YEAR

    def first_year(self, panel: Panel) -> int:
        """First year shown in a panel."""
        if self.time_range.first is not None:
            return self.time_range.first
        return self.default_first_year(panel)

    @property
    def last_year(self) -> int:
        """Last year shown in all panels."""
        return LAST_PLOT_YEAR if self.time_range.last is None else self.time_range.last

    def shown(self, time, panel: Panel):
        """Mask of the years of `time` (numpy array) shown in a panel."""
        return (time >= self.first_year(panel)) & (time <= self.last_year)

    def historical_label_side(self, panel: Panel) -> str:
        """Side of the label of the last historical year: right of the line if the shown
        historical period is shorter than HISTORICAL_LABEL_MIN_SHARE of the shown period."""
        first, last = self.first_year(panel), self.last_year
        historical_share = (LAST_HISTORICAL_YEAR - first) / (last - first)
        return "left" if historical_share >= HISTORICAL_LABEL_MIN_SHARE else "right"

    @property
    def name(self) -> str:
        """Part of the file names, with the shown period if it is constrained."""
        if not self.time_range.is_constrained:
            return self.base_name
        return f"{self.base_name}_{self.first_year(self.panels[0])}-{self.last_year}"

    @property
    def framed_world(self) -> bool:
        """Whether the World panel (the first panel) is framed."""
        return False

    def make_figure(self) -> go.Figure:
        return make_subplots(
            subplot_titles=[region_title(panel.region) for panel in self.panels],
            **self.subplot_arguments(),
        )

    def finish(self, fig: go.Figure, ylabel: str, margin: dict[str, int]) -> tuple[int, int]:
        """Time axes, last historical year, titles, frame and y-axis title of a drawn figure.

        Args:
            fig: Figure made by `make_figure`, with the panel contents drawn.
            ylabel: Title of the y-axis.
            margin: Margins (px), e.g. `margin` widened for a legend.

        Returns:
            Width and height (px) of the figure.
        """
        for panel in self.panels:
            # not at the right edge, e.g. of a figure of the historical period only
            if self.first_year(panel) <= LAST_HISTORICAL_YEAR < self.last_year:
                add_last_historical_line(
                    fig,
                    label=panel.region is None,
                    label_side=self.historical_label_side(panel),
                    **panel.position,
                )
            fig.update_xaxes(range=[self.first_year(panel), self.last_year], **panel.position)
            fig.update_yaxes(showgrid=True, **panel.position)
        for annotation in fig.layout.annotations[: len(self.panels)]:
            annotation.font = {"size": self.fonts.title}
        for annotation in fig.layout.annotations:
            if annotation.text == LAST_HISTORICAL_LABEL:
                annotation.font = {"size": self.fonts.label, "color": "black"}
        fig.update_xaxes(tickfont={"size": self.fonts.tick})
        fig.update_yaxes(tickfont={"size": self.fonts.tick})
        if self.framed_world:
            self.add_world_frame(fig)
        fig.add_annotation(
            text=ylabel,
            x=-self.ylabel_offset / self.plot_width,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            textangle=-90,
            font={"size": self.fonts.axis_title},
        )
        fig.update_layout(
            template="plotly_white",
            margin=margin,
            paper_bgcolor=BACKGROUND,
            plot_bgcolor=BACKGROUND,
        )
        width = self.plot_width + margin["l"] + margin["r"]
        height = self.plot_height + margin["t"] + margin["b"]
        return width, height

    def add_world_frame(self, fig: go.Figure):
        """Frame with rounded corners around the World panel (axes x, y)."""
        fig.add_shape(
            type="path",
            path=rounded_rectangle_path(
                *fig.layout.xaxis.domain,
                *fig.layout.yaxis.domain,
                radius_x=WORLD_FRAME["radius"] / self.plot_width,
                radius_y=WORLD_FRAME["radius"] / self.plot_height,
            ),
            xref="paper",
            yref="paper",
            line={"color": WORLD_FRAME["color"], "width": WORLD_FRAME["width"]},
            fillcolor=TRANSPARENT,
        )


class SinglePanelLayout(RegionLayout):
    """One panel for a region (None for the World)."""

    def __init__(self, region: Region, time_range: TimeRange = TimeRange()):
        self.base_name = "world" if region is None else region
        self.time_range = time_range
        self.panels = [Panel(region, 1, 1)]
        self.plot_width, self.plot_height = 670, 440
        self.margin = {"t": 60, "l": 90, "b": 50, "r": 30}
        self.fonts = FontSizes(title=18, tick=13, axis_title=16, label=12)
        self.ylabel_offset = 65

    def subplot_arguments(self) -> dict:
        return {"rows": 1, "cols": 1}


class GridLayout(RegionLayout):
    """A panel per region on a grid, optionally with the World first and framed."""

    def __init__(
        self,
        name: str,
        regions: list[str],
        ncols: int,
        include_world: bool,
        time_range: TimeRange = TimeRange(),
    ):
        self.base_name = name
        self.time_range = time_range
        self.include_world = include_world
        self.ncols = ncols
        panel_regions: list[Region] = [None, *regions] if include_world else list(regions)
        self.panels = [
            Panel(region, index // ncols + 1, index % ncols + 1)
            for index, region in enumerate(panel_regions)
        ]
        self.plot_width, self.plot_height = 1295, 670
        self.margin = {"t": 70, "l": 115, "b": 60, "r": 30}
        self.fonts = FontSizes(title=13, tick=12, axis_title=16, label=13)
        self.ylabel_offset = 80

    @property
    def framed_world(self) -> bool:
        return self.include_world

    def subplot_arguments(self) -> dict:
        return {
            "rows": math.ceil(len(self.panels) / self.ncols),
            "cols": self.ncols,
            "vertical_spacing": 0.12,
            "horizontal_spacing": 0.06,
        }


class WorldOnTopLayout(RegionLayout):
    """A World panel on top, spanning all but the last column, and the H12 regions below.

    By default, the World panel starts in FIRST_MODEL_YEAR, the regional panels in
    REGIONAL_FIRST_YEAR.
    """

    REGIONAL_FIRST_YEAR = 2000

    def __init__(self, ncols: int = 4, time_range: TimeRange = TimeRange()):
        self.base_name = "h12_world"
        self.time_range = time_range
        self.ncols = ncols
        self.nrows_regional = math.ceil(len(H12_REGION_ORDER) / ncols)
        self.panels = [Panel(None, 1, 1)] + [
            Panel(region, index // ncols + 2, index % ncols + 1)
            for index, region in enumerate(H12_REGION_ORDER)
        ]
        self.plot_width, self.plot_height = 1560, 1140
        self.margin = {"t": 60, "l": 110, "b": 60, "r": 30}
        self.fonts = FontSizes(title=19, tick=16, axis_title=22, label=19)
        self.ylabel_offset = 94

    def default_first_year(self, panel: Panel) -> int:
        return FIRST_MODEL_YEAR if panel.region is None else self.REGIONAL_FIRST_YEAR

    def subplot_arguments(self) -> dict:
        return {
            "rows": self.nrows_regional + 1,
            "cols": self.ncols,
            "specs": [
                [{"colspan": self.ncols - 1}] + [None] * (self.ncols - 1),
                *([{}] * self.ncols for _ in range(self.nrows_regional)),
            ],
            "vertical_spacing": 0.09,
            "horizontal_spacing": 0.055,
            "row_heights": [1.6] + [1] * self.nrows_regional,
        }

    def finish(self, fig: go.Figure, ylabel: str, margin: dict[str, int]) -> tuple[int, int]:
        size = super().finish(fig, ylabel, margin)
        if not self.time_range.is_constrained:
            for panel in self.panels[1:]:
                fig.update_xaxes(dtick=50, **panel.position)
        fig.update_yaxes(nticks=4)
        # left-aligned, clear of the label of the last historical year
        fig.layout.annotations[0].update(x=fig.layout.xaxis.domain[0], xanchor="left")
        return size


def make_layout(
    name: str, region: Region = None, time_range: TimeRange = TimeRange()
) -> RegionLayout:
    """Layout of `LAYOUT_NAMES`; `region` is the region of the "single" layout."""
    if name == "single":
        return SinglePanelLayout(region, time_range)
    if name == "agg":
        return GridLayout("agg", AGG_REGION_ORDER, 3, include_world=True, time_range=time_range)
    if name == "h12":
        return GridLayout("h12", H12_REGION_ORDER, 4, include_world=False, time_range=time_range)
    if name == "h12_world":
        return WorldOnTopLayout(time_range=time_range)
    raise ValueError(f"Unknown layout {name}, choose from {LAYOUT_NAMES}.")


def make_layouts(
    names: list[str], single_regions: list[Region], time_range: TimeRange = TimeRange()
) -> list[RegionLayout]:
    """Layouts of `names`; the "single" layout once per region of `single_regions`."""
    layouts = []
    for name in names:
        if name == "single":
            layouts.extend(SinglePanelLayout(region, time_range) for region in single_regions)
        else:
            layouts.append(make_layout(name, time_range=time_range))
    return layouts
