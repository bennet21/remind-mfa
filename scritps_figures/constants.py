from pathlib import Path

import pyam.plotting

PATH_CEMENT = Path("data_out")
CACHE_DIR_CEMENT = Path("data/cement/output/cache")
FIGURES_DIR = Path("data/cement/output/figures")
TRANSPARENT = "rgba(0,0,0,0)"
# Switch for the background of all figures: white, or transparent (e.g. for coloured slides).
TRANSPARENT_BACKGROUND = False
BACKGROUND = TRANSPARENT if TRANSPARENT_BACKGROUND else "white"
FIRST_MODEL_YEAR = 1880
LAST_HISTORICAL_YEAR = 2025
# First year shown on the time axes.
FIRST_PLOT_YEAR = 1950
# Region resolution of the model runs the figures are built from: "h12" or "gtap155".
# Results are aggregated to H12 (and AGG_REGIONS) for plotting.
REGION_MAPPING = "gtap155"
REGIONMAPPING_CSV = Path("scritps_figures/h12.csv")
# Files mapping iso countries to the regions of each supported REGION_MAPPING.
MODEL_REGIONMAPPING_CSVS = {
    "h12": REGIONMAPPING_CSV,
    "gtap155": Path("data_in/piam_mappings/regional/regionmappingGTAP12custom.csv"),
}
MODEL_REGIONMAPPING_CSV = MODEL_REGIONMAPPING_CSVS[REGION_MAPPING]

# Cumulative-value marker years for figure 8 (absolute panel only)
CUMULATIVE_MARKER_YEARS = [2050,]
CUMULATIVE_MARKER_YEAR_HISTORICAL = 1990

# Lightening applied to a bar's own colour for the circular-economy savings boxes
# (figures 7 and 8), so both figures render the same annotation the same way.
CE_SHADE = 0.55


# Masks
CEMENT_MASK = {"k": "cement"}
CONCRETE_MASK = {"m": "concrete"}

STRUCTURE_DISPLAY_NAMES = {
    "C": "Concrete buildings",
    "M": "Masonry buildings",
    "T": "Timber buildings",
    "S": "Steel buildings",
    "U": "Unspecified",
}

# Structure item(s) excluded from the per-structure building bands and shown as the "Other" band
# instead. "U" (Unspecified structure) carries the nonzero non-building cement (industrial + civil
# goods, and all mortar). Building goods (RS/RM/Com) may also take structure "U", but their material
# intensity there is zero, so they contribute no concrete and the C/M/T/S bands capture all building
# concrete.
OTHER_STRUCTURE_KEYS = {"U"}

# Three grey shades for the Other sub-categories (darkest -> lightest), kept close together
# so they recede visually relative to the saturated building-use colors.
OTHER_RES_COM_MORTAR_COLOR = "#8a8a8a"
OTHER_IND_COLOR = "#a4a4a4"
OTHER_CIV_COLOR = "#bebebe"

OTHER_IND_NAME = "Industrial buildings"
OTHER_CIV_NAME = "Civil engineering"
OTHER_RES_COM_MORTAR_NAME = "Res./com. mortar"

# Building function split (subdivides each structure via shading).
FUNCTION_DISPLAY_NAMES = {
    "RS": "Single-family res. buildings",
    "RM": "Multi-family res. buildings",
    "Com": "Commercial buildings",
}

# One distinct, mid-tone hue per building structure; functions become shades of it.
STRUCTURE_BASE_COLORS = {
    "C": "#2C7FB8",  # blue
    "M": "#D9820B",  # orange
    "T": "#2CA25F",  # green
    "S": "#B0436B",  # rose
}

REGION_DISPLAY_NAMES = {
    "CAZ": "Canada, NZ, Australia",
    "CHA": "China",
    "EUR": "EU 28",
    "IND": "India",
    "JPN": "Japan",
    "LAM": "Latin America and<br>the Caribbean",
    "MEA": "Middle East,<br>North Africa,<br>Central Asia",
    "NEU": "Non-EU28 Europe",
    "OAS": "Other Asia",
    "REF": "Countries from the<br>Reforming Economies of<br>the Former Soviet Union",
    "SSA": "Sub-Saharan Africa",
    "USA": "USA",
}

# Single-line versions of REGION_DISPLAY_NAMES, used in the figures.
REGION_SHORT_NAMES = {
    "CAZ": "Canada, NZ, Australia",
    "CHA": "China",
    "EUR": "EU 28",
    "IND": "India",
    "JPN": "Japan",
    "LAM": "Latin America",
    "MEA": "Middle East, N. Africa",
    "NEU": "Non-EU Europe",
    "OAS": "Other Asia",
    "REF": "Former Soviet Union",
    "SSA": "Sub-Saharan Africa",
    "USA": "USA",
}

AGG_REGIONS = {
    "CAZ": "OECD",
    "CHA": "China",
    "EUR": "OECD",
    "IND": "S & SE Asia",
    "JPN": "OECD",
    "LAM": "Rest of the World",
    "MEA": "Rest of the World",
    "NEU": "OECD",
    "OAS": "S & SE Asia",
    "REF": "Rest of the World",
    "SSA": "Sub-Saharan Africa",
    "USA": "OECD",
}

# Bottom to top in stacked plots.
AGG_REGION_ORDER = [
    "OECD",
    "Rest of the World",
    "S & SE Asia",
    "Sub-Saharan Africa",
    "China",
]

# H12 regions grouped by aggregated region, in the order of AGG_REGION_ORDER.
H12_REGION_ORDER = ["USA", "EUR", "NEU", "JPN", "CAZ", "LAM", "MEA", "REF", "IND", "OAS", "SSA", "CHA"]

# Fixed per-region colors for distinguishing aggregated regions (e.g. figure 8)
AGG_REGION_COLORS = {
    "Sub-Saharan Africa": "#70A0CD",
    "S & SE Asia": "#C47900",
    "Rest of the World": "#B2B2B2",
    "China": "#003466",
    "OECD": "#004F00",
}

# Alternative palette (blue, gold, green, pink, coral) that avoids the hues of SSP_PALETTE and
# stays distinguishable under red-green colour blindness.
AGG_REGION_COLORS_2 = {
    "OECD": "#2F6B9A",
    "Rest of the World": "#E3B23C",
    "S & SE Asia": "#3E9C7C",
    "Sub-Saharan Africa": "#C77BA6",
    "China": "#E9786A",
}

# Dusty palette (indigo, rose, mustard, olive, orchid), meant for OKLCH lightness ramps of the
# H12 regions (see helpers.H12_SHADING).
AGG_REGION_COLORS_3 = {
    "OECD": "#5B5EA6",
    "Rest of the World": "#C9606B",
    "S & SE Asia": "#D4A93F",
    "Sub-Saharan Africa": "#8FA55A",
    "China": "#D98FCB",
}

# Neutral warm taupe for historical segments, distinct from the AGG_REGION_COLORS_3 palette
HISTORICAL_COLOR = "#8C7B6B"

COLOR_PALETTE_1 = [
    "#6929c4",  # Purple
    "#1192e8",  # Cyan
    "#005d5d",  # Teal
    "#9c456b",  # Magenta
    "#fa4d56",  # Red
    "#570408",  # Dark red
    "#198038",  # Green
    "#002d9c",  # Blue
    "#ee538b",  # Magenta
    "#b28600",  # Yellow
    "#009d9a",  # Teal
    "#012749",  # Dark cyan
]

COLOR_PALETTE_2 = [
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#0032BC",
    "#a65628",
    "#f781bf",
    "#999999",
    "#1b9e77",
    "#d95f02",
    "#7570b3",
]

# 6 hues x 2 brightness levels, chosen to stay distinct and readable on white backgrounds.
COLOR_PALETTE_3 = [
    "#4C9FD6",  # blue light
    "#1F6FA8",  # blue dark
    "#F2A541",  # orange light
    "#C77900",  # orange dark
    "#36B39A",  # teal light
    "#007F6A",  # teal dark
    "#C97DB1",  # magenta light
    "#9B4F83",  # magenta dark
    "#9FAE4C",  # olive light
    "#6F7F1E",  # olive dark
    "#9A7A52",  # brown light
    "#6B4F2A",  # brown dark
]

# 6 hues x 2 brightness levels, increased lightness differences and saturation
COLOR_PALETTE_4 = [
    "#8299FD",  # blue light
    "#4A37C2",  # blue dark
    "#CF8517",  # orange light
    "#B35A00",  # orange dark
    "#4DCCB8",  # teal light
    "#0063AF",  # teal dark
    "#CC79B7",  # magenta light
    "#7B2C65",  # magenta dark
    "#94A42A",  # olive light
    "#4D5F0A",  # olive dark
    "#B89968",  # brown light
    "#4D3412",  # brown dark
]

STOCK_TYPE_BASE_COLORS = {
    "Res": "#C0392B",  # crimson-red
    "Com": "#16A085",  # teal
}

COLORS_REMIND = {
    "CAZ": "#f58231",
    "CHA": "#3cb44b",
    "MEA": "#4363d8",
    "LAM": "#96cfc8",
    "SSA": "#911eb4",
    "JPN": "#ff9999",
    "USA": "#e6194B",
    "OAS": "#800000",
    "IND": "#808000",
    "FRA": "#000075",
    "DEU": "#f032e6",
    "REF": "#9A6324",
    "World": "#404040",
    "NEU": "#42d4f4",
    "EUR": "#ffd610",
}

COLOR_PALETTE = COLOR_PALETTE_1

SCENARIOS = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5", "SSP1_CE", "SSP2_CE"]
CE_SCENARIOS = [ssp for ssp in SCENARIOS if ssp.endswith("_CE")]

# Scenario of the single-scenario figures (4, 5).
MAIN_SCENARIO = "SSP2"

# Export prefixes of the reconciled and the unreconciled model runs.
RECONCILED_PREFIX = "figs"
UNRECONCILED_PREFIX = "figs_unreconciled"

def source_pickle(ssp: str, reconciled: bool = True, region_mapping: str = REGION_MAPPING) -> Path:
    """Model pickle of a reconciled or unreconciled run (see generate_data.py)."""
    prefix = RECONCILED_PREFIX if reconciled else UNRECONCILED_PREFIX
    return PATH_CEMENT / f"{prefix}_cement_{ssp}_{region_mapping}" / "model.pickle"


def figure_cache_dir(ssp: str, region_mapping: str = REGION_MAPPING) -> Path:
    """Folder of the figure data extracted from the model runs of a scenario."""
    return CACHE_DIR_CEMENT / region_mapping / ssp


SSP_SOURCE_PICKLES = {ssp: source_pickle(ssp) for ssp in SCENARIOS}
SOURCE_PICKLE = SSP_SOURCE_PICKLES[MAIN_SCENARIO]

SSP_PALETTE = [
    pyam.plotting.PYAM_COLORS[f"AR6-{ssp}"] for ssp in ("SSP1", "SSP2", "SSP3", "SSP4", "SSP5")
]
SSP_COLORS = {
    ssp: color for ssp, color in zip(("SSP1", "SSP2", "SSP3", "SSP4", "SSP5"), SSP_PALETTE)
}
SSP_COLORS.update(
    {
        # Circular-economy variants share their parent SSP hue; distinguished by a dashed line.
        "SSP1_CE": SSP_COLORS["SSP1"],
        "SSP2_CE": SSP_COLORS["SSP2"],
    }
)

# Line-dash style per scenario: CE variants dashed, base SSPs solid.
SSP_DASHES = {ssp: ("dash" if ssp.endswith("_CE") else "solid") for ssp in SCENARIOS}

# Legend labels; the CE variants carry descriptive names.
SSP_LABELS = {ssp: ssp for ssp in SCENARIOS} | {
    "SSP1_CE": "Ambitious Circularity",
    "SSP2_CE": "Pragmatic Circularity",
}
