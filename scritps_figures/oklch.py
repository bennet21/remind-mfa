"""Colours in OKLCH (perceptual lightness, chroma, hue), used for lightness ramps of one hue."""

from dataclasses import dataclass, replace
from math import atan2, cos, degrees, hypot, radians, sin

import numpy as np

GAMUT_TOLERANCE = 1e-4
GAMUT_SEARCH_STEPS = 30


def _srgb_to_linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(channel: float) -> float:
    channel = min(max(channel, 0.0), 1.0)
    return channel * 12.92 if channel <= 0.0031308 else 1.055 * channel ** (1 / 2.4) - 0.055


@dataclass(frozen=True)
class OklchColor:
    """A colour in OKLCH.

    Attributes:
        lightness: Perceptual lightness, 0 (black) to 1 (white).
        chroma: Colourfulness, 0 (grey) up to about 0.3 for sRGB.
        hue: Hue angle in degrees.
    """

    lightness: float
    chroma: float
    hue: float

    @classmethod
    def from_hex(cls, hex_color: str) -> "OklchColor":
        red, green, blue = (
            _srgb_to_linear(int(hex_color[i : i + 2], 16) / 255) for i in (1, 3, 5)
        )
        l_root = np.cbrt(0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue)
        m_root = np.cbrt(0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue)
        s_root = np.cbrt(0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue)
        lightness = 0.2104542553 * l_root + 0.7936177850 * m_root - 0.0040720468 * s_root
        a = 1.9779984951 * l_root - 2.4285922050 * m_root + 0.4505937099 * s_root
        b = 0.0259040371 * l_root + 0.7827717662 * m_root - 0.8086757660 * s_root
        return cls(float(lightness), hypot(a, b), degrees(atan2(b, a)) % 360)

    def with_lightness(self, lightness: float) -> "OklchColor":
        return replace(self, lightness=lightness)

    def _linear_rgb(self, chroma: float) -> tuple[float, float, float]:
        a, b = chroma * cos(radians(self.hue)), chroma * sin(radians(self.hue))
        l_cubed = (self.lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
        m_cubed = (self.lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
        s_cubed = (self.lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
        return (
            4.0767416621 * l_cubed - 3.3077115913 * m_cubed + 0.2309699292 * s_cubed,
            -1.2684380046 * l_cubed + 2.6097574011 * m_cubed - 0.3413193965 * s_cubed,
            -0.0041960863 * l_cubed - 0.7034186147 * m_cubed + 1.7076147010 * s_cubed,
        )

    def _in_gamut(self, chroma: float) -> bool:
        return all(
            -GAMUT_TOLERANCE <= channel <= 1 + GAMUT_TOLERANCE
            for channel in self._linear_rgb(chroma)
        )

    def to_hex(self) -> str:
        """sRGB hex string; the chroma is reduced until the colour fits into the sRGB gamut."""
        chroma = self.chroma
        if not self._in_gamut(chroma):
            low, high = 0.0, chroma
            for _ in range(GAMUT_SEARCH_STEPS):
                middle = (low + high) / 2
                low, high = (middle, high) if self._in_gamut(middle) else (low, middle)
            chroma = low
        red, green, blue = (round(_linear_to_srgb(c) * 255) for c in self._linear_rgb(chroma))
        return f"#{red:02X}{green:02X}{blue:02X}"


def lightness_ramp(base_hex: str, count: int, half_range: float) -> list[str]:
    """`count` colours of the hue and chroma of `base_hex`, darkest to lightest.

    The lightness runs from `base - half_range` to `base + half_range`, the base colour is in the
    middle. A single colour is the base colour itself.
    """
    if count == 1:
        return [base_hex]
    base = OklchColor.from_hex(base_hex)
    offsets = np.linspace(-half_range, half_range, count)
    return [base.with_lightness(base.lightness + float(offset)).to_hex() for offset in offsets]
