"""Tests for font weight selection and letter spacing in the PIL renderer.

Run from the repo root: python -m pytest data_generation/test_font_weight_spacing.py
Uses the font bundled with Pillow, so the fonts/ folder is not needed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

from create_font_pil_images import FontConfig, TextRenderer
from match_fonts import FontVariant, read_metadata_styles, select_variant, style_from_filename

FONT_SIZE = 40


def static(weight, italic=False):
    return FontVariant(f"{weight}{'i' if italic else ''}.ttf", italic, weight, weight, False)


@pytest.mark.parametrize("available, requested, expected", [
    ([400, 700], 100, 400),
    ([400, 700], 500, 400),
    ([400, 700], 600, 700),
    ([400, 700], 900, 700),
    ([400, 500], 450, 500),
    ([300, 700], 400, 300),
    ([500, 300], 400, 500),
    ([200, 400], 300, 200),
    ([300], 900, 300),
])
def test_static_weight_follows_css_matching(available, requested, expected):
    variant, weight = select_variant([static(w) for w in available], requested)
    assert (variant.min_weight, weight) == (expected, expected)


def test_variable_font_covers_its_range_and_clamps_outside_it():
    variable = FontVariant("Family[wght].ttf", False, 200, 800, True)
    assert select_variant([variable], 600) == (variable, 600)
    assert select_variant([variable], 900) == (variable, 800)


def test_italic_is_used_only_when_there_is_no_upright():
    assert select_variant([static(700, italic=True), static(400)], 700)[0] == static(400)
    assert select_variant([static(400, italic=True)], 400)[0] == static(400, italic=True)


@pytest.mark.parametrize("name, expected", [
    ("Lato-Thin.ttf", (100, False)),
    ("Lato-SemiBoldItalic.ttf", (600, True)),
    ("Lato-Italic.ttf", (400, True)),
    ("EBGaramond-Italic[wght].ttf", (400, True)),
    ("Megrim.ttf", (400, False)),
])
def test_style_from_filename(name, expected):
    assert style_from_filename(name) == expected


def test_read_metadata_styles(tmp_path):
    assert read_metadata_styles(tmp_path) == {}
    (tmp_path / "METADATA.pb").write_text(
        'name: "Gentium Basic"\n'
        'fonts {\n  name: "Gentium Basic"\n  style: "normal"\n  weight: 700\n  filename: "GenBasB.ttf"\n}\n'
        'fonts {\n  name: "Gentium Basic"\n  style: "italic"\n  weight: 400\n  filename: "GenBasI.ttf"\n}\n'
    )
    assert read_metadata_styles(tmp_path) == {"GenBasB.ttf": (700, False), "GenBasI.ttf": (400, True)}


class StubFontManager:
    def __init__(self):
        self.font = ImageFont.load_default(FONT_SIZE)
        self.requested_weight = None

    def load_font(self, font_name, font_size, font_weight=400):
        self.requested_weight = font_weight
        return self.font


def render(text, letter_spacing, weight=400):
    manager = StubFontManager()
    config = FontConfig(name="stub", output_path=Path("unused"), image_width=600, image_height=200,
                        font_size=FONT_SIZE, font_weight=weight, letter_spacing=letter_spacing)
    image, boxes = TextRenderer(manager).render_text_image(text, config)
    return np.array(image.convert("L")), boxes, manager


def ink_width(image):
    columns = np.flatnonzero((image < 128).any(axis=0))
    return columns[-1] - columns[0]


def test_sampled_weight_reaches_the_font_loader():
    assert render("Hill", 0, weight=900)[2].requested_weight == 900


@pytest.mark.parametrize("spacing", [-0.1, 0.2, 0.6])
def test_letter_spacing_moves_ink_by_em(spacing):
    text = "Hillside"
    change = ink_width(render(text, spacing)[0]) - ink_width(render(text, 0)[0])
    assert change == pytest.approx(spacing * FONT_SIZE * (len(text) - 1), abs=2)


def test_zero_spacing_matches_a_single_draw_call():
    image, _, manager = render("AVATAR office", 0)
    expected = Image.new("RGB", (600, 200), "white")
    x = (600 - manager.font.getbbox("AVATAR office")[2]) // 2
    y = (200 - sum(manager.font.getmetrics()) - 40) // 8
    ImageDraw.Draw(expected).text((x, y), "AVATAR office", font=manager.font, fill="black")
    assert np.array_equal(image, np.array(expected.convert("L")))


def test_kerning_is_kept_when_spacing_is_applied():
    font = ImageFont.load_default(FONT_SIZE)
    start, second = TextRenderer(None)._get_char_positions("AV", font, 5.0)
    assert start == 0
    assert second == pytest.approx(font.getlength("AV") - font.getlength("V") + 5.0)


def test_spaced_text_wraps_inside_the_image():
    _, boxes, _ = render("many short words that wrap over a few lines", 0.6)
    assert min(box[0] for _, box in boxes) >= 0
    assert max(box[2] for _, box in boxes) <= 600


@pytest.mark.parametrize("spacing", [0, 0.3])
def test_boxes_contain_the_ink(spacing):
    image, boxes, _ = render("Hill gypsy", spacing)
    assert [char for char, _ in boxes] == list("Hillgypsy")
    for _, (left, top, right, bottom) in boxes:
        image[int(top):int(np.ceil(bottom)) + 1, int(left):int(np.ceil(right)) + 1] = 255
    assert (image >= 128).all()
