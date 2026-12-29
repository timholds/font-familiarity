"""Tests that fonts which cannot draw letters and digits are refused by the PIL renderer.

Run from the repo root: python -m pytest data_generation/test_font_coverage.py
The font files are made on the fly, so the fonts/ folder is not needed.
"""
import string
import sys
from pathlib import Path

import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

sys.path.insert(0, str(Path(__file__).resolve().parent))

from create_font_pil_images import FontDatasetGenerator
from download_google_fonts import select_folders
from match_fonts import REQUIRED_CHARACTERS, FontMatcher, missing_characters


def write_font(path, characters, empty=""):
    """Write a font that draws a square for each character, and nothing for those in empty."""
    pen = TTGlyphPen(None)
    pen.moveTo((100, 0))
    for point in [(100, 700), (500, 700), (500, 0)]:
        pen.lineTo(point)
    pen.closePath()
    square, blank = pen.glyph(), TTGlyphPen(None).glyph()

    names = {ord(char): f"u{ord(char):04X}" for char in characters + empty}
    glyphs = {".notdef": square}  # The missing-character box has to come first
    glyphs.update({name: blank if chr(code) in empty else square for code, name in names.items()})
    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder(list(glyphs))
    builder.setupCharacterMap(names)
    builder.setupGlyf(glyphs)
    builder.setupHorizontalMetrics({name: (600, 0) for name in glyphs})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    builder.setupOS2()
    builder.setupPost()
    path.parent.mkdir(parents=True, exist_ok=True)
    builder.save(str(path))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A folder with one good font, one Khmer-only font, and a text file."""
    monkeypatch.chdir(tmp_path)
    write_font(tmp_path / "fonts/good/Good-Regular.ttf", REQUIRED_CHARACTERS)
    write_font(tmp_path / "fonts/khmeronly/KhmerOnly-Regular.ttf", "កខគ")
    (tmp_path / "text.txt").write_text("plain words " * 30)
    return tmp_path


def make_generator(workspace, names):
    (workspace / "list.txt").write_text("\n".join(names))
    return FontDatasetGenerator("list.txt", "text.txt", "images", num_samples_per_font=1, image_size=(384, 192))


def test_missing_characters_finds_unmapped_and_empty_glyphs(tmp_path):
    write_font(tmp_path / "font.ttf", "abc", empty="d")
    assert missing_characters(str(tmp_path / "font.ttf"), "abcde") == "de"


def test_matcher_rejects_a_family_without_letters(workspace):
    (workspace / "list.txt").write_text("Good\nKhmer Only\nNot There")
    matcher = FontMatcher("list.txt", "fonts")
    assert matcher.get_available_fonts() == ["Good"]
    assert matcher.get_unmatched_fonts() == ["Khmer Only", "Not There"]
    assert list(matcher.rejected_fonts) == ["Khmer Only"]
    with pytest.raises(ValueError):
        matcher.load_font("Khmer Only", 24)


def test_matcher_skips_only_the_files_that_lack_letters(workspace):
    write_font(workspace / "fonts/good/Good-Bold.ttf", string.digits)
    (workspace / "list.txt").write_text("Good")
    variants = FontMatcher("list.txt", "fonts").font_variants["Good"]
    assert [Path(v.path).name for v in variants] == ["Good-Regular.ttf"]


def test_generator_names_every_unusable_font_and_renders_nothing(workspace):
    with pytest.raises(ValueError, match=r"(?s)2 of 3 fonts.*Khmer Only: no file in khmeronly.*Not There: no matching"):
        make_generator(workspace, ["Good", "Khmer Only", "Not There"])
    assert list((workspace / "images").iterdir()) == []


def test_generator_reports_missing_symbols_but_still_runs(workspace, caplog):
    (workspace / "text.txt").write_text("plain words → " * 30)
    make_generator(workspace, ["Good"]).generate_dataset()
    assert "1 of 1 fonts cannot draw every symbol" in caplog.text and "→" in caplog.text
    assert len(list((workspace / "images/good").glob("*.jpg"))) == 1


def test_text_with_newlines_renders(workspace):
    (workspace / "text.txt").write_text("plain words\n\n" * 30)
    make_generator(workspace, ["Good"]).generate_dataset()
    assert len(list((workspace / "images/good").glob("*.jpg"))) == 1


def test_failed_images_are_raised_at_the_end(workspace, monkeypatch):
    generator = make_generator(workspace, ["Good"])
    (workspace / "images/good").write_text("a file where the image folder should go")
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match=r"1 of 1 images could not be rendered.*Good"):
        generator.generate_dataset()


def test_select_folders_needs_an_exact_family_name():
    folders = ["ofl", "ofl/karla", "ofl/karlatamilupright", "ofl/muli/static", "apache/robotoslab"]
    found, missing = select_folders(folders, ["Karla", "Roboto Slab", "Muli"])
    assert found == {"Karla": "ofl/karla", "Roboto Slab": "apache/robotoslab"}
    assert missing == ["Muli"]


def test_fonts_dir_is_used_and_recorded(workspace):
    (workspace / "fonts").rename(workspace / "google-fonts")
    (workspace / "list.txt").write_text("Good")
    FontDatasetGenerator("list.txt", "text.txt", "images", 1, (384, 192), fonts_dir="google-fonts").generate_dataset()
    assert "Font files: google-fonts" in (workspace / "images/dataset_info.txt").read_text()
