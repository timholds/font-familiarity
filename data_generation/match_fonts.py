import os
import re
import glob
import logging
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from fontTools.ttLib import TTFont
from PIL import ImageFont

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Weight names used in Google Fonts file names (Family-SemiBoldItalic.ttf). Only a
# fallback for directories without a METADATA.pb. OS/2 usWeightClass is not used
# because it is wrong in shipped files (Chivo-Bold says 400, Roboto-Thin says 250).
FILENAME_WEIGHTS = {
    'thin': 100, 'hairline': 100, 'extralight': 200, 'ultralight': 200, 'light': 300,
    'regular': 400, 'medium': 500, 'semibold': 600, 'demibold': 600, 'bold': 700,
    'extrabold': 800, 'ultrabold': 800, 'black': 900, 'heavy': 900,
}

# A font file that cannot draw all of these is never used
REQUIRED_CHARACTERS = string.ascii_letters + string.digits


@dataclass(frozen=True)
class FontVariant:
    """One font file and the weights it can render."""
    path: str
    italic: bool
    min_weight: float
    max_weight: float
    is_variable: bool


def read_metadata_styles(directory) -> Dict[str, Tuple[int, bool]]:
    """Read {file name: (weight, is_italic)} from a Google Fonts METADATA.pb, if there is one."""
    metadata_path = Path(directory) / "METADATA.pb"
    if not metadata_path.exists():
        return {}
    styles = {}
    text = metadata_path.read_text(encoding='utf-8')
    for block in re.findall(r'^fonts\s*\{(.*?)^\}', text, re.DOTALL | re.MULTILINE):
        fields = dict(re.findall(r'^\s*(filename|style|weight):\s*"?([^"\n]+?)"?\s*$', block, re.MULTILINE))
        if 'filename' in fields and 'weight' in fields:
            styles[fields['filename']] = (int(fields['weight']), fields.get('style') == 'italic')
    return styles


def style_from_filename(path) -> Tuple[int, bool]:
    """Guess (weight, is_italic) from a file name such as Family-SemiBoldItalic.ttf."""
    stem = re.sub(r'\[.*\]', '', Path(path).stem).lower()
    style = stem.rsplit('-', 1)[1] if '-' in stem else ''
    italic = 'italic' in style or 'oblique' in style
    style = style.replace('italic', '').replace('oblique', '')
    return FILENAME_WEIGHTS.get(style, 400), italic


def read_weight_axis(path) -> Optional[Tuple[float, float]]:
    """Return the (min, max) of a variable font's weight axis, or None if it has none."""
    try:
        axes = ImageFont.truetype(path, 16).get_variation_axes()
    except OSError:  # Not a variable font
        return None
    for axis in axes:
        if axis['name'] == b'Weight':
            return axis['minimum'], axis['maximum']
    return None


def missing_characters(path, characters=REQUIRED_CHARACTERS) -> str:
    """
    Return the characters a font file cannot draw: not in its character map, or mapped
    to an empty glyph. Pillow draws the first kind as an empty box without any error.
    """
    with TTFont(path, lazy=True) as font_file:
        mapped = font_file.getBestCmap() or {}
    font = ImageFont.truetype(path, 64)
    return ''.join(
        char for char in characters
        if ord(char) not in mapped or font.getmask(char).getbbox() is None
    )


def select_variant(variants: List[FontVariant], weight: int) -> Tuple[FontVariant, float]:
    """
    Pick the file and the real weight to render for a requested weight.

    Upright files are always preferred over italics. The weight follows the CSS font
    matching order that browsers use, so a Regular + Bold family renders Regular up to
    500 and Bold from 600. Missing weights are never synthesized: a family with a
    single weight always renders at that weight.
    """
    candidates = [v for v in variants if not v.italic] or variants

    def rank(variant):
        actual = min(max(weight, variant.min_weight), variant.max_weight)
        if actual == weight:
            tier = 0
        elif 400 <= weight <= 500:
            # Up to 500 first, then lighter, then heavier
            tier = 1 if weight < actual <= 500 else 2 if actual < weight else 3
        elif weight < 400:
            tier = 1 if actual < weight else 2
        else:
            tier = 1 if actual > weight else 2
        return tier, abs(actual - weight), not variant.is_variable, variant.path

    best = min(candidates, key=rank)
    return best, min(max(weight, best.min_weight), best.max_weight)


class FontMatcher:
    """Match font names from a list to font files in a directory."""
    
    def __init__(self, font_list_file, fonts_dir="fonts"):
        """
        Initialize the font matcher.
        
        Args:
            font_list_file: Path to a file containing a list of font names
            fonts_dir: Path to the directory containing font files
        """
        self.font_list_file = font_list_file
        self.fonts_dir = Path(fonts_dir)
        self.font_mappings = {}  # Maps font names to the font file used at weight 400
        self.font_variants = {}  # Maps font names to every usable FontVariant in the family
        self.rejected_fonts = {} # Maps font names to why their files cannot be used
        self.font_cache = {}     # Cache for loaded fonts
        
        # Load all font files
        self._discover_font_files()
        
        # Match font names to font files
        self._match_fonts()
    
    def normalize_font_name(self, name):
        """Normalize a font name by removing spaces and converting to lowercase."""
        return name.replace(' ', '').lower()
    
    def _discover_font_files(self):
        """Discover all font files in the fonts directory."""
        self.all_font_files = {}
        
        # Find all .ttf files using glob
        ttf_files = glob.glob(str(self.fonts_dir / "**" / "*.ttf"), recursive=True)
        
        # Group font files by directory
        for file_path in ttf_files:
            dir_name = os.path.basename(os.path.dirname(file_path))
            if dir_name not in self.all_font_files:
                self.all_font_files[dir_name] = []
            self.all_font_files[dir_name].append(file_path)
        
        logger.info(f"Found {len(ttf_files)} font files in {len(self.all_font_files)} directories")
    
    def _match_fonts(self):
        """Match font names from the list to font files."""
        # Read font list
        with open(self.font_list_file, 'r', encoding='utf-8') as f:
            font_names = [line.strip() for line in f if line.strip()]
        
        # Try to match each font name to a directory
        for font_name in font_names:
            normalized_name = self.normalize_font_name(font_name)
            
            # Try exact directory name match
            if normalized_name in self.all_font_files:
                self._add_font(font_name, self.all_font_files[normalized_name])
                continue
            
            # Try to find a directory that contains this font name
            found = False
            for dir_name, font_files in self.all_font_files.items():
                if normalized_name in dir_name.lower():
                    logger.warning(f"No exact match for font: {font_name}, using directory {dir_name}")
                    self._add_font(font_name, font_files)
                    found = True
                    break
            
            if not found:
                logger.warning(f"No match found for font: {font_name}, {normalized_name}")
        
        logger.info(f"Matched {len(self.font_mappings)} out of {len(font_names)} fonts")
    
    def _add_font(self, font_name, font_files):
        """Register every usable file of a family, with the weights each one can render."""
        metadata = {}
        for directory in {os.path.dirname(f) for f in font_files}:
            metadata.update(read_metadata_styles(directory))
        
        variants = []
        for path in sorted(font_files):
            missing = missing_characters(path)
            if missing:
                logger.warning(f"Not using {path} for font {font_name}: it cannot draw {missing}")
                continue
            weight, italic = metadata.get(os.path.basename(path)) or style_from_filename(path)
            axis = read_weight_axis(path)
            min_weight, max_weight = axis or (weight, weight)
            variants.append(FontVariant(path, italic, min_weight, max_weight, axis is not None))
        
        if not variants:
            directory = os.path.basename(os.path.dirname(font_files[0]))
            self.rejected_fonts[font_name] = f"no file in {directory} has all letters and digits"
            return
        
        self.font_variants[font_name] = variants
        self.font_mappings[font_name] = select_variant(variants, 400)[0].path
    
    def get_available_fonts(self):
        """Get a list of available fonts that have matching files."""
        return list(self.font_mappings.keys())
    
    def get_font_file(self, font_name):
        """
        Get the file path for a font.
        
        Args:
            font_name: Font name as it appears in the font list file
            
        Returns:
            Path to the font file
            
        Raises:
            ValueError: If the font is not found
        """
        if font_name in self.font_mappings:
            return self.font_mappings[font_name]
        else:
            raise ValueError(f"Font '{font_name}' not found in available fonts")
    
    def load_font(self, font_name, font_size, font_weight=400):
        """
        Load a font with the specified name, size and weight.
        
        Args:
            font_name: Font name as it appears in the font list file
            font_size: Size of the font to load
            font_weight: Requested weight (100-900). The closest weight the family
                really has is used, see select_variant.
            
        Returns:
            PIL ImageFont object
            
        Raises:
            ValueError: If the font is not found
        """
        if font_name not in self.font_variants:
            raise ValueError(f"Font '{font_name}' not found in available fonts")
        variant, weight = select_variant(self.font_variants[font_name], font_weight)
        
        cache_key = (variant.path, font_size, weight)
        if cache_key in self.font_cache:
            return self.font_cache[cache_key]
        
        try:
            font = ImageFont.truetype(variant.path, font_size)
            if variant.is_variable:
                # Axes other than weight (width, optical size, ...) stay at their default
                font.set_variation_by_axes([
                    weight if axis['name'] == b'Weight' else axis['default']
                    for axis in font.get_variation_axes()
                ])
        except Exception as e:
            raise ValueError(f"Failed to load font '{font_name}' from {variant.path}: {e}")
        
        self.font_cache[cache_key] = font
        return font
    
    def get_unmatched_fonts(self):
        """Get a list of fonts from the font list that don't have usable matching files."""
        with open(self.font_list_file, 'r', encoding='utf-8') as f:
            all_fonts = [line.strip() for line in f if line.strip()]
        
        return [font for font in all_fonts if font not in self.font_mappings]
    
    def generate_pruned_font_list(self, output_file):
        """
        Generate a new font list containing only the fonts that have matching files.
        
        Args:
            output_file: Path to the output file
        """
        with open(output_file, 'w', encoding='utf-8') as f:
            for font_name in self.get_available_fonts():
                f.write(f"{font_name}\n")
        
        logger.info(f"Generated pruned font list with {len(self.font_mappings)} fonts")

# Example usage
if __name__ == "__main__":
    font_matcher = FontMatcher("data_generation/full_fonts_list.txt", "fonts")
    
    # Print some stats
    available_fonts = font_matcher.get_available_fonts()
    unmatched_fonts = font_matcher.get_unmatched_fonts()
    
    print(f"Found {len(available_fonts)} available fonts out of {len(available_fonts) + len(unmatched_fonts)} in the list")
    
    # Print a few examples
    print("\nSample available fonts:")
    for font_name in available_fonts[:5]:
        font_file = font_matcher.get_font_file(font_name)
        print(f"Font '{font_name}' -> {font_file}")
    
    print("\nUnmatched fonts:")
    for font_name in unmatched_fonts:
        print(f"Font '{font_name}' not found")
    # Generate a pruned font list
    font_matcher.generate_pruned_font_list("available_fonts.txt")
    
    # Test loading a font
    try:
        font = font_matcher.load_font(available_fonts[0], 24)
        print(f"\nSuccessfully loaded {available_fonts[0]} at size 24")
    except ValueError as e:
        print(f"\nError loading font: {e}")