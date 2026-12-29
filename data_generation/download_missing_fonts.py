"""Add the fonts in dataset_fonts.txt that the keras-ocr v0.8.4 font release lacks.

Run from the repo root: python data_generation/download_missing_fonts.py
Files come from one fixed google/fonts commit and are checked against their sha256.
Families that already have their own folder in --fonts_dir are left alone.
"""
import argparse
from pathlib import Path
from urllib.parse import quote

from data_generation_utils import download_and_verify

COMMIT = "d50d12f162efc7bde4ce60f64b03949c56c9f317"
URL = "https://raw.githubusercontent.com/google/fonts/{commit}/ofl/{path}"
SHA256 = {
    "almendradisplay/AlmendraDisplay-Regular.ttf": "04b543a9e7bfe39262e47d47ae7ec6a04166ce2d05383a911b256cfcb783383f",
    "drsugiyama/DrSugiyama-Regular.ttf": "8436c1eae3a06126a6e0aa85b1dffb1b507d39eab7b6512a9bb1adc5d514d9b9",
    "ericaone/EricaOne-Regular.ttf": "4b135f75996959d65d425b7175f0944243fabe8e9d62238555ad9c9b19a17d93",
    "italiana/Italiana-Regular.ttf": "0ad271d9cd42a57cd5c5fa483ae2406a8138b95acb2a43eb73a8d37b7291fee9",
    "italianno/Italianno-Regular.ttf": "f6ae96dea0da46c73370eb0575848ab0eda190315bdfda3f5b252bba3dc9173c",
    "karla/Karla[wght].ttf": "ed3ca4cd9bdd899c543927c30bf5ff50706b24b3f2b7328e64b25f7d2a9d23dc",
    "leaguescript/LeagueScript-Regular.ttf": "42c3a493028aec3a2266e540a1264f7b5e26eefd17219dda9b165b928986308a",
    "ralewaydots/RalewayDots-Regular.ttf": "a35582c11e29d5d40bf5ed263f4be18c42264376b51b6b8a7a1b79252b853e09",
    "sevillana/Sevillana-Regular.ttf": "2489af08e91d2a9befde3a3a2b6138749ff65dd74e2af0cb9bc3ff52d38fd20f",
    "sixcaps/SixCaps.ttf": "7b54a46671722fb670647c9c3951e6e618b6a9d876fc5d9ae34dfd311628ae5a",
    "yanonekaffeesatz/YanoneKaffeesatz[wght].ttf": "17e3bd546d57d2c41200866ac310bd76b8c59c44cd738f6ca402a285f45e97b8",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fonts_dir", default="fonts", help="Folder with one subfolder per font family")
    args = parser.parse_args()

    for path, sha256 in SHA256.items():
        family, filename = path.split("/")
        family_dir = Path(args.fonts_dir) / family
        if any(family_dir.glob("*.ttf")):
            print(f"Already have {family}")
            continue
        download_and_verify(
            url=URL.format(commit=COMMIT, path=quote(path)),
            sha256=sha256,
            cache_dir=str(family_dir),
            filename=filename,
        )


if __name__ == "__main__":
    main()
