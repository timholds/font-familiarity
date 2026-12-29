"""Download the families in a font list from google/fonts, at one fixed commit.

Run from the repo root: python data_generation/download_google_fonts.py
Then render with: --font_file data_generation/dataset_fonts.txt --fonts_dir google-fonts
Needs git 2.25 or newer. Only the listed families are downloaded.
"""
import argparse
import subprocess
from pathlib import Path

REPOSITORY = "https://github.com/google/fonts"
# Changing this changes the training data: letter shapes and weights differ between versions
COMMIT = "d50d12f162efc7bde4ce60f64b03949c56c9f317"  # 2026-12-25


def select_folders(folders, font_names):
    """Return ({font name: folder}, [names without a folder]) for folders such as ofl/karla."""
    by_family = {folder.split("/")[1]: folder for folder in folders if folder.count("/") == 1}
    found = {}
    missing = []
    for name in font_names:
        folder = by_family.get(name.replace(" ", "").lower())
        if folder:
            found[name] = folder
        else:
            missing.append(name)
    return found, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font_file", default="data_generation/dataset_fonts.txt", help="Font names, one per line")
    parser.add_argument("--output_dir", default="google-fonts", help="New folder for the fonts")
    args = parser.parse_args()

    names = [line.strip() for line in Path(args.font_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not (output_dir / ".git").exists():
        raise SystemExit(f"{output_dir} already has other files in it. Choose a new --output_dir.")

    def git(*arguments, **kwargs):
        return subprocess.run(["git", "-C", str(output_dir), *arguments], check=True, text=True, **kwargs)

    output_dir.mkdir(parents=True, exist_ok=True)
    git("init", "--quiet")
    git("fetch", "--depth", "1", "--filter=blob:none", REPOSITORY, COMMIT)
    listing = git("ls-tree", "-r", "-d", "--name-only", COMMIT, stdout=subprocess.PIPE).stdout
    found, missing = select_folders(listing.splitlines(), names)
    if missing:
        raise SystemExit(f"Not in google/fonts at {COMMIT[:7]}: {', '.join(missing)}")

    # The files themselves are fetched by the checkout, from the remote set here
    git("config", "remote.origin.url", REPOSITORY)
    git("config", "remote.origin.promisor", "true")
    git("config", "remote.origin.partialclonefilter", "blob:none")
    git("sparse-checkout", "init", "--cone")
    git("sparse-checkout", "set", "--stdin", input="\n".join(found.values()))
    git("checkout", "--quiet", "--detach", COMMIT)
    print(f"{len(found)} font families from google/fonts {COMMIT[:7]} are in {output_dir}")


if __name__ == "__main__":
    main()
