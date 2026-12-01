"""Adds the unit tests' comparison figures to the documentation site.

The tests write their Python against Julia figures to

    tests/test_generated_figures/<category>/<signal>/[<group>/]<figure>.png

and the page docs/tests/ (site path tests/) displays them, one tab per category and signal.
GitHub Pages serves no directory listings, so the page reads the manifest.json written here: the
sorted list of every figure's path relative to test_generated_figures/. The site shows the
figures committed to the repository; the docs CI does not run the tests.

MkDocs runs on_post_build after every build (mkdocs.yml `hooks`). Standalone:

    python tests/build_test_figures_site.py --out_dir <dir>
"""

import argparse
import glob
import json
import os
import shutil

FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_generated_figures")
#where the page lives inside the built site
SITE_SUBDIR = "tests"
#the folder of the built site the figures are copied into
SITE_FIGURES_DIR = "figures"
MANIFEST_FILE_NAME = "manifest.json"
FIGURE_GLOB = "**/*.png"

def build(figures_dir, out_dir):
    """Copies every PNG under out_dir/figures/ and writes out_dir/manifest.json."""
    figures = sorted(os.path.relpath(path, figures_dir).replace(os.sep, "/")
                     for path in glob.glob(os.path.join(figures_dir, FIGURE_GLOB), recursive = True))
    for figure in figures:
        target = os.path.join(out_dir, SITE_FIGURES_DIR, figure)
        os.makedirs(os.path.dirname(target), exist_ok = True)
        shutil.copyfile(os.path.join(figures_dir, figure), target)
    os.makedirs(out_dir, exist_ok = True)
    with open(os.path.join(out_dir, MANIFEST_FILE_NAME), "w") as manifest_file:
        json.dump({"figures": figures}, manifest_file, indent = 1)
    return figures

def on_post_build(config, **kwargs):
    """MkDocs hook: add the figures and the manifest to the built site."""
    build(FIGURES_DIR, os.path.join(config["site_dir"], SITE_SUBDIR))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    parser.add_argument("--out_dir", required = True,
                        help = "where figures/ and manifest.json are written")
    args = parser.parse_args()
    build(FIGURES_DIR, args.out_dir)
