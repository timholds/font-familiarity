"""Render every family at every upright weight Google Fonts offers, in two layouts, squashed to 64x64.

python render.py OUT META SHARD SHARDS [FAMILIES]
"""
import asyncio
import colorsys
import io
import json
import random
import re
import sys
import zlib
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright

REPO = Path(__file__).resolve().parents[2]
CELLS = 64
PER_FAMILY = 512
LEGACY = {
    "andada": "Andada", "ek_mukta": "Ek Mukta", "fredoka_one": "Fredoka One", "gentium_basic": "Gentium Basic",
    "gentium_book_basic": "Gentium Book Basic", "merienda_one": "Merienda One",
    "montserrat_subrayada": "Montserrat Subrayada", "muli": "Muli", "open_sans_condensed": "Open Sans Condensed",
    "rubik_one": "Rubik One", "sansita_one": "Sansita One", "scheherazade": "Scheherazade",
    "source_sans_pro": "Source Sans Pro", "source_serif_pro": "Source Serif Pro",
}
LOREM = (REPO / "data_generation/lorem_ipsum.txt").read_text().split()
CUT = int(len(LOREM) * 0.8)
WORDS = [w for w in Path("/usr/share/dict/words").read_text().split() if 2 <= len(w) <= 11]


def key(name):
    return re.sub("[^a-z0-9]", "", name.lower())


def standard(rng, held_out):
    lo, hi = (CUT, len(LOREM) - 160) if held_out else (0, CUT - 160)
    s = rng.randrange(lo, hi)
    return ("width:256px;height:256px;padding:0 20px;background:#fff;color:#000;font-size:16px;line-height:1.5",
            " ".join(LOREM[s:s + 160]))


def colour(rng, light):
    r, g, b = colorsys.hls_to_rgb(rng.random(), light, rng.choice([0, 0, rng.random()]))
    return f"rgb({r * 255:.0f},{g * 255:.0f},{b * 255:.0f})"


def varied(rng, held_out):
    words = rng.sample(WORDS, rng.choice([1, 2, 3, 4, 6, 10, 20, 30]))
    if rng.random() < 0.2:
        words[rng.randrange(len(words))] = str(rng.randrange(10 ** rng.randint(1, 6)))
    text = " ".join(words).lower()
    text = rng.choice([text, text.capitalize(), text.capitalize(), text.title(), text.upper()])
    ink, paper = colour(rng, rng.uniform(0, 0.3)), colour(rng, rng.uniform(0.85, 1))
    if rng.random() < 0.35:
        ink, paper = colour(rng, rng.uniform(0.85, 1)), colour(rng, rng.uniform(0, 0.35))
    size = round(12 * 2 ** rng.uniform(0, 2.4))
    return (f"max-width:{rng.randint(120, 700)}px;padding:{rng.randint(0, 24)}px {rng.randint(0, 24)}px;"
            f"background:{paper};color:{ink};font-size:{size}px;line-height:{rng.uniform(1.1, 1.8):.2f};"
            f"letter-spacing:{rng.choice([0, 0, rng.uniform(-0.05, 0.15)]):.3f}em", text)


# part id: (layout, uses held-out randomness)
PARTS = {0: (standard, False), 1: (varied, False), 2: (standard, True), 3: (varied, True)}


def plan(weights, has_bold):
    """[(part, weight, cells)]. Regular always gets the full count so a regular-only control can be drawn."""
    others = [w for w in weights if w != 400]
    out = []
    for w in weights:
        if w == 400 or len(weights) == 1:
            n = PER_FAMILY
        else:
            n = PER_FAMILY * (0.3 if w == 700 else 0.3 / max(1, len(others) - has_bold))
        for part in (0, 1):
            out += [(part, w)] * int(np.ceil(n / CELLS))
        out += [(2, w), (3, w)]
    return out


async def render_family(page, name, family, weights, legacy, rows):
    if legacy:
        url = f"https://fonts.googleapis.com/css?family={quote_plus(family)}:{','.join(map(str, weights))}"
    else:
        url = f"https://fonts.googleapis.com/css2?family={quote_plus(family)}:wght@{';'.join(map(str, weights))}"
    await page.set_content(f'<link rel=stylesheet href="{url}"><style>body{{margin:0}}#c{{width:2048px;font-family:"{family}"}}'
                           f"#c div{{display:inline-block;vertical-align:top;overflow:hidden;box-sizing:border-box}}</style>"
                           f"<div id=c style='font-size:0'></div>", wait_until="load")
    ok = []
    for w in weights:
        got = await page.evaluate("async([f,w])=>(await document.fonts.load(`${w} 16px '${f}'`,'Hamburg')).map(x=>x.weight)", [family, w])
        if str(w) in got:
            ok.append(w)
    for n, (part, w) in enumerate(plan(ok, 700 in ok)):
        rng = random.Random(zlib.crc32(f"{name}/{w}/{part}/{n}".encode()))
        layout, held_out = PARTS[part]
        cells = [layout(rng, held_out) for _ in range(CELLS if part < 2 else 16)]
        boxes = await page.evaluate(
            """async([cells,w])=>{const c=document.getElementById('c');c.style.fontWeight=w;c.innerHTML='';
            for(const [s,t] of cells){const d=document.createElement('div');d.style.cssText=s;d.textContent=t;c.append(d)}
            await document.fonts.ready;
            return [...c.children].map(d=>{const r=d.getBoundingClientRect();return [r.left,r.top,r.right,r.bottom]})}""",
            [cells, w])
        sheet = Image.open(io.BytesIO(await page.locator("#c").screenshot())).convert("L")
        for l, t, r, b in boxes:
            cell = sheet.crop((round(l), round(t), max(round(r), round(l) + 1), max(round(b), round(t) + 1)))
            rows.append((name, w, part, np.asarray(cell.resize((64, 64), Image.BILINEAR))))
    return ok


async def main(out, meta, shard, shards, only):
    meta = {key(f["family"]): f for f in json.load(open(meta))["familyMetadataList"]}
    jobs = []
    for name in sorted(np.load(REPO / "model/label_mapping.npy", allow_pickle=True).item()):
        if key(name) in meta:
            m = meta[key(name)]
            jobs.append((name, m["family"], sorted(int(w) for w in m["fonts"] if w.isdigit()), False))
        elif name in LEGACY:
            jobs.append((name, LEGACY[name], [400, 700], True))
    jobs = [j for j in jobs if not only or j[0] in only][shard::shards]
    total, rows, failed = len(jobs), [], []

    async def worker(browser):
        page = await browser.new_page(viewport={"width": 2048, "height": 2048})
        while jobs:
            job = jobs.pop()
            for attempt in range(3):
                mine = []
                try:
                    ok = await render_family(page, *job, mine)
                    if ok:
                        break
                    error = "font did not load"
                except Exception as e:
                    error = repr(e)[:120]
            else:
                failed.append((job[0], error))
                continue
            rows.extend(mine)
            if len(jobs) % 25 == 0:
                print(shard, total - len(jobs), "/", total, len(rows), flush=True)

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        await asyncio.gather(*(worker(browser) for _ in range(3)))
        await browser.close()
    np.savez(Path(out) / f"shard{shard}.npz", image=np.stack([r[3] for r in rows]), name=[r[0] for r in rows],
             weight=np.array([r[1] for r in rows], np.int16), part=np.array([r[2] for r in rows], np.int8))
    print("done", shard, len(rows), "failed", failed, flush=True)


asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",") if len(sys.argv) > 5 else None))
