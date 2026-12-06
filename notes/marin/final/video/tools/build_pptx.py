#!/usr/bin/env python3
"""Build a PPTX: one slide per build step, a full-bleed still, and (with --clips)
the step's motion clip on top that starts automatically and holds its last frame.
Fades between steps; the step's own note paragraph in the notes.

Usage (from the deck root): build_pptx.py [--png export/png] [--clips export/clips]
       [--html site/index.html] [--out export/deck.pptx] [--title T] [--author A] [--no-notes]
Run export_steps.py first; record_clips.py for --clips.
"""
import argparse
import html
import pathlib
import re

from lxml import etree
from pptx import Presentation
from pptx.util import Inches

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
AUTOPLAY = """<p:timing xmlns:p="{ns}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>
<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>
<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>
<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
<p:par><p:cTn id="5" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="6" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd>
</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>
</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>
<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>
<p:video><p:cMediaNode vol="80000"><p:cTn id="7" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn>
<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>
</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>"""


def slides_from_html(path):
    doc = path.read_text()
    out = []
    for n, body in re.findall(r'<section class="slide[^"]*" data-steps="(\d+)">(.*?)</section>', doc, re.S):
        t = re.search(r'<h[12][^>]*>(.*?)</h[12]>', body, re.S)
        title = html.unescape(re.sub(r"<[^>]+>", "", t.group(1))).replace("\xa0", " ") if t else ""
        m = re.search(r'<aside class="notes">(.*?)</aside>', body, re.S)
        parts = re.split(r"<b>Click\.</b>", m.group(1) if m else "")
        clean = [html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", p))).strip() for p in parts]
        out.append({"steps": int(n), "title": title, "notes": [clean[k] if k < len(clean) else "" for k in range(int(n))]})
    return out


def add_fade(slide):
    sld = slide._element
    tr = etree.Element(f"{{{P_NS}}}transition", spd="med")
    etree.SubElement(tr, f"{{{P_NS}}}fade")
    sld.find(f"{{{P_NS}}}clrMapOvr").addnext(tr)


def set_autoplay(slide, spid, dur_ms):
    sld = slide._element
    for old in sld.findall(f"{{{P_NS}}}timing"):
        sld.remove(old)
    timing = etree.fromstring(AUTOPLAY.format(ns=P_NS, spid=spid, dur=dur_ms))
    anchor = sld.find(f"{{{P_NS}}}transition")
    if anchor is None:
        anchor = sld.find(f"{{{P_NS}}}clrMapOvr")
    anchor.addnext(timing)


def clip_ms(mp4, fps=25):
    # duration from the frame count the recorder printed is not stored; estimate from file via mvhd
    data = mp4.read_bytes()
    i = data.find(b"mvhd")
    if i < 0:
        return 3000
    ver = data[i + 4]
    if ver == 1:
        scale = int.from_bytes(data[i + 24:i + 28], "big"); dur = int.from_bytes(data[i + 28:i + 36], "big")
    else:
        scale = int.from_bytes(data[i + 16:i + 20], "big"); dur = int.from_bytes(data[i + 20:i + 24], "big")
    return max(500, int(1000 * dur / max(scale, 1)))


def add_tiles(slide, img, W, H, desc, name, overlap=16):
    """2x2 tiles, each under 2,048 px, overlapping by `overlap` identical pixels."""
    import io
    from PIL import Image
    im = Image.open(img)
    pw, ph = im.size
    ex, ey = W / pw, H / ph
    xs = [(0, pw // 2 + overlap // 2), (pw // 2 - overlap // 2, pw)]
    ys = [(0, ph // 2 + overlap // 2), (ph // 2 - overlap // 2, ph)]
    k = 0
    for y0, y1 in ys:
        for x0, x1 in xs:
            buf = io.BytesIO()
            im.crop((x0, y0, x1, y1)).save(buf, "PNG", optimize=True)
            buf.seek(0)
            pic = slide.shapes.add_picture(buf, round(x0 * ex), round(y0 * ey), round((x1 - x0) * ex), round((y1 - y0) * ey))
            pic.name = f"{name} tile {k + 1}"
            pic._element.nvPicPr.cNvPr.set("descr", desc if k == 0 else "")
            k += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="export/png")
    ap.add_argument("--clips", default="")
    ap.add_argument("--html", default="site/index.html")
    ap.add_argument("--out", default="export/deck.pptx")
    ap.add_argument("--title", default="")
    ap.add_argument("--author", default="Deepak Buddha")
    ap.add_argument("--no-notes", action="store_true", help="leave the speaker notes out")
    ap.add_argument("--tiles", action="store_true", help="split each picture into 2x2 overlapping tiles under 2,048 px (Google Slides keeps them sharp)")
    a = ap.parse_args()
    png, clips = pathlib.Path(a.png), pathlib.Path(a.clips) if a.clips else None
    deck = slides_from_html(pathlib.Path(a.html))
    page_title = re.search(r"<title>(.*?)</title>", pathlib.Path(a.html).read_text(), re.S)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    W, H = prs.slide_width, prs.slide_height
    prs.core_properties.author = a.author
    prs.core_properties.title = a.title or (html.unescape(page_title.group(1)).split(" · ")[0].strip() if page_title else "")
    n_video = 0
    for i, sl in enumerate(deck, 1):
        for s in range(1, sl["steps"] + 1):
            img = png / f"s{i}_{s}.png"
            if not img.exists():
                raise SystemExit(f"missing {img}: run export_steps.py first")
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            desc = f"{sl['title'] or 'Title slide'} (slide {i}, step {s} of {sl['steps']})"
            if a.tiles:
                add_tiles(slide, img, W, H, desc, f"Slide {i} step {s}")
            else:
                pic = slide.shapes.add_picture(str(img), 0, 0, W, H)
                pic.name = f"Slide {i} step {s}"
                pic._element.nvPicPr.cNvPr.set("descr", desc)
            if s > 1:
                add_fade(slide)
            mp4 = clips / f"s{i}_{s}.mp4" if clips else None
            if mp4 and mp4.exists():
                poster = clips / f"s{i}_{s}_poster.png"
                mov = slide.shapes.add_movie(str(mp4), 0, 0, W, H, poster_frame_image=str(poster), mime_type="video/mp4")
                mov.name = f"Motion {i}.{s}"
                mov._element.nvPicPr.cNvPr.set("descr", desc + ", animated")
                set_autoplay(slide, mov.shape_id, clip_ms(mp4))
                n_video += 1
            if a.no_notes:
                continue
            note = sl["notes"][s - 1]
            head = f"Slide {i}, step {s}/{sl['steps']}"
            slide.notes_slide.notes_text_frame.text = f"{head}\n{note}" if note else head
    prs.save(a.out)
    print(a.out, sum(d["steps"] for d in deck), "slides,", n_video, "with motion")


if __name__ == "__main__":
    main()
