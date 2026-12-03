#!/usr/bin/env python3
"""
Zero-dependency static site builder for Tuna Meral's academic website.
Compiles data/*.json and _templates/ into static HTML files.
"""

import os
import json
import re
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / "data"
TEMPLATES_DIR = ROOT_DIR / "_templates"
PAGES_DIR = TEMPLATES_DIR / "pages"
SITE_DIR = ROOT_DIR / "_site"

def load_json(filename):
    with open(DATA_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)

def new_tab(url):
    # mailto: links in a new tab leave a stray blank tab in some browsers.
    return ' target="_blank" rel="noopener"' if url.startswith("http") else ""

def render_social_links(profile):
    return " ".join(f'<a href="{s["url"]}"{new_tab(s["url"])}>{s["name"]}</a>' for s in profile.get("social", []))

def render_venue(pub):
    # "ICML 2025 (Oral)" -> venue + award badge; other parentheticals (e.g. "Main Technical Track") are dropped.
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", pub["venue"])
    base, extra = (m.group(1), m.group(2)) if m else (pub["venue"], "")
    if str(pub["year"]) not in base:
        base = f"{base} {pub['year']}"
    badge = f' <span class="award">{extra}</span>' if extra in ("Oral", "Highlight") else ""
    return f'<span class="venue">{base}</span>{badge}'

def render_pub(pub, details=False):
    link = pub.get("link") or next(iter(pub.get("links", {}).values()), "")
    title = f'<a class="pub__title" href="{link}"{new_tab(link)}>{pub["title"]}</a>' if link else f'<span class="pub__title">{pub["title"]}</span>'
    links = [f'<a href="{url}"{new_tab(url)}>{name}</a>' for name, url in pub.get("links", {}).items()]
    note = '<span class="pub__note"><sup>*</sup> equal contribution</span>' if "<sup>*</sup>" in pub["authors"] else ""
    desc = cite = ""
    if details:
        desc = f'<p class="pub__desc">{pub["description"]}</p>' if pub.get("description") else ""
        if pub.get("bibtex"):
            links.append(f'<button type="button" class="link-button" aria-expanded="false" aria-controls="{pub["id"]}" onclick="toggleCitation(\'{pub["id"]}\', this)">Cite</button>')
            cite = f"""
      <div id="{pub['id']}" class="bibtex" hidden>
        <button type="button" class="link-button" onclick="copyCitation('{pub['id']}', this)">Copy</button>
        <pre>{pub['bibtex']}</pre>
      </div>"""
    img = f'<img src="{pub["image"]}" alt="" loading="lazy">' if pub.get("image") else ""
    return f"""  <article class="pub{'' if img else ' pub--no-image'}">
    {img}
    <div>
      {title}
      <span class="pub__authors">{pub['authors']}</span>{note}
      <span class="pub__meta">{render_venue(pub)} <span class="pub__links">{" ".join(links)}</span></span>{desc}{cite}
    </div>
  </article>"""

def render_featured_publications(publications):
    return "\n".join(render_pub(p) for p in publications if p.get("selected"))

def render_all_publications(publications):
    sections = []
    for year in dict.fromkeys(p["year"] for p in publications):
        sections.append(f"<h2>{year}</h2>\n" + "\n".join(render_pub(p, details=True) for p in publications if p["year"] == year))
    return "\n".join(sections)

def render_news_item(item):
    links = " ".join(f'<a href="{l["url"]}"{new_tab(l["url"])}>{l["text"]}</a>' for l in item.get("links", []))
    # Same link spacing as publication entries.
    links = f' <span class="pub__links">{links}</span>' if links else ""
    return f'  <li><time>{item["date"]}</time><span>{item["content"]}{links}</span></li>'

def render_home_news(news_items, count=5):
    return "\n".join(render_news_item(n) for n in [n for n in news_items if n.get("sidebar", True)][:count])

def render_news_timeline(news_items):
    sections = []
    for year in sorted({n["year"] for n in news_items}, reverse=True):
        rows = "\n".join(render_news_item(n) for n in news_items if n["year"] == year)
        sections.append(f'<h2>{year}</h2>\n<ul class="dated">\n{rows}\n</ul>')
    return "\n".join(sections)

def build():
    profile = load_json("profile.json")
    publications = load_json("publications.json")
    news = load_json("news.json")

    base_template = open(TEMPLATES_DIR / "base.html", "r", encoding="utf-8").read()

    rendered_featured_pubs = render_featured_publications(publications)
    rendered_all_pubs = render_all_publications(publications)
    rendered_timeline = render_news_timeline(news)

    pages = [
        {
            "template": "index.html",
            "output": "index.html",
            "title": "Tuna Meral &#8211; Ph.D. Candidate, Virginia Tech",
            "page_description": "Ph.D. candidate at Virginia Tech researching controllable and efficient generative vision models (image and video generation). On the job market for Spring 2027.",
            "page_url": "/",
            "current_nav": "home",
            "page_header": "",
            "substitutions": {
                "{{featured_publications}}": rendered_featured_pubs,
                "{{home_news}}": render_home_news(news),
                "{{social_links}}": render_social_links(profile)
            }
        },
        {
            "template": "publications.html",
            "output": "publications/index.html",
            "title": "Publications &#8211; Tuna Meral",
            "page_description": "Publications and preprints by Tuna Meral on generative AI, spherical flow matching, and video diffusion models.",
            "page_url": "/publications/",
            "current_nav": "publications",
            "page_header": "\n        <h1>Publications</h1>\n      ",
            "substitutions": {
                "{{publications_list}}": rendered_all_pubs
            }
        },
        {
            "template": "news.html",
            "output": "news/index.html",
            "title": "News &#8211; Tuna Meral",
            "page_description": "Recent research news, paper releases, fellowship awards, and career milestones for Tuna Meral.",
            "page_url": "/news/",
            "current_nav": "news",
            "page_header": "\n        <h1>News</h1>\n      ",
            "substitutions": {
                "{{news_timeline}}": rendered_timeline
            }
        },
        {
            "template": "404.html",
            "output": "404.html",
            "title": "Page Not Found &#8211; Tuna Meral",
            "page_description": "Page not found.",
            "page_url": "/404.html",
            "current_nav": "",
            "page_header": "\n        <h1>Page Not Found</h1>\n      ",
            "substitutions": {}
        }
    ]

    # Ensure output directories exist
    (ROOT_DIR / "publications").mkdir(exist_ok=True)
    (ROOT_DIR / "news").mkdir(exist_ok=True)
    SITE_DIR.mkdir(exist_ok=True)
    (SITE_DIR / "publications").mkdir(exist_ok=True)
    (SITE_DIR / "news").mkdir(exist_ok=True)

    for p in pages:
        page_body = open(PAGES_DIR / p["template"], "r", encoding="utf-8").read()

        # Guard: Strip accidental full-page wrapper tags if pasted into page templates
        if "<header" in page_body or "<footer" in page_body or "<body" in page_body:
            # Extract content from inside .article-wrap if present, or strip header/footer
            m_wrap = re.search(r'<div class="article-wrap">(.*?)</div>\s*</article>', page_body, re.DOTALL)
            if m_wrap:
                page_body = m_wrap.group(1).strip()
            else:
                page_body = re.sub(r'<header.*?</header>', '', page_body, flags=re.DOTALL)
                page_body = re.sub(r'<footer.*?</footer>', '', page_body, flags=re.DOTALL)
                page_body = re.sub(r'<head.*?</head>', '', page_body, flags=re.DOTALL)

        for placeholder, value in p["substitutions"].items():
            page_body = page_body.replace(placeholder, value)


        html = base_template
        html = html.replace("{{title}}", p["title"])
        html = html.replace("{{page_description}}", p["page_description"])
        html = html.replace("{{page_url}}", p["page_url"])
        html = html.replace("{{page_header}}", p["page_header"])
        html = html.replace("{{content}}", page_body)
        # Home already shows the name as its heading.
        html = html.replace("{{brand}}", "" if p["current_nav"] == "home" else '<a class="brand" href="/">Tuna Meral</a>')
        html = html.replace("{{resume_pdf}}", profile.get("resume_pdf", "#"))

        # Active nav classes
        for nav in ["publications", "news"]:
            active_str = ' aria-current="page"' if nav == p["current_nav"] else ""
            html = html.replace(f"{{{{nav_active_{nav}}}}}", active_str)

        # Write to root and to _site
        out_root = ROOT_DIR / p["output"]
        out_site = SITE_DIR / p["output"]
        with open(out_root, "w", encoding="utf-8") as f:
            f.write(html)
        with open(out_site, "w", encoding="utf-8") as f:
            f.write(html)

    # /resume/ is kept as a redirect so old links reach the CV PDF.
    redirect = f'<!doctype html><meta charset="utf-8"><title>CV &#8211; Tuna Meral</title><meta http-equiv="refresh" content="0; url={profile["resume_pdf"]}"><p><a href="{profile["resume_pdf"]}">Open the CV (PDF)</a></p>\n'
    for d in (ROOT_DIR, SITE_DIR):
        (d / "resume").mkdir(exist_ok=True)
        (d / "resume" / "index.html").write_text(redirect, encoding="utf-8")

    urls = "".join(f"  <url><loc>https://tmeral.com{p['page_url']}</loc></url>\n" for p in pages if p["page_url"] != "/404.html")
    sitemap = f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}</urlset>\n'
    robots = "User-agent: *\nAllow: /\n\nSitemap: https://tmeral.com/sitemap.xml\n"
    for d in (ROOT_DIR, SITE_DIR):
        (d / "sitemap.xml").write_text(sitemap, encoding="utf-8")
        (d / "robots.txt").write_text(robots, encoding="utf-8")

    # Copy static assets into _site
    for item in ["assets", "images"]:
        src = ROOT_DIR / item
        dst = SITE_DIR / item
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    for single_file in ["CNAME", ".nojekyll", "favicon.ico", "favicon.png", "cv.pdf"]:
        src = ROOT_DIR / single_file
        dst = SITE_DIR / single_file
        if src.exists():
            shutil.copy2(src, dst)

    print("Site built successfully! HTML generated in root and _site/.")

if __name__ == "__main__":
    build()
