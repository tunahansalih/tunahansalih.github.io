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
    return "" if url.startswith("/") else ' target="_blank" rel="noopener"'

def render_profile_card(profile):
    social_html = []
    for s in profile.get("social", []):
        social_html.append(
            f'    <a href="{s["url"]}" class="author-social" title="{s["name"]}" aria-label="{s["name"]}">'
            f'<i class="{s["icon"]}"></i></a>'
        )
    social_links_str = "\n".join(social_html)

    return f"""<aside class="academic-author-card profile-card">
  <div class="profile-card__photo-wrap">
    <img src="{profile['photo']}" class="academic-bio-photo profile-card__photo"
      alt="{profile['name']} portrait">
  </div>

  <p class="academic-author-name profile-card__name">{profile['name']}</p>
  <p class="profile-card__role">{profile['role']}</p>
  <p class="profile-card__affiliation">{profile['affiliation']}</p>

  <div class="social-icons profile-card__social">
{social_links_str}
  </div>
</aside>"""

def render_sidebar_news(news_items, count=3):
    items_html = []
    for item in [n for n in news_items if n.get("sidebar", True)][:count]:
        links_html = ""
        if item.get("links"):
            link_tags = [f'<a href="{l["url"]}" class="sidebar-news__link"{new_tab(l["url"])}>[{l["text"]}]</a>' for l in item["links"]]
            links_html = f"""
            <span class="sidebar-news__links">
              {" ".join(link_tags)}
            </span>"""

        items_html.append(f"""      <li class="sidebar-news__item">
        <time class="sidebar-news__date">{item['date']}</time>
        <div class="sidebar-news__body">
          {item['content']}{links_html}
        </div>
      </li>""")

    list_str = "\n".join(items_html)
    return f"""<section class="sidebar-news" aria-label="Recent news">
  <h2 class="sidebar-news__title">Recent news</h2>
  <ul class="sidebar-news__list">
{list_str}
  </ul>
  <p class="sidebar-news__more">
    <a href="/news/">All news &rarr;</a>
  </p>
</section>"""

def render_featured_publications(publications):
    cards = []
    for pub in publications:
        if not pub.get("selected"):
            continue

        link = pub.get("link") or (next(iter(pub["links"].values())) if pub.get("links") else "#")
        img_src = pub.get("image", "")

        links_html = ""
        if pub.get("links"):
            link_tags = [f'<a href="{url}" class="pub-btn" target="_blank" rel="noopener">{name}</a>' for name, url in pub["links"].items()]
            links_html = f"""
            <div class="pub-actions">
              {" ".join(link_tags)}
            </div>"""

        equal_note = ""
        if "<sup>*</sup>" in pub["authors"]:
            equal_note = '\n          <p class="featured-pub-note"><sup>*</sup> denotes equal contribution.</p>'

        cards.append(f"""      <article class="featured-pub-card">
        <figure class="featured-pub-image">
          <a class="featured-pub-image-frame" href="{link}" target="_blank" rel="noopener">
            <img src="{img_src}" onerror="this.style.display='none'; this.parentElement.classList.add('featured-pub-image-frame--empty');" alt="{pub['title']}" />
          </a>
        </figure>

        <div class="featured-pub-content">
          <h3>
            <a href="{link}" target="_blank" rel="noopener">{pub['title']}</a>
          </h3>
          <p class="pub-venue-tags">
            {render_venue_tags(pub['venue'])}{'' if str(pub['year']) in pub['venue'] else f' <span class="venue-tag venue-tag--plain">{pub["year"]}</span>'}
          </p>
          <p class="featured-pub-authors">{pub['authors']}</p>{equal_note}
{links_html}
        </div>
      </article>""")

    return "\n".join(cards)

NON_PEER_REVIEWED = ("preprint", "under review", "workshop", "thesis")

def render_venue_tags(venue):
    # "ICML 2025 (Oral)" -> venue tag + award tag; other parentheticals (e.g. "Main Technical Track") are dropped.
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", venue)
    base, extra = (m.group(1), m.group(2)) if m else (venue, "")
    kind = "plain" if any(w in base.lower() for w in NON_PEER_REVIEWED) else "peer"
    tags = f'<span class="venue-tag venue-tag--{kind}">{base}</span>'
    if extra in ("Oral", "Highlight"):
        tags += f' <span class="venue-tag venue-tag--award">{extra}</span>'
    return tags

def render_all_publications(publications):
    sections = []
    years = []
    for pub in publications:
        if pub["year"] not in years:
            years.append(pub["year"])

    for year in years:
        cards = []
        for pub in (p for p in publications if p["year"] == year):
            link = pub.get("link") or (next(iter(pub["links"].values())) if pub.get("links") else "")
            title_html = f'<a href="{link}" target="_blank" rel="noopener">{pub["title"]}</a>' if link else pub["title"]
            desc_html = f'\n          <p class="featured-pub-desc">{pub["description"]}</p>' if pub.get("description") else ""
            equal_note = '\n          <p class="featured-pub-note"><sup>*</sup> denotes equal contribution.</p>' if "<sup>*</sup>" in pub["authors"] else ""

            buttons = [f'<a href="{url}" class="pub-btn" target="_blank" rel="noopener">{name}</a>' for name, url in pub.get("links", {}).items()]
            cite_html = ""
            if pub.get("bibtex"):
                buttons.append(f'<button type="button" class="pub-btn" aria-expanded="false" aria-controls="{pub["id"]}" onclick="toggleCitation(\'{pub["id"]}\', this)">Cite</button>')
                cite_html = f"""
          <div id="{pub['id']}" class="citation-text-academic" hidden="">
            <button type="button" class="pub-btn pub-btn--copy" onclick="copyCitation('{pub['id']}', this)">Copy</button>
            <pre>{pub['bibtex']}</pre>
          </div>"""
            actions_html = f'\n          <div class="pub-actions">{" ".join(buttons)}</div>' if buttons else ""

            figure_html, mod = "", " pub-card--no-image"
            if pub.get("image"):
                mod = ""
                tag, href = ("a", f' href="{link}" target="_blank" rel="noopener"') if link else ("div", "")
                figure_html = f"""
        <figure class="featured-pub-image">
          <{tag} class="featured-pub-image-frame"{href}>
            <img src="{pub['image']}" loading="lazy" onerror="this.style.display='none'; this.parentElement.classList.add('featured-pub-image-frame--empty');" alt="{pub['title']}" />
          </{tag}>
        </figure>"""

            cards.append(f"""      <article class="featured-pub-card pub-card{mod}">{figure_html}
        <div class="featured-pub-content">
          <h3>{title_html}</h3>
          <p class="pub-venue-tags">{render_venue_tags(pub['venue'])}</p>
          <p class="featured-pub-authors">{pub['authors']}</p>{equal_note}{desc_html}{actions_html}{cite_html}
        </div>
      </article>""")

        sections.append(f'    <h2 class="pub-year-heading">{year}</h2>\n' + "\n".join(cards))

    return "\n".join(sections)

def render_resume_publications(publications):
    blocks = []
    for pub in publications:
        links_parts = []
        if pub.get("links"):
            for name, url in pub["links"].items():
                links_parts.append(f'<a href="{url}">{name}</a>')
        links_str = f"<br />\n{' &middot; '.join(links_parts)}" if links_parts else ""

        blocks.append(f"""<p><code>{pub['year']}</code><br />
<strong>{pub['title']}</strong><br />
{pub['authors']}<br />
<em>{pub['venue']}</em>{links_str}</p>""")

    return "\n\n".join(blocks)

def render_news_timeline(news_items):
    by_year = {}
    for item in news_items:
        y = item["year"]
        by_year.setdefault(y, []).append(item)

    timeline_blocks = []
    for year in sorted(by_year.keys(), reverse=True):
        timeline_blocks.append(f'      <h2 class="pub-year-heading">{year}</h2>\n')
        for item in by_year[year]:
            links_html = ""
            if item.get("links"):
                link_tags = [f'<a href="{l["url"]}" class="timeline-link"{new_tab(l["url"])}>{l["text"]}</a>' for l in item["links"]]
                links_html = f"""
            <div class="timeline-links">
              {" ".join(link_tags)}
            </div>"""

            timeline_blocks.append(f"""        <article class="timeline-item" data-type="{item.get('type', 'milestone')}">
          <p class="timeline-date">{item['date']}</p>
          <div class="timeline-content">
            {item['content']}
          </div>
{links_html}
        </article>""")

    return "\n".join(timeline_blocks)

def build():
    profile = load_json("profile.json")
    publications = load_json("publications.json")
    news = load_json("news.json")

    base_template = open(TEMPLATES_DIR / "base.html", "r", encoding="utf-8").read()

    rendered_profile = render_profile_card(profile)
    rendered_sidebar_news = render_sidebar_news(news, count=3)
    rendered_featured_pubs = render_featured_publications(publications)
    rendered_all_pubs = render_all_publications(publications)
    rendered_resume_pubs = render_resume_publications(publications)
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
            "sidebar_extra": f"\n{rendered_sidebar_news}",
            "substitutions": {
                "{{featured_publications}}": rendered_featured_pubs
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
            "sidebar_extra": "",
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
            "sidebar_extra": "",
            "substitutions": {
                "{{news_timeline}}": rendered_timeline
            }
        },
        {
            "template": "resume.html",
            "output": "resume/index.html",
            "title": "Resume &#8211; Tuna Meral",
            "page_description": "Curriculum vitae and academic resume for Tuna Meral, Ph.D. Candidate at Virginia Tech.",
            "page_url": "/resume/",
            "current_nav": "resume",
            "page_header": "\n        <h1>Resume</h1>\n      ",
            "sidebar_extra": "",
            "substitutions": {
                "{{resume_publications}}": rendered_resume_pubs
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
            "sidebar_extra": "",
            "substitutions": {}
        }
    ]

    # Ensure output directories exist
    (ROOT_DIR / "publications").mkdir(exist_ok=True)
    (ROOT_DIR / "news").mkdir(exist_ok=True)
    (ROOT_DIR / "resume").mkdir(exist_ok=True)
    SITE_DIR.mkdir(exist_ok=True)
    (SITE_DIR / "publications").mkdir(exist_ok=True)
    (SITE_DIR / "news").mkdir(exist_ok=True)
    (SITE_DIR / "resume").mkdir(exist_ok=True)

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

        page_body = page_body.replace("{{resume_pdf}}", profile.get("resume_pdf", "#"))

        html = base_template
        html = html.replace("{{title}}", p["title"])
        html = html.replace("{{page_description}}", p["page_description"])
        html = html.replace("{{page_url}}", p["page_url"])
        html = html.replace("{{profile_card}}", rendered_profile)
        html = html.replace("{{sidebar_extra}}", p["sidebar_extra"])
        html = html.replace("{{page_header}}", p["page_header"])
        html = html.replace("{{content}}", page_body)

        # Active nav classes
        for nav in ["home", "publications", "news", "resume"]:
            active_str = " active" if nav == p["current_nav"] else ""
            html = html.replace(f"{{{{nav_active_{nav}}}}}", active_str)

        # Write to root and to _site
        out_root = ROOT_DIR / p["output"]
        out_site = SITE_DIR / p["output"]
        with open(out_root, "w", encoding="utf-8") as f:
            f.write(html)
        with open(out_site, "w", encoding="utf-8") as f:
            f.write(html)

    # Copy static assets into _site
    for item in ["assets", "images"]:
        src = ROOT_DIR / item
        dst = SITE_DIR / item
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    for single_file in ["CNAME", ".nojekyll", "favicon.ico", "favicon.png"]:
        src = ROOT_DIR / single_file
        dst = SITE_DIR / single_file
        if src.exists():
            shutil.copy2(src, dst)

    print("Site built successfully! HTML generated in root and _site/.")

if __name__ == "__main__":
    build()
