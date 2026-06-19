"""Harvest arXiv papers on electromembrane processes / electroconvection.

Queries the arXiv Atom API over a set of topical search terms, deduplicates by
arXiv id, scores each hit by keyword relevance, then downloads the top-N PDFs
into the RAG raw-documents directory and writes a JSONL manifest.

No new dependencies: uses httpx (already a project dep) + stdlib xml parsing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

# Be a polite API citizen: >=3s between requests, identify ourselves.
REQUEST_DELAY = 3.5
USER_AGENT = "domain-rag-harvester/0.1 (academic RAG knowledge base; mailto:didoperecords@gmail.com)"

CATEGORIES = ["physics.flu-dyn", "physics.chem-ph", "cond-mat.soft", "physics.app-ph"]

# Search terms grouped by topic; each becomes a title/abstract query.
SEARCH_TERMS = [
    # core electromembrane
    "electromembrane",
    "electrodialysis",
    "reverse electrodialysis",
    "ion-exchange membrane",
    "bipolar membrane",
    # electroconvection / instabilities
    "electroconvection",
    "electro-osmotic instability",
    "electrokinetic instability",
    "concentration polarization membrane",
    "overlimiting current",
    "limiting current membrane",
    # adjacent (to reach 100)
    "electrodeionization",
    "capacitive deionization",
    "membrane desalination",
    "ion concentration polarization",
    "electroosmotic flow membrane",
    # extra membrane-specific terms (keep on-topic pool >= target)
    "electroconvective instability",
    "Nernst-Planck membrane",
    "space charge membrane",
    "diffusion layer membrane",
    "Donnan exclusion membrane",
    "electrolyte concentration polarization",
    "selective membrane electric current",
    "water splitting bipolar membrane",
]

# Papers matching these are a DIFFERENT phenomenon (electroconvection /
# electric-field pattern formation in liquid crystals & electrorheological
# fluids) and must be excluded from an electromembrane knowledge base.
EXCLUDE_KEYWORDS = [
    "nematic",
    "liquid crystal",
    "liquid-crystal",
    "electrorheological",
    "smectic",
    "cholesteric",
    "freedericksz",
    "freederi",
]

# Keywords for relevance scoring of title+abstract (weight by specificity).
SCORE_KEYWORDS = {
    "electromembrane": 5,
    "electrodialysis": 5,
    "electroconvection": 5,
    "electroconvective": 5,
    "ion-exchange membrane": 4,
    "bipolar membrane": 4,
    "overlimiting": 4,
    "concentration polarization": 3,
    "electro-osmotic instability": 4,
    "electrokinetic instability": 3,
    "limiting current": 2,
    "nernst-planck": 2,
    "electrodeionization": 3,
    "capacitive deionization": 2,
    "ion concentration polarization": 3,
    "desalination": 1,
    "electrodialytic": 4,
    "membrane": 1,
    "electrokinetic": 1,
    "electroosmotic": 1,
}


@dataclass
class Paper:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: str
    pdf_url: str
    score: int = 0
    matched_queries: list[str] = field(default_factory=list)


def build_query(term: str) -> str:
    """Search term in title or abstract, restricted to relevant categories."""
    field_clause = f'(ti:"{term}" OR abs:"{term}")'
    cat_clause = " OR ".join(f"cat:{c}" for c in CATEGORIES)
    return f"{field_clause} AND ({cat_clause})"


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_response(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = entry.findtext(f"{ATOM}id", default="")
        # e.g. http://arxiv.org/abs/2103.01234v2 -> 2103.01234
        m = re.search(r"abs/([^v]+)(?:v\d+)?$", raw_id)
        arxiv_id = m.group(1) if m else raw_id.rsplit("/", 1)[-1]

        title = normalize_ws(entry.findtext(f"{ATOM}title", default=""))
        abstract = normalize_ws(entry.findtext(f"{ATOM}summary", default=""))
        published = entry.findtext(f"{ATOM}published", default="")[:10]

        authors = [
            normalize_ws(a.findtext(f"{ATOM}name", default=""))
            for a in entry.findall(f"{ATOM}author")
        ]
        categories = [
            c.attrib.get("term", "")
            for c in entry.findall(f"{ATOM}category")
        ]

        pdf_url = ""
        for link in entry.findall(f"{ATOM}link"):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=title,
                authors=authors,
                abstract=abstract,
                categories=categories,
                published=published,
                pdf_url=pdf_url,
            )
        )
    return papers


def is_excluded(p: Paper) -> bool:
    haystack = f"{p.title} {p.abstract}".lower()
    return any(kw in haystack for kw in EXCLUDE_KEYWORDS)


def score_paper(p: Paper) -> int:
    haystack = f"{p.title} {p.abstract}".lower()
    return sum(weight for kw, weight in SCORE_KEYWORDS.items() if kw in haystack)


def search_term(
    client: httpx.Client, term: str, per_term: int, verbose: bool = True
) -> list[Paper]:
    params = {
        "search_query": build_query(term),
        "start": 0,
        "max_results": per_term,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    resp = client.get(ARXIV_API, params=params, timeout=60)
    resp.raise_for_status()
    papers = parse_response(resp.text)
    if verbose:
        print(f"  '{term}': {len(papers)} hits")
    return papers


def harvest(per_term: int) -> dict[str, Paper]:
    found: dict[str, Paper] = {}
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for i, term in enumerate(SEARCH_TERMS):
            try:
                papers = search_term(client, term, per_term)
            except Exception as e:  # noqa: BLE001
                print(f"  '{term}': ERROR {e}", file=sys.stderr)
                papers = []
            for p in papers:
                if p.arxiv_id in found:
                    found[p.arxiv_id].matched_queries.append(term)
                else:
                    p.matched_queries.append(term)
                    p.score = score_paper(p)
                    found[p.arxiv_id] = p
            if i < len(SEARCH_TERMS) - 1:
                time.sleep(REQUEST_DELAY)
    return found


def download_pdfs(papers: list[Paper], raw_dir: Path) -> int:
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    ok = 0
    with httpx.Client(headers=headers, follow_redirects=True, timeout=120) as client:
        for i, p in enumerate(papers, 1):
            safe_id = p.arxiv_id.replace("/", "_")
            dest = raw_dir / f"{safe_id}.pdf"
            if dest.exists() and dest.stat().st_size > 0:
                print(f"  [{i}/{len(papers)}] {safe_id} already present, skip")
                ok += 1
                continue
            try:
                r = client.get(p.pdf_url)
                r.raise_for_status()
                dest.write_bytes(r.content)
                ok += 1
                print(f"  [{i}/{len(papers)}] {safe_id} <- {len(r.content)//1024} KB")
            except Exception as e:  # noqa: BLE001
                print(f"  [{i}/{len(papers)}] {safe_id} FAILED: {e}", file=sys.stderr)
            time.sleep(REQUEST_DELAY)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=100, help="number of papers to keep")
    parser.add_argument("--per-term", type=int, default=60, help="max results per search term")
    parser.add_argument("--min-score", type=int, default=2, help="drop papers below this relevance score")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "raw",
        help="where to write PDFs (default: data/raw)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parent / "manifest.jsonl",
    )
    parser.add_argument("--dry-run", action="store_true", help="search + manifest only, no PDF download")
    args = parser.parse_args()

    print(f"Searching arXiv across {len(SEARCH_TERMS)} terms (per_term={args.per_term})...")
    found = harvest(args.per_term)
    print(f"\nUnique papers found: {len(found)}")

    excluded = [p for p in found.values() if is_excluded(p)]
    print(f"Excluded (liquid-crystal / electrorheological, off-topic): {len(excluded)}")

    ranked = sorted(
        (p for p in found.values() if not is_excluded(p)),
        key=lambda p: (p.score, len(p.matched_queries)),
        reverse=True,
    )
    relevant = [p for p in ranked if p.score >= args.min_score]
    print(f"On-topic above min-score ({args.min_score}): {len(relevant)}")

    selected = relevant[: args.target]
    print(f"Selected: {len(selected)} (target={args.target})")

    args.manifest.write_text(
        "\n".join(json.dumps(asdict(p), ensure_ascii=False) for p in selected) + "\n",
        encoding="utf-8",
    )
    print(f"Manifest -> {args.manifest}")

    if selected:
        print("\nTop 10 by relevance:")
        for p in selected[:10]:
            print(f"  [{p.score:>2}] {p.arxiv_id}  {p.title[:70]}")

    if args.dry_run:
        print("\n--dry-run: skipping PDF download.")
        return

    print(f"\nDownloading {len(selected)} PDFs to {args.raw_dir} ...")
    ok = download_pdfs(selected, args.raw_dir)
    print(f"\nDone. {ok}/{len(selected)} PDFs in place.")


if __name__ == "__main__":
    main()
