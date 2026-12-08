# slr_agent/subgraphs/fulltext.py
import os
import time
import xml.etree.ElementTree as ET
import warnings
from Bio import Entrez
from langgraph.graph import StateGraph, END
from slr_agent.db import Database
from slr_agent.grounding import ExtractionGrounder
from slr_agent.state import FulltextCounts
from slr_agent.pdf_descarga import descargarPDF


class FulltextUnavailable(Exception):
    """Raised when a paper is confirmed not in PMC Open Access."""

#funciones nuevas
def _safe_id(pmid: str) -> str:
    """Nombre seguro para archivos (OpenAlex/arXiv usan :// y .)."""
    return pmid.replace("openalex:", "").replace("arxiv:", "") \
               .replace("/", "_").replace(":", "_")[:80]


def _save_pdf(content: bytes, output_dir: str, run_id: str, prefix: str, pmid: str) -> str | None:
    """Guarda el PDF en outputs/{run_id}/pdfs/ si es un PDF real."""
    if not content.startswith(b"%PDF"):
        return None
    pdfs_dir = os.path.join(output_dir, run_id, "pdfs")
    os.makedirs(pdfs_dir, exist_ok=True)
    path = os.path.join(pdfs_dir, f"{prefix}_{_safe_id(pmid)}.pdf")
    with open(path, "wb") as f:
        f.write(content)
    return path

def _pdf_to_images(content: bytes, output_dir: str, run_id: str, prefix: str,
                   pmid: str, max_pages: int = 10) -> list[str]:
    """Convierte las primeras N páginas de un PDF (en memoria) a PNG."""
    import fitz
    pages_dir = os.path.join(output_dir, run_id, "pages")
    os.makedirs(pages_dir, exist_ok=True)
    doc = fitz.open(stream=content, filetype="pdf")
    paths: list[str] = []
    for i in range(min(max_pages, len(doc))):
        pix = doc[i].get_pixmap(dpi=150)
        p = os.path.join(pages_dir, f"{prefix}_{_safe_id(pmid)}_p{i}.png")
        pix.save(p)
        paths.append(p)
    doc.close()
    return paths

def _download_arxiv_pdf(arxiv_id: str) -> bytes | None:
    import httpx
    r = httpx.get(f"https://arxiv.org/pdf/{arxiv_id}.pdf", timeout=90,
                  follow_redirects=True,
                  headers={"User-Agent": "SLR-Agent/1.0 (mailto:slr-agent@local)"})
    return r.content if r.status_code == 200 and r.content.startswith(b"%PDF") else None

def _download_pmc_pdf(pmc_id: str) -> bytes | None:
    import httpx
    url = f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmc_id}/pdf/main.pdf"
    r = httpx.get(url, timeout=60, follow_redirects=True,
                  headers={"User-Agent": "SLR-Agent/1.0 (mailto:slr-agent@local)"})
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        return None
    return r.content


def fetch_arxiv_paper(pmid: str, output_dir: str, run_id: str
                      ) -> tuple[str | None, list[str], str | None]:
    """Devuelve (text_plano, images, pdf_path)."""
    arxiv_id = pmid[len("arxiv:"):]
    pdf_bytes = _download_arxiv_pdf(arxiv_id)            # helper nuevo (solo descarga)
    if not pdf_bytes:
        return None, [], None

    pdf_path = _save_pdf(pdf_bytes, output_dir, run_id, "arxiv", pmid)
    images   = _pdf_to_images(pdf_bytes, output_dir, run_id, "arxiv", pmid)

    # extraer texto del PDF
    import fitz
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(p.get_text() for p in doc)
    doc.close()
    if not text.strip():
        return None, images, pdf_path          # PDF guardado pero sin texto
    return _clean_pdf_text(text), images, pdf_path


def fetch_openalex_paper(pmid: str, output_dir: str, run_id: str,
                         grobid_url: str | None, pdf_url: str | None,
                         api_key: str | None
                         ) -> tuple[str | None, list[str], str | None]:
    """Devuelve (text_tei, images, pdf_path).

    - Texto: siempre del XML GROBID (OpenAlex).
    - PDF: intenta descargarlo con `descargarPDF` (fallbacks cloudscraper/HTML).
    - Imágenes: si hay PDF, desde sus páginas; si no, tablas del XML TEI.
    """
    if not grobid_url:
        return None, [], None
    text = fetch_openalex_grobid_xml(grobid_url, api_key)
    if not text:
        return None, [], None

    pdf_path: str | None = None
    images: list[str] = []

    if pdf_url:
        # Misma ruta que usaría _save_pdf, para consistencia
        pdfs_dir = os.path.join(output_dir, run_id, "pdfs")
        os.makedirs(pdfs_dir, exist_ok=True)
        candidate = os.path.join(
            pdfs_dir, f"openalex_{_safe_id(pmid)}.pdf"
        )

        exito, mensaje, historial = descargarPDF(candidate, pdf_url)

        if exito:
            pdf_path = candidate
            try:
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                images = _pdf_to_images(
                    pdf_bytes, output_dir, run_id, "openalex", pmid
                )
            except OSError as e:
                warnings.warn(
                    f"PDF guardado pero no legible ({pmid}): {e}",
                    RuntimeWarning,
                )

    # Fallback: si no hay imágenes, renderizar tablas del XML TEI
    if not images:
        images = render_grobid_tables_as_images(
            text, output_dir, run_id, pmid
        )

    return text, images, pdf_path

def fetch_pmc_fulltext(pmid: str) -> tuple[str | None, str | None]:
    """Fetch full text from PubMed Central.

    Returns (fulltext_xml_str, pmc_id) or (None, None) if unavailable.
    pmc_id is returned so callers can attempt PDF download without a second elink call.
    Raises FulltextUnavailable when confirmed not in PMC (vs network error).
    """
    handle = Entrez.elink(dbfrom="pubmed", db="pmc", id=pmid)
    record = Entrez.read(handle)
    handle.close()
    link_sets = record[0].get("LinkSetDb", [])
    if not link_sets:
        raise FulltextUnavailable(f"PMID {pmid} not linked to PMC")
    pmc_ids = [lnk["Id"] for lnk in link_sets[0].get("Link", [])]
    if not pmc_ids:
        raise FulltextUnavailable(f"PMID {pmid} not linked to PMC")
    pmc_id = pmc_ids[0]

    handle = Entrez.efetch(db="pmc", id=pmc_id, rettype="full", retmode="xml")
    text = handle.read()
    handle.close()
    fulltext = text.decode("utf-8") if isinstance(text, bytes) else text
    return fulltext, pmc_id

def fetch_pubmed_paper(pmid: str, output_dir: str, run_id: str
                       ) -> tuple[str | None, list[str], str | None]:
    """Devuelve (text_xml, images, pdf_path)."""
    fulltext_xml, pmc_id = fetch_pmc_fulltext(pmid)     # puede lanzar FulltextUnavailable
    if not fulltext_xml:
        return None, [], None

    pdf_bytes = _download_pmc_pdf(pmc_id) if pmc_id else None

    if pdf_bytes:
        pdf_path = _save_pdf(pdf_bytes, output_dir, run_id, "pubmed", pmid)
        images   = _pdf_to_images(pdf_bytes, output_dir, run_id, "pubmed", pmid)
    else:
        pdf_path = None
        images   = render_xml_tables_as_images(fulltext_xml, output_dir, run_id, pmid)

    return fulltext_xml, images, pdf_path



def fetch_openalex_grobid_xml(
    grobid_url: str, api_key: str | None = None
) ->  str | None:
    """Descarga el XML de GROBID desde OpenAlex.

    Requiere una API key de OpenAlex con acceso a content_urls.
    Devuelve (xml_text, None) o (None, None) si no está disponible.
    """
    try:
        import httpx

        params = {}
        if api_key:
            params["api_key"] = api_key

        resp = httpx.get(
            grobid_url,
            params=params,
            timeout=90,
            follow_redirects=True,
            headers={"User-Agent": "SLR-Agent/1.0 (mailto:slr-agent@local)"},
        )

        if resp.status_code != 200:
            return None

        # GROBID XML empieza típicamente con <?xml o <TEI
        content = resp.text
        if not content.lstrip().startswith(("<?xml", "<TEI")):
            return None

        return content
    except Exception:
        return None



def render_grobid_tables_as_images(
    fulltext_xml: str, output_dir: str, run_id: str, pmid: str
) -> list[str]:
    """Render tables from GROBID TEI XML as PNG images.

    GROBID emits tables as <figure type="table"> with <row>/<cell> children.
    Falls back gracefully if matplotlib is not installed or no tables exist.
    """
    try:
        import re
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        def _strip_tags(s: str) -> str:
            s = re.sub(r"<[^>]+>", " ", s)
            return re.sub(r"\s+", " ", s).strip()

        # 1. Localizar todas las figuras que sean tablas
        #    GROBID también emite <figure type="graphic"> (no queremos esas)
        table_figs = re.findall(
            r'<figure[^>]*type="table"[^>]*>(.*?)</figure>',
            fulltext_xml,
            re.DOTALL,
        )
        if not table_figs:
            return []

        pages_dir = os.path.join(output_dir, run_id, "pages")
        os.makedirs(pages_dir, exist_ok=True)
        image_paths: list[str] = []

        for tbl_idx, tbl_xml in enumerate(table_figs):
            # 2. Caption (GROBID usa <head>)
            head_match = re.search(r"<head[^>]*>(.*?)</head>", tbl_xml, re.DOTALL)
            label = _strip_tags(head_match.group(1)) if head_match else f"Table {tbl_idx + 1}"

            # 3. Filas y celdas
            rows_xml = re.findall(r"<row[^>]*>(.*?)</row>", tbl_xml, re.DOTALL)
            table_data: list[list[str]] = []
            for row_xml in rows_xml:
                cells = re.findall(
                    r"<cell[^>]*>(.*?)</cell>", row_xml, re.DOTALL
                )
                cells = [_strip_tags(c) for c in cells]
                if any(cells):
                    table_data.append(cells)

            if not table_data:
                continue

            # 4. Renderizar (igual que la función de PMC)
            n_cols = max(len(r) for r in table_data)
            n_rows = len(table_data)
            row_h = 0.55
            col_w = max(1.4, 8.0 / n_cols)
            total_w = col_w * n_cols
            fig_h = max(2.5, n_rows * row_h + 1.2)

            fig, ax = plt.subplots(figsize=(total_w, fig_h))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")
            ax.axis("off")

            x_starts = [col_w * i for i in range(n_cols)]
            total_h = n_rows * row_h

            for ri, row in enumerate(table_data):
                y = total_h - (ri + 1) * row_h
                is_header = ri == 0
                bg = "#1a3a6e" if is_header else ("#f0f4ff" if ri % 2 == 0 else "#ffffff")
                txt_color = "#ffffff" if is_header else "#111111"
                for ci in range(n_cols):
                    val = row[ci] if ci < len(row) else ""
                    xs = x_starts[ci]
                    ax.add_patch(patches.FancyBboxPatch(
                        (xs, y), col_w, row_h,
                        boxstyle="square,pad=0",
                        facecolor=bg, edgecolor="#cccccc", lw=0.4,
                    ))
                    align = "left" if ci == 0 else "center"
                    xoff = 0.1 if ci == 0 else col_w / 2
                    ax.text(
                        xs + xoff, y + row_h / 2, val,
                        ha=align, va="center",
                        color=txt_color,
                        fontsize=max(5.5, min(8.0, 72 / (n_cols * max(len(v) for v in row) + 1))),
                        fontweight="bold" if is_header else "normal",
                        clip_on=True,
                    )

            ax.text(total_w / 2, total_h + 0.05, label,
                    ha="center", va="bottom", fontsize=8, fontweight="bold", color="#111111")
            ax.set_xlim(-0.05, total_w + 0.05)
            ax.set_ylim(-0.2, total_h + 0.5)

            safe_id = pmid.replace("openalex:", "").replace("/", "_").replace(":", "_")[:80]
            img_path = os.path.join(pages_dir, f"openalex_{safe_id}_tbl{tbl_idx}.png")
            fig.savefig(img_path, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            image_paths.append(img_path)

        return image_paths
    except Exception:
        return []



def _clean_pdf_text(text: str) -> str:
    """Limpia el texto extraído del PDF para que el LLM lo procese mejor."""
    import re
    text = text.replace("\xa0", " ").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()



def render_xml_tables_as_images(
    fulltext_xml: str, output_dir: str, run_id: str, pmid: str
) -> list[str]:
    """Render HTML tables from PMC XML fulltext as PNG images for vision extraction.

    Parses ``<table-wrap>`` elements from the XML, renders each as a styled matplotlib
    figure, and saves to ``output_dir/<run_id>/pages/``. Falls back gracefully if
    matplotlib is not installed or the XML contains no parseable tables.

    Returns a list of absolute PNG file paths (one per table).
    """
    try:
        import re
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        def _strip_tags(s: str) -> str:
            s = re.sub(r"<[^>]+>", " ", s)
            return re.sub(r"\s+", " ", s).strip()

        table_wraps = re.findall(r"<table-wrap[\s>].*?</table-wrap>", fulltext_xml, re.DOTALL)
        if not table_wraps:
            return []

        pages_dir = os.path.join(output_dir, run_id, "pages")
        os.makedirs(pages_dir, exist_ok=True)
        image_paths: list[str] = []

        for tbl_idx, tbl_xml in enumerate(table_wraps):
            # Extract caption
            cap_match = re.search(r"<caption>(.*?)</caption>", tbl_xml, re.DOTALL)
            caption = _strip_tags(cap_match.group(1)) if cap_match else ""
            label_match = re.search(r"<label>(.*?)</label>", tbl_xml, re.DOTALL)
            label = _strip_tags(label_match.group(1)) if label_match else f"Table {tbl_idx + 1}"

            # Parse rows
            rows_xml = re.findall(r"<tr>(.*?)</tr>", tbl_xml, re.DOTALL)
            table_data: list[list[str]] = []
            for row_xml in rows_xml:
                cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_xml, re.DOTALL)
                cells = [_strip_tags(c) for c in cells]
                if any(cells):
                    table_data.append(cells)

            if not table_data:
                continue

            n_cols = max(len(r) for r in table_data)
            n_rows = len(table_data)
            row_h = 0.55
            col_w = max(1.4, 8.0 / n_cols)
            total_w = col_w * n_cols
            fig_h = max(2.5, n_rows * row_h + 1.2)

            fig, ax = plt.subplots(figsize=(total_w, fig_h))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")
            ax.axis("off")

            x_starts = [col_w * i for i in range(n_cols)]
            total_h = n_rows * row_h

            for ri, row in enumerate(table_data):
                y = total_h - (ri + 1) * row_h
                is_header = ri == 0
                bg = "#1a3a6e" if is_header else ("#f0f4ff" if ri % 2 == 0 else "#ffffff")
                txt_color = "#ffffff" if is_header else "#111111"
                for ci in range(n_cols):
                    val = row[ci] if ci < len(row) else ""
                    xs = x_starts[ci]
                    ax.add_patch(patches.FancyBboxPatch(
                        (xs, y), col_w, row_h,
                        boxstyle="square,pad=0",
                        facecolor=bg, edgecolor="#cccccc", lw=0.4,
                    ))
                    align = "left" if ci == 0 else "center"
                    xoff = 0.1 if ci == 0 else col_w / 2
                    ax.text(
                        xs + xoff, y + row_h / 2, val,
                        ha=align, va="center",
                        color=txt_color,
                        fontsize=max(5.5, min(8.0, 72 / (n_cols * max(len(v) for v in row) + 1))),
                        fontweight="bold" if is_header else "normal",
                        clip_on=True,
                    )

            title = f"{label}" + (f" — {caption[:80]}" if caption else "")
            ax.text(total_w / 2, total_h + 0.05, title,
                    ha="center", va="bottom", fontsize=8, fontweight="bold", color="#111111")

            ax.set_xlim(-0.05, total_w + 0.05)
            ax.set_ylim(-0.2, total_h + 0.5)

            img_path = os.path.join(pages_dir, f"{pmid}_tbl{tbl_idx}.png")
            fig.savefig(img_path, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            image_paths.append(img_path)

        return image_paths
    except Exception:
        return []
    

def _build_criteria_section(criteria: dict) -> str:
    """Format inclusion/exclusion/study_design criteria for the fulltext screening prompt."""
    if not criteria:
        return ""
    lines = []
    inc = criteria.get("inclusion_criteria", [])
    exc = criteria.get("exclusion_criteria", [])
    des = criteria.get("study_designs", [])
    if des:
        lines.append("Eligible study designs (paper must match at least one):")
        for i, c in enumerate(des, 1):
            lines.append(f"  SD{i}. {c}")
    if inc:
        lines.append("Inclusion criteria (ALL must be met):")
        for i, c in enumerate(inc, 1):
            lines.append(f"  IN{i}. {c}")
    if exc:
        lines.append("Exclusion criteria (ANY one met → exclude):")
        for i, c in enumerate(exc, 1):
            lines.append(f"  EX{i}. {c}")
    return "\n".join(lines) + "\n\n"


def _fetch_fulltext_node(state: dict, db: Database, llm, output_dir: str) -> dict:
    
    run_id = state["run_id"]
    pico = state["pico"]
    criteria = state.get("screening_criteria") or {}
    criteria_section = _build_criteria_section(criteria)
    included = db.get_papers_by_decision(run_id, "include")
    uncertain = db.get_papers_by_decision(run_id, "uncertain")
    candidates = included + uncertain
    grounder = ExtractionGrounder()

    n_fetched = n_unavailable = n_excluded = n_error = 0

    for paper in candidates:
        pmid = paper["pmid"]
        fulltext = None
        #pmc_id = None
        #source_prefix = None
        page_image_paths: list[str] = []   # ← añadir esto

        try:
            if pmid.startswith("openalex:"):
                data = paper.get("extracted_data") or {}
                config = state.get("config") or {}
                fulltext, page_image_paths, pdf_path = fetch_openalex_paper(
                    pmid, output_dir, run_id,
                    data.get("grobid_xml_url"),
                    data.get("oa_pdf_url"),
                    config.get("openalex_api_key"),
                )
                pause = 0.34
            elif pmid.startswith("arxiv:"):
                fulltext, page_image_paths, pdf_path = fetch_arxiv_paper(pmid, output_dir, run_id)
                pause = 3.0
            elif pmid.isdigit():
                fulltext, page_image_paths, pdf_path = fetch_pubmed_paper(pmid, output_dir, run_id)
                pause = 0.34
            else:
                n_unavailable += 1
                continue
        except FulltextUnavailable:
            n_unavailable += 1
            time.sleep(0.34)
            continue
        except Exception as e:
            import warnings
            warnings.warn(f"{pmid}: fulltext fetch failed: {e}", RuntimeWarning)
            n_error += 1
            time.sleep(0.34)
            continue

        if not fulltext:
            n_unavailable += 1
            time.sleep(pause)
            continue
        

        # Screen full text with thinking enabled, applying the same criteria used at stage 3
        result = llm.chat([{
            "role": "user",
            "content": (
                f"Screen this full text for a systematic review.\n"
                f"PICO: P={pico['population']}, I={pico['intervention']}, "
                f"C={pico['comparator']}, O={pico['outcome']}\n\n"
                f"{criteria_section}"
                "STRICT RULES:\n"
                "1. Protocol/design papers with no reported results → EXCLUDE.\n"
                "2. The intervention must be the PRIMARY focus — incidental mentions → EXCLUDE.\n"
                "3. Outcomes must include observed data, not just planned endpoints → EXCLUDE.\n"
                "4. Use 'uncertain' only when the full text genuinely lacks information after careful reading.\n\n"
                f"Full text (first 8000 chars):\n{fulltext[:8000]}\n\n"
                "Return JSON with fields: decision (include/exclude/uncertain), reason."
            ),
        }], schema={
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": ["include", "exclude", "uncertain"]},
                "reason": {"type": "string"},
            },
            "required": ["decision", "reason"],
        }, think=True)

        dec = result["decision"]
        reason = result["reason"]

        _, quarantined_fields = grounder.ground_extracted_data(
            {"screening_reason": reason},
            source_text=fulltext[:8000],
            pmid=pmid,
            source="fulltext",
            stage="fulltext_screening",
        )
        for qf in quarantined_fields:
            db.insert_quarantine(run_id, pmid, qf)

        paper["fulltext"] = fulltext
        paper["page_image_paths"] = page_image_paths
        paper["source"] = "fulltext"
        paper["screening_decision"] = dec
        paper["screening_reason"] = reason
        paper["quarantined_fields"] = quarantined_fields
        db.upsert_paper(paper)

        n_fetched += 1
        #if dec == "exclude":
        if dec in ("exclude", "uncertain"):   # ← tratar uncertain como excluded
            n_excluded += 1
        

    return {
        "fulltext_counts": FulltextCounts(
            n_fetched=n_fetched,
            n_unavailable=n_unavailable,
            n_excluded=n_excluded,
            n_error=n_error,
        )
    }


def create_fulltext_subgraph(db: Database, llm, output_dir: str = "outputs"):
    builder = StateGraph(dict)
    builder.add_node(
        "fetch_fulltext",
        lambda s: _fetch_fulltext_node(s, db, llm, output_dir),
    )
    builder.set_entry_point("fetch_fulltext")
    builder.add_edge("fetch_fulltext", END)
    return builder.compile()
