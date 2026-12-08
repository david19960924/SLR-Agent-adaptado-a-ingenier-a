# slr_agent/subgraphs/manuscript.py
import os
import re
from langgraph.graph import StateGraph, END
from slr_agent.db import Database
from slr_agent.export import run_pandoc
from slr_agent.template import DEFAULT_PRISMA_TEMPLATE, score_rubric


#def _build_study_table(papers: list[dict]) -> str:
#    """Generate a markdown study characteristics table directly from extracted data."""
#    if not papers:
#        return "_No included studies._"
#    header = (
#        "| PMID | Title | Study Design | Population | Intervention | "
#        "Comparator | Primary Outcome | Sample Size | Follow-up |\n"
#        "|------|-------|--------------|------------|--------------|"
#        "------------|-----------------|-------------|----------|\n"
#    )
#    rows = []
#    for p in papers:
#        ed = p.get("extracted_data") or {}
#        title = (p.get("title") or "")[:60]
#        rows.append(
#            f"| {p['pmid']} | {title} | {ed.get('study_design', '?')} | "
#            f"{ed.get('population_details', '?')[:60]} | "
#            f"{ed.get('intervention', '?')[:60]} | "
#            f"{ed.get('comparator', '?')[:60]} | "
#            f"{ed.get('primary_outcome', '?')[:60]} | "
#            f"{ed.get('sample_size', '?')} | "
#            f"{ed.get('follow_up_duration', '?')} |"
#        )
#    return header + "\n".join(rows)

def _aggregate_grade_stats(papers: list[dict]) -> dict:
    """Agrega los grade_score de todos los papers en estadísticas interpretables.
    
    No usa LLM. Retorna estructura lista para pasar al prompt o para generar
    narrativa estática (fallback).
    """
    from collections import Counter
    
    VALID = {
        "certainty":     {"high", "moderate", "low", "very_low"},
        "risk_of_bias":  {"low", "some_concerns", "high"},
        "inconsistency": {"no", "some", "serious"},
        "indirectness":  {"no", "some", "serious"},
        "imprecision":   {"no", "some", "serious"},
    }
    
    # Distribuciones
    dist = {
        "certainty": Counter(),
        "risk_of_bias": Counter(),
        "inconsistency": Counter(),
        "indirectness": Counter(),
        "imprecision": Counter(),
    }
    
    # Filas por paper
    per_paper = []
    
    # Downgrades (dominios en su peor nivel)
    downgrades = Counter()
    
    for p in papers:
        gs = p.get("grade_score") or {}
        row = {"pmid": p["pmid"]}
        
        for domain in VALID:
            val = str(gs.get(domain, "")).strip().lower().replace(" ", "_")
            if val not in VALID[domain]:
                val = "unknown"
            dist[domain][val] += 1
            row[domain] = val
            
            # Contar downgrades severos
            if domain == "risk_of_bias" and val == "high":
                downgrades["risk_of_bias = high"] += 1
            elif domain in ("inconsistency", "indirectness", "imprecision") and val == "serious":
                downgrades[f"{domain} = serious"] += 1
        
        per_paper.append(row)
    
    return {
        "n_papers": len(papers),
        "distributions": {k: dict(v) for k, v in dist.items()},
        "downgrades": dict(downgrades),
        "per_paper": per_paper,
    }

def _build_grade_narrative(
    papers: list[dict],
    llm,
    context: str = "computer science, cybersecurity, and artificial intelligence",
) -> str:
    """Genera narrativa interpretativa de GRADE usando el LLM.
    
    Le pasa al LLM las estadísticas reales calculadas por _aggregate_grade_stats()
    y le pide que interprete (no describa la metodología, no invente números).
    
    Si el LLM falla, devuelve una narrativa estática generada programáticamente.
    """
    if not papers:
        return "_No included studies to assess._"
    
    stats = _aggregate_grade_stats(papers)
    n = stats["n_papers"]
    
    # ─── Construir el bloque de datos para el LLM ───
    data_block = [f"GRADE RESULTS FOR {n} INCLUDED STUDIES:\n"]
    
    data_block.append("1. Certainty distribution:")
    for level in ["high", "moderate", "low", "very_low"]:
        count = stats["distributions"]["certainty"].get(level, 0)
        if count > 0:
            data_block.append(f"   - {level}: {count}/{n} papers")
    
    data_block.append("\n2. Risk of bias distribution:")
    for level in ["low", "some_concerns", "high"]:
        count = stats["distributions"]["risk_of_bias"].get(level, 0)
        if count > 0:
            data_block.append(f"   - {level}: {count}/{n} papers")
    
    for domain in ["inconsistency", "indirectness", "imprecision"]:
        data_block.append(f"\n{3 if domain=='inconsistency' else 4 if domain=='indirectness' else 5}. {domain.capitalize()} distribution:")
        for level in ["no", "some", "serious"]:
            count = stats["distributions"][domain].get(level, 0)
            if count > 0:
                data_block.append(f"   - {level}: {count}/{n} papers")
    
    if stats["downgrades"]:
        data_block.append("\n6. Most common downgrade reasons:")
        for reason, count in sorted(stats["downgrades"].items(), key=lambda x: -x[1]):
            data_block.append(f"   - {reason}: {count}/{n} papers")
    else:
        data_block.append("\n6. Most common downgrade reasons: none (no severe downgrades).")
    
    # Filas por paper (compactas)
    data_block.append("\n7. Per-study GRADE ratings:")
    for row in stats["per_paper"]:
        data_block.append(
            f"   - {row['pmid']}: certainty={row['certainty']}, "
            f"rob={row['risk_of_bias']}, "
            f"inc={row['inconsistency']}, "
            f"ind={row['indirectness']}, "
            f"imp={row['imprecision']}"
        )
    
    data_text = "\n".join(data_block)
    
    # ─── Prompt al LLM ───
    prompt = f"""You are writing the GRADE interpretation subsection of a systematic review 
in {context}.

Your task: INTERPRET the GRADE assessment results below. Do NOT:
- Describe the GRADE methodology (it is already in the Methodology section)
- Invent or paraphrase numbers that are not in the data
- Mention studies that are not in the data
- Use bracketed placeholders

Your task IS:
- State the certainty distribution with exact counts (e.g., "5 high, 9 moderate, ...")
- Discuss the main downgrade reasons and their prevalence
- Interpret what the distributions mean for the corpus (e.g., "the field is limited 
  by imprecision due to heterogeneous benchmarks")
- Write 3-4 paragraphs in academic tone (IEEE/ACM style)
- Return plain text only (no markdown headers, no bullet lists)

{data_text}

Now write the narrative interpretation as 3-4 paragraphs of flowing academic prose. 
Return JSON with field 'text'."""
    
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    
    try:
        result = llm.chat([{"role": "user", "content": prompt}], schema=schema)
        text = result.get("text", "").strip()
        if text and len(text) > 100:
            return text
    except Exception:
        pass  # fallback abajo
    
    # ─── Fallback estático (si el LLM falla o devuelve texto muy corto) ───
    return _build_grade_fallback(stats)


def _build_grade_fallback(stats: dict) -> str:
    """Fallback determinístico: narrativa estática generada programáticamente."""
    n = stats["n_papers"]
    cert = stats["distributions"]["certainty"]
    
    parts = []
    parts.append(
        f"Across the {n} included studies, GRADE certainty was distributed as: "
        + ", ".join(f"{v} {k}" for k, v in sorted(cert.items(), key=lambda x: -x[1]))
        + "."
    )
    
    if stats["downgrades"]:
        reasons = ", ".join(
            f"{k} ({v}/{n} papers)" 
            for k, v in sorted(stats["downgrades"].items(), key=lambda x: -x[1])[:3]
        )
        parts.append(f"The most frequent downgrade reasons were: {reasons}.")
    else:
        parts.append("No severe downgrades were recorded across the corpus.")
    
    parts.append(
        "These distributions indicate that the evidence base varies in reliability; "
        "readers should interpret study-level conclusions with the reported certainty "
        "levels in mind."
    )
    
    return " ".join(parts)

def _build_grade_section(papers: list[dict], llm, section_name: str) -> str:
    """Construye la sección completa: heading + narrativa LLM + tabla GRADE."""
    narrative = _build_grade_narrative(papers, llm)
    grade_table = _build_grade_table(papers)
    return (
        f"## {section_name}\n\n"
        f"{narrative}\n\n"
        f"**Table 2. GRADE Evidence Quality Assessment**\n\n"
        f"{grade_table}\n"
    )

def _build_study_table(papers: list[dict]) -> str:
    """Tabla 1: columnas originales + columna TEC Score (0-100).
    
    Asume nombres canónicos garantizados por merge_with_required_fields.
    Si algún campo cae a cuarentena (comparator suele fallar), muestra '?'.
    """
    if not papers:
        return "_No included studies._"
    
    header = (
        "| PMID | Title | Study Design | Population | Intervention | "
        "Comparator | Primary Outcome | Sample Size | Follow-up | TEC Score |\n"
        "|------|-------|--------------|------------|--------------|"
        "------------|-----------------|-------------|----------|-----------|\n"
    )
    
    def _safe(val, max_len: int | None = None) -> str:
        """Limpia y trunca un valor para la tabla."""
        if val is None:
            return "?"
        s = str(val).strip().replace("|", "/").replace("\n", " ")
        if not s or s.lower() in {"n/a", "none", "not specified", "unknown", "not provided"}:
            return s if s else "?"  # mantener "N/A" si es explícito
        if max_len and len(s) > max_len:
            s = s[:max_len] + "…"
        return s
    
    rows = []
    for p in papers:
        ed = p.get("extracted_data") or {}
        title = (p.get("title") or "")[:50].replace("|", "/")
        
        # TEC Score: total, criterios extraídos, normalizado
        tec_total, tec_extracted, tec_norm = _compute_tec_score(ed)
        if tec_norm > 0:
            tec_cell = f"{tec_norm:.1f} ({tec_extracted}/9)"
        else:
            tec_cell = "?"
        
        rows.append(
 #           f"| {p['pmid']} | {title} | "
 #           f"{_safe(ed.get('study_design'), 40)} | "
 #           f"{_safe(ed.get('population_details'), 50)} | "
 #           f"{_safe(ed.get('intervention'), 50)} | "
 #           f"{_safe(ed.get('comparator'), 50)} | "
 #           f"{_safe(ed.get('primary_outcome'), 40)} | "
 #           f"{_safe(ed.get('sample_size'), 25)} | "
 #           f"{_safe(ed.get('follow_up_duration'), 15)} | "
            f"| {p['pmid']} | {title} | {ed.get('study_design', '?')} | "
            f"{ed.get('population_details', '?')[:60]} | "
            f"{ed.get('intervention', '?')[:60]} | "
            f"{ed.get('comparator', '?')[:60]} | "
            f"{ed.get('primary_outcome', '?')[:60]} | "
            f"{ed.get('sample_size', '?')} | "
            f"{ed.get('follow_up_duration', '?')} |"
            f"{tec_cell} |"
        )
    
    return header + "\n".join(rows)



def _extract_tec_scores(ed: dict) -> dict[int, int | None]:
    """Extrae los 9 scores TEC del formato 'N - justificación'.
    
    Returns: {1: 2, 2: 1, 3: 0, ..., 9: None}  (None = no extraído)
    """
    scores: dict[int, int | None] = {}
    for i in range(1, 10):
        key = next((k for k in ed.keys() if k.startswith(f"TC{i}_")), None)
        if key and isinstance(ed[key], str):
            match = re.match(r"^\s*([0-2])", ed[key])
            if match:
                scores[i] = int(match.group(1))
                continue
        scores[i] = None
    return scores


def _compute_tec_score(ed: dict) -> tuple[int, int, float]:
    """Devuelve (suma, criterios_extraidos, normalizado_0_100)."""
    scores = _extract_tec_scores(ed)
    valid = [v for v in scores.values() if v is not None]
    if not valid:
        return 0, 0, 0.0
    total = sum(valid)
    # Normalizar sobre 18 (máximo teórico), penalizando criterios faltantes
    normalized = (total / 18.0) * 100.0
    return total, len(valid), normalized


def _build_tec_methodology_section(papers: list[dict]) -> str:
    """Sección estática de metodología TEC + estadísticas agregadas del corpus.
    
    Esta sección NO la genera el LLM, para garantizar consistencia entre runs
    y evitar que el modelo parafrasee mal los criterios o la fórmula.
    """
    # Calcular estadísticas del corpus
    scores = []
    per_criterion: dict[int, list[int]] = {i: [] for i in range(1, 10)}
    for p in papers:
        ed = p.get("extracted_data") or {}
        _, _, norm = _compute_tec_score(ed)
        if norm > 0:
            scores.append(norm)
        tc_scores = _extract_tec_scores(ed)
        for i, v in tc_scores.items():
            if v is not None:
                per_criterion[i].append(v)

    # Calcular agregados
    if scores:
        mean_score = sum(scores) / len(scores)
        sorted_scores = sorted(scores)
        median_score = sorted_scores[len(scores) // 2]
        min_score = min(scores)
        max_score = max(scores)
        corpus_stats = (
            f"mean **{mean_score:.1f}/100**, median {median_score:.1f}, "
            f"range {min_score:.1f}–{max_score:.1f}"
        )
    else:
        corpus_stats = "no valid scores"

    # Identificar criterios fuertes y débiles
    def criterion_mean(i: int) -> float:
        vals = per_criterion[i]
        return sum(vals) / len(vals) if vals else 0.0

    means = {i: criterion_mean(i) for i in range(1, 10)}
    strong = [i for i, m in means.items() if m >= 1.3]
    weak = [i for i, m in means.items() if 0 < m < 0.7]

    names = {
        1: "Experimental Design", 2: "Evaluation Quality", 3: "Artifacts Availability",
        4: "Reproducibility", 5: "Validity", 6: "Ecological Validity",
        7: "Threat Model", 8: "Resource Footprint", 9: "Ethics & Bias",
    }

    strong_str = ", ".join(f"TC{i} {names[i]} (mean {means[i]:.1f}/2)" for i in strong) or "none"
    weak_str = ", ".join(f"TC{i} {names[i]} (mean {means[i]:.1f}/2)" for i in weak) or "none"

    return f"""### Technical Evidence Core (TEC) Scoring Methodology

To quantify the methodological and technical quality of each included study, we 
applied the **Technical Evidence Core (TEC)** framework — a nine-criterion 
assessment tool specifically designed for systematic reviews in computer science, 
cybersecurity, and artificial intelligence. Each criterion is scored on a 
three-point ordinal scale:

- **0** = Absent or insufficiently evidenced
- **1** = Partially evidenced or moderately reported
- **2** = Clearly reported and sufficiently supported

The nine criteria are:

| Criterion | Description |
|-----------|-------------|
| **TC1**. Experimental Design | Quality of hypothesis formulation, variable definition, comparison groups, and design adequacy for the research question |
| **TC2**. Evaluation Quality | Adequacy of metrics, datasets, test procedures, and comparison methods used to support conclusions |
| **TC3**. Artifacts Availability | Public availability of source code, datasets, trained models, configurations, and documentation |
| **TC4**. Reproducibility | Sufficiency of methodological description (software versions, hyperparameters, procedures) to reconstruct the experiment |
| **TC5**. Validity | Soundness of inferences; treatment of threats to internal, external, construct, and statistical validity |
| **TC6**. Ecological Validity | Degree to which experimental conditions represent real or plausible usage situations |
| **TC7**. Threat Model | Explicitness of adversary capabilities, attack surface, security assumptions, and evaluation conditions |
| **TC8**. Resource Footprint | Transparency regarding hardware, memory, execution time, energy consumption, and cost |
| **TC9**. Ethics & Bias | Treatment of privacy, data protection, algorithmic bias, discrimination, and societal impact |

**Normalization.** The raw TEC score is the sum of the nine criteria (range 0–18). 
To facilitate cross-study comparison, the raw score is normalized to a 0–100 scale 
using the formula:

$$\\text{{TEC Score}} = \\frac{{\\sum_{{i=1}}^{{9}} \\text{{TC}}_i}}{{18}} \\times 100$$

A score of 100 indicates that all nine criteria were fully met (all = 2), whereas 
a score of 0 indicates that none were evidenced. Papers with missing criteria (due 
to extraction failure or omission) are penalized conservatively — the missing 
criterion is counted as 0 rather than excluded from the denominator — preserving 
comparability across the corpus.

"""

def _build_grade_table(papers: list[dict]) -> str:
    """Generate a markdown GRADE summary table directly from grade_score data."""
    if not papers:
        return "_No included studies._"
    header = (
        "| PMID | Title | Certainty | Risk of Bias | Inconsistency | "
        "Indirectness | Imprecision |\n"
        "|------|-------|-----------|--------------|---------------|"
        "--------------|-------------|\n"
    )
    rows = []
    for p in papers:
        gs = p.get("grade_score") or {}
        title = (p.get("title") or "")[:60]
        rows.append(
            f"| {p['pmid']} | {title} | {gs.get('certainty', '?')} | "
            f"{gs.get('risk_of_bias', '?')} | {gs.get('inconsistency', '?')} | "
            f"{gs.get('indirectness', '?')} | {gs.get('imprecision', '?')} |"
        )
    return header + "\n".join(rows)

_ANCHOR_SCHEMA = {
    "type": "object",
    "properties": {
        "anchored": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "pmids": {"type": "array", "items": {"type": "string"}},
                    "section": {"type": "string"},
                },
                "required": ["claim", "pmids", "section"],
            },
        },
    },
    "required": ["anchored"],
}

def _format_pmid_for_display(pmid: str) -> str:
    """Convierte el PMID interno a una cita legible."""
    if pmid.startswith("openalex:"):
        doi = pmid[len("openalex:"):]
        # "https://doi.org/10.1002/ett.4150" → "10.1002/ett.4150"
        if "doi.org/" in doi:
            return "DOI:" + doi.split("doi.org/")[-1]
        return doi
    if pmid.startswith("arxiv:"):
        return "arXiv:" + pmid[len("arxiv:"):]
    if pmid.startswith("biorxiv:"):
        return "bioRxiv:" + pmid[len("biorxiv:"):]
    return "PMID:" + pmid   # numérico puro de PubMed

_CITATION_MARKERS = ("(PMID:", "(DOI:", "(arXiv:", "(bioRxiv:")

def _has_citation(line: str) -> bool:
    return any(m in line for m in _CITATION_MARKERS)

def _verify_citations_node(draft: str, synthesis_path: str, llm) -> str:
    """Second pass: anchor synthesis claims to PMID citations in the draft.

    Reads grounded claims from the synthesis file (lines matching "- ... [PMIDs]"),
    asks the LLM which section of the draft each claim appears in, then injects
    "(PMID: X, Y)" markers at the end of the first matching line per claim.

    Returns the annotated draft string.
    """
    if not draft or not synthesis_path or not os.path.exists(synthesis_path):
        return draft

    # Parse grounded claims — lines of the form: "- claim text [PMID1, PMID2]"
    claims = []
    # ✅ FIX: added encoding="utf-8"
    with open(synthesis_path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^- (.+) \[([^\]]+)\]$", line.strip())
            if m:
                claims.append({
                    "text": m.group(1).strip(),
                    "pmids": [p.strip() for p in m.group(2).split(",")],
                })

    if not claims:
        return draft

    claims_text = "\n".join(
        f"- \"{c['text']}\" → PMIDs: {', '.join(c['pmids'])}"
        for c in claims
    )

    try:
        result = llm.chat([{
            "role": "user",
            "content": (
                "Anchor citations for a systematic review manuscript.\n\n"
                "Below is the draft and grounded claims with their supporting PMIDs. "
                "For each claim, identify which section of the manuscript contains a "
                "sentence making this point, and return the claim, its PMIDs, and the section.\n\n"
                # Draft truncated to 6000 chars for LLM context budget.
                # Claims appearing in sections past this point fall back to section-header injection.
                f"DRAFT:\n{draft[:6000]}\n\n"
                f"CLAIMS WITH PMIDS:\n{claims_text}\n\n"
                "Return JSON with field 'anchored': list of {claim, pmids, section}."
            ),
        }], schema=_ANCHOR_SCHEMA)
    except Exception:
        # Citation anchoring is non-critical; degrade gracefully on LLM failure
        return draft

    # Inject "(PMID: X, Y)" after the first line containing the claim key (first 60 chars).
    # Fallback: if the claim text is not found verbatim, inject at the first non-empty
    # content line inside the named section.
    annotated = draft
    for anchor in result.get("anchored", []):
        claim_key = anchor["claim"][:60].lower().strip()
        #pmid_tag = " (PMID: " + ", ".join(anchor["pmids"]) + ")"
        pmid_tag = " (" + ", ".join(_format_pmid_for_display(p) for p in anchor["pmids"]) + ")"
        section_name = (anchor.get("section") or "").lower().strip()
        # Inject into the first line containing the claim text.
        # If two claims match the same line, the second falls through to the section fallback.
        lines = annotated.split("\n")
        injected = False
        # First try: find claim text directly
        for i, line in enumerate(lines):
            #if claim_key in line.lower() and "(PMID:" not in line:
            if claim_key in line.lower() and not _has_citation(line):
                lines[i] = line.rstrip() + pmid_tag
                injected = True
                break
        # Fallback: inject into the named section's first content line
        if not injected and section_name:
            in_section = False
            for i, line in enumerate(lines):
                stripped = line.strip()
                if stripped.lower() in (f"## {section_name}", f"# {section_name}"):
                    in_section = True
                    continue
                if in_section and stripped.startswith("#"):
                    break  # reached next section
                #if in_section and stripped and "(PMID:" not in line:
                if in_section and stripped and not _has_citation(line):
                    lines[i] = line.rstrip() + pmid_tag
                    injected = True
                    break
        annotated = "\n".join(lines)

    return annotated


_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {"type": "string", "enum": ["FATAL", "MAJOR", "MINOR"]},
                    "section": {"type": "string"},
                    "issue": {"type": "string"},
                    "suggestion": {"type": "string"},
                    "rerun_stage": {
                        "type": ["string", "null"],
                        "enum": ["screening", "extraction", "synthesis", None],
                    },
                },
                "required": ["severity", "section", "issue", "suggestion", "rerun_stage"],
            },
        },
    },
    "required": ["issues"],
}


def _adversarial_review_node(draft: str, synthesis_path: str, llm, citation_warning: str | None = None) -> dict:
    """Adversarial reviewer: critiques the draft with FATAL/MAJOR/MINOR severity.

    FATAL issues may name a prior pipeline stage to rerun (rerun_stage: screening |
    extraction | synthesis | null). All issues are returned as a dict for the
    orchestrator to surface at Gate 7 or trigger automatic reruns.

    Returns {"issues": [...]} — empty list on LLM failure (non-fatal degradation).
    """
    synthesis_text = ""
    if synthesis_path and os.path.exists(synthesis_path):
        # ✅ FIX: added encoding="utf-8"
        with open(synthesis_path, encoding="utf-8") as f:
            synthesis_text = f.read()

    citation_section = ""
    if citation_warning:
        citation_section = (
            f"\n\nCITATION NETWORK ALERT:\n{citation_warning}\n"
            "Check whether the manuscript accurately represents the independence "
            "of the evidence base, or whether it overstates the number of independent studies."
        )

    try:
        result = llm.chat([{
            "role": "user",
            "content": (
                "You are an adversarial reviewer for a systematic review manuscript. "
                "Find every flaw, gap, and inconsistency in this draft before it reaches "
                "a human editor.\n\n"
                "Severity levels:\n"
                "- FATAL: the manuscript is wrong or misleading in a way that requires "
                "redoing a prior pipeline stage (name the stage in rerun_stage: "
                "screening | extraction | synthesis | null)\n"
                "- MAJOR: a significant flaw the human must address before submission\n"
                "- MINOR: a style, clarity, or minor accuracy issue\n\n"
                f"MANUSCRIPT DRAFT:\n{draft[:8000]}\n\n"
                f"SYNTHESIS:\n{synthesis_text[:2000]}\n\n"
                f"{citation_section}"
                "Return JSON with field 'issues': list of "
                "{severity, section, issue, suggestion, rerun_stage}."
            ),
        }], schema=_REVIEW_SCHEMA, think=True)
    except Exception as exc:
        # Non-fatal: degrade to empty review rather than aborting the draft
        import traceback
        traceback.print_exc()
        return {"issues": []}

    return result if isinstance(result, dict) and "issues" in result else {"issues": []}


_TEXT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}


def _draft_manuscript_node(state: dict, db: Database, llm, output_dir: str) -> dict:
    run_id = state["run_id"]
    pico = state["pico"]
    synthesis_path = state.get("synthesis_path")
    output_language = pico.get("output_language", "en")
    template = state.get("template") or DEFAULT_PRISMA_TEMPLATE
    draft_version = state.get("manuscript_draft_version", 0) + 1

    synthesis_text = ""
    if synthesis_path and os.path.exists(synthesis_path):
        # ✅ FIX: added encoding="utf-8"
        with open(synthesis_path, encoding="utf-8") as f:
            synthesis_text = f.read()

    papers = db.get_papers_by_decision(run_id, "include")
    screening = state.get("screening_counts") or {}
    search = state.get("search_counts") or {}
    fulltext = state.get("fulltext_counts") or {}
    extraction = state.get("extraction_counts") or {}
    lang_suffix = f" Write in {output_language}." if output_language != "en" else ""

    # Build a factual search context block from actual run state so the LLM
    # does not hallucinate databases, dates, or PRISMA counts.
    sources = state.get("search_sources") or ["pubmed"]
    source_labels = {"pubmed": "PubMed/MEDLINE", "biorxiv": "bioRxiv", "arxiv": "arXiv", "openalex": "OpenAlex"}
    sources_str = ", ".join(source_labels.get(s, s) for s in sources)
    sources_api_labels = {"pubmed":   "PubMed Entrez API", "biorxiv":  "bioRxiv REST API", "arxiv":    "arXiv Atom API", "openalex": "OpenAlex REST API"} #linea nueva
    sources_apis = ", ".join(sources_api_labels.get(s, f"{s} API") for s in sources) #linea nueva
    date_from = state.get("date_from") or "2000-01-01"
    date_to = state.get("date_to") or "present"
    query_strings = (pico.get("query_strings") or [])
    queries_str = "\n".join(f"  - {q}" for q in query_strings)
    screening_criteria = state.get("screening_criteria") or {}
    inclusion_str = "; ".join(screening_criteria.get("inclusion_criteria") or [])
    exclusion_str = "; ".join(screening_criteria.get("exclusion_criteria") or [])

    #variables para el prisma
    n_incl_scr = screening.get("n_included", "?")
    n_excl_scr = screening.get("n_excluded", "?")
    n_unc_scr  = screening.get("n_uncertain", "?")
    n_ft       = fulltext.get("n_fetched", "not fetched — abstracts only")

    search_context = (
        f"ACTUAL SEARCH AND PIPELINE DETAILS — use only these facts. "
        f"Do not invent reviewer names, software names, reference managers, "
        f"figure numbers, or placeholders in brackets.\n\n"
        f"Databases searched: {sources_str} (no other databases were searched)\n"
        f"Date range: {date_from} to {date_to}\n"
        f"Search queries used:\n{queries_str}\n"
        f"Records retrieved: {search.get('n_retrieved', len(papers))}\n"

        # ▼ ORIGINAL (bug: 'len(papers)' es el conteo FINAL post-fulltext, no el de screening;
        #    además decía "studies included" usando el total final, confundiendo al LLM):
        # f"After screening: {len(papers)} studies included, "
        # f"{screening.get('n_excluded', '?')} excluded, "
        # f"{screening.get('n_uncertain', '?')} uncertain\n"
        # ▼ CORREGIDO — usa conteos de screening y aclara explícitamente el destino de 'uncertain':
        f"After title/abstract screening: "
        f"{screening.get('n_included', '?')} classified as include, "
        f"{screening.get('n_excluded', '?')} excluded, "
        f"{screening.get('n_uncertain', '?')} uncertain "
        f"(the 'uncertain' records are NOT discarded — they proceed to full-text "
        f"assessment for resolution)\n"

        f"Inclusion criteria: {inclusion_str or 'see PICO'}\n"
        f"Exclusion criteria: {exclusion_str or 'see PICO'}\n\n"
        f"EXACT PRISMA FLOW COUNTS (use only these numbers — do not invent any):\n"
        f"- Records identified via database search: {search.get('n_retrieved', len(papers))}\n"
        f"- Duplicates removed: {search.get('n_duplicates_removed', 0)}\n"
        f"- Records screened (titles/abstracts): {search.get('n_retrieved', len(papers)) - search.get('n_duplicates_removed', 0)}\n"

        # ▼ ORIGINAL (etiqueta correcta pero incompleta: no distinguía include vs uncertain):
        # f"- Records excluded after screening: {screening.get('n_excluded', '?')}\n"
        # ▼ CORREGIDO:
        f"- Records excluded at title/abstract screening: {screening.get('n_excluded', '?')}\n"
        # ▼ NUEVO — faltaba en el original; imprescindible para reconciliar la aritmética:
        f"- Records classified as 'include' at screening (eligible, carried to full-text): "
        f"{screening.get('n_included', '?')}\n"

        # ▼ ORIGINAL (le dice al LLM que los inciertos NO se evaluaron — origen exacto del error):
        # f"- Records uncertain / not assessed: {screening.get('n_uncertain', '?')}\n"
        # ▼ CORREGIDO:
        f"- Records classified as 'uncertain' at screening (NOT discarded — deferred "
        f"to full-text for resolution): {screening.get('n_uncertain', '?')}\n"

        # ▼ ORIGINAL (no aclara que full-text = include + uncertain, dejando 49+6+11 ≠ 60):
        # f"- Full-text articles assessed: {fulltext.get('n_fetched', 'not fetched — abstracts only')}\n"
        # ▼ CORREGIDO:
        f"- Full-text articles assessed: {fulltext.get('n_fetched', 'not fetched — abstracts only')} "
        f"(these are exactly the {screening.get('n_included', '?')} 'include' + "
        f"{screening.get('n_uncertain', '?')} 'uncertain' records from screening)\n"

        f"- Full-text excluded: {fulltext.get('n_excluded', 'N/A')}\n"
        f"- Studies included in review: {len(papers)}\n"
        f"- Studies with quarantined extraction fields: {extraction.get('n_quarantined_fields', '?')}\n"
        f"- PRISMA flow diagram: generated as a separate file ({run_id}_prisma.md) — "
        f"do not write '[Figure would be included here]'; instead refer to it as "
        f"'the accompanying PRISMA flow diagram'\n"

        # ▼ NUEVO — reglas narrativas obligatorias (el LLM debe respetarlas siempre):
        f"\nNARRATIVE RULES — MANDATORY (violating any = factually incorrect manuscript):\n"
        f"  - The {screening.get('n_uncertain', '?')} 'uncertain' records WERE assessed at\n"
        f"    full-text. They were NOT discarded, NOT skipped, and NOT excluded at screening.\n"
        f"    They were resolved (either included or excluded) during full-text assessment.\n"
        f"  - NEVER write any of these (they are factually wrong):\n"
        f"      * 'uncertain and not assessed'\n"
        f"      * 'uncertain or not assessed'\n"
        f"      * 'uncertain records were not carried forward'\n"
        f"      * 'uncertain records were not assessed for full-text retrieval'\n"
        f"  - CORRECT phrasing: 'classified as uncertain at screening, resolved at\n"
        f"    full-text assessment'.\n"
        f"  - Arithmetic MUST reconcile:\n"
        f"      {screening.get('n_excluded', '?')} excluded + "
        f"{screening.get('n_included', '?')} include + "
        f"{screening.get('n_uncertain', '?')} uncertain = "
        f"{search.get('n_retrieved', len(papers))} total records retrieved.\n"
        f"  - PRISMA full-text box count MUST equal "
        f"{screening.get('n_included', '?')} + {screening.get('n_uncertain', '?')} = "
        f"{fulltext.get('n_fetched', '?')}.\n"

        f"\nHOW THIS REVIEW WAS CONDUCTED (AI-assisted pipeline — describe accurately):\n"
        f"- Search: automated via {sources_apis}; "
        f"deduplication by PMID (programmatic, no reference manager used)\n"
        f"- Screening: performed by a large language model (Gemma) applying the "
        f"inclusion/exclusion criteria above to titles and abstracts; "
        f"results reviewed and overrideable by a human operator at a checkpoint\n"
        f"- Data extraction: performed by the same LLM from abstracts "
        f"(full text where available); each extracted field verified against "
        f"source text via fuzzy string matching (rapidfuzz); unverifiable fields "
        f"quarantined and flagged for human review\n"
        f"- Risk of bias: assessed using GRADE (Grading of Recommendations "
        f"Assessment, Development and Evaluation), not Cochrane RoB 2.0 or NOS; "
        f"five GRADE domains assessed per study: risk of bias, inconsistency, "
        f"indirectness, imprecision, and overall certainty "
        f"(high/moderate/low/very low); assessed by the LLM from extracted data\n"
        f"- Synthesis: narrative synthesis only — no meta-analysis, no forest "
        f"plots, no statistical pooling; each synthesised claim was verified "
        f"against the source paper extractions (LLM grounding); claims without "
        f"supporting evidence were quarantined\n"
        f"- There were no named human reviewers, no third reviewer, no Cochrane "
        f"tools, no NOS scale, no Excel forms, and no reference management "
        f"software; do not invent these or leave bracketed placeholders\n"
        f"- Do not reference supplementary tables, supplementary materials, "
        f"or appendices — no such files exist\n"
    )
    # Pre-generate tables directly from DB — no LLM, exact data
    study_table = _build_study_table(papers)
    grade_table = _build_grade_table(papers)
    grade_narrative = _build_grade_narrative(papers, llm)
    print(grade_narrative)
 
    # Section names that should receive the pre-generated tables appended verbatim
    _STUDY_TABLE_SECTIONS = {"study characteristics", "characteristics of included studies", "results"}
    _GRADE_TABLE_SECTIONS = {"risk of bias", "quality assessment", "grade assessment","results"}
    # Section names that should receive the TEC methodology
    _TEC_METHODOLOGY_SECTIONS = {"methodology","methods"}
    # Antes del loop, pre-generar el texto de metodología TEC
    tec_methodology = _build_tec_methodology_section(papers)

    # Draft each section from the template
    sections_md = []
    for section in template["sections"]:
        print(section["name"])
        name = section["name"]
        instructions = section.get("instructions", "")
        style = template.get("style_notes", "")
        
        response = llm.chat([{
            "role": "user",
            "content": (
                f"write the {name.lower()} section of a systematic review manuscript "
                f"in computer science, cybersecurity, and artificial intelligence. "
                f"Instructions: {instructions}\n\n"
                f"Research context (PICO reinterpreted for engineering): "
                f"Problem/Domain={pico['population']}, Technology/Method={pico['intervention']}, "
                f"Baseline/Comparison={pico['comparator']}, Metrics/Outcome={pico['outcome']}.\n\n"
                f"{search_context}\n"
                f"Synthesis:\n{synthesis_text[:3000]}\n\n"
                f"Style: {style}{lang_suffix} "
                "Write in an academic style appropriate for engineering venues (IEEE, ACM). "
                "Use technical terminology precisely. Report quantitative metrics with units. "
                "DO NOT generate a section title or heading. "
                "Do NOT include inline citations (no PMID numbers, no author-year, "
                "no brackets). Citations will be added in a separate verification pass. "
                "Return JSON with field 'text'."
            ),
        }], schema=_TEXT_SCHEMA)


        section_md = f"## {name}\n\n{response['text']}"

        # Append pre-generated tables to the relevant sections
        name_lower = name.lower()
        if any(k in name_lower for k in _STUDY_TABLE_SECTIONS):
            section_md += f"\n\n**Table 1. Characteristics of Included Studies**\n\n{study_table}"
        if any(k in name_lower for k in _GRADE_TABLE_SECTIONS):
            #section_md += f"\n\n**Table 2. GRADE Evidence Quality Assessment**\n\n{grade_table}"
            section_md += (
            f"\n\n### Quality Assessment and Risk of Bias\n\n"
            f"{grade_narrative}\n\n"
            f"**Table 2. GRADE Evidence Quality Assessment**\n\n"
            f"{grade_table}\n"
        )
         # 3. TEC methodology (inserted verbatim, not generated by the LLM)
        if any(k in name_lower for k in _TEC_METHODOLOGY_SECTIONS):
            section_md += ("\n\n"f"{tec_methodology}")

        sections_md.append(section_md)

    draft = (
        f"# Systematic Review: {pico['intervention']} in {pico['population']}\n\n"
        + "\n\n".join(sections_md)
    )

    # Citation verifier pass — anchors synthesis claims to PMIDs in the draft
    draft = _verify_citations_node(draft, synthesis_path, llm)

    # Adversarial reviewer pass — structured critique before Gate 7
    citation_warning = None
    cn = state.get("citation_network") or {}
    if cn.get("warning"):
        citation_warning = cn["warning"]

    adversarial_review = _adversarial_review_node(draft, synthesis_path, llm, citation_warning=citation_warning)

    # Write versioned draft
    run_dir = os.path.join(output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    draft_path = os.path.join(run_dir, f"stage_7_draft_v{draft_version}.md")
    # ✅ FIX: added encoding="utf-8"
    with open(draft_path, "w", encoding="utf-8") as f:
        f.write(draft)

    # Final manuscript path (updated each revision)
    md_path = os.path.join(run_dir, f"{run_id}_manuscript.md")
    # ✅ FIX: added encoding="utf-8"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(draft)

    # Score rubric
    rubric_result = score_rubric(draft, template, llm)

    # Export to Word
    docx_path = md_path.replace(".md", ".docx")
    try:
        run_pandoc(md_path, docx_path)
    except RuntimeError:
        pass

    return {
        "manuscript_path": md_path,
        "manuscript_rubric": {**rubric_result, "template": template},
        "manuscript_draft_version": draft_version,
        "adversarial_review": adversarial_review,
    }


def create_manuscript_subgraph(db: Database, llm, output_dir: str):
    builder = StateGraph(dict)
    builder.add_node("draft", lambda s: _draft_manuscript_node(s, db, llm, output_dir))
    builder.set_entry_point("draft")
    builder.add_edge("draft", END)
    return builder.compile()