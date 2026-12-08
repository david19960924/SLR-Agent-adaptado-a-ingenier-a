# slr_agent/subgraphs/extraction.py
import base64
from langgraph.graph import StateGraph, END
from slr_agent.db import Database, GRADEScore
from slr_agent.grounding import ExtractionGrounder, GroundedField
from slr_agent.state import ExtractionCounts


# Confidence assigned to LLM-confirmed fields (auto-grounding pass).
# Sits between the abstract fuzzy threshold (75) and fulltext threshold (85);
# reflects LLM confirmation without a character-level span.
_LLM_GROUND_CONFIDENCE = 80.0


# Default extraction fields — used as fallback and as the base for LLM-suggested fields.
# Exported so orchestrator.py can reference them for the pre-extraction HITL gate.
#DEFAULT_EXTRACTION_FIELDS = [
#    {"name": "sample_size",       "description": "Total number of participants or observations"},
#    {"name": "intervention",      "description": "Primary treatment, exposure, or intervention applied"},
#    {"name": "comparator",        "description": "Control group, placebo, or comparison condition"},
#    {"name": "primary_outcome",   "description": "Main outcome measure or endpoint"},
#    {"name": "result",            "description": "Key numerical or qualitative result for the primary outcome"},
#    {"name": "study_design",      "description": "Study design type (e.g. RCT, cohort, meta-analysis)"},
#    {"name": "follow_up_duration","description": "Length of follow-up or observation period"},
#    {"name": "population_details","description": "Key characteristics of the study population"},
#    {"name": "TC1_experimental_design", "description": "TC1 (0-2): Quality of experimental design including hypothesis formulation, variable definition, comparison groups or baselines, experimental protocol, and design adequacy for the research question. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC2_evaluation_quality", "description": "TC2 (0-2): Adequacy of metrics, datasets, scenarios, test procedures, and comparison methods used to support conclusions. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC3_artifacts_availability", "description": "TC3 (0-2): Availability of source code, datasets, trained models, configurations, parameters, scripts, documentation, or other experimental artifacts. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC4_reproducibility", "description": "TC4 (0-2): Sufficiency of methodological description, software versions, parameters, configurations, and procedures to reconstruct the experiment. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC5_validity", "description": "TC5 (0-2): Soundness of inferences, identification and treatment of threats to internal, external, construct, and statistical validity, and potential sources of experimental bias. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC6_ecological_validity", "description": "TC6 (0-2): Degree to which experimental conditions represent real or plausible usage situations, including representativeness of datasets, scenarios, workloads, devices, networks, threats, and operational constraints. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC7_threat_model", "description": "TC7 (0-2): Explicitness and consistency of threat definitions, adversary capabilities, security assumptions, attack surface, protected assets, and evaluation conditions. Especially relevant for cybersecurity but applicable to AI, IoT, Cloud when security requirements exist. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC8_resource_footprint", "description": "TC8 (0-2): Transparency regarding technical resources required including hardware, memory, storage, execution time, energy consumption, cloud infrastructure, number of devices, costs, or other relevant resources. Format: 'N - justification text' where N is 0, 1, or 2"},
#    {"name": "TC9_ethics_bias", "description": "TC9 (0-2): Treatment of ethical aspects including privacy, data protection, consent where applicable, biases in datasets or models, discrimination, risks derived from technology use, and transparency about limitations and potential impacts. Format: 'N - justification text' where N is 0, 1, or 2"},
#]

DEFAULT_EXTRACTION_FIELDS = [
     {
        "name": "sample_size",
        "description": "Size of the evaluated dataset, including the number of records, network traffic flows, packets, devices, or attack samples used in the experiments."
    },
    {
        "name": "intervention",
        "description": "Main computational method, algorithm, model, or system implemented for the task, including AI, machine learning, deep learning, or traditional cybersecurity techniques."
    },
    {
        "name": "comparator",
        "description": "Baseline algorithms, alternative models, existing security solutions, or reference methods used to compare the performance of the proposed approach."
    },
    {
        "name": "primary_outcome",
        "description": "Main technical performance metrics or evaluation criteria, such as accuracy, precision, recall, F1-score, detection rate, false positive rate, AUC, detection latency, or computational overhead."
    },
    {
        "name": "result",
        "description": "Key quantitative or qualitative experimental results, including metric values, performance improvements, comparative findings, and effectiveness in detecting anomalies, intrusions, Zero-Day attacks, or APTs."
    },
    {
        "name": "study_design",
        "description": "Research and experimental methodology, including simulation, benchmark evaluation, real-world deployment, comparative experiments, laboratory testing, or systematic performance evaluation."
    },
    {
        "name": "follow_up_duration",
        "description": "Duration of the experiments, simulation, system monitoring, or network traffic observation period used to evaluate the proposed computational or cybersecurity solution."
    },
    {
        "name": "population_details",
        "description": "Characteristics of the evaluated computing environment, including network architecture, IoT devices, cloud infrastructure, datasets, operating systems, network protocols, traffic characteristics, and types of cyberattacks."
    },
    {"name": "TC1_experimental_design", "description": "TC1 (0-2): Quality of experimental design including hypothesis formulation, variable definition, comparison groups or baselines, experimental protocol, and design adequacy for the research question. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC2_evaluation_quality", "description": "TC2 (0-2): Adequacy of metrics, datasets, scenarios, test procedures, and comparison methods used to support conclusions. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC3_artifacts_availability", "description": "TC3 (0-2): Availability of source code, datasets, trained models, configurations, parameters, scripts, documentation, or other experimental artifacts. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC4_reproducibility", "description": "TC4 (0-2): Sufficiency of methodological description, software versions, parameters, configurations, and procedures to reconstruct the experiment. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC5_validity", "description": "TC5 (0-2): Soundness of inferences, identification and treatment of threats to internal, external, construct, and statistical validity, and potential sources of experimental bias. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC6_ecological_validity", "description": "TC6 (0-2): Degree to which experimental conditions represent real or plausible usage situations, including representativeness of datasets, scenarios, workloads, devices, networks, threats, and operational constraints. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC7_threat_model", "description": "TC7 (0-2): Explicitness and consistency of threat definitions, adversary capabilities, security assumptions, attack surface, protected assets, and evaluation conditions. Especially relevant for cybersecurity but applicable to AI, IoT, Cloud when security requirements exist. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC8_resource_footprint", "description": "TC8 (0-2): Transparency regarding technical resources required including hardware, memory, storage, execution time, energy consumption, cloud infrastructure, number of devices, costs, or other relevant resources. Format: 'N - justification text' where N is 0, 1, or 2"},
    {"name": "TC9_ethics_bias", "description": "TC9 (0-2): Treatment of ethical aspects including privacy, data protection, consent where applicable, biases in datasets or models, discrimination, risks derived from technology use, and transparency about limitations and potential impacts. Format: 'N - justification text' where N is 0, 1, or 2"},

]

def merge_with_tc_fields(suggested_fields: list[dict]) -> list[dict]:
    """Asegura que los campos TC1-TC9 estén presentes en la lista de extracción.

    Preserva el orden: primero los campos sugeridos por el LLM, luego los TC
    que falten. No duplica nombres ya existentes.
    """
    existing_names = {f.get("name") for f in suggested_fields if f.get("name")}
    tc_fields = [
        f for f in DEFAULT_EXTRACTION_FIELDS
        if f.get("name", "").startswith("TC")
    ]
    merged = list(suggested_fields)
    for tc in tc_fields:
        if tc["name"] not in existing_names:
            merged.append(tc)
    return merged



def _build_extraction_schema(fields: list[dict]) -> dict:
    """Build an Ollama-compatible JSON schema from a list of field specs."""
    names = [f["name"] for f in fields if f.get("name")]
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": names,
    }


def _load_page_images_b64(page_image_paths: list[str], max_images: int = 8) -> list[str]:
    """Read PNG files and return as base64-encoded strings for multimodal LLM calls."""
    images: list[str] = []
    for path in page_image_paths[:max_images]:
        try:
            with open(path, "rb") as fh:
                images.append(base64.b64encode(fh.read()).decode())
        except OSError:
            pass
    return images


_LLM_GROUND_SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "span": {"type": "string"},
    },
    "required": ["supported", "span"],
}


def _auto_llm_ground(
    quarantined_fields: list,
    source_text: str,
    llm,
) -> tuple[dict, list]:
    """Try LLM grounding on each quarantined field.

    Returns (promoted, remaining):
      promoted — dict of field_name → value for fields confirmed by LLM
      remaining — quarantined fields that LLM also could not confirm
    """
    promoted: dict[str, str] = {}
    remaining = []
    for qf in quarantined_fields:
        field = qf.get("field_name", "")
        value = qf.get("value", "")
        result = llm.chat([{
            "role": "user",
            "content": (
                f"You are verifying an extracted field for a systematic review.\n\n"
                f"Field: {field}\n"
                f"Extracted value: \"{value}\"\n\n"
                f"Source text:\n{source_text[:6000]}\n\n"
                "Does the source text support this value, even if phrased differently "
                "(e.g. paraphrased, abbreviated, or expressed as a number vs words)? "
                "Return JSON: {\"supported\": true or false, "
                "\"span\": \"the relevant quote from the source, or empty string\"}"
            ),
        }], schema=_LLM_GROUND_SCHEMA)
        if result.get("supported"):
            promoted[field] = value
        else:
            remaining.append(qf)
    # TODO: construct Span with provenance_type="inferred" once the LLM returns
    # a character-level span. For now, span=None; provenance is untracked for
    # LLM-confirmed fields. See Span TypedDict in db.py.
    return promoted, remaining


def _extract_node(state: dict, db: Database, llm) -> dict:
    run_id = state["run_id"]
    pico = state["pico"]
    included = db.get_papers_by_decision(run_id, "include")
    # If llm_ground_pmids is set (post-gate re-extraction), only process those papers
    reextract_pmids = state.get("reextract_pmids")
    if reextract_pmids:
        included = [p for p in included if p["pmid"] in reextract_pmids]
    grounder = ExtractionGrounder()

    # Use user-approved extraction fields (from pre-extraction gate) if present
    extraction_fields = state.get("extraction_fields") or DEFAULT_EXTRACTION_FIELDS
    schema = _build_extraction_schema(extraction_fields)
    field_names = ", ".join(f["name"] for f in extraction_fields)

    counts = ExtractionCounts(
        n_extracted=0, n_grade_high=0, n_grade_moderate=0,
        n_grade_low=0, n_grade_very_low=0, n_quarantined_fields=0,
    )

    for paper in included:
        pmid = paper["pmid"]
        source_text = paper.get("fulltext") or paper["abstract"]
        source_type = "fulltext" if paper.get("fulltext") else "abstract"

        # Build extraction message — multimodal when PDF page images are available
        #extraction_prompt = (
        #    f"Extract structured data from this paper for a systematic review.\n"
        #    f"PICO: P={pico['population']}, I={pico['intervention']}, "
        #    f"C={pico['comparator']}, O={pico['outcome']}\n\n"
        #    f"Source text:\n{source_text[:6000]}\n\n"
        #    f"Return JSON with fields: {field_names}.\n"
        #    "Pay special attention to tables and figures if page images are provided."
        #)
        extraction_prompt = (
            f"Extract structured data from this paper for a systematic review "
            f"in computer science, cybersecurity, and artificial intelligence.\n"
            f"Research context (PICO reinterpreted for engineering): "
            f"Problem/Domain={pico['population']}, Technology/Method={pico['intervention']}, "
            f"Baseline/Comparison={pico['comparator']}, Metrics/Outcome={pico['outcome']}\n\n"
            f"Source text:\n{source_text[:6000]}\n\n"
            f"Return JSON with fields: {field_names}.\n"
            "Pay special attention to tables and figures if page images are provided.\n"
            "For TC1-TC9 fields, use the format 'N - justification' where N is 0, 1, or 2.\n"
            "Example: 'TC1_experimental_design': '2 - The paper clearly defines experimental "
            "groups with baselines and reports statistical significance tests'"
        )

        extraction_message: dict = {"role": "user", "content": extraction_prompt}

        page_image_paths = paper.get("page_image_paths") or []
        print(f"[DEBUG] {pmid}: {len(page_image_paths)} imágenes en page_image_paths") #codigo nuevo

        if page_image_paths:
            images = _load_page_images_b64(page_image_paths)
            if images:
                extraction_message["images"] = images

        #print(extraction_message)
        extracted = llm.chat([extraction_message], schema=schema)

        # Ground extracted fields against source text
        grounded, quarantined_fields = grounder.ground_extracted_data(
            extracted_data={k: v for k, v in extracted.items() if isinstance(v, str)},
            source_text=source_text,
            pmid=pmid,
            source=source_type,
            stage="extraction",
        )
        # Auto LLM grounding: give quarantined fields a second chance before
        # writing them to the quarantine table. Failures are non-fatal — a grounding
        # error leaves the field quarantined rather than aborting the extraction run.
        if quarantined_fields:
            try:
                promoted, still_quarantined = _auto_llm_ground(
                    quarantined_fields, source_text, llm
                )
            except Exception:
                promoted, still_quarantined = {}, quarantined_fields
            for field_name, value in promoted.items():
                grounded[field_name] = GroundedField(
                    value=value,
                    span=None,  # LLM confirmed but no character span available
                    confidence=_LLM_GROUND_CONFIDENCE,
                    status="grounded",
                )
            quarantined_fields = still_quarantined

        for qf in quarantined_fields:
            db.insert_quarantine(run_id, pmid, qf)

        # GRADE scoring — thinking enabled for careful evidence quality judgment
        grade_result = llm.chat([{
            "role": "user",
            "content": (
                f"Assess the technical quality of this engineering paper using the GRADE "
                f"framework reinterpreted for computer science research.\n"
                f"Study type: {extracted.get('study_design', 'unknown')}\n"
                f"Results: {extracted.get('result', 'unknown')}\n\n"
                "Semantic interpretation for engineering:\n"
                "- certainty: overall confidence in the technical evidence "
                "(high/moderate/low/very_low)\n"
                "- risk_of_bias: methodological rigor and reproducibility "
                "(low = sound methodology with reproducible results, "
                "high = flawed methodology or non-reproducible)\n"
                "- inconsistency: consistency of results across different experiments "
                "or conditions (no/some/serious)\n"
                "- indirectness: ecological validity and generalization to real-world "
                "conditions (no = tested in realistic conditions, "
                "serious = only synthetic/controlled environments)\n"
                "- imprecision: precision of metrics and statistical analysis "
                "(no = comprehensive statistical analysis, "
                "serious = no statistical analysis or unclear metrics)\n"
                "- rationale: one-paragraph technical justification of the quality "
                "assessment\n\n"
                "Return JSON with fields: certainty, risk_of_bias, inconsistency, "
                "indirectness, imprecision, rationale."

            ),
        }], schema={
            "type": "object",
            "properties": {
                "certainty": {"type": "string"},
                "risk_of_bias": {"type": "string"},
                "inconsistency": {"type": "string"},
                "indirectness": {"type": "string"},
                "imprecision": {"type": "string"},
                "rationale": {"type": "string"},
            },
            "required": ["certainty", "risk_of_bias", "inconsistency",
                         "indirectness", "imprecision", "rationale"],
        }, think=True)

        grade = GRADEScore(
            certainty=grade_result["certainty"],
            risk_of_bias=grade_result["risk_of_bias"],
            inconsistency=grade_result["inconsistency"],
            indirectness=grade_result["indirectness"],
            imprecision=grade_result["imprecision"],
            rationale=grade_result["rationale"],
        )

        # Only store grounded fields in extracted_data; quarantined fields excluded
        paper["extracted_data"] = {k: v["value"] for k, v in grounded.items()}
        paper["grade_score"] = grade
        paper["provenance"] = [v["span"] for v in grounded.values() if v["span"]]
        paper["quarantined_fields"] = list(paper["quarantined_fields"]) + quarantined_fields
        db.upsert_paper(paper)

        counts["n_extracted"] += 1
        counts["n_quarantined_fields"] += len(quarantined_fields)
        grade_key = f"n_grade_{grade['certainty']}"
        if grade_key in counts:
            counts[grade_key] += 1

    return {"extraction_counts": counts}


def create_extraction_subgraph(db: Database, llm):
    builder = StateGraph(dict)
    builder.add_node("extract", lambda s: _extract_node(s, db, llm))
    builder.set_entry_point("extract")
    builder.add_edge("extract", END)
    return builder.compile()
