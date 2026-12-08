import re
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from slr_agent.state import PICOResult

#funcion para validar cadenas de busquedas en arxiv
def _sanitize_query(query: str) -> str:
    """Clean a query string so it is compatible with the arXiv API.

#    - Removes quotes (single and double), commas, colons, semicolons.
#    - Removes stray parentheses and normalises whitespace.
#    - Truncates to 250 characters at the nearest word boundary.
#    """
    # Quitar comillas y signos problemáticos
    q = query.replace('"', ' ').replace("'", ' ')
    q = re.sub(r"[,:;]", " ", q)
    # Balancear paréntesis: eliminar si están desbalanceados
    if q.count("(") != q.count(")"):
        q = q.replace("(", " ").replace(")", " ")
    # Normalizar espacios
    q = re.sub(r"\s+", " ", q).strip()
    # Truncar a 250 caracteres respetando palabras
    #if len(q) > 250:
    #    q = q[:250].rsplit(" ", 1)[0]
    return q

class PICOSubgraphState(TypedDict):
    raw_question: str
    pico: PICOResult | None
    validation_errors: list[str]
    _detected_language: str
    _translated_question: str
    _source_language: str
    _pico_components: dict
    _query_strings: list[str]


def _detect_language_node(state: dict, llm) -> dict:
    result = llm.chat([{
        "role": "user",
        "content": (
            f"detect the language of this text and return JSON with field "
            f"'language_code' (ISO 639-1).\n\nText: {state['raw_question']}"
        ),
    }], schema={"type": "object", "properties": {"language_code": {"type": "string"}},
                "required": ["language_code"]})
    return {"_detected_language": result["language_code"]}


def _translate_node(state: dict, llm) -> dict:
    lang = state.get("_detected_language", "en")
    if lang == "en":
        return {"_translated_question": state["raw_question"], "_source_language": "en"}
    result = llm.chat([{
        "role": "user",
        "content": (
            f"translate the following research question to English. "
            f"Return JSON with field 'translated'.\n\n{state['raw_question']}"
        ),
    }], schema={"type": "object", "properties": {"translated": {"type": "string"}},
                "required": ["translated"]})
    return {
        "_translated_question": result["translated"],
        "_source_language": lang,
    }


def _expand_pico_node(state: dict, llm) -> dict:
    question = state.get("_translated_question") or state["raw_question"]
    result = llm.chat([{
        "role": "user",
        "content": (
            f"expand this research question into PICO components for engineering research "
            f"in computer science, cybersecurity, and artificial intelligence. "
            f"Return JSON with fields: population, intervention, comparator, outcome.\n\n"
            f"Semantic interpretation for engineering domains:\n"
            f"- population: the problem domain, system context, or target environment "
            f"(e.g., intrusion detection in IoT networks, code generation by LLMs, "
            f"authentication in distributed systems)\n"
            f"- intervention: the specific technology, algorithm, method, or system "
            f"being studied (e.g., deep reinforcement learning, federated averaging, "
            f"zero-knowledge proofs)\n"
            f"- comparator: the baseline, alternative approach, or control condition "
            f"(e.g., supervised learning methods, centralized training, traditional "
            f"cryptographic protocols)\n"
            f"- outcome: the performance metrics or evaluation criteria "
            f"(e.g., false positive rate, detection accuracy, latency, throughput, "
            f"F1-score, energy consumption)\n\n"
            f"Research question: {question}"

        ),
    }], schema={
        "type": "object",
        "properties": {
            "population": {"type": "string"},
            "intervention": {"type": "string"},
            "comparator": {"type": "string"},
            "outcome": {"type": "string"},
        },
        "required": ["population", "intervention", "comparator", "outcome"],
    })
    return {"_pico_components": result}


def _generate_queries_node(state: dict, llm) -> dict:
    pico = state["_pico_components"]
    #result = llm.chat([{
    #   "role": "user",
    #    "content": (
    #        f"Generate 3-4 search query strings for this engineering research question:\n"
    #        f"P (problem/domain): {pico['population']}\n"
    #        f"I (intervention/technology): {pico['intervention']}\n"
    #        f"C (comparison/baseline): {pico['comparator']}\n"
    #        f"O (outcome/metrics): {pico['outcome']}\n\n"
    #        f"Rules:\n"
    #        f"- Use plain Boolean operators: AND, OR, NOT, and parentheses.\n"
    #        f"- Do NOT use PubMed-specific field tags like [MeSH], [tiab], [pt].\n"
    #        f"- Each query should include terms from P, I, and O at minimum.\n"
    #        f"- Include C terms when relevant baselines are important.\n"
    #        f"- Use terminology appropriate for computer science venues "
    #        f"(arXiv, IEEE, ACM, Semantic Scholar, DBLP).\n"
    #        f"- Include synonyms and related terms using OR within each component.\n"
    #        f"- Example: (intrusion detection OR anomaly detection) AND "
    #        f"(deep reinforcement learning OR DRL OR PPO) AND "
    #        f"(false positive rate OR detection accuracy OR F1 score)\n\n"
    #        f"Return JSON with field 'query_strings' (list of strings)."
    #   ),

    result = llm.chat([{
        "role": "user",
        "content": (
            f"Generate exactly 3-4 search query strings for this engineering research question.\n\n"
            f"P (problem/domain): {pico['population']}\n"
            f"I (intervention/technology): {pico['intervention']}\n"
            f"C (comparison/baseline): {pico['comparator']}\n"
            f"O (outcome/metrics): {pico['outcome']}\n\n"
            "STRICT RULES — the queries will be sent to the arXiv API:\n"
            "- Use ONLY plain Boolean operators: AND, OR, NOT and parentheses.\n"
            "- Do NOT use field tags like [MeSH], [tiab], [pt].\n"
            "- Do NOT use quotes around multi-word terms (arXiv treats quotes as literals).\n"
            "- Do NOT use commas, colons, semicolons, or single quotes.\n"
            "- Each query must include at least terms from P, I, and O.\n"
            "- Include C (baseline/comparator) terms in at least 2 of the queries. "
            "Use terms like: SVM, Random Forest, signature-based IDS, rule-based firewall, "
            "traditional machine learning.\n"
            "- Do NOT nest more than two levels of parentheses.\n\n"
            "Good example:\n"
           "  (intrusion detection OR anomaly detection) AND (deep learning OR GNN) "
            "AND (IoT OR ICS) AND (false positive rate OR detection accuracy)\n\n"
            "Bad example (do not do this):\n"
            "  (\"intrusion detection system\" OR 'anomaly detection') AND "
            "(deep learning OR CNN OR RNN OR GNN OR transformer) AND ...\n\n"
            "Return JSON with field 'query_strings' (list of strings)."
    ),

    }], schema={
        "type": "object",
        "properties": {"query_strings": {"type": "array", "items": {"type": "string"}}},
        "required": ["query_strings"],
    })



     # Sanear cada query antes de devolverla
    cleaned = [_sanitize_query(q) for q in result["query_strings"]]
    print("Query de busqueda  de arxiv")
    print(cleaned)
    return {"_query_strings": cleaned}
    #return {"_query_strings": result["query_strings"]}


def _validate_node(state: dict) -> dict:
    errors = []
    pico = state.get("_pico_components", {})
    for field in ["population", "intervention", "comparator", "outcome"]:
        if not pico.get(field, "").strip():
            errors.append(f"PICO field '{field}' is empty")
    queries = state.get("_query_strings", [])
    if not queries:
        errors.append("No query strings generated")
    for q in queries:
        if q.count("(") != q.count(")"):
            errors.append(f"Unbalanced parentheses in query: {q}")

    if errors:
        return {"validation_errors": errors, "pico": None}

    source_lang = state.get("_source_language", "en")
    pico_result = PICOResult(
        population=pico["population"],
        intervention=pico["intervention"],
        comparator=pico["comparator"],
        outcome=pico["outcome"],
        query_strings=state["_query_strings"],
        source_language=source_lang,
        search_language="en",
        output_language=source_lang,
    )
    return {"pico": pico_result, "validation_errors": []}


def create_pico_subgraph(llm):
    builder = StateGraph(PICOSubgraphState)

    builder.add_node("detect_language", lambda s: _detect_language_node(s, llm))
    builder.add_node("translate", lambda s: _translate_node(s, llm))
    builder.add_node("expand_pico", lambda s: _expand_pico_node(s, llm))
    builder.add_node("generate_queries", lambda s: _generate_queries_node(s, llm))
    builder.add_node("validate", _validate_node)

    builder.set_entry_point("detect_language")
    builder.add_edge("detect_language", "translate")
    builder.add_edge("translate", "expand_pico")
    builder.add_edge("expand_pico", "generate_queries")
    builder.add_edge("generate_queries", "validate")
    builder.add_edge("validate", END)

    return builder.compile()
