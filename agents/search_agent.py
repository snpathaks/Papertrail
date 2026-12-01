from concurrent.futures import ThreadPoolExecutor
import config
from llm import llm, ask_structured
from schemas import Queries, RelevanceDecision
from tools.search_tools import search_openalex, search_arxiv, search_crossref

def expand_queries(state):
    attempt = state.get("attempts", 0)
    prev = state.get("expanded_queries", [])
    extra = f" Do NOT repeat these: {prev}. Use broader terms." if attempt else ""
    prompt = (
        f"Research topic: {state['query']}\n"
        "You are an expert research librarian and academic literature specialist. "
        "Write 8 short, highly targeted academic search queries (each 2 to 4 words) to discover "
        "the most seminal, landmark, and benchmark papers in this field.\n"
        "Crucial requirements:\n"
        "1. Name specific canonical architectures, landmark models, and famous algorithms by their proper names "
        "(e.g. for time series: PatchTST, Informer, Autoformer; for molecular GNN: MoleculeNet, SchNet, DimeNet, MPNN; for RAG: Self-RAG, Corrective RAG, REPLUG).\n"
        "2. Include primary benchmark datasets, evaluation frameworks, and canonical review terms.\n"
        "3. Keep each query short (2-4 words) so academic search engines index them with high recall."
        + extra
    )
    try:
        res = ask_structured(Queries, prompt)
        qs = res.queries if res else []
    except Exception:
        qs = []
    queries = list(dict.fromkeys(prev + [state["query"]] + qs))
    return {"expanded_queries": queries, "attempts": attempt + 1}

def _search_query_all_sources(q):
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_oa = ex.submit(search_openalex, q, 8)
        f_ax = ex.submit(search_arxiv, q, 6)
        f_cr = ex.submit(search_crossref, q, 8)
        return f_oa.result() + f_ax.result() + f_cr.result()

def search_papers(state):
    queries = state.get("expanded_queries", [state.get("query", "")])
    seen_ids = set()
    seen_titles = set()
    all_papers = []

    # Run first batch of queries in parallel instead of sequentially
    batch = queries[:5]
    with ThreadPoolExecutor(max_workers=min(5, max(1, len(batch)))) as ex:
        results = list(ex.map(_search_query_all_sources, batch))

    for found in results:
        for p in found:
            norm_title = p["title"].strip().lower()
            if p["id"] not in seen_ids and norm_title not in seen_titles:
                seen_ids.add(p["id"])
                seen_titles.add(norm_title)
                all_papers.append(p)
                if len(all_papers) >= config.MAX_PAPERS * 2:
                    break
        if len(all_papers) >= config.MAX_PAPERS * 2:
            break

    return {"papers": all_papers}

def _check_relevance(args):
    p, topic = args
    prompt = (f"Research topic: {topic}\n"
              f"Paper title: {p['title']}\n"
              f"Abstract: {p.get('abstract', '')[:1000]}\n"
              "Is this paper relevant to the research topic?")
    decision = ask_structured(RelevanceDecision, prompt)
    if decision is not None:
        if decision.relevant:
            p["relevance_reason"] = decision.reason
            return p
        return None
    q_terms = set(topic.lower().split())
    text = (p["title"] + " " + p.get("abstract", "")).lower()
    if any(t in text for t in q_terms if len(t) > 3):
        p["relevance_reason"] = "Keyword overlap with topic"
    else:
        p["relevance_reason"] = "Retained as potential candidate"
    return p

def filter_relevance(state):
    papers = state.get("papers", [])
    topic = state.get("query", "")
    filtered = []

    with ThreadPoolExecutor(max_workers=4) as ex:
        decisions = list(ex.map(_check_relevance, [(p, topic) for p in papers]))

    for res in decisions:
        if res is not None:
            filtered.append(res)
            if len(filtered) >= config.MAX_PAPERS:
                break

    # If filter was too aggressive and we have papers, preserve candidates up to MIN_PAPERS
    if len(filtered) < config.MIN_PAPERS and len(papers) > len(filtered):
        for p in papers:
            if p not in filtered:
                p.setdefault("relevance_reason", "Included to meet minimum paper threshold")
                filtered.append(p)
                if len(filtered) >= config.MIN_PAPERS:
                    break

    return {"papers": filtered}
