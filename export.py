import re

def _label(p):
    authors = p.get("authors") or []
    first = authors[0].split()[-1] if authors else "Unknown"
    return f"{first} et al., {p.get('year', 'n.d.')}"

def render_review(review, papers):
    by_ref = {p["ref"]: p for p in papers if p.get("ref")}
    text = re.sub(r"\[(P\d+)\]",
                  lambda m: f"[{_label(by_ref[m.group(1)])}]" if m.group(1) in by_ref else m.group(0),
                  review)
    refs = "\n".join(f"- {_label(p)}: {p.get('title', 'Untitled')}. {p.get('id', p.get('uid', ''))}" for p in papers)
    return f"# Literature Review\n\n{text}\n\n## References\n{refs}"

def to_bibtex(papers):
    entries = []
    for p in papers:
        authors = p.get("authors") or []
        first = authors[0].split()[-1] if authors else "x"
        key = re.sub(r"\W", "", first) + str(p.get("year", ""))
        url = p.get("id", p.get("uid", ""))
        entries.append(f"@article{{{key},\n  title = {{{p.get('title', 'Untitled')}}},\n"
                       f"  author = {{{' and '.join(authors)}}},\n"
                       f"  year = {{{p.get('year', '')}}},\n  url = {{{url}}}\n}}")
    return "\n\n".join(entries)