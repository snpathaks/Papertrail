import re
from datetime import datetime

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


def to_datasets_pdf(papers, query="", shared_datasets=None):
    """Generate a fillable PDF form summarizing ResultsInfo.datasets & metrics across papers."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4
    margin = 44
    y = 48

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=595, height=842)
        y = 48

    def ensure_space(needed):
        if y + needed > 790:
            new_page()

    # Header banner
    page.draw_rect(pymupdf.Rect(margin, y, 595 - margin, y + 54), color=None, fill=(0.06, 0.11, 0.18))
    page.insert_text((margin + 14, y + 24), "PaperTrail - ResultsInfo.datasets Audit Form",
                     fontsize=15, fontname="helv", color=(1, 1, 1))
    subtitle = f"Topic: {query[:75]}" if query else "Extracted Evaluation Datasets & Metrics"
    page.insert_text((margin + 14, y + 42), f"{subtitle}  |  Generated: {datetime.now().strftime('%Y-%m-%d')}",
                     fontsize=9, fontname="helv", color=(0.56, 0.78, 0.75))
    y += 72

    # Reviewer metadata form fields
    page.insert_text((margin, y), "Reviewer Name:", fontsize=10, fontname="helv", color=(0.15, 0.15, 0.15))
    w_rev = pymupdf.Widget()
    w_rev.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    w_rev.field_name = "reviewer_name"
    w_rev.rect = pymupdf.Rect(margin + 88, y - 12, 340, y + 5)
    w_rev.border_color = (0.16, 0.62, 0.56)
    w_rev.border_width = 0.8
    w_rev.text_fontsize = 9
    page.add_widget(w_rev)

    page.insert_text((360, y), "Date:", fontsize=10, fontname="helv", color=(0.15, 0.15, 0.15))
    w_dt = pymupdf.Widget()
    w_dt.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    w_dt.field_name = "review_date"
    w_dt.rect = pymupdf.Rect(392, y - 12, 595 - margin, y + 5)
    w_dt.border_color = (0.16, 0.62, 0.56)
    w_dt.border_width = 0.8
    w_dt.text_fontsize = 9
    page.add_widget(w_dt)
    y += 24

    # Aggregate unique datasets from ResultsInfo.datasets and ResultsInfo.metrics
    ds_index = {}
    for idx, p in enumerate(papers, 1):
        ref = p.get("ref", f"P{idx}")
        for d in (p.get("datasets") or []):
            name = str(d).strip()
            if name:
                key = name.lower()
                ds_index.setdefault(key, {"name": name, "refs": [], "metrics": []})
                if ref not in ds_index[key]["refs"]:
                    ds_index[key]["refs"].append(ref)
        for m in (p.get("metrics") or []):
            dname = str(m.get("dataset", "")).strip()
            if dname:
                key = dname.lower()
                ds_index.setdefault(key, {"name": dname, "refs": [], "metrics": []})
                if ref not in ds_index[key]["refs"]:
                    ds_index[key]["refs"].append(ref)
                ds_index[key]["metrics"].append(f"{ref}: {m.get('name', '')}={m.get('value', '')}")

    # Section 1: Dataset Summary Checklist
    page.insert_text((margin, y), f"1. Extracted Datasets Summary ({len(ds_index)} unique)",
                     fontsize=12, fontname="helv", color=(0.06, 0.11, 0.18))
    y += 16

    if not ds_index:
        page.insert_text((margin, y), "No datasets were extracted in ResultsInfo.datasets for this run.",
                         fontsize=10, fontname="helv", color=(0.35, 0.35, 0.35))
        y += 20
    else:
        for i, (_, info) in enumerate(ds_index.items(), 1):
            ensure_space(42)
            # Fillable checkbox per dataset
            cb = pymupdf.Widget()
            cb.field_type = pymupdf.PDF_WIDGET_TYPE_CHECKBOX
            cb.field_name = f"ds_verified_{i}"
            cb.rect = pymupdf.Rect(margin, y - 10, margin + 12, y + 2)
            cb.border_color = (0.16, 0.62, 0.56)
            cb.border_width = 1
            page.add_widget(cb)

            refs_str = ", ".join(info["refs"])
            shared_tag = " [SHARED]" if len(info["refs"]) >= 2 else ""
            page.insert_text((margin + 18, y), f"{info['name']}  ({refs_str}){shared_tag}",
                             fontsize=10, fontname="helv", color=(0.1, 0.1, 0.1))
            y += 14
            if info["metrics"]:
                m_line = "Metrics: " + "; ".join(info["metrics"][:4])
                page.insert_text((margin + 18, y), m_line[:95],
                                 fontsize=8.5, fontname="helv", color=(0.3, 0.35, 0.4))
                y += 13
            y += 4

    # Section 2: Per-Paper ResultsInfo.datasets & Notes Form
    ensure_space(40)
    y += 8
    page.insert_text((margin, y), "2. Per-Paper Dataset & Metric Verification",
                     fontsize=12, fontname="helv", color=(0.06, 0.11, 0.18))
    y += 18

    for idx, p in enumerate(papers, 1):
        ensure_space(82)
        ref = p.get("ref", f"P{idx}")
        title = (p.get("title") or "Untitled")[:78]
        ds_list = ", ".join(p.get("datasets") or []) or "None extracted"
        m_list = "; ".join(
            f"{m.get('name', '')}: {m.get('value', '')} ({m.get('dataset', '')})"
            for m in (p.get("metrics") or [])[:4]
        ) or "None extracted"

        page.draw_rect(pymupdf.Rect(margin, y - 11, 595 - margin, y + 60),
                       color=(0.75, 0.82, 0.85), width=0.6)
        page.insert_text((margin + 8, y + 2), f"[{ref}] {title} ({p.get('year', 'n.d.')})",
                         fontsize=9.5, fontname="helv", color=(0.06, 0.11, 0.18))
        page.insert_text((margin + 8, y + 16), f"Datasets: {ds_list[:88]}",
                         fontsize=8.5, fontname="helv", color=(0.2, 0.2, 0.2))
        page.insert_text((margin + 8, y + 29), f"Metrics:  {m_list[:88]}",
                         fontsize=8.5, fontname="helv", color=(0.25, 0.3, 0.35))

        page.insert_text((margin + 8, y + 48), "Notes:", fontsize=8.5, fontname="helv", color=(0.2, 0.2, 0.2))
        note_w = pymupdf.Widget()
        note_w.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        note_w.field_name = f"paper_note_{idx}"
        note_w.rect = pymupdf.Rect(margin + 42, y + 37, 595 - margin - 8, y + 54)
        note_w.border_color = (0.7, 0.78, 0.82)
        note_w.border_width = 0.6
        note_w.text_fontsize = 8.5
        page.add_widget(note_w)

        y += 72

    return doc.tobytes()