"""Document navigation and non-persistent highlights on the original PDF."""
import re
import pymupdf


def target(message, docs):
    ids = {d["doc_id"] for d in docs}
    for c in message.get("citations", []):
        if c["doc_id"] in ids:
            return c
    for t in message.get("tables", []):
        if t.get("doc_id") in ids and t.get("page"):
            return dict(doc_id=t["doc_id"], page_start=t["page"], excerpt="")
        matches = [d for d in docs if d["filename"] == t.get("filename")]
        if len(matches) == 1 and t.get("page"):
            return dict(doc_id=matches[0]["doc_id"], page_start=t["page"], excerpt="")
    for e in message.get("evidence", []):
        if e.get("doc_id") in ids and e.get("page_start"):
            return dict(e, excerpt=e["text"])
    return None


def matches(page, excerpt):
    """Use exact, unambiguous locations. Never infer a position from an answer."""
    if not excerpt:
        return []
    cells = re.findall(r"\b((?:19|20)\d\d):\s*[^\d|]*([\d,]+(?:\.\d+)?)", excerpt)
    if cells and "|" in excerpt:
        label = excerpt.split("|")[0].splitlines()[-1].strip()
        boxes = page.search_for(label) if label else []
        hits = []
        for year, value in cells:
            pairs = [(a, b) for a in boxes for b in page.search_for(value)
                     if abs(a.y0-b.y0) < max(a.height, b.height)*0.55 and a.x1 < b.x0
                     and page.get_textbox(b + (-1,-1,1,1)).strip() == value]
            if len(pairs) == 1:
                a, b = pairs[0]
                hits.extend([a, b])
                headers = [h for h in page.search_for(year) if h.y1 < b.y0 and
                           b.x0-8 <= (h.x0+h.x1)/2 <= b.x1+8]
                if len(headers) == 1:
                    hits.extend(headers)
        return list(dict.fromkeys(hits))
    # Match a contiguous, unique passage. Avoid short headings and isolated digits.
    for fragment in re.split(r"[\n|]|(?<=[.!?])\s+", excerpt):
        words = fragment.strip(' “”…').split()
        for i in range(0, min(len(words), 60), 8):
            part = " ".join(words[i:i+18])
            if len(part) < 26 or len(part.split()) < 5:
                continue
            boxes = page.search_for(part)
            if boxes and len(boxes) <= 6:
                extracted = " ".join(page.get_textbox(r + (-1,-1,1,1)) for r in boxes)
                if " ".join(extracted.split()).casefold() == part.casefold():
                    return boxes
    return []


def render(path, number, excerpt="", zoom=100):
    with pymupdf.open(path) as pdf:
        page = pdf[number-1]
        boxes = matches(page, excerpt)
        if boxes:
            page.add_highlight_annot(boxes)
        scale = min(1.65 * zoom / 100, 3200/max(page.rect.width, page.rect.height))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")
