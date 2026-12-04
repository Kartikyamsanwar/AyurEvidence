import re

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
# don't end a sentence after "W." (W. somnifera), "et al.", "e.g.", "i.e.", "vs.", "approx."
_NO_BREAK = re.compile(r"(?:\b[A-Z]|\bet al|\be\.g|\bi\.e|\bvs|\bapprox|\bFig|\bNo|\bspp?)\.$")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT.split(text or "") if p.strip()]
    out: list[str] = []
    for p in parts:
        if out and _NO_BREAK.search(out[-1]):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line breaks from PDFs
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split())


def truncate_words(text: str, n: int) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n]) + " …"


def chunk_text(text: str, target_words: int = 180, overlap_sentences: int = 1) -> list[str]:
    """Sentence-aware chunks of ~target_words with a one-sentence overlap."""
    text = clean_text(text)
    if not text:
        return []
    sentences = split_sentences(text)
    chunks, cur, cur_words = [], [], 0
    for s in sentences:
        w = word_count(s)
        if cur and cur_words + w > target_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            cur_words = sum(word_count(x) for x in cur)
        cur.append(s)
        cur_words += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks
