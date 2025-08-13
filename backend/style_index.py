# style_index.py  (verbose 디버그 + 느슨한 분리)
import os, json, glob, re
import numpy as np
from dotenv import load_dotenv


load_dotenv()
BASE_DIR   = os.path.dirname(__file__)
CORPUS_DIR = os.path.join(BASE_DIR, "style_corpus")
INDEX_DIR  = os.path.join(BASE_DIR, "style_index")
os.makedirs(INDEX_DIR, exist_ok=True)

MODEL_EMB = "text-embedding-3-small"

def read_corpus_files():
    print("[i] CORPUS_DIR =", CORPUS_DIR)
    if not os.path.isdir(CORPUS_DIR):
        print("[!] style_corpus 폴더가 없습니다. 경로를 확인하세요.")
        return []

    files = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.txt")))
    print(f"[i] 찾은 텍스트 파일 수: {len(files)}")
    for p in files[:3]:
        print("    - 예:", os.path.basename(p))

    docs = []
    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(path, "r", encoding="cp949", errors="ignore") as f:
                text = f.read()
        text = text.strip()
        print(f"    > {os.path.basename(path)} 길이: {len(text)}자")
        docs.append({"id": os.path.basename(path), "text": text})
    return docs

def _split_by_paragraphs(text: str):
    # 빈 줄 기준 (CRLF/ LF 모두 대응)
    paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", text) if p.strip()]
    return paras

def _split_by_sentences(text: str):
    # 마침표/물음표/느낌표/개행 등으로 러프하게 분리
    sents = re.split(r"(?<=[.!?。…]|[다요죠]\s)|\r?\n", text)
    sents = [s.strip() for s in sents if s and s.strip()]
    return sents

def _chunk_long_text(text: str, target_len=320, overlap=80):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + target_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n: break
        start = max(end - overlap, start + 1)
    return chunks

def chunk_text(text: str, min_len=60, max_len=800):
    """
    1) 빈 줄 문단 → 2) 문장 묶기 → 3) 글자수 슬라이딩 윈도우
    (기존보다 훨씬 느슨하게)
    """
    blocks = []

    paras = _split_by_paragraphs(text)
    if paras:
        print(f"      - 문단 수: {len(paras)}")
        for p in paras:
            if len(p) <= max_len:
                blocks.append(p)
            else:
                sents = _split_by_sentences(p)
                if not sents:
                    blocks.extend(_chunk_long_text(p))
                else:
                    buf = ""
                    for s in sents:
                        cand = (buf + " " + s).strip()
                        if len(cand) > max_len:
                            if buf: blocks.append(buf)
                            buf = s
                        else:
                            buf = cand
                    if buf: blocks.append(buf)
    else:
        print("      - 문단 없음 → 문장/글자수 기반으로 분리")
        sents = _split_by_sentences(text)
        if sents:
            buf = ""
            for s in sents:
                cand = (buf + " " + s).strip()
                if len(cand) > max_len:
                    if buf: blocks.append(buf)
                    buf = s
                else:
                    buf = cand
            if buf: blocks.append(buf)
        else:
            blocks = _chunk_long_text(text)

    # 너무 짧은 블록 제거 (기존보다 느슨)
    blocks = [b for b in blocks if len(b) >= min_len]
    # 그래도 없으면 강제로 래핑
    if not blocks:
        print("      - 유효 블록이 없어 글자수 기반 fallback 적용")
        blocks = _chunk_long_text(text, target_len=min_len*3, overlap=min_len//2)
        blocks = [b for b in blocks if len(b) >= min_len]

    print(f"      - 생성 블록 수: {len(blocks)}")
    return blocks

def embed_texts(texts):
    from openai import OpenAI
    client = OpenAI()
    res = client.embeddings.create(model=MODEL_EMB, input=texts)
    vecs = [r.embedding for r in res.data]
    return np.array(vecs, dtype=np.float32)

def main():
    docs = read_corpus_files()
    if not docs:
        print("[!] 코퍼스가 비어있습니다. style_corpus/*.txt 파일을 확인하세요.")
        return

    all_chunks, meta = [], []
    for d in docs:
        print(f"[i] 처리 중: {d['id']}")
        chunks = chunk_text(d["text"])
        for i, c in enumerate(chunks):
            all_chunks.append(c)
            meta.append({"file": d["id"], "chunk_id": i})

    print(f"\n총 문단(chunks): {len(all_chunks)}")
    if len(all_chunks) == 0:
        print("[!] 문단이 너무 짧거나 없음. 파일 내용을 확인하세요.")
        return

    vecs = embed_texts(all_chunks)
    np.save(os.path.join(INDEX_DIR, "vecs.npy"), vecs)
    with open(os.path.join(INDEX_DIR, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"chunks": all_chunks, "meta": meta}, f, ensure_ascii=False, indent=2)

    print("[✓] style_index/vecs.npy, index.json 저장 완료")

if __name__ == "__main__":
    main()


