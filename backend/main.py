# backend/main.py — 단일 장소 리뷰 생성기 (안전 폴백 + 자연스러운 톤 + 한국어 UI)

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.exceptions import RequestValidationError
from starlette.status import HTTP_422_UNPROCESSABLE_ENTITY
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any
from jinja2 import Environment, FileSystemLoader, select_autoescape
from dotenv import load_dotenv
import os, io, re

# (선택) 스타일 말투 참고: style_retriever.py 가 있으면 사용
try:
    from style_retriever import retriever
except Exception:
    retriever = None

# -------------------- 기본 설정 --------------------
load_dotenv()
for k in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):
    os.environ.pop(k, None)

app = FastAPI(
    title="단일 장소 리뷰 생성기",
    version="1.4.2",
    description="한 곳(가게/식당/카페/장소) 리뷰 글을 네이버 블로그에 바로 붙여넣을 수 있는 HTML 생성 + 자연스러운 톤 + 안정 폴백"
)

BASE_DIR = os.path.dirname(__file__)
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

env = Environment(
    loader=FileSystemLoader(TEMPLATES_DIR),
    autoescape=select_autoescape(["html", "xml"]),
)

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    from openai import OpenAI
    return OpenAI(api_key=api_key)

# -------------------- 파서 --------------------
RGX_H2   = re.compile(r"^\[H2\]\s*(.+)$")
RGX_H3   = re.compile(r"^\[H3\]\s*(.+)$")
RGX_P    = re.compile(r"^\[PARA\]\s*(.+)$")
RGX_LIST = re.compile(r"^\[LIST\]\s*(.+)$")  # '- a; - b'

def parse_blocks(raw: str):
    blocks=[]
    for line in raw.splitlines():
        line=line.strip()
        if not line: continue
        m=RGX_H2.match(line)
        if m: blocks.append({"type":"h2","text":m.group(1)}); continue
        m=RGX_H3.match(line)
        if m: blocks.append({"type":"h3","text":m.group(1)}); continue
        m=RGX_P.match(line)
        if m: blocks.append({"type":"para","text":m.group(1)}); continue
        m=RGX_LIST.match(line)
        if m:
            items=[s.strip("- ").strip() for s in m.group(1).split(";") if s.strip()]
            blocks.append({"type":"list","items":items}); continue
    return blocks

def extract_summary(blocks, fallback: str) -> str:
    for b in blocks:
        if b["type"]=="para":
            return b["text"][:120]
    return fallback[:120]

def blocks_plain_text(blocks: List[Dict[str,Any]]) -> str:
    txt=[]
    for b in blocks:
        if b["type"] in ("h2","h3","para"):
            txt.append(b.get("text",""))
        elif b["type"]=="list":
            txt.extend(b.get("items",[]))
    return "\n".join(txt)

# -------------------- 입력 스키마 --------------------
class ReviewInput(BaseModel):
    place_name: str = Field(..., description="장소/가게명")
    category: Literal["식당","카페","관광지","기타"] = Field("식당")
    main_keyword: str = Field(..., description="메인 키워드 (예: 대전 맛집)")
    title: Optional[str] = Field(None, description="글 제목 (미입력시 자동)")
    tone: Literal["정보성","후기체","보도자료형","유머러스"] = Field("후기체")
    length: Literal["short","medium","long"] = Field("medium")
    tags: Optional[List[str]] = Field(default_factory=list)
    related_keywords: Optional[List[str]] = Field(default_factory=list)

    address: Optional[str] = Field("", description="주소")
    hours: Optional[str] = Field("", description="영업시간 (여러 줄)")
    visit_date: Optional[str] = Field("", description="방문일")
    menus: Optional[List[str]] = Field(default_factory=list, description="메뉴 (한 줄: '메뉴 | 가격 | 설명')")
    pros: Optional[List[str]] = Field(default_factory=list, description="장점")
    cons: Optional[List[str]] = Field(default_factory=list, description="아쉬운 점")
    review_notes: Optional[str] = Field("", description="후기 메모(자유서술)")

# -------------------- 길이/토큰 프리셋 --------------------
LENGTH_PRESET = {
    "short":  {"min_chars": 900,  "max_tokens": 700},
    "medium": {"min_chars": 1800, "max_tokens": 1200},
    "long":   {"min_chars": 3200, "max_tokens": 1800},
}
def preset_for(length: str): return LENGTH_PRESET.get(length, LENGTH_PRESET["medium"])

# -------------------- 유틸 --------------------
def build_loc_list(inp: ReviewInput) -> str:
    items = []
    if inp.address:    items.append(f"- 주소: {inp.address}")
    if inp.hours:      items.append(f"- 영업시간: {inp.hours.replace(chr(10),' / ')}")
    if inp.visit_date: items.append(f"- 방문일: {inp.visit_date}")
    return "; ".join(items)

def normalize_menus(menus: List[str]) -> List[str]:
    out=[]
    for m in menus or []:
        parts=[x.strip() for x in m.split("|")]
        if len(parts)==1: out.append(f"- {parts[0]}")
        elif len(parts)==2: out.append(f"- {parts[0]} ({parts[1]})")
        else: out.append(f"- {parts[0]} ({parts[1]}): {parts[2]}")
    return out

def ends_with_sentence_kor(s: str) -> bool:
    s=s.strip()
    return len(s)>0 and s[-1] in "다요죠함음다!?.…"

# -------------------- 안전 폴백(입력값으로 기본 본문 구성) --------------------
def safe_blocks_from_inputs(inp: ReviewInput) -> List[Dict[str,Any]]:
    title = inp.title or f"{inp.main_keyword} - {inp.place_name}"
    loc_list = build_loc_list(inp)
    menu_lines = normalize_menus(inp.menus)

    blocks=[]
    blocks.append({"type":"h2","text":title})
    intro = inp.review_notes.strip() or f"{inp.place_name} 방문기를 간단히 정리합니다. {inp.main_keyword} 키워드로 찾는 분들께 도움이 되길 바랍니다."
    blocks.append({"type":"para","text":intro})

    if loc_list:
        blocks.append({"type":"h3","text":"위치 · 영업시간"})
        blocks.append({"type":"list","items":[s.strip("- ").strip() for s in loc_list.split(";") if s.strip()]})

    if menu_lines:
        blocks.append({"type":"h3","text":"대표 메뉴"})
        blocks.append({"type":"list","items":[s.strip("- ").strip() for s in menu_lines]})

    blocks.append({"type":"h3","text":"방문 후기"})
    blocks.append({"type":"para","text":"매장 분위기, 대기, 좌석, 서비스, 맛/식감을 중심으로 느낀 점을 차분히 정리했습니다. 전반적으로 만족도가 높았고 재방문 의사가 있습니다."})

    if (inp.pros or inp.cons):
        items=[]
        if inp.pros: items.append(f"장점: {', '.join(inp.pros)}")
        if inp.cons: items.append(f"아쉬운 점: {', '.join(inp.cons)}")
        blocks.append({"type":"h3","text":"장단점"})
        blocks.append({"type":"list","items":items})

    blocks.append({"type":"h3","text":"한 줄 평"})
    blocks.append({"type":"para","text":"핵심 강점이 분명한 곳. 첫 방문/가벼운 간식/가성비 중심 이용자에게 추천합니다."})
    return blocks

# -------------------- 본문 생성 --------------------
def generate_single_place_review(inp: ReviewInput) -> str:
    title = inp.title or f"{inp.main_keyword} - {inp.place_name} 방문기"
    client = get_openai_client()
    p = preset_for(inp.length)

    loc_list = build_loc_list(inp)
    menu_lines = normalize_menus(inp.menus)

    # 스타일 샘플(있으면) 말투 힌트
    style_hint = ""
    if retriever:
        try:
            q = f"{inp.category} {inp.tone} {inp.main_keyword} 후기 말투"
            top = retriever.search_clean(q, k=4) or []
            if top:
                style_hint = "\n\n".join([t for (t, _) in top])
        except Exception:
            pass

    sys = (
        "Write Korean blog posts STRICTLY using [H2]/[H3]/[PARA]/[LIST] markers. "
        "Do not invent facts. If some field is missing, simply omit that LIST/section."
    )

    user = f"""
제목: {title}
톤: {inp.tone}
카테고리: {inp.category}
메인 키워드: {inp.main_keyword}

규칙:
- 마크업은 반드시 [H2]/[H3]/[PARA]/[LIST]만 사용. 이외 금지.
- [PARA]는 3~6문장, 첫 문단은 끊김 없이 완결.
- [H3]'방문 후기'는 6~10문장.
- [LIST] 항목은 4~8개.
- 데이터가 없으면 그 섹션/리스트 자체를 생략. '정보 부족' 같은 표현 금지.

데이터:
- 위치/영업: {loc_list or '(없음)'}
- 대표 메뉴: {('; '.join(menu_lines)) if menu_lines else '(없음)'}
- 장점: {', '.join(inp.pros) if inp.pros else '(없음)'}
- 아쉬운 점: {', '.join(inp.cons) if inp.cons else '(없음)'}
- 메모: {inp.review_notes or '(없음)'}

글 구조(순서 유지):
[H2] {title}
[PARA] 인트로(방문 계기, 기대/목적, 핵심 요약 3~6문장)
[H3] 위치 · 영업시간
[LIST] {loc_list or '(데이터 없으면 이 [LIST] 생략)'}
[H3] 대표 메뉴
[LIST] {('; '.join(menu_lines)) if menu_lines else '(데이터 없으면 이 [LIST] 생략)'}
[H3] 방문 후기
[PARA] 실제 경험 기반 세부 묘사(대기, 동선, 서비스, 좌석, 소음, 시그니처 메뉴 맛/식감, 재방문 의사 등) 6~10문장
[H3] 장단점
[LIST] - 장점 {(': ' + ', '.join(inp.pros)) if inp.pros else '(데이터 없으면 생략)'}; - 아쉬운 점 {(': ' + ', '.join(inp.cons)) if inp.cons else '(데이터 없으면 생략)'}; - 가성비 평가; - 접근성/주차; - 대기/회전; - 위생/청결
[H3] 한 줄 평
[PARA] 강점 한 문장 요약 + 누구에게 추천하는지 (2~3문장)

스타일 힌트(문체/호흡만 참고, 표현은 새로 쓰기):
{style_hint or '(없음)'}
""".strip()

    def _call(prompt:str, max_tokens:int)->str:
        res = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role":"system","content":sys},{"role":"user","content":prompt}],
            temperature=0.3,
            max_tokens=max_tokens,
            presence_penalty=0.0, frequency_penalty=0.2,
        )
        return res.choices[0].message.content.strip()

    if client:
        try:
            text=_call(user, p["max_tokens"])
            if len(text)<int(p["min_chars"]*0.8):
                extend=(f"아래 글을 유지하면서 구체 사례와 묘사를 추가해 총 {p['min_chars']}자 이상으로 확장하세요.\n"
                        "마크업/섹션 유지, 중복 최소화:\n"+text)
                text=_call(extend, p["max_tokens"])
            return text
        except Exception as e:
            print("[WARN] OpenAI 호출 실패:", e)

    # 모델 호출 실패 시 텍스트(마크업) 없이도 살아남도록
    return ""

# -------------------- 사후 클린업 --------------------
def cleanup_blocks(blocks: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    # 1) 첫 번째 문단 끊김 보정
    for b in blocks:
        if b["type"]=="para":
            if not ends_with_sentence_kor(b["text"]):
                b["text"] = b["text"].rstrip() + " 방문 이유와 기대감을 덧붙여 자연스럽게 시작합니다."
            break

    # 2) 비어 있는 리스트/헤더 제거
    cleaned=[]
    i=0
    while i<len(blocks):
        b=blocks[i]
        if b["type"]=="list":
            items=[t.strip() for t in b.get("items",[]) if t.strip()]
            if items:
                cleaned.append({"type":"list","items":items})
            i+=1
            continue
        cleaned.append(b)
        i+=1

    out=[]
    j=0
    while j<len(cleaned):
        b=cleaned[j]
        if b["type"] in ("h2","h3"):
            k=j+1
            has_follow=False
            while k<len(cleaned) and cleaned[k]["type"] not in ("h2","h3"):
                has_follow=True
                break
            if not has_follow:
                j+=1
                continue
        out.append(b)
        j+=1
    return out

# -------------------- 피드백(간략) --------------------
def make_feedback(inp: ReviewInput, blocks: List[Dict[str,Any]]) -> Dict[str,Any]:
    p = preset_for(inp.length)
    text = blocks_plain_text(blocks)
    char_count = len(text.replace("\n","").strip())
    kw_title = 1 if (inp.title or "").find(inp.main_keyword)>=0 else 0
    first_para = next((b["text"] for b in blocks if b["type"]=="para"), "")
    kw_intro = first_para.count(inp.main_keyword) if inp.main_keyword else 0

    tips=[]
    if char_count < p["min_chars"]:
        tips.append(f"분량이 다소 짧습니다. (현재 약 {char_count}자 / 목표 {p['min_chars']}자 이상)")
        tips.append("대표 메뉴/방문 후기 문장을 2~3개씩 늘려 보세요.")
    if not kw_title: tips.append("제목에 메인 키워드를 1회 포함하면 SEO에 유리합니다.")
    if kw_intro < 1: tips.append("첫 문단에도 메인 키워드를 1회 자연스럽게 포함해 보세요.")

    return {
        "chars": char_count,
        "target_min": p["min_chars"],
        "keyword": {"title_has": bool(kw_title), "intro_count": kw_intro},
        "tips": tips or ["좋아요! 바로 게시해도 무난한 톤과 분량입니다."]
    }

# -------------------- 라우트 --------------------
@app.get("/health")
async def health(): return {"status":"ok"}

@app.post("/generate")
async def generate(payload: ReviewInput):
    raw = generate_single_place_review(payload)

    # 1) 파싱 시도
    blocks = parse_blocks(raw) if raw else []

    # 2) 비어있다면: 안전 폴백(입력값으로 기본 블록 구성)
    if not blocks:
        print("[INFO] 모델 마크업 미준수 또는 응답 없음 → 입력값 기반 안전 폴백 사용")
        blocks = safe_blocks_from_inputs(payload)

    # 3) 클린업
    blocks = cleanup_blocks(blocks)
    summary = extract_summary(blocks, payload.title or payload.place_name)

    tags = payload.tags or [payload.main_keyword] + (payload.related_keywords or [])
    tags = [t.strip().replace(" ","-") for t in tags if t.strip()]

    template = env.get_template("post.html.j2")
    html = template.render(
        title=payload.title or f"{payload.main_keyword} - {payload.place_name}",
        summary=summary,
        blocks=blocks,
        images=[],
        tags=tags[:10],
    )

    feedback = make_feedback(payload, blocks)
    return JSONResponse({"title": payload.title or payload.place_name,
                         "summary": summary, "tags": tags[:10], "html": html,
                         "feedback": feedback})

@app.post("/generate/html", response_class=HTMLResponse)
async def generate_html(payload: ReviewInput):
    data = await generate(payload)
    return HTMLResponse(content=data.body.decode("utf-8"))

@app.post("/download/html", response_class=HTMLResponse)
async def download_html(payload: ReviewInput):
    data = await generate(payload)
    html = data.body.decode("utf-8")
    buf = io.BytesIO(html.encode("utf-8"))
    headers = {"Content-Disposition": "attachment; filename=post.html"}
    return StreamingResponse(buf, media_type="text/html; charset=utf-8", headers=headers)

# -------------------- 한국어 UI --------------------
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
<!doctype html><meta charset="utf-8">
<title>단일 장소 리뷰 생성기</title>
<style>
:root{--bg:#fafafa;--card:#fff;--ink:#1f2937;--line:#e5e7eb;--pri:#2563eb}
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Apple SD Gothic Neo,Noto Sans KR,sans-serif;background:var(--bg);color:var(--ink);margin:0}
.wrap{max-width:980px;margin:40px auto;padding:0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
h1{font-size:24px;margin:0 0 16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.row{display:flex;gap:8px;align-items:center;margin:8px 0}
label{font-weight:600;font-size:14px;min-width:120px}
input,select,textarea{width:100%;padding:10px 12px;border:1px solid var(--line);border-radius:10px;font-size:14px;background:#fff}
textarea{min-height:68px}
small{color:#6b7280}
.btn{background:var(--pri);color:#fff;border:none;border-radius:10px;padding:10px 14px;font-weight:600;cursor:pointer}
.btn.sub{background:#111}
.btn.ghost{background:#fff;color:#111;border:1px solid var(--line)}
.toolbar{display:flex;gap:8px;flex-wrap:wrap}
iframe{width:100%;height:560px;border:1px solid var(--line);border-radius:12px;background:#fff}
.pad{padding:16px}
.tips{padding:12px 16px;border-top:1px solid var(--line);background:#f8fafc;color:#0f172a;border-radius:0 0 14px 14px}
.tips li{margin:6px 0}
.badge{display:inline-block;background:#eef2ff;color:#3730a3;border-radius:12px;padding:2px 8px;font-weight:700;margin-right:6px}
</style>

<div class="wrap">
  <h1>단일 장소 리뷰 생성기</h1>
  <div class="card">
    <div class="pad">
      <div class="grid">
        <div>
          <div class="row"><label>장소명</label><input id="place_name" value="성심당"></div>
          <div class="row"><label>카테고리</label>
            <select id="category"><option>식당</option><option selected>카페</option><option>관광지</option><option>기타</option></select>
          </div>
          <div class="row"><label>메인 키워드</label><input id="main_keyword" value="대전 맛집"></div>
          <div class="row"><label>제목</label><input id="title" placeholder="미입력시 자동 생성"></div>
          <div class="row"><label>톤</label>
            <select id="tone"><option selected>후기체</option><option>정보성</option><option>보도자료형</option><option>유머러스</option></select>
          </div>
        </div>
        <div>
          <div class="row"><label>길이</label>
            <select id="length"><option>short</option><option selected>medium</option><option>long</option></select>
          </div>
          <div class="row"><label>주소</label><input id="address" placeholder="주소/위치"></div>
          <div class="row"><label>방문일</label><input id="visit_date" placeholder="YYYY-MM-DD"></div>
          <div class="row"><label>태그</label><input id="tags" placeholder="예: 대전맛집, 성심당, 빵집" value="대전맛집, 성심당, 빵집"></div>
        </div>
      </div>

      <div class="row"><label>영업시간</label>
        <textarea id="hours" placeholder="여러 줄 가능 예)&#10;평일 08:00~22:00&#10;주말 08:00~22:00"></textarea>
      </div>

      <div class="row"><label>메뉴 목록</label>
        <textarea id="menus" placeholder="한 줄에 하나: 메뉴 | 가격 | 설명(선택) 예)&#10;튀김소보로 | 1,800원 | 바삭+촉촉 대표 메뉴&#10;부추빵 | 3,000원"></textarea>
      </div>

      <div class="row"><label>장점</label><input id="pros" placeholder="쉼표로 구분 예: 종류 다양, 회전 빠름"></div>
      <div class="row"><label>아쉬운 점</label><input id="cons" placeholder="쉼표로 구분 예: 대기 길다"></div>

      <div class="row"><label>후기 메모</label>
        <textarea id="review_notes" placeholder="느낀 점을 간단히 메모(비워도 생성됩니다)"></textarea>
      </div>

      <div class="toolbar" style="margin-top:12px">
        <button class="btn" onclick="preview()">미리보기</button>
        <button class="btn ghost" onclick="copyHtml()">복사하기(클립보드)</button>
        <button class="btn sub" onclick="downloadHtml()">HTML 다운로드</button>
        <small>미리보기 후 복사/다운로드하세요.</small>
      </div>
    </div>

    <iframe id="preview" title="미리보기"></iframe>

    <div id="feedback" class="feedback"></div>

    <div class="tips">
      <span class="badge">팁</span>
      <ul>
        <li><b>붙여넣는 곳:</b> 네이버 블로그 글쓰기 → <u>HTML 편집</u> 탭에 붙여넣는 것이 가장 안정적입니다.</li>
        <li><b>키워드:</b> 제목/첫 문단/소제목(H2)에 메인 키워드를 1~2회 자연스럽게 포함.</li>
        <li><b>분량 모자라면:</b> 메뉴/후기 문장을 2~3개씩 늘리면 금방 채워집니다.</li>
      </ul>
    </div>
  </div>
</div>

<script>
function splitComma(s){return (s||'').split(',').map(x=>x.trim()).filter(Boolean)}
function splitLines(s){return (s||'').split('\\n').map(x=>x.trim()).filter(Boolean)}
function payload(){
  return {
    place_name: document.getElementById('place_name').value,
    category: document.getElementById('category').value,
    main_keyword: document.getElementById('main_keyword').value,
    title: document.getElementById('title').value || null,
    tone: document.getElementById('tone').value,
    length: document.getElementById('length').value,
    tags: splitComma(document.getElementById('tags').value),
    related_keywords: [],
    address: document.getElementById('address').value,
    hours: document.getElementById('hours').value,
    visit_date: document.getElementById('visit_date').value,
    menus: splitLines(document.getElementById('menus').value),
    pros: splitComma(document.getElementById('pros').value),
    cons: splitComma(document.getElementById('cons').value),
    review_notes: document.getElementById('review_notes').value
  };
}
function renderFeedback(fb){
  const el=document.getElementById('feedback');
  if(!fb){el.innerHTML='';return;}
  el.innerHTML = `
    <h3>자동 피드백</h3>
    <ul>
      <li>분량: 약 <b>${fb.chars}</b>자 (목표 ${fb.target_min}자 이상)</li>
      <li>키워드: 제목 포함 ${fb.keyword.title_has?'O':'X'}, 첫 문단 등장 ${fb.keyword.intro_count}회</li>
    </ul>
    <h3>개선 제안</h3>
    <ul>${(fb.tips||[]).map(t=>`<li>${t}</li>`).join('')}</ul>
  `;
}
async function preview(){
  const res = await fetch('/generate', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload())});
  const data = await res.json();
  document.getElementById('preview').srcdoc = data.html;
  window._lastHtml = data.html;
  renderFeedback(data.feedback);
}
async function copyHtml(){
  if(!window._lastHtml) await preview();
  try{await navigator.clipboard.writeText(window._lastHtml||""); alert('복사 완료! 네이버 "HTML 편집" 탭에 붙여넣으세요.');}
  catch(e){
    const ta=document.createElement('textarea'); ta.value=window._lastHtml||""; document.body.appendChild(ta);
    ta.select(); document.execCommand('copy'); document.body.removeChild(ta);
    alert('복사 완료! 네이버 "HTML 편집" 탭에 붙여넣으세요.');
  }
}
async function downloadHtml(){
  if(!window._lastHtml) await preview();
  const blob = new Blob([window._lastHtml||""], {type:'text/html;charset=utf-8'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='post.html'; a.click();
}
</script>
"""

# -------------------- Swagger 한글화 (선택) --------------------
TRANSLATE_SNIPPET = r"""
<script>
const map={"Try it out":"입력하기","Execute":"실행","Clear":"초기화","Cancel":"취소","Download":"다운로드",
"Server response":"서버 응답","Request body":"요청 본문","Parameters":"요청 매개변수","Responses":"응답",
"Example Value":"예시","Schema":"스키마","Response headers":"응답 헤더","Request URL":"요청 URL",
"Curl":"curl 명령","Media type":"미디어 타입","No links":"링크 없음","Successful Response":"성공 응답",
"Error: Internal Server Error":"오류: 서버 내부 오류"};
function tr(){document.querySelectorAll('*').forEach(el=>{const t=(el.innerText||'').trim(); if(map[t]&&el.childNodes.length===1) el.innerText=map[t]; if(el.title&&map[el.title]) el.title=map[el.title];});}
new MutationObserver(tr).observe(document.body,{childList:true,subtree:true}); window.addEventListener('load', tr);
</script>
"""
@app.get("/docs-kr", include_in_schema=False)
def docs_kr():
    resp = get_swagger_ui_html(openapi_url=app.openapi_url, title="API 문서 (한국어)")
    content = resp.body.decode("utf-8").replace("</body>", f"{TRANSLATE_SNIPPET}</body>")
    return HTMLResponse(content=content)

# -------------------- 검증 에러 한글화 --------------------
def _kr(msg: str) -> str:
    table = {"Field required":"필수 항목입니다.","field required":"필수 항목입니다."}
    for k,v in table.items():
        if k.lower() in msg.lower(): return v
    return msg

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    errors=[]
    for e in exc.errors():
        loc=[str(x) for x in e.get("loc",[]) if x!="body"]
        field=".".join(loc) if loc else "요청"
        msg=e.get("msg",""); errors.append({"필드":field,"오류":_kr(msg)})
    return JSONResponse(status_code=HTTP_422_UNPROCESSABLE_ENTITY,
                        content={"detail":"요청 형식이 올바르지 않습니다.","errors":errors})







