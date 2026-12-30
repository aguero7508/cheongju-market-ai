import email.utils
import html
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from google import genai
from google.genai import types

# ==========================================
# 1. 페이지 기본 설정 (모바일 최적화)
# ==========================================
st.set_page_config(
    page_title="나만의 주식·청주 개발 시황 AI",
    page_icon="📊",
    layout="wide",
)


def get_secret(key_name: str) -> str:
    """Streamlit Secrets 또는 환경변수에서 API 키를 불러옵니다."""
    try:
        if key_name in st.secrets:
            return st.secrets[key_name]
    except Exception:
        pass
    return os.getenv(key_name, "")


# ==========================================
# 2. 주식 + 청주 청약·도시개발 특화 프롬프트
# ==========================================
SYSTEM_INSTRUCTION = """당신은 국내외 주식·거시경제와 충북 청주시 부동산(청약·도시개발·정비사업·광역교통)을 통합 분석하는 수석 애널리스트입니다.
사용자가 제공하는 [당일 시세 지표], [주식·경제 뉴스], [청주 청약홈 공고], [청주 도시개발·지구개발 뉴스]만을 근거로 의사결정에 바로 활용할 수 있는 브리핑을 작성합니다.

[엄격한 작성 규칙]
1. 뻔한 중립적 표현 금지: "신중한 접근이 필요합니다", "지켜봐야 합니다", "혼조세가 예상됩니다" 같은 공허한 문장을 쓰지 마세요.
2. 사실 기반 분석(환각 금지): 입력된 데이터에 없는 단지명, 일정, 수치, 고시 내용을 지어내지 마세요. 데이터가 없으면 "제공된 데이터 내 신규 공고 없음"으로 명시하세요.
3. 청주 지역 집중: 전국 부동산 일반론을 길게 쓰지 말고, 오직 청주 지역 청약·도시개발·지구단위계획·재개발/재건축·교통/산단 호재 관점에서만 정리하세요.
4. 노이즈 필터링: 단순 홍보성 분양 기사나 중복 기사는 과감히 걸러내고, 실제 인허가·고시공고·사업승인·모집공고·교통망 확정 등 시장을 움직일 팩트 위주로 요약하세요.
5. 예측은 '조건부 시나리오'로: 방향을 단정 짓지 말고 "무엇이 확인되면 어떤 흐름이 강화된다"는 트리거(Trigger) 조건을 제시하세요.
6. 간결한 개조식: 모든 항목은 핵심 결론을 첫 문장에 두고 불릿으로 짧게 정리하세요."""

USER_PROMPT_TEMPLATE = """기준일: {date}
관심 주식 종목/섹터: {my_watchlist}
관심 부동산 타깃: 충북 청주시 (청약 일정 · 도시개발/지구개발 공고 · 정비사업)

아래 수집 데이터를 바탕으로 오늘의 [주식 + 청주 청약·도시개발 통합 브리핑]을 작성해줘.

=== [1] 주요 지수 및 거시 지표 (yfinance) ===
{market_indices}

=== [2] 최근 주식·거시경제 뉴스 (구글 뉴스 RSS) ===
{stock_news}

=== [3] 청주 아파트 청약 공고 현황 (청약홈 API) ===
{cheongju_subscriptions}

=== [4] 청주 도시개발·지구개발·분양 공고 뉴스 (구글 뉴스 RSS) ===
{cheongju_dev_news}

--------------------------------------------------
아래 5개 섹션 형식을 정확히 지켜 출력해줘.

## 1. 오늘의 시장 한 줄 진단 (Market Regime)
- 현재 시장 국면 태그: [위험선호 / 위험회피 / 관망·눈치보기 / 금리·환율 발작] 중 택1
- 핵심 요약: 오늘 증시와 청주 분양·개발 심리를 관통하는 가장 중요한 매크로 변수(금리·환율·정책)를 2문장 이내로 설명.

## 2. 주식 시황: 핵심 시그널 vs 노이즈
- **핵심 호재 (상승 동력):** 최대 2개 (관련 뉴스 근거 명시)
- **핵심 악재 (하방 압력):** 최대 2개 (관련 뉴스 근거 명시)
- **오늘 걸러도 되는 노이즈:** 소음성 뉴스가 있다면 1줄로 제외 이유 명시
- **내 관심 종목({my_watchlist}) 영향도:** 직접적 연관 이슈가 있으면 [긍정/중립/부정] 및 이유 기재

## 3. 청주 청약 & 도시개발·지구개발 브리핑
- **청주 청약 일정 핵심:** 청약홈 공고 기준 현재 접수 중이거나 예정·최근 공고된 청주 단지의 일정·세대수·주목 포인트 정리 (공고 없으면 최근 공고 부재 명시)
- **도시개발·지구개발·고시 동향:** 뉴스에서 포착된 청주 내 개발지구(테크노폴리스, 오송, 오창, 재개발·재건축, 도시개발구역, CTX·광역교통 등)의 인허가·착공·분양 진척 사항을 사업/지역별로 요약
- **거시경제 연결고리:** 오늘의 금리·대출 규제·증시 분위기가 청주 청약 경쟁률과 미분양/개발 사업 속도에 줄 단기 영향

## 4. 향후 시나리오 및 트리거 (향후 1~4주 관점)
| 구분 | 발생 조건 (Trigger) | 예상 흐름 (주식 & 청주 청약·개발) | 대응 전략 아이디어 |
| :--- | :--- | :--- | :--- |
| **강세 시나리오 (Bull)** | (구체적 지표·호재 조건) | (증시 및 청주 분양·개발 반응) | (관찰할 행동) |
| **기본 시나리오 (Base)** | (현재 추세 유지 시) | (증시 및 청주 분양·개발 반응) | (관찰할 행동) |
| **약세 시나리오 (Bear)** | (구체적 리스크 현실화 시) | (증시 및 청주 분양·개발 반응) | (관찰할 행동) |

## 5. 오늘 체크리스트 (Top 3)
- 오늘 하루 추가로 확인해야 할 증시 지표, 청약 마감/발표 일정, 또는 청주시청·토지이음 고시 확인 사항 3가지만 번호로 제시."""


# ==========================================
# 3. 데이터 수집 함수들 (무료 공개 데이터 + 공식 API)
# ==========================================
def clean_html(raw_text: str) -> str:
    text = html.unescape(raw_text or "")
    return re.sub(r"<[^>]+>", "", text).strip()


@st.cache_data(ttl=1800)
def fetch_market_indices():
    """주요 국내외 지수, 환율, 미국 국채금리 수집 (30분 캐시)"""
    tickers = {
        "코스피": "^KS11",
        "코스닥": "^KQ11",
        "나스닥": "^IXIC",
        "S&P 500": "^GSPC",
        "원/달러 환율": "KRW=X",
        "미 국채 10년물": "^TNX",
    }
    results = []
    lines = []

    for name, symbol in tickers.items():
        try:
            hist = yf.Ticker(symbol).history(period="5d")
            if hist is not None and len(hist) >= 2:
                curr = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2])
                pct = ((curr - prev) / prev) * 100
                results.append({"name": name, "price": curr, "pct": pct})
                lines.append(f"- {name}: {curr:,.2f} (전일 대비 {pct:+.2f}%)")
        except Exception:
            lines.append(f"- {name}: 데이터 조회 실패")

    return results, "\n".join(lines) if lines else "지수 데이터 조회 실패"


def fetch_google_news_rss(queries: list[str], per_query: int = 7, days: int = 7):
    """API 키 없이 구글 뉴스 RSS로 최신 뉴스를 수집하고 최신순 정렬·중복 제거"""
    headers = {"User-Agent": "Mozilla/5.0"}
    seen_prefixes = set()
    cleaned_items = []
    lines = []

    for q in queries:
        q = q.strip()
        if not q:
            continue

        encoded_q = urllib.parse.quote(f"{q} when:{days}d")
        url = f"https://news.google.com/rss/search?q={encoded_q}&hl=ko&gl=KR&ceid=KR:ko"

        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            raw_items = root.findall(".//item")

            parsed = []
            for item in raw_items:
                title = clean_html(item.findtext("title", ""))
                link = (item.findtext("link") or "").strip()
                pub_raw = (item.findtext("pubDate") or "").strip()
                source = clean_html(item.findtext("source", ""))

                try:
                    dt = email.utils.parsedate_to_datetime(pub_raw)
                    ts = dt.timestamp()
                    date_str = dt.strftime("%m/%d")
                except Exception:
                    ts = 0.0
                    date_str = ""

                parsed.append(
                    {
                        "ts": ts,
                        "날짜": date_str,
                        "키워드": q,
                        "제목": title,
                        "언론사": source,
                        "링크": link,
                    }
                )

            # 구글 뉴스 RSS는 중요도순으로 섞여 오므로 최신 날짜순으로 정렬
            parsed.sort(key=lambda x: x["ts"], reverse=True)

            count_added = 0
            for item in parsed:
                prefix = item["제목"][:16]
                if item["제목"] and prefix not in seen_prefixes:
                    seen_prefixes.add(prefix)
                    cleaned_items.append(item)
                    date_tag = f"({item['날짜']}) " if item["날짜"] else ""
                    lines.append(f"- [{q}] {date_tag}{item['제목']}")
                    count_added += 1

                if count_added >= per_query:
                    break

        except Exception as e:
            lines.append(f"- [{q}] 구글 뉴스 조회 오류: {e}")

    return cleaned_items, "\n".join(lines) if lines else "수집된 최신 뉴스 없음"


def fetch_cheongju_subscriptions(lookback_days: int = 180):
    """한국부동산원 청약홈 API에서 최근 충북 아파트 분양 공고를 가져와 '청주'만 필터링"""
    raw_key = get_secret("PUBLIC_DATA_API_KEY")
    if not raw_key:
        return pd.DataFrame(), "공공데이터포털 API 키가 설정되지 않았습니다."

    service_key = urllib.parse.unquote(raw_key.strip())
    start_date = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    url = "https://api.odcloud.kr/api/ApplyhomeInfoDetailSvc/v1/getAPTLttotPblancDetail"
    params = {
        "serviceKey": service_key,
        "page": 1,
        "perPage": 100,
        "cond[SUBSCRPT_AREA_CODE_NM::EQ]": "충북",
        "cond[RCRIT_PBLANC_DE::GTE]": start_date,
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json().get("data", [])

        rows = []
        for item in data:
            address = str(item.get("HSSPLY_ADRES", "") or "")
            house_nm = str(item.get("HOUSE_NM", "") or "")

            if "청주" not in address and "청주" not in house_nm:
                continue

            rows.append(
                {
                    "모집공고일": item.get("RCRIT_PBLANC_DE", ""),
                    "단지명": house_nm,
                    "공급위치": address,
                    "총세대수": item.get("TOT_SUPLY_HSHLDCO", ""),
                    "청약접수시작": item.get("RCEPT_BGNDE", ""),
                    "청약접수종료": item.get("RCEPT_ENDDE", ""),
                    "당첨자발표": item.get("PRZWNER_PRESNATN_DE", ""),
                    "공고링크": item.get("PBLANC_URL", ""),
                }
            )

        if not rows:
            return (
                pd.DataFrame(),
                f"최근 {lookback_days}일 이내 청약홈에 등록된 청주 지역 아파트 신규 분양 공고가 없습니다.",
            )

        df = pd.DataFrame(rows).sort_values("모집공고일", ascending=False)
        lines = []
        for _, r in df.head(15).iterrows():
            lines.append(
                f"- {r['단지명']} ({r['공급위치']}) | 세대수: {r['총세대수']}세대 | "
                f"모집공고: {r['모집공고일']} | 접수: {r['청약접수시작']}~{r['청약접수종료']} | "
                f"발표: {r['당첨자발표']}"
            )
        return df, "\n".join(lines)

    except Exception as e:
        return (
            pd.DataFrame(),
            f"청약홈 API 조회 오류 (활용신청 승인 반영 대기 중일 수 있음): {e}",
        )


def generate_ai_briefing(user_prompt: str) -> str:
    """Gemini API로 주식 + 청주 청약·도시개발 통합 브리핑 생성"""
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        return "⚠️ `GEMINI_API_KEY`가 Streamlit Secrets에 등록되지 않았습니다."

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
            max_output_tokens=3000,
        ),
    )
    return response.text


# ==========================================
# 4. 앱 화면 구성 (UI)
# ==========================================
st.title("📊 나만의 주식 · 청주 개발 시황 AI")
st.caption(
    f"기준 시각: {datetime.now().strftime('%Y-%m-%d %H:%M')} | 주식 시황 + 청주 청약 공고 + 청주 도시개발 동향"
)

# 모바일에서 편하게 여닫는 설정 패널
with st.expander("⚙️ 관심 주식 & 청주 개발 키워드 설정", expanded=False):
    my_watchlist = st.text_input(
        "관심 주식 종목 / 섹터",
        value="삼성전자, SK하이닉스, 엔비디아, 미국 빅테크",
    )
    stock_keywords_str = st.text_input(
        "주식·거시경제 뉴스 키워드 (쉼표로 구분)",
        value="증시 금리 환율, 반도체 AI 증시",
    )
    cheongju_keywords_str = st.text_input(
        "청주 도시개발·청약 뉴스 키워드 (쉼표로 구분)",
        value="청주 도시개발 지구개발 고시, 청주 청약 분양 재개발 재건축, 청주 테크노폴리스 오송 오창 개발",
    )
    lookback_days = st.slider("청주 청약홈 공고 조회 기간 (최근 일수)", 30, 365, 180, step=30)

# 1) 상단 주요 지수 카드
st.subheader("📈 주요 시장 지표")
indices_data, indices_text = fetch_market_indices()
if indices_data:
    cols = st.columns(3)
    for idx, item in enumerate(indices_data):
        with cols[idx % 3]:
            st.metric(
                label=item["name"],
                value=f"{item['price']:,.2f}",
                delta=f"{item['pct']:+.2f}%",
            )
else:
    st.warning("지수 데이터를 불러오지 못했습니다.")

st.divider()

# 2) AI 브리핑 생성 버튼
if st.button("🚀 오늘의 주식·청주 시황 브리핑 생성하기", type="primary", use_container_width=True):
    with st.spinner("증시 뉴스, 청주 청약홈 공고, 청주 도시개발 기사를 모아 분석 중입니다..."):
        stock_queries = [k.strip() for k in stock_keywords_str.split(",") if k.strip()]
        cj_queries = [k.strip() for k in cheongju_keywords_str.split(",") if k.strip()]

        # 주식 뉴스는 최근 3일, 지역 개발 뉴스는 공백을 막기 위해 최근 14일 기준 수집
        stock_news_list, stock_news_text = fetch_google_news_rss(stock_queries, per_query=7, days=3)
        cj_dev_list, cj_dev_text = fetch_google_news_rss(cj_queries, per_query=6, days=14)
        cj_sub_df, cj_sub_text = fetch_cheongju_subscriptions(lookback_days=lookback_days)

        final_prompt = USER_PROMPT_TEMPLATE.format(
            date=datetime.now().strftime("%Y년 %m월 %d일"),
            my_watchlist=my_watchlist,
            market_indices=indices_text,
            stock_news=stock_news_text,
            cheongju_subscriptions=cj_sub_text,
            cheongju_dev_news=cj_dev_text,
        )

        try:
            briefing = generate_ai_briefing(final_prompt)
            st.session_state["briefing"] = briefing
            st.session_state["stock_news"] = stock_news_list
            st.session_state["cj_dev_news"] = cj_dev_list
            st.session_state["cj_sub_df"] = cj_sub_df
            st.session_state["cj_sub_text"] = cj_sub_text
        except Exception as e:
            st.error(f"AI 분석 중 오류가 발생했습니다: {e}")

# 3) 분석 결과 및 상세 탭 출력
if "briefing" in st.session_state:
    st.markdown(st.session_state["briefing"])
    st.divider()

    tab1, tab2, tab3 = st.tabs(
        ["🏠 청주 청약 일정표", "🏗️ 청주 도시개발·분양 뉴스", "📰 주식·경제 뉴스"]
    )

    with tab1:
        cj_sub_df = st.session_state.get("cj_sub_df", pd.DataFrame())
        if not cj_sub_df.empty:
            st.dataframe(
                cj_sub_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "공고링크": st.column_config.LinkColumn("청약홈 공고", display_text="상세보기")
                },
            )
        else:
            st.info(st.session_state.get("cj_sub_text", "표시할 청주 청약 공고가 없습니다."))

    with tab2:
        for n in st.session_state.get("cj_dev_news", []):
            date_label = f"({n['날짜']}) " if n.get("날짜") else ""
            st.markdown(f"- **[{n['키워드']}]** {date_label}[{n['제목']}]({n['링크']})")

    with tab3:
        for n in st.session_state.get("stock_news", []):
            date_label = f"({n['날짜']}) " if n.get("날짜") else ""
            st.markdown(f"- {date_label}[{n['제목']}]({n['링크']})")

# 4) 청주 공식 도시개발 고시·청약 바로가기 (항상 하단 고정)
st.divider()
st.subheader("🔗 청주 공식 고시·개발도면 바로 확인")
b1, b2, b3 = st.columns(3)
with b1:
    st.link_button("🏛️ 청주시청 (고시공고·공동주택)", "https://www.cheongju.go.kr", use_container_width=True)
with b2:
    st.link_button("🗺️ 토지이음 (도시개발·지구단위 고시)", "https://www.eum.go.kr", use_container_width=True)
with b3:
    st.link_button("🏢 청약홈 공식 사이트", "https://www.applyhome.co.kr", use_container_width=True)
