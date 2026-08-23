import os

import requests
import streamlit as st


API_URL = os.getenv("RAG_API_URL", "http://localhost:8010")
st.set_page_config(page_title="RAG Knowledge Assistant", page_icon="R", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
    :root { --navy:#102a43; --blue:#1769aa; --cyan:#2aa7c9; --ink:#243b53; --muted:#627d98; --paper:#f4f7fa; --line:#d9e2ec; }
    .stApp { background:var(--paper); color:var(--ink); font-family:'IBM Plex Sans',sans-serif; }
    [data-testid='stSidebar'] { background:var(--navy); } [data-testid='stSidebar'] * { color:#d9e2ec; }
    h1,h2,h3 { color:var(--navy); letter-spacing:0; } h1 { font-size:2.8rem; }
    .brand { color:white; font-size:1.3rem; font-weight:700; margin:1rem 0 2.5rem; } .brand span { color:#63c5dc; }
    .eyebrow { color:var(--blue); font-size:.7rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
    .answer { background:white; border:1px solid var(--line); border-left:4px solid var(--blue); padding:1.2rem; border-radius:4px; line-height:1.65; }
    .citation { border-left:2px solid var(--cyan); padding:.35rem 0 .7rem .8rem; margin:.4rem 0; font-size:.85rem; color:var(--muted); }
    .mono { font-family:'IBM Plex Mono',monospace; font-size:.76rem; color:var(--muted); }
    div.stButton > button { border-radius:3px; font-weight:600; } div.stButton > button[kind='primary'] { background:var(--blue); border-color:var(--blue); }
    </style>
    """, unsafe_allow_html=True,
)


def api_request(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        st.error(f"API unavailable: {error}")
        return None


with st.sidebar:
    st.markdown("<div class='brand'>rag <span>knowledge assistant</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow' style='color:#8fb3ce'>Knowledge workspace</div>", unsafe_allow_html=True)
    st.caption("Grounded answers with traceable sources")
    st.divider()
    st.markdown("<div class='eyebrow' style='color:#8fb3ce'>Add knowledge</div>", unsafe_allow_html=True)
    upload = st.file_uploader("Upload document", type=["pdf", "txt", "md", "html"])
    if upload and st.button("Index document", type="primary", width="stretch"):
        result = api_request("POST", "/api/v1/documents/upload", files={"file": (upload.name, upload.getvalue(), upload.type)})
        if result:
            st.success(f"Indexed {result['chunks']} chunks")
    url = st.text_input("Web page URL", placeholder="https://example.com/guide")
    if st.button("Index webpage", width="stretch") and url:
        result = api_request("POST", "/api/v1/documents/url", json={"url": url})
        if result:
            st.success(f"Indexed {result['chunks']} chunks")

st.markdown("<div class='eyebrow'>Knowledge intelligence / grounded search</div>", unsafe_allow_html=True)
st.title("Ask your knowledge base.")
st.markdown("Search indexed documents and receive answers backed by source citations.")

question = st.text_area("Question", placeholder="What does the employee handbook say about annual leave?", height=100, label_visibility="collapsed")
ask_col, status_col = st.columns([1, 4])
with ask_col:
    ask = st.button("Ask assistant", type="primary", width="stretch")
with status_col:
    st.markdown(f"<span class='mono'>API: {API_URL} | Retrieval: TF-IDF + keyword-aware ranking</span>", unsafe_allow_html=True)

if ask:
    if len(question.strip()) < 3:
        st.warning("Enter a question with at least 3 characters.")
    else:
        result = api_request("POST", "/api/v1/ask", json={"question": question, "top_k": 5})
        if result:
            st.markdown("<div class='eyebrow'>Answer</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='answer'>{result['answer']}</div>", unsafe_allow_html=True)
            st.caption(f"Retrieval: {result['retrieval_mode']} | Generation: {result['generation_mode']}")
            st.markdown("<div class='eyebrow' style='margin-top:1.8rem'>Sources</div>", unsafe_allow_html=True)
            if result["citations"]:
                for citation in result["citations"]:
                    location = f"Page {citation['page']}" if citation["page"] else "Web source"
                    st.markdown(f"<div class='citation'><strong>{citation['document']}</strong> | {location} | relevance {citation['relevance']}<br>{citation['preview']}</div>", unsafe_allow_html=True)
            else:
                st.info("No supporting sources were found.")

st.markdown("<div class='eyebrow' style='margin-top:2.4rem'>Indexed library</div>", unsafe_allow_html=True)
documents = api_request("GET", "/api/v1/documents")
if documents:
    st.dataframe(documents, width="stretch", hide_index=True, column_config={"source_url": st.column_config.LinkColumn("Source")})
else:
    st.info("Upload a document or index a webpage to begin.")
