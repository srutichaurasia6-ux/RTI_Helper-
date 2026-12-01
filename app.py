"""Web interface for the RTI Act, 2005 Student Helper. Run with: streamlit run app.py"""
from datetime import date

import streamlit as st

import evaluate
import rag
import rti_tools

st.set_page_config(page_title="RTI Helper (Act 2005)", page_icon="📜", layout="wide")


@st.cache_resource(show_spinner="Reading documents and preparing search index...")
def load_index(offline, retry_token):
    """Cache the index; changing retry_token lets the user recover from transient API errors."""
    client = None if offline else rag.get_client()
    return rag.Index(client=client)


st.session_state.setdefault("history", [])
st.session_state.setdefault("retry_token", 0)
st.session_state.setdefault("counter", 0)
st.session_state.setdefault("pending_question", None)

# ---- Sidebar Navigation & Settings ----
st.sidebar.title("📜 RTI Helper")
page = st.sidebar.radio(
    "Navigate",
    [
        "Ask RTI Chatbot",
        "Draft RTI / Appeal Letter",
        "Filing Guide & Deadlines",
        "System & Evaluation",
    ],
)

st.sidebar.divider()
offline = st.sidebar.toggle("Offline mode (search only, 0 API calls)", value=False)
style_choice = st.sidebar.selectbox(
    "Answer style",
    options=[
        ("simple", "Simple English (Student Friendly)"),
        ("legal", "Legal & Exact"),
        ("hindi", "Hindi (हिन्दी)"),
    ],
    format_func=lambda item: item[1],
)
style_key = style_choice[0]

try:
    index = load_index(offline, st.session_state.retry_token)
except Exception as error:
    st.error(f"Could not load documents: {error}")
    st.stop()

st.sidebar.divider()
st.sidebar.write(f"**Indexed chunks:** {len(index.chunks)}")
st.sidebar.write("**Documents:**", ", ".join(sorted({c["file"] for c in index.chunks})))
st.sidebar.write(
    "**Search:**",
    "Keyword + Meaning (Hybrid)" if index.vectors is not None else "Keyword only (Local BM25)",
)

if index.warning:
    st.sidebar.warning(index.warning)
    if not offline and st.sidebar.button("Retry AI Connection", width="stretch"):
        st.session_state.retry_token += 1
        st.rerun()
elif not offline and index.client is None:
    st.sidebar.info("No Gemini API key detected. Running local keyword search only.")

col_clear, col_export = st.sidebar.columns(2)
if col_clear.button("Clear chat", width="stretch"):
    st.session_state.history = []
    st.session_state.pending_question = None
    st.rerun()

if st.session_state.history:
    transcript = "\n\n".join(
        f"Q: {item['q']}\nA ({item['mode']}): {item['a']}" for item in st.session_state.history
    )
    col_export.download_button(
        "Export",
        data=transcript,
        file_name="rti_chat_history.txt",
        mime="text/plain",
        width="stretch",
    )


def render_message(item, is_latest=False):
    """Render one Q&A turn with confidence badge, verified citations, and source highlights."""
    with st.chat_message("user"):
        st.write(item["q"])

    with st.chat_message("assistant"):
        if item.get("redacted_pii"):
            st.info(
                "Privacy guard masked personal details ("
                + ", ".join(item["redacted_pii"])
                + ") before processing your question."
            )
        if item.get("warning"):
            st.warning(item["warning"])

        st.markdown(item["a"])

        # Status & citation verification bar
        conf = item.get("confidence", "None")
        cites = item.get("citations", {})
        cite_note = ""
        if item["mode"] not in ("search-only", "no-match") and not rag.is_not_found_answer(item["a"]):
            if cites.get("invalid"):
                cite_note = f" | Warning: unverified source ref {cites['invalid']}"
            elif cites.get("has_citations"):
                cite_note = f" | Verified citations: {cites['valid']}"
            else:
                cite_note = " | Note: no inline [n] citations returned"
        st.caption(f"Mode: {item['mode']} | Retrieval confidence: {conf}{cite_note}")

        if item["hits"] and not rag.is_not_found_answer(item["a"]):
            with st.expander("Check the sources", expanded=item["mode"] == "search-only"):
                terms = item.get("matched_terms") or rag.tokenize(item["q"])
                for n, h in enumerate(item["hits"], start=1):
                    section = h.get("section", "General")
                    pages = h.get("pages", h["page"])
                    st.markdown(f"**[{n}] {h['file']} — {section} (PDF page {pages})**")
                    highlighted = rti_tools.highlight_keywords_html(h["text"], terms)
                    st.markdown(
                        f"<div style='background-color:#f8fafc;color:#0f172a;padding:10px 12px;"
                        f"border-left:3px solid #3b82f6;border-radius:4px;font-size:0.92rem;"
                        f"margin-bottom:8px;'>{highlighted}</div>",
                        unsafe_allow_html=True,
                    )

        if is_latest and item.get("followups"):
            st.caption("Suggested follow-up questions:")
            cols = st.columns(len(item["followups"]))
            for idx_btn, (col, prompt_text) in enumerate(zip(cols, item["followups"])):
                if col.button(prompt_text, key=f"fup-{item['id']}-{idx_btn}", width="stretch"):
                    st.session_state.pending_question = prompt_text
                    st.rerun()


# ==============================================================================
# PAGE 1: CHATBOT
# ==============================================================================
if page == "Ask RTI Chatbot":
    st.title("📜 RTI Act, 2005 Student Assistant")
    st.caption(
        "General educational information based on the RTI Act, 2005 (amended up to Nov 2025) & "
        "Central RTI Rules, 2012. Not legal advice. Avoid entering personal names or phone numbers."
    )

    if not st.session_state.history:
        st.markdown("**Try a quick question:**")
        samples = [
            "How many days does an officer have to reply?",
            "What is the RTI application fee and BPL rule?",
            "What can I do if I get no reply?",
            "What is the fine on an officer who delays information?",
        ]
        for col, sample in zip(st.columns(len(samples)), samples):
            if col.button(sample, width="stretch"):
                st.session_state.pending_question = sample
                st.rerun()

    for idx_msg, old in enumerate(st.session_state.history):
        render_message(old, is_latest=(idx_msg == len(st.session_state.history) - 1))

    typed_question = st.chat_input("Ask about RTI timelines, fees, exemptions, or appeals...", max_chars=600)
    question = typed_question or st.session_state.pending_question
    st.session_state.pending_question = None

    if question:
        with st.spinner("Searching RTI Act & Rules..."):
            res = rag.answer_with_details(
                index,
                question,
                history=st.session_state.history,
                style=style_key,
            )
        st.session_state.counter += 1
        item = {
            "id": st.session_state.counter,
            "q": question,
            "a": res["answer"],
            "hits": res["hits"],
            "mode": res["mode"],
            "confidence": res["confidence"],
            "citations": res["citations"],
            "followups": res["followups"],
            "redacted_pii": res["redacted_pii"],
            "warning": res["warning"],
            "matched_terms": res["matched_terms"],
        }
        st.session_state.history.append(item)
        st.rerun()


# ==============================================================================
# PAGE 2: DRAFT RTI / FIRST APPEAL LETTER
# ==============================================================================
elif page == "Draft RTI / Appeal Letter":
    st.title("📝 RTI Application & First Appeal Generator")
    st.info(
        "This tool runs 100% locally in your browser/app (nothing is sent to AI). "
        "You can keep placeholders or fill your own details before downloading."
    )

    tab_app, tab_appeal = st.tabs(["RTI Application (Section 6(1))", "First Appeal (Section 19(1))"])

    with tab_app:
        col1, col2 = st.columns(2)
        with col1:
            app_lang = st.radio("Letter language", ["English", "Hindi"], horizontal=True, key="app_lang")
            dept = st.text_input("Department / Public Authority", placeholder="e.g., Ministry of Education / Municipal Corporation")
            pio_addr = st.text_area("PIO Office Address", height=80, placeholder="Office address of the Public Information Officer")
            bpl = st.checkbox("I belong to Below Poverty Line (BPL) category (Fee Exempt - Rule 5)")
            pay_info = st.text_input(
                "Fee / Payment details",
                value="Rs. 10 via Indian Postal Order / Online RTI Portal (Central Rules 2012, Rule 3)",
                disabled=bpl,
            )
        with col2:
            name = st.text_input("Applicant Name", value="[YOUR FULL NAME]", key="app_name")
            addr = st.text_area("Applicant Address", value="[YOUR POSTAL ADDRESS]", height=80, key="app_addr")
            q_raw = st.text_area(
                "Information Sought (one point per line)",
                height=140,
                placeholder="1. Certified copy of...\n2. Status of application dated...",
            )

        questions_list = [line.lstrip("0123456789. )") for line in q_raw.splitlines() if line.strip()]
        draft_app = rti_tools.generate_rti_application(
            department=dept,
            pio_address=pio_addr,
            questions=questions_list,
            applicant_name=name,
            applicant_address=addr,
            bpl=bpl,
            payment_details=pay_info,
            language=app_lang,
        )
        st.subheader("Preview")
        st.code(draft_app, language="text")
        st.download_button(
            "Download RTI Application (.txt)",
            data=draft_app,
            file_name="rti_application_section6.txt",
            mime="text/plain",
        )

    with tab_appeal:
        c1, c2 = st.columns(2)
        with c1:
            ap_lang = st.radio("Appeal language", ["English", "Hindi"], horizontal=True, key="ap_lang")
            ap_dept = st.text_input("Department / Public Authority", key="ap_dept")
            faa_addr = st.text_area("First Appellate Authority (FAA) Address", height=80)
            rti_dt = st.date_input("Date of Original RTI Application", value=date.today())
            pio_ref = st.text_input("Concerned PIO Name / Office")
        with c2:
            ap_name = st.text_input("Applicant Name", value="[YOUR FULL NAME]", key="ap_name")
            ap_addr = st.text_area("Applicant Address", value="[YOUR POSTAL ADDRESS]", height=80, key="ap_addr")
            ground = st.selectbox(
                "Ground for Appeal",
                [
                    "No reply received within 30 days (Deemed refusal under s.7(2))",
                    "Incomplete, misleading, or false information supplied",
                    "Information wrongly refused under exemptions",
                    "Unreasonable additional fee demanded",
                ],
            )
            facts = st.text_area("Brief Facts", height=100, placeholder="Explain briefly what you asked and what happened.")

        draft_ap = rti_tools.generate_first_appeal(
            department=ap_dept,
            faa_address=faa_addr,
            rti_date=rti_dt,
            pio_name_or_office=pio_ref,
            ground=ground,
            brief_facts=facts,
            applicant_name=ap_name,
            applicant_address=ap_addr,
            language=ap_lang,
        )
        st.subheader("Preview")
        st.code(draft_ap, language="text")
        st.download_button(
            "Download First Appeal (.txt)",
            data=draft_ap,
            file_name="rti_first_appeal_section19.txt",
            mime="text/plain",
        )


# ==============================================================================
# PAGE 3: STEP-BY-STEP GUIDE & DEADLINE CALCULATOR
# ==============================================================================
elif page == "Filing Guide & Deadlines":
    st.title("🧭 Step-by-Step RTI Filing Guide & Deadline Calculator")

    st.subheader("1. Statutory Deadline Calculator")
    c_date, c_life, c_xfer = st.columns([2, 1, 1])
    filed_on = c_date.date_input("Date you filed / plan to file RTI", value=date.today())
    life_lib = c_life.checkbox("Life or liberty matter (48h)")
    transferred = c_xfer.checkbox("Transferred to another office (+5 days)")

    dl = rti_tools.calculate_rti_deadlines(filed_on, life_or_liberty=life_lib, transferred=transferred)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Wrong Dept Transfer (s.6(3))", dl["transfer_deadline"].strftime("%d %b %Y"))
    m2.metric("PIO Reply Due", dl["pio_deadline"].strftime("%d %b %Y"), dl["pio_label"])
    m3.metric("First Appeal Window Ends (s.19(1))", dl["first_appeal_end"].strftime("%d %b %Y"))
    m4.metric("Second Appeal Window Ends (s.19(3))", dl["second_appeal_end"].strftime("%d %b %Y"))

    st.divider()
    st.subheader("2. How to File an RTI (5 Simple Steps)")
    steps = [
        ("Step 1: Identify the Public Authority", "Check if the office is Central (`rtionline.gov.in`) or State-level. Ask specific questions for records, documents, or inspection (Section 2(f), 2(j))."),
        ("Step 2: Write Your Application (Section 6(1))", "Write in English, Hindi, or the local official language. Under Section 6(2), you do NOT have to give a reason for asking."),
        ("Step 3: Pay the Prescribed Fee (Central Rules 2012)", "Application fee is Rs. 10 (Rule 3). Copy fee is Rs. 2 per A4/A3 page (Rule 4). BPL applicants pay Rs. 0 with a valid BPL certificate (Rule 5). State fees may differ."),
        ("Step 4: Track the 30-Day Clock (Section 7)", "Normal reply: 30 days. Life or liberty: 48 hours. Wrong-office transfer: 5 days. If the PIO misses the deadline, information must be given FREE (Section 7(6))."),
        ("Step 5: Appeal if Denied or Delayed (Section 19)", "File First Appeal within 30 days to the First Appellate Authority (senior officer). If still unsatisfied, file Second Appeal within 90 days to CIC/SIC. Erring PIOs face Rs. 250/day penalty up to Rs. 25,000 (Section 20)."),
    ]
    for title, desc in steps:
        with st.expander(title, expanded=True):
            st.write(desc)


# ==============================================================================
# PAGE 4: SYSTEM & EVALUATION DASHBOARD
# ==============================================================================
elif page == "System & Evaluation":
    st.title("📊 System Health & Search Evaluation")
    c1, c2, c3 = st.columns(3)
    c1.metric("Indexed Chunks", len(index.chunks))
    c2.metric("Documents Loaded", len({c["file"] for c in index.chunks}))
    c3.metric("Vector Embeddings", len(index.vectors) if index.vectors is not None else 0)

    st.write("**Indexed Sections / Sources Preview:**")
    summary_rows = []
    for doc_name in sorted({c["file"] for c in index.chunks}):
        doc_chunks = [c for c in index.chunks if c["file"] == doc_name]
        summary_rows.append(
            {
                "Document": doc_name,
                "Chunks": len(doc_chunks),
                "Unique Sections": len({c.get("section", "General") for c in doc_chunks}),
            }
        )
    st.table(summary_rows)

    st.subheader("Offline Retrieval Benchmark (`eval_questions.csv`)")
    if st.button("Run Offline Benchmark Now"):
        report = evaluate.run_evaluation(offline=True)
        k1, k2, k3 = st.columns(3)
        k1.metric("Answerable Hit Rate", f"{report['pos_passed']}/{report['pos_total']}")
        k2.metric("Mean Reciprocal Rank (MRR)", f"{report['mrr']:.2f}")
        k3.metric("Off-Topic Refusal Rate", f"{report['neg_passed']}/{report['neg_total']}")
        st.dataframe(report["rows"], width="stretch")
