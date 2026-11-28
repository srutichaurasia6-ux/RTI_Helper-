"""Web interface. Run with:  streamlit run app.py"""
import streamlit as st

import rag

st.set_page_config(page_title="RTI Helper", page_icon="📜")


@st.cache_resource(show_spinner="Reading documents (first run takes longer)...")
def load_index(offline):
    return rag.Index(client=None if offline else rag.get_client())


st.title("📜 RTI Helper")
st.caption("Ask about the Right to Information Act. Student project: general information, "
           "not legal advice. Do not type names, phone numbers or other personal details.")

offline = st.sidebar.toggle("Offline mode (search only)", value=False)
try:
    index = load_index(offline)
except Exception as error:
    st.error(f"Could not load documents: {error}")
    st.stop()

st.sidebar.write(f"**Indexed pieces:** {len(index.chunks)}")
st.sidebar.write("**Documents:**", sorted({c["file"] for c in index.chunks}))
st.sidebar.write("**Search:**", "keyword + meaning" if index.vectors is not None else "keyword only")
if index.warning:
    st.sidebar.warning(index.warning)
if st.sidebar.button("Clear chat (next visitor)"):
    st.session_state.history = []

st.session_state.setdefault("history", [])

samples = ["How many days does an officer have to reply?",
           "Do I have to give a reason for asking?",
           "What can I do if I get no reply?"]
clicked = None
for column, sample in zip(st.columns(3), samples):
    if column.button(sample, use_container_width=True):
        clicked = sample


def show(item):
    with st.chat_message("user"):
        st.write(item["q"])
    with st.chat_message("assistant"):
        st.markdown(item["a"])
        st.caption(f"Answered by: {item['mode']}")
        if item["hits"] and item["a"] != rag.NOT_FOUND:
            with st.expander("Check the sources", expanded=item["mode"] == "search-only"):
                for n, h in enumerate(item["hits"], start=1):
                    st.markdown(f"**[{n}] {h['file']}, PDF page {h['page']}**")
                    st.text_area("passage", h["text"], height=120, disabled=True,
                                 label_visibility="collapsed", key=f"{item['id']}-{n}")


for old in st.session_state.history:
    show(old)

question = st.chat_input("Type your question", max_chars=300) or clicked
if question:
    with st.spinner("Searching the documents..."):
        text, hits, mode = rag.answer(index, question)
    st.session_state.counter = st.session_state.get("counter", 0) + 1
    item = {"id": st.session_state.counter, "q": question, "a": text, "hits": hits, "mode": mode}
    st.session_state.history.append(item)
    show(item)
