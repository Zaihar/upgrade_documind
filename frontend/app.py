
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# 2. Session State
# --------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# --------------------------------------------------
# 3. Source Display Function
# --------------------------------------------------

def display_sources(sources):

    with st.expander("View Sources"):

        for i, source in enumerate(sources, start=1):

            with st.container(border=True):

                st.markdown(f"**Source {i}**")

                metadata = source.get("metadata", {})

                filename = metadata.get("source")
                page = metadata.get("page")

                if filename:
                    st.caption(f"📄 {filename}")

                if page is not None:
                    st.caption(f"Page {page + 1}")

                content = source.get("content", "")

                st.write(content)


# --------------------------------------------------
# 4. Header
# --------------------------------------------------

st.title("📚 DocuMind AI")

st.caption(
    "Your Intelligent AI-Powered Document Assistant."
)

st.divider()


# --------------------------------------------------
# 5. Sidebar - PDF Upload
# --------------------------------------------------

with st.sidebar:

    st.header("Document Workspace")

    pdf = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if st.button(
        "Process Document",
        use_container_width=True
    ):

        if pdf is None:

            st.warning("Please upload a PDF first.")

        else:

            try:

                with st.spinner("Processing your document..."):

                    response = requests.post(
                        f"{API_URL}/upload_pdf",
                        files={
                            "pdf": (
                                pdf.name,
                                pdf.getvalue(),
                                "application/pdf"
                            )
                        },
                        timeout=300
                    )

                    response.raise_for_status()

                    data = response.json()

                    st.session_state.session_id = data["session_id"]

                    st.session_state.pdf_name = pdf.name

                    st.session_state.messages = []

                st.success("Document processed successfully!")

            except requests.RequestException as e:
                st.error(f"Upload failed: {e}")

                if e.response is not None:
                    st.write("Status Code:", e.response.status_code)
                    st.write("Backend Response:")

                    try:
                        st.code(e.response.json(), language="json")
                    except ValueError:
                        st.code(e.response.text)

    # Current document information

    if st.session_state.session_id:

        st.divider()

        st.subheader("Current Document")

        st.write(f"📄 {st.session_state.pdf_name}")

        st.success("Ready to chat")


# --------------------------------------------------
# 6. Main Chat Interface
# --------------------------------------------------

st.subheader("Chat with your document")


if not st.session_state.session_id:

    st.info("Upload and process a PDF to start chatting.")


else:

    # Display previous messages

    for message in st.session_state.messages:

        avatar = (
            "👤"
            if message["role"] == "user"
            else "📚"
        )

        with st.chat_message(
            message["role"],
            avatar=avatar
        ):

            st.markdown(message["content"])

            if message.get("sources"):

                display_sources(message["sources"])


    # --------------------------------------------------
    # 7. Chat Input
    # --------------------------------------------------

    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        # Save user question

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user", avatar="👤"):

            st.markdown(question)


        # --------------------------------------------------
        # 8. Send Question to FastAPI
        # --------------------------------------------------

        with st.chat_message("assistant", avatar="📚"):

            try:

                with st.spinner("Finding the answer..."):

                    response = requests.post(
                        f"{API_URL}/chat",
                        json={
                            "session_id": st.session_state.session_id,
                            "question": question
                        },
                        timeout=120
                    )

                    response.raise_for_status()

                    data = response.json()


                # Extract answer and sources

                answer = data["answer"]

                sources = data.get("sources", [])


                # Display answer

                st.markdown(answer)


                # Display source cards

                if sources:

                    display_sources(sources)


                # Save assistant response

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })


            except requests.RequestException as e:

                st.error(f"Something went wrong: {e}")
