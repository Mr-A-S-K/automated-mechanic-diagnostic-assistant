import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
PIPELINES_DIR = PROJECT_ROOT / "pipelines"

if str(PIPELINES_DIR) not in sys.path:
    sys.path.append(str(PIPELINES_DIR))


from pipelines.config import has_openai_api_key, save_openai_settings
from pipelines.diagnostic_chain import run_diagnostic_chain


st.set_page_config(
    page_title="Automated Mechanic Diagnostic Assistant",
    page_icon=":wrench:",
    layout="wide",
)


def rerun_app() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def show_api_key_setup() -> None:
    st.title("Automated Mechanic Diagnostic Assistant")
    st.subheader("Local OpenAI API key setup")
    st.write(
        "Enter your OpenAI API key to run the diagnostic assistant on this machine."
    )
    st.caption("Your key is saved locally in `.env` and is not committed to GitHub.")

    with st.form("openai_api_key_setup"):
        api_key = st.text_input(
            "OpenAI API key",
            type="password",
            placeholder="sk-...",
        )
        submitted = st.form_submit_button("Save key")

    if submitted:
        try:
            save_openai_settings(api_key)
        except ValueError as exc:
            st.error(str(exc))
            return

        st.success("OpenAI API key saved locally. Loading the diagnostic assistant...")
        rerun_app()


def show_diagnostic_ui() -> None:
    st.title("Automated Mechanic Diagnostic Assistant")

    st.write(
        "Describe your vehicle issue in plain English. "
        "You can include an OBD code if you have one, but it is optional."
    )

    with st.sidebar:
        st.header("Options")

        show_interpretation = st.checkbox(
            "Show query interpretation",
            value=False,
        )

        show_context = st.checkbox(
            "Show retrieved diagnostic context",
            value=False,
        )

        top_k_per_query = st.slider(
            "Results per search query",
            min_value=1,
            max_value=8,
            value=4,
        )

        max_results = st.slider(
            "Maximum context chunks",
            min_value=5,
            max_value=20,
            value=12,
        )

        st.markdown("---")
        st.caption(
            "This assistant uses generic OBD-II diagnostic information. "
            "It does not replace a professional inspection."
        )
        st.caption("Your key is saved locally in `.env` and is not committed to GitHub.")

    example_queries = [
        "my car shakes when idling and loses power",
        "I have P0171 and the car idles rough",
        "my check engine light is on and the car hesitates",
        "car has rough idle and smells like fuel",
        "P0300 engine misfire and loss of power",
    ]

    selected_example = st.selectbox(
        "Try an example:",
        [""] + example_queries,
    )

    user_query = st.text_area(
        "Vehicle issue",
        value=selected_example,
        placeholder="Example: My car shakes when idling and loses power",
        height=120,
    )

    run_button = st.button("Diagnose Issue", type="primary")

    if run_button:
        if not user_query.strip():
            st.warning("Please describe the vehicle issue first.")
            return

        with st.spinner(
            "Analyzing symptoms, retrieving OBD context, and generating answer..."
        ):
            try:
                result = run_diagnostic_chain(
                    user_query=user_query.strip(),
                    top_k_per_query=top_k_per_query,
                    max_results=max_results,
                    show_context=show_context,
                    show_interpretation=show_interpretation,
                )
            except Exception as exc:
                st.error("Something went wrong while running the diagnostic pipeline.")
                st.exception(exc)
                return

        st.subheader("Diagnostic Answer")
        st.markdown(result["answer"])

        interpretation = result.get("interpretation", {})
        retrieved_context = result.get("retrieved_context", [])

        if show_interpretation:
            st.subheader("Query Interpretation")
            st.json(interpretation)

        if show_context:
            st.subheader("Retrieved Diagnostic Context")

            for i, item in enumerate(retrieved_context, start=1):
                code = item.get("code", "Unknown")
                title = item.get("title", "Unknown title")
                section = item.get("section", "unknown")
                reason = item.get("retrieval_reason", "")
                source = item.get("source_url", "")
                score = item.get("score", 0.0)
                text = item.get("text", "")

                with st.expander(f"{i}. {code} | {title} | {section}"):
                    st.write(f"**Reason:** {reason}")
                    st.write(f"**Score:** {score:.4f}")
                    st.write(f"**Source:** {source}")
                    st.text(text[:2000])

        st.info(
            "This is a generic OBD-II based diagnostic suggestion, not a confirmed "
            "diagnosis. Use a scan tool and vehicle-specific service information "
            "before replacing parts."
        )


if has_openai_api_key():
    show_diagnostic_ui()
else:
    show_api_key_setup()
