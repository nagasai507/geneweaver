
import streamlit as st
import pandas as pd
import tempfile
import os
import time

from src.genomics.fasta_parser import parse_fasta
from src.alignment.pam_aware import find_pam_aware_off_targets


st.set_page_config(
    page_title="GeneWeaver",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 GeneWeaver")
st.subheader("CRISPR Alignment and Off-Target Analysis")

st.write(
    "Analyze genomic sequences using PAM-aware CRISPR "
    "off-target detection and biological risk classification."
)

st.divider()

st.header("1. Upload FASTA File")

uploaded_file = st.file_uploader(
    "Upload your genomic FASTA file",
    type=["fasta", "fa", "fna"]
)

st.header("2. Guide RNA Configuration")

guide_sequence = st.text_input(
    "Enter 20-base guide sequence (5' to 3')",
    max_chars=20
).strip().upper()

max_mismatches = st.number_input(
    "Maximum mismatches",
    min_value=0,
    max_value=20,
    value=2,
    step=1
)

pam_pattern = st.text_input(
    "PAM pattern",
    value="NGG"
).strip().upper()

st.caption("Default PAM pattern: NGG")

if st.button("Run Off-Target Analysis", type="primary"):

    if uploaded_file is None:
        st.error("Please upload a FASTA file.")
    elif not guide_sequence:
        st.error("Please enter a guide sequence.")
    elif not pam_pattern:
        st.error("Please enter a PAM pattern.")
    else:
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".fasta",
                delete=False
            ) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            with st.spinner("Processing genomic sequences..."):

                sequences = parse_fasta(temp_path)

                start_time = time.perf_counter()

                results = find_pam_aware_off_targets(
                    sequences,
                    guide_sequence,
                    max_mismatches=int(max_mismatches),
                    pam_pattern=pam_pattern
                )

                elapsed_time = (
                    time.perf_counter() - start_time
                ) * 1000

            st.success("Analysis completed successfully!")

            st.header("3. Analysis Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric("Genes Analyzed", len(sequences))
            col2.metric("Potential Off-Targets", len(results))
            col3.metric("Execution Time", f"{elapsed_time:.2f} ms")

            st.header("4. Biological Risk Summary")

            if results:
                df = pd.DataFrame(results)

                risk_counts = (
                    df["risk"]
                    .value_counts()
                    .reindex(
                        ["HIGH", "MEDIUM", "LOW", "UNKNOWN"],
                        fill_value=0
                    )
                )

                risk_col1, risk_col2, risk_col3, risk_col4 = (
                    st.columns(4)
                )

                risk_col1.metric("HIGH", int(risk_counts["HIGH"]))
                risk_col2.metric("MEDIUM", int(risk_counts["MEDIUM"]))
                risk_col3.metric("LOW", int(risk_counts["LOW"]))
                risk_col4.metric("UNKNOWN", int(risk_counts["UNKNOWN"]))

                st.header("5. Off-Target Results")

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Results as CSV",
                    data=csv_data,
                    file_name="geneweaver_results.csv",
                    mime="text/csv"
                )

                st.header("6. Risk Distribution")

                st.bar_chart(risk_counts)

            else:
                st.info("No potential off-target sites found.")

            st.caption(
                "Risk labels are project-defined computational "
                "heuristics, not clinically validated predictions."
            )

        except (ValueError, OSError) as error:
            st.error(f"Analysis error: {error}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
