"""Educational anatomy glossary and recall-practice page."""

from __future__ import annotations

import streamlit as st

from .anatomy import render_structure_list


def main() -> None:
    st.markdown('<div class="nm-kicker">NeuroMap · Learning tools</div>', unsafe_allow_html=True)
    st.title("Study & recall mode")
    st.markdown(
        '<div class="nm-banner"><strong>Educational anatomy index.</strong> '
        'Terms are not spatially registered to uploaded images, and this page '
        'does not identify anatomy or disease on a scan.</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.2, 2.4], gap="large")
    with left:
        render_structure_list()
    with right:
        st.markdown("#### How to use this index")
        st.write(
            "Use Full Labels to review the study terms, Pin Markers to practice "
            "recalling a term by its index number, or Study / Practice to hide "
            "names until you reveal the answer."
        )
        st.info(
            "These are glossary entries only. The project does not include a "
            "registered brain atlas, vascular-territory map, tractography, or "
            "spatial labels for these structures."
        )
        st.markdown("#### Image series supported by the current workspace")
        st.write("The demo dataset contains T1, T1ce, T2, and FLAIR channels.")
        st.caption(
            "ADC and DICOM series are not currently supported. Uploads must be "
            "a 4D NIfTI with the documented four-channel order."
        )
