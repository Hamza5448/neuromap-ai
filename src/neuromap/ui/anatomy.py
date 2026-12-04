"""Searchable anatomy glossary with explicit non-localization safeguards."""

from __future__ import annotations

import streamlit as st

from .catalog import CATEGORIES, search_structures

LABEL_MODES = ("Full Labels", "Pin Markers", "Study / Practice")


def render_structure_inspector(title: str = "Structure index") -> dict | None:
    st.markdown(f'<div class="nm-panel-title">{title}</div>', unsafe_allow_html=True)
    st.caption(
        "Textbook terms only. No spatial atlas is registered to this scan, so "
        "these entries are not pins or segmentations on the images."
    )
    mode = st.segmented_control(
        "Label mode",
        LABEL_MODES,
        key="nm_label_mode",
        label_visibility="collapsed",
    )
    mode = mode or LABEL_MODES[0]
    search = st.text_input(
        "Search structures",
        placeholder="Search anatomy terms",
        key="nm_structure_search",
    )
    selected_categories = st.multiselect(
        "Categories",
        CATEGORIES,
        default=list(CATEGORIES),
        key="nm_structure_categories",
        placeholder="Filter categories",
    )
    matches = search_structures(search, tuple(selected_categories))
    if not matches:
        st.info("No anatomy terms match these filters.")
        return None

    items_by_id = {item["id"]: item for item in matches}
    options = tuple(items_by_id)

    def format_label(structure_id: str) -> str:
        item = items_by_id[structure_id]
        if mode == "Full Labels":
            return item["name"]
        if mode == "Pin Markers":
            return f"Pin {item['pin']:02d}"
        return f"Structure {item['pin']:02d}"

    current_id = st.session_state.get("nm_selected_structure")
    current_selection = st.session_state.get("nm_structure_selection")
    if current_selection not in items_by_id:
        current_selection = current_id if current_id in items_by_id else options[0]
        st.session_state["nm_structure_selection"] = current_selection
    previous_id = st.session_state.get("nm_selected_structure")
    selected_label = st.selectbox(
        "Select a structure",
        options,
        index=options.index(current_selection),
        format_func=format_label,
        key="nm_structure_selection",
    )
    selected = items_by_id[selected_label]
    st.session_state["nm_selected_structure"] = selected["id"]
    if previous_id != selected["id"]:
        st.session_state["nm_revealed_structure"] = False

    if st.session_state.get("nm_last_label_mode") != mode:
        st.session_state["nm_revealed_structure"] = False
        st.session_state["nm_last_label_mode"] = mode
    if mode == "Full Labels":
        st.session_state["nm_revealed_structure"] = True
    elif st.button(
        "Reveal answer",
        key="nm_reveal_anatomy_answer",
        type="secondary",
    ):
        st.session_state["nm_revealed_structure"] = True

    revealed = bool(st.session_state.get("nm_revealed_structure"))
    if mode == "Full Labels" or revealed:
        st.markdown(f"**{selected['name']}**")
        st.caption(f"Parent region · {selected['parent']}")
        st.write(selected["note"])
        st.caption(f"Category · {selected['category']}")
    else:
        st.info(
            "Answer hidden. Reveal it to review the name, parent region, and note."
        )
    return selected


def render_structure_list() -> None:
    st.markdown(
        '<div class="nm-panel-title">Anatomy study index</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "This educational glossary is not an MRI atlas and does not localize "
        "structures in a scan."
    )
    search = st.text_input(
        "Search anatomy terms",
        placeholder="e.g. ventricle, lobe, tract",
        key="nm_study_search",
    )
    categories = st.multiselect(
        "Filter categories",
        CATEGORIES,
        default=list(CATEGORIES),
        key="nm_study_categories",
    )
    matches = search_structures(search, tuple(categories))
    mode = st.segmented_control(
        "Study mode",
        LABEL_MODES,
        key="nm_label_mode",
    )
    mode = mode or LABEL_MODES[0]
    if not matches:
        st.info("No anatomy terms match these filters.")
        return

    items_by_id = {item["id"]: item for item in matches}
    options = tuple(items_by_id)
    if st.session_state.get("nm_study_selection") not in items_by_id:
        st.session_state["nm_study_selection"] = options[0]
    previous_id = st.session_state.get("nm_study_selection")

    def format_label(structure_id: str) -> str:
        item = items_by_id[structure_id]
        if mode == "Full Labels":
            return item["name"]
        if mode == "Pin Markers":
            return f"Pin {item['pin']:02d}"
        return f"Structure {item['pin']:02d}"

    selected_label = st.selectbox(
        "Choose a term",
        options,
        format_func=format_label,
        key="nm_study_selection",
    )
    selected = items_by_id[selected_label]
    if previous_id != selected_label:
        st.session_state["nm_revealed_structure"] = False
    if st.session_state.get("nm_last_label_mode") != mode:
        st.session_state["nm_revealed_structure"] = False
        st.session_state["nm_last_label_mode"] = mode
    if mode == "Full Labels":
        st.session_state["nm_revealed_structure"] = True
    elif st.button("Reveal answer", key="nm_study_reveal"):
        st.session_state["nm_revealed_structure"] = True

    if st.session_state.get("nm_revealed_structure"):
        st.subheader(selected["name"])
        st.caption(f"Parent region · {selected['parent']}")
        st.write(selected["note"])
        st.caption(f"Category · {selected['category']}")
    else:
        st.info("Recall the term, then reveal the answer.")

    with st.expander("Available structure index"):
        for item in matches:
            if mode == "Study / Practice":
                st.write(f"Structure {item['pin']:02d}")
            elif mode == "Pin Markers":
                st.write(f"Pin {item['pin']:02d}")
            else:
                st.write(item["name"])
