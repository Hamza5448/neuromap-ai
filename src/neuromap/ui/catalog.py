"""Educational anatomy index; entries intentionally have no scan coordinates."""

from __future__ import annotations

STRUCTURES = (
    {
        "id": "frontal_lobe",
        "name": "Frontal lobe",
        "category": "Cerebral Lobes",
        "parent": "Cerebrum",
        "note": "A broad cerebral region involved in several higher-order and voluntary functions.",
        "pin": 1,
    },
    {
        "id": "parietal_lobe",
        "name": "Parietal lobe",
        "category": "Cerebral Lobes",
        "parent": "Cerebrum",
        "note": "A broad region that helps integrate sensory information and spatial attention.",
        "pin": 2,
    },
    {
        "id": "temporal_lobe",
        "name": "Temporal lobe",
        "category": "Cerebral Lobes",
        "parent": "Cerebrum",
        "note": "A broad region involved in hearing, memory, and language-related processing.",
        "pin": 3,
    },
    {
        "id": "occipital_lobe",
        "name": "Occipital lobe",
        "category": "Cerebral Lobes",
        "parent": "Cerebrum",
        "note": "A broad posterior region involved in visual processing.",
        "pin": 4,
    },
    {
        "id": "central_sulcus",
        "name": "Central sulcus",
        "category": "Sulci & Gyri",
        "parent": "Cerebral cortex",
        "note": "A major cortical groove separating frontal and parietal regions.",
        "pin": 5,
    },
    {
        "id": "precentral_gyrus",
        "name": "Precentral gyrus",
        "category": "Sulci & Gyri",
        "parent": "Frontal lobe",
        "note": "A cortical region associated with voluntary motor control.",
        "pin": 6,
    },
    {
        "id": "lateral_ventricle",
        "name": "Lateral ventricle",
        "category": "Ventricles & Cisterns",
        "parent": "Ventricular system",
        "note": "One of the paired cerebrospinal-fluid spaces within the cerebral hemispheres.",
        "pin": 7,
    },
    {
        "id": "third_ventricle",
        "name": "Third ventricle",
        "category": "Ventricles & Cisterns",
        "parent": "Ventricular system",
        "note": "A midline cerebrospinal-fluid space between parts of the diencephalon.",
        "pin": 8,
    },
    {
        "id": "thalamus",
        "name": "Thalamus",
        "category": "Basal Nuclei",
        "parent": "Diencephalon",
        "note": "A paired deep-brain structure involved in relaying and regulating information.",
        "pin": 9,
    },
    {
        "id": "putamen",
        "name": "Putamen",
        "category": "Basal Nuclei",
        "parent": "Basal ganglia",
        "note": "A deep-gray-matter structure participating in motor and learning circuits.",
        "pin": 10,
    },
    {
        "id": "corpus_callosum",
        "name": "Corpus callosum",
        "category": "White Matter / Tractography",
        "parent": "Cerebral white matter",
        "note": "A large white-matter bundle connecting the two cerebral hemispheres.",
        "pin": 11,
    },
    {
        "id": "hippocampus",
        "name": "Hippocampus",
        "category": "White Matter / Tractography",
        "parent": "Medial temporal lobe",
        "note": "A paired structure important in memory formation and spatial navigation.",
        "pin": 12,
    },
    {
        "id": "cerebellum",
        "name": "Cerebellum",
        "category": "Cerebellum & Brainstem",
        "parent": "Hindbrain",
        "note": "A structure involved in coordinating movement, balance, and motor learning.",
        "pin": 13,
    },
    {
        "id": "brainstem",
        "name": "Brainstem",
        "category": "Cerebellum & Brainstem",
        "parent": "Hindbrain",
        "note": "A set of structures linking the brain with the spinal cord and supporting essential pathways.",
        "pin": 14,
    },
    {
        "id": "middle_cerebral_artery",
        "name": "Middle cerebral artery",
        "category": "Arteries & Venous Sinuses",
        "parent": "Cerebral arterial circulation",
        "note": "A major artery supplying portions of the cerebral hemispheres.",
        "pin": 15,
    },
    {
        "id": "superior_sagittal_sinus",
        "name": "Superior sagittal sinus",
        "category": "Arteries & Venous Sinuses",
        "parent": "Dural venous sinuses",
        "note": "A dural venous channel that drains blood from parts of the brain.",
        "pin": 16,
    },
)

CATEGORIES = tuple(dict.fromkeys(item["category"] for item in STRUCTURES))


def get_structure(structure_id: str) -> dict:
    for item in STRUCTURES:
        if item["id"] == structure_id:
            return item
    raise ValueError(f"Unknown anatomy term: {structure_id}")


def search_structures(query: str, categories: tuple[str, ...]) -> list[dict]:
    needle = query.strip().casefold()
    return [
        item
        for item in STRUCTURES
        if item["category"] in categories
        and (
            not needle
            or needle in item["name"].casefold()
            or needle in item["category"].casefold()
            or needle in item["parent"].casefold()
        )
    ]
