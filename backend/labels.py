"""Single source of truth for RFMiD 46 output classes and symptom mappings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiseaseLabel:
    code: str
    name: str
    category: str
    symptom_keys: tuple[str, ...] = ()


# Exact order matching RFMiD_Training_Labels.csv columns [1:] (46 classes)
RFMID_LABELS: tuple[DiseaseLabel, ...] = (
    DiseaseLabel("Disease_Risk", "Disease Risk", "Overall"),
    DiseaseLabel(
        "DR",
        "Diabetic Retinopathy",
        "Retinal Vascular",
        ("Blurred Vision", "Floaters"),
    ),
    DiseaseLabel(
        "ARMD",
        "Age-related Macular Degeneration",
        "Macular",
        ("Blurred Vision", "Floaters"),
    ),
    DiseaseLabel(
        "MH",
        "Media Haze",
        "Optical Media",
        ("Blurred Vision", "Night Vision Difficulty"),
    ),
    DiseaseLabel("DN", "Drusen", "Macular", ("Blurred Vision",)),
    DiseaseLabel(
        "MYA",
        "Myopia",
        "Refractive",
        ("Blurred Vision", "Night Vision Difficulty"),
    ),
    DiseaseLabel(
        "BRVO",
        "Branch Retinal Vein Occlusion",
        "Retinal Vascular",
        ("Blurred Vision", "Floaters"),
    ),
    DiseaseLabel("TSLN", "Tessellation", "Retinal"),
    DiseaseLabel("ERM", "Epiretinal Membrane", "Macular", ("Blurred Vision",)),
    DiseaseLabel("LS", "Laser Scars", "Treatment/Scar"),
    DiseaseLabel("MS", "Macular Scar", "Macular", ("Blurred Vision",)),
    DiseaseLabel(
        "CSR",
        "Central Serous Retinopathy",
        "Macular",
        ("Blurred Vision",),
    ),
    DiseaseLabel(
        "ODC",
        "Optic Disc Cupping",
        "Optic Nerve",
        ("Eye Pain", "Night Vision Difficulty"),
    ),
    DiseaseLabel(
        "CRVO",
        "Central Retinal Vein Occlusion",
        "Retinal Vascular",
        ("Blurred Vision", "Floaters"),
    ),
    DiseaseLabel("TV", "Tortuous Vessels", "Retinal Vascular"),
    DiseaseLabel("AH", "Asteroid Hyalosis", "Vitreous", ("Floaters",)),
    DiseaseLabel("ODP", "Optic Disc Pallor", "Optic Nerve", ("Blurred Vision",)),
    DiseaseLabel(
        "ODE",
        "Optic Disc Edema",
        "Optic Nerve",
        ("Blurred Vision", "Eye Pain"),
    ),
    DiseaseLabel("ST", "Optociliary Shunt", "Optic Nerve"),
    DiseaseLabel(
        "AION",
        "Anterior Ischemic Optic Neuropathy",
        "Optic Nerve",
        ("Blurred Vision",),
    ),
    DiseaseLabel("PT", "Parafoveal Telangiectasia", "Macular"),
    DiseaseLabel("RT", "Retinal Traction", "Retinal", ("Floaters", "Blurred Vision")),
    DiseaseLabel(
        "RS",
        "Retinitis",
        "Inflammatory",
        ("Eye Redness", "Eye Pain", "Blurred Vision"),
    ),
    DiseaseLabel(
        "CRS",
        "Chorioretinitis",
        "Inflammatory",
        ("Eye Redness", "Floaters", "Blurred Vision"),
    ),
    DiseaseLabel("EDN", "Exudation", "Retinal Vascular"),
    DiseaseLabel("RPEC", "Retinal Pigment Epithelium Changes", "Retinal"),
    DiseaseLabel("MHL", "Macular Hole", "Macular", ("Blurred Vision",)),
    DiseaseLabel(
        "RP",
        "Retinitis Pigmentosa",
        "Degenerative",
        ("Night Vision Difficulty", "Blurred Vision"),
    ),
    DiseaseLabel("CWS", "Cotton Wool Spots", "Retinal Vascular"),
    DiseaseLabel("CB", "Coloboma", "Congenital"),
    DiseaseLabel("ODPM", "Optic Disc Pit Maculopathy", "Optic Nerve"),
    DiseaseLabel(
        "PRH",
        "Preretinal Hemorrhage",
        "Hemorrhage",
        ("Floaters", "Blurred Vision"),
    ),
    DiseaseLabel("MNF", "Myelinated Nerve Fibers", "Optic Nerve"),
    DiseaseLabel(
        "HR",
        "Hemorrhagic Retinopathy",
        "Hemorrhage",
        ("Floaters", "Blurred Vision"),
    ),
    DiseaseLabel(
        "CRAO",
        "Central Retinal Artery Occlusion",
        "Retinal Vascular",
        ("Blurred Vision",),
    ),
    DiseaseLabel("TD", "Tilted Disc", "Optic Nerve"),
    DiseaseLabel("CME", "Cystoid Macular Edema", "Macular", ("Blurred Vision",)),
    DiseaseLabel("PTCR", "Post-Traumatic Choroidal Rupture", "Trauma"),
    DiseaseLabel("CF", "Choroidal Folds", "Choroidal"),
    DiseaseLabel(
        "VH",
        "Vitreous Hemorrhage",
        "Vitreous",
        ("Floaters", "Blurred Vision"),
    ),
    DiseaseLabel("MCA", "Macroaneurysm", "Retinal Vascular"),
    DiseaseLabel(
        "VS",
        "Vasculitis",
        "Inflammatory",
        ("Eye Redness", "Eye Pain", "Floaters"),
    ),
    DiseaseLabel(
        "BRAO",
        "Branch Retinal Artery Occlusion",
        "Retinal Vascular",
        ("Blurred Vision",),
    ),
    DiseaseLabel("PLQ", "Plaque", "Retinal Vascular"),
    DiseaseLabel(
        "HPED",
        "Hemorrhagic Pigment Epithelial Detachment",
        "Macular",
        ("Blurred Vision",),
    ),
    DiseaseLabel("CL", "Collateral", "Retinal Vascular"),
)

ALL_SYMPTOMS: tuple[str, ...] = (
    "Blurred Vision",
    "Eye Redness",
    "Eye Pain",
    "Night Vision Difficulty",
    "Floaters",
    "Dry Eyes",
)

# Symptoms that indicate anterior/ocular surface irritation when fundus appears normal
SURFACE_SYMPTOMS: frozenset[str] = frozenset({"Eye Redness", "Dry Eyes"})


def calculate_symptom_match(selected_symptoms: list[str], label: DiseaseLabel) -> float:
    """Return fraction of label's associated symptoms reported by the user."""
    if not label.symptom_keys:
        return 0.0
    selected = set(selected_symptoms)
    matched = sum(1 for key in label.symptom_keys if key in selected)
    return matched / len(label.symptom_keys)
