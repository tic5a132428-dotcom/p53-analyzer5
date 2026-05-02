import os
import re
import matplotlib
matplotlib.use("Agg")

import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from Bio.Align import PairwiseAligner


DATA_DIR = "data"
CURATED_PATH = os.path.join(DATA_DIR, "curated_tp53.csv")
CLINVAR_PATH = os.path.join(DATA_DIR, "clinvar.tsv")
GNOMAD_PATH = os.path.join(DATA_DIR, "gnomad_tp53.csv")


CHROMOSOME_MAP = {
    "Humano": "17p13.1",
    "Rato": "11B2"
}


DOMINIOS = [
    {"nome": "TAD", "inicio": 1, "fim": 42, "cor": "#FF9999"},
    {"nome": "PRD", "inicio": 63, "fim": 94, "cor": "#99FF99"},
    {"nome": "DBD", "inicio": 95, "fim": 289, "cor": "#9999FF"},
    {"nome": "OD", "inicio": 323, "fim": 355, "cor": "#FFFF99"},
    {"nome": "CTD", "inicio": 356, "fim": 393, "cor": "#FFCC99"},
]


HUMAN_TO_MOUSE = {
    "R175H": "R172H",
    "Y220C": "Y217C",
    "G245S": "G242S",
    "R248Q": "R245Q",
    "R248W": "R245W",
    "R249S": "R246S",
    "R273H": "R270H",
    "R273C": "R270C",
    "R282W": "R279W",
    "V157F": "V154F",
    "R158L": "R155L",
    "R196*": "R193*",
    "R213*": "R210*",
    "C238Y": "C235Y",
    "C242F": "C239F",
    "R337H": "R334H",
}

MOUSE_TO_HUMAN = {v: k for k, v in HUMAN_TO_MOUSE.items()}


HOTSPOT_POSITIONS_HUMAN = {
    157, 158, 175, 196, 213, 220, 238, 242,
    245, 248, 249, 273, 282, 337
}


AA3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    "*": "Ter"
}


DEFAULT_CURATED_DATA = {
    "R175H": {
        "cancers": ["Mama", "Pulmão", "Ovário", "Cólon"],
        "phenotypes": ["Neoplasia", "Proliferação celular", "Perda de função", "Possível ganho de função"],
        "expression": ["Mama", "Pulmão", "Ovário", "Cólon"],
        "gnomad_freq": "1e-05",
        "mouse_model": "Modelo murino equivalente Trp53 R172H; tumores espontâneos e modelos pré-clínicos",
        "clinical_trials": "Ensaios e investigação com reativadores de p53",
        "treatments": ["APR-246 (Eprenetapopt)", "Terapias alvo MDM2", "Reativação de p53 mutante"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/12826609/",
        "article_desc": "o impacto funcional da mutação R175H na proteína p53 e estratégias de reativação farmacológica"
    },
    "Y220C": {
        "cancers": ["Pulmão", "Cólon", "Leucemia", "Tumores sólidos"],
        "phenotypes": ["Instabilidade estrutural", "Criação de cavidade farmacologicamente explorável", "Perda parcial de função"],
        "expression": ["Pulmão", "Cólon", "Tecido hematológico"],
        "gnomad_freq": "2e-05",
        "mouse_model": "Modelos pré-clínicos para estabilização de p53 Y220C",
        "clinical_trials": "Ensaios com estabilizadores seletivos de p53 Y220C",
        "treatments": ["Rezatapopt/PC14586", "Estabilizadores de p53 Y220C", "PK7088"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/18723670/",
        "article_desc": "a instabilidade estrutural causada pela mutação Y220C e estratégias de estabilização da p53"
    },
    "G245S": {
        "cancers": ["Mama", "Cólon", "Pulmão", "Tumores sólidos"],
        "phenotypes": ["Alteração do domínio de ligação ao ADN", "Perda de função", "Hotspot estrutural"],
        "expression": ["Mama", "Cólon", "Pulmão"],
        "gnomad_freq": "1e-05",
        "mouse_model": "Modelos Trp53 equivalentes ou modelos celulares usados em estudos funcionais",
        "clinical_trials": "Investigação pré-clínica em reativação de p53",
        "treatments": ["Terapias experimentais de reativação p53", "Estratégias pró-ferroptose em investigação"],
        "article": "https://pubmed.ncbi.nlm.nih.gov/20407015/",
        "article_desc": "o impacto funcional de mutações no domínio de ligação ao ADN da p53"
    },
    "R248Q": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Ovário", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Perda de ligação ao ADN", "Perda de função", "Possível ganho de função"],
        "expression": ["Cólon", "Pulmão", "Mama", "Ovário"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R245Q; modelos celulares e murinos de p53 mutante",
        "clinical_trials": "Investigação em reativação de p53 e vulnerabilidades de p53 mutante",
        "treatments": ["Reativadores de p53 em investigação", "Estratégias pró-ferroptose", "Terapias combinatórias experimentais"],
        "article": "Não disponível",
        "article_desc": "hotspot clássico de contacto com ADN no domínio DBD da p53"
    },
    "R248W": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Perda de ligação ao ADN", "Perda de função"],
        "expression": ["Cólon", "Pulmão", "Mama"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R245W; modelos celulares e murinos usados em estudos de p53 mutante",
        "clinical_trials": "Investigação pré-clínica e translacional",
        "treatments": ["Reativadores de p53 em investigação", "Terapias combinatórias experimentais"],
        "article": "Não disponível",
        "article_desc": "hotspot clássico de contacto com ADN associado a perda de função"
    },
    "R249S": {
        "cancers": ["Fígado", "Cólon", "Pulmão", "Tumores sólidos"],
        "phenotypes": ["Hotspot TP53", "Perda de função", "Associação a carcinogénese hepática em alguns contextos"],
        "expression": ["Fígado", "Cólon", "Pulmão"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R246S; modelos celulares e murinos usados para estudo de mutações hotspot",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação", "Estratégias pró-ferroptose experimentais"],
        "article": "Não disponível",
        "article_desc": "hotspot TP53 frequentemente estudado em carcinogénese hepática e tumores sólidos"
    },
    "R273H": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Ovário", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Perda de ligação ao ADN", "Perda de função", "Possível ganho de função"],
        "expression": ["Cólon", "Pulmão", "Mama", "Ovário"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R270H; modelos celulares e murinos de TP53 mutante",
        "clinical_trials": "Investigação em vulnerabilidades de p53 mutante",
        "treatments": ["Reativadores de p53 em investigação", "Estratégias pró-ferroptose", "Terapias combinatórias experimentais"],
        "article": "https://civicdb.org/variants/122/summary",
        "article_desc": "hotspot de contacto com ADN TP53 R273H e interpretações clínicas curadas"
    },
    "R273C": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Tumores sólidos"],
        "phenotypes": ["Hotspot de contacto com ADN", "Alteração da ligação ao ADN", "Perda de função"],
        "expression": ["Cólon", "Pulmão", "Mama"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R270C; modelos celulares e murinos de TP53 mutante",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação", "Terapias combinatórias experimentais"],
        "article": "Não disponível",
        "article_desc": "hotspot de contacto com ADN no domínio DBD da p53"
    },
    "R282W": {
        "cancers": ["Mama", "Pulmão", "Cólon", "Tumores sólidos"],
        "phenotypes": ["Hotspot estrutural", "Destabilização do domínio DBD", "Perda de função"],
        "expression": ["Mama", "Pulmão", "Cólon"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R279W; modelos celulares e murinos usados para estudo funcional de p53 mutante",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação", "Terapias combinatórias experimentais"],
        "article": "Não disponível",
        "article_desc": "hotspot estrutural no domínio de ligação ao ADN da p53"
    },
    "V157F": {
        "cancers": ["Pulmão", "Cólon", "Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Alteração estrutural", "Possível perda de função"],
        "expression": ["Pulmão", "Cólon"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 V154F; modelos celulares usados em estudos funcionais de p53 mutante",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Reativadores de p53 em investigação"],
        "article": "Não disponível",
        "article_desc": "mutação no domínio de ligação ao ADN associada a alteração funcional"
    },
    "R158L": {
        "cancers": ["Pulmão", "Cólon", "Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Impacto funcional provável"],
        "expression": ["Pulmão", "Cólon"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R155L",
        "clinical_trials": "Não disponível",
        "treatments": ["Não disponível"],
        "article": "Não disponível",
        "article_desc": "mutação no domínio de ligação ao ADN com impacto funcional provável"
    },
    "R196*": {
        "cancers": ["Tumores sólidos"],
        "phenotypes": ["Mutação nonsense", "Perda de função", "Truncação proteica"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R193*; modelos de perda de função Trp53 relevantes",
        "clinical_trials": "Não disponível",
        "treatments": ["Não disponível"],
        "article": "Não disponível",
        "article_desc": "mutação truncante associada a perda de função da p53"
    },
    "R213*": {
        "cancers": ["Tumores sólidos"],
        "phenotypes": ["Mutação nonsense", "Perda de função", "Truncação proteica"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R210*; modelos de perda de função Trp53 relevantes",
        "clinical_trials": "Não disponível",
        "treatments": ["Não disponível"],
        "article": "Não disponível",
        "article_desc": "mutação truncante recorrente associada a perda de função"
    },
    "C238Y": {
        "cancers": ["Cólon", "Pulmão", "Mama", "Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Possível alteração estrutural", "Perda de função provável"],
        "expression": ["Cólon", "Pulmão", "Mama"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 C235Y",
        "clinical_trials": "Investigação pré-clínica",
        "treatments": ["Não disponível"],
        "article": "Não disponível",
        "article_desc": "mutação no domínio de ligação ao ADN"
    },
    "C242F": {
        "cancers": ["Tumores sólidos"],
        "phenotypes": ["Mutação no domínio DBD", "Possível alteração estrutural"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 C239F",
        "clinical_trials": "Não disponível",
        "treatments": ["Não disponível"],
        "article": "Não disponível",
        "article_desc": "mutação no domínio de ligação ao ADN"
    },
    "R337H": {
        "cancers": ["Tumores adrenocorticais", "Tumores pediátricos", "Predisposição hereditária"],
        "phenotypes": ["Alteração no domínio de oligomerização", "Predisposição tumoral em alguns contextos"],
        "expression": ["Variável"],
        "gnomad_freq": "Não disponível",
        "mouse_model": "Equivalente murino aproximado Trp53 R334H; modelos de predisposição tumoral Trp53 relevantes",
        "clinical_trials": "Aconselhamento genético e vigilância em contexto hereditário",
        "treatments": ["Vigilância clínica", "Abordagem dependente do tumor"],
        "article": "Não disponível",
        "article_desc": "mutação no domínio de oligomerização associada a predisposição tumoral em populações específicas"
    },
}


CURATED_DF = None
CLINVAR_DF = None
GNOMAD_DF = None


def _safe_split(value):
    if value is None or pd.isna(value):
        return ["Não disponível"]

    value = str(value).strip()
    if not value or value.lower() == "nan":
        return ["Não disponível"]

    return [x.strip() for x in value.split(";") if x.strip()]


def load_databases():
    load_curated()
    load_clinvar()
    load_gnomad()


def load_curated():
    global CURATED_DF

    if CURATED_DF is not None:
        return

    if os.path.exists(CURATED_PATH):
        try:
            CURATED_DF = pd.read_csv(CURATED_PATH)
        except Exception:
            CURATED_DF = None


def load_clinvar():
    global CLINVAR_DF

    if CLINVAR_DF is not None:
        return

    if os.path.exists(CLINVAR_PATH):
        try:
            CLINVAR_DF = pd.read_csv(CLINVAR_PATH, sep="\t", low_memory=False)
        except Exception:
            CLINVAR_DF = None


def load_gnomad():
    global GNOMAD_DF

    if GNOMAD_DF is not None:
        return

    if os.path.exists(GNOMAD_PATH):
        try:
            GNOMAD_DF = pd.read_csv(GNOMAD_PATH)
        except Exception:
            GNOMAD_DF = None


def parse_mutation(mutation):
    mutation = mutation.strip().upper()

    match = re.fullmatch(r"([A-Z])(\d+)([A-Z*])", mutation)
    if not match:
        raise ValueError("Formato inválido. Use, por exemplo, R175H.")

    ref = match.group(1)
    pos = int(match.group(2))
    alt = match.group(3)

    return ref, pos, alt


def mutation_to_long(mutation):
    ref, pos, alt = parse_mutation(mutation)
    return f"{AA3.get(ref, ref)}{pos}{AA3.get(alt, alt)}"


def mutation_to_p_hgvs(mutation):
    return f"p.{mutation_to_long(mutation)}"


def get_seq(uid):
    try:
        r = requests.get(
            f"https://rest.uniprot.org/uniprotkb/{uid}.fasta",
            timeout=5
        )
        if r.status_code == 200:
            return "".join(r.text.split("\n")[1:])
    except Exception:
        pass

    return None


mouse_seq = get_seq("P02340")
human_seq = get_seq("P04637")

aligner = PairwiseAligner(mode="global")
alignment = aligner.align(mouse_seq, human_seq)[0] if mouse_seq and human_seq else None


def map_position(pos, from_mouse=True):
    if alignment is None:
        if from_mouse:
            return pos + 3
        return max(1, pos - 3)

    m_idx, h_idx = (0, 1) if from_mouse else (1, 0)
    blocks = alignment.aligned
    c1 = c2 = 0

    for b1, b2 in zip(blocks[m_idx], blocks[h_idx]):
        for _ in range(b1[1] - b1[0]):
            c1 += 1
            c2 += 1
            if c1 == pos:
                return c2

    if from_mouse:
        return pos + 3
    return max(1, pos - 3)


def get_domain(pos):
    for d in DOMINIOS:
        if d["inicio"] <= pos <= d["fim"]:
            return d["nome"]
    return "Linker"


def infer_species_warning(mutation, selected_species):
    if selected_species == "Humano" and mutation in MOUSE_TO_HUMAN:
        return "Mutação de rato detetada em contexto humano. Tente selecionar Rato."

    if selected_species == "Rato" and mutation in HUMAN_TO_MOUSE:
        return "Mutação humana detetada em contexto de rato. Tente selecionar Humano."

    return None


def infer_equivalent_mutation(mutation, species):
    ref, pos, alt = parse_mutation(mutation)

    if species == "Humano":
        if mutation in HUMAN_TO_MOUSE:
            return HUMAN_TO_MOUSE[mutation]
        mouse_pos = map_position(pos, from_mouse=False)
        return f"{ref}{mouse_pos}{alt}"

    if mutation in MOUSE_TO_HUMAN:
        return MOUSE_TO_HUMAN[mutation]

    human_pos = map_position(pos, from_mouse=True)
    return f"{ref}{human_pos}{alt}"


def canonical_human_mutation(mutation, species):
    if species == "Humano":
        return mutation

    return MOUSE_TO_HUMAN.get(mutation, infer_equivalent_mutation(mutation, "Rato"))


def query_curated(mutation):
    load_curated()

    if CURATED_DF is not None:
        try:
            res = CURATED_DF[
                CURATED_DF["mutation"].astype(str).str.upper() == mutation.upper()
            ]

            if not res.empty:
                row = res.iloc[0]
                return {
                    "cancers": _safe_split(row.get("cancers")),
                    "phenotypes": _safe_split(row.get("phenotypes")),
                    "expression": _safe_split(row.get("expression")),
                    "gnomad_freq": str(row.get("gnomad_freq")) if not pd.isna(row.get("gnomad_freq")) else "Não disponível",
                    "mouse_model": str(row.get("mouse_model")) if not pd.isna(row.get("mouse_model")) else "Não disponível",
                    "clinical_trials": str(row.get("clinical_trials")) if not pd.isna(row.get("clinical_trials")) else "Não disponível",
                    "treatments": _safe_split(row.get("treatments")),
                    "article": str(row.get("article")) if not pd.isna(row.get("article")) else "Não disponível",
                    "article_desc": str(row.get("article_desc")) if not pd.isna(row.get("article_desc")) else "esta mutação específica",
                }
        except Exception:
            pass

    return DEFAULT_CURATED_DATA.get(mutation)


def query_clinvar(mutation):
    load_clinvar()

    if CLINVAR_DF is None:
        return None

    try:
        df = CLINVAR_DF.copy()

        if "GeneSymbol" in df.columns:
            df = df[df["GeneSymbol"].astype(str).str.upper() == "TP53"]

        short_name = mutation.upper()
        long_name = mutation_to_long(mutation)
        hgvs_name = mutation_to_p_hgvs(mutation)

        search_cols = [
            col for col in [
                "Name", "Protein change", "HGVS_c", "HGVS_p",
                "VariationID", "PhenotypeList"
            ]
            if col in df.columns
        ]

        if not search_cols:
            return None

        mask = False

        for col in search_cols:
            values = df[col].astype(str)
            mask = mask | values.str.contains(short_name, case=False, na=False)
            mask = mask | values.str.contains(long_name, case=False, na=False)
            mask = mask | values.str.contains(hgvs_name, case=False, na=False)

        res = df[mask]

        if res.empty:
            return None

        row = res.iloc[0]

        clinical = None
        phenotype = None
        review_status = None

        for col in [
            "ClinicalSignificance",
            "GermlineClassification",
            "SomaticClinicalImpact",
            "Oncogenicity"
        ]:
            if col in row and not pd.isna(row.get(col)):
                clinical = str(row.get(col))
                break

        if "PhenotypeList" in row and not pd.isna(row.get("PhenotypeList")):
            phenotype = str(row.get("PhenotypeList"))

        if "ReviewStatus" in row and not pd.isna(row.get("ReviewStatus")):
            review_status = str(row.get("ReviewStatus"))

        return {
            "clinical": clinical,
            "phenotype": phenotype,
            "review_status": review_status
        }

    except Exception:
        return None


def query_gnomad(mutation):
    load_gnomad()

    if GNOMAD_DF is None:
        return None

    try:
        candidates = ["mutation", "protein_change", "Protein_change", "aa_change"]

        col = None
        for c in candidates:
            if c in GNOMAD_DF.columns:
                col = c
                break

        if col is None:
            return None

        res = GNOMAD_DF[
            GNOMAD_DF[col].astype(str).str.upper() == mutation.upper()
        ]

        if res.empty:
            return None

        row = res.iloc[0]

        for freq_col in ["frequency", "af", "AF", "allele_frequency"]:
            if freq_col in row and not pd.isna(row.get(freq_col)):
                return str(row.get(freq_col))

    except Exception:
        return None

    return None


def enrich_variant(mutation, species, human_pos):
    canonical = canonical_human_mutation(mutation, species)

    curated = query_curated(canonical)

    if curated:
        return curated

    clinvar_data = query_clinvar(canonical)
    gnomad_freq = query_gnomad(canonical)

    cancers = ["Não disponível"]
    phenotypes = ["Não disponível"]

    if clinvar_data:
        if clinvar_data.get("phenotype"):
            cancers = [clinvar_data["phenotype"]]
        if clinvar_data.get("clinical"):
            phenotypes = [clinvar_data["clinical"]]

    if phenotypes == ["Não disponível"] and get_domain(human_pos) == "DBD":
        phenotypes = ["Possível impacto funcional por localização no domínio de ligação ao ADN"]

    return {
        "cancers": cancers,
        "phenotypes": phenotypes,
        "expression": ["Não disponível"],
        "gnomad_freq": gnomad_freq if gnomad_freq else "Não disponível",
        "mouse_model": "Não disponível",
        "clinical_trials": "Não disponível",
        "treatments": ["Não disponível"],
        "article": "Não disponível",
        "article_desc": "esta mutação específica",
    }


def compute_score(mutation, species, human_pos, clinvar, has_equivalent):
    canonical = canonical_human_mutation(mutation, species)

    score = 0
    details = []

    if 95 <= human_pos <= 289:
        score += 2
        details.append(("Domínio DBD", "+2", "Região crítica (máx: +2)"))

    if query_curated(canonical):
        score += 3
        details.append(("Mutação conhecida", "+3", "Evidência curada (máx: +3)"))

    if human_pos in HOTSPOT_POSITIONS_HUMAN:
        score += 3
        details.append(("Hotspot", "+3", "Alta frequência/recorrência funcional (máx: +3)"))

    if has_equivalent:
        score += 2
        details.append(("Equivalente interespécies", "+2", "Impacto conservado (máx: +2)"))

    if clinvar and any(
        key in str(clinvar).lower()
        for key in ["pathogenic", "likely pathogenic", "oncogenic", "risk factor"]
    ):
        score += 3
        details.append(("ClinVar", "+3", "Evidência clínica (máx: +3)"))

    return min(score, 11), details


def classify(score):
    if score >= 6:
        return "Maligno"
    if score >= 3:
        return "Potencialmente maligno"
    if score >= 1:
        return "Indeterminado"
    return "Benigno"


def plot_protein_map(mut_pos, mut_name):
    fig, ax = plt.subplots(figsize=(8, 1.8), dpi=100)

    ax.add_patch(
        patches.Rectangle(
            (1, 0.46),
            393,
            0.18,
            edgecolor="black",
            facecolor="lightgrey",
            alpha=0.5
        )
    )

    for d in DOMINIOS:
        rect = patches.Rectangle(
            (d["inicio"], 0.4),
            d["fim"] - d["inicio"],
            0.3,
            edgecolor="black",
            facecolor=d["cor"],
            alpha=0.85
        )
        ax.add_patch(rect)
        ax.text(
            (d["inicio"] + d["fim"]) / 2,
            0.55,
            d["nome"],
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold"
        )

    ax.annotate(
        mut_name,
        xy=(mut_pos, 0.62),
        xytext=(mut_pos, 0.1),
        arrowprops=dict(facecolor="red", width=1, headwidth=6),
        ha="center",
        fontsize=8,
        color="red"
    )

    ax.set_xlim(0, 400)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()

    return fig


def generate_report(mutation, pos, clinvar, score, details, species, equiv, human_pos):
    canonical = canonical_human_mutation(mutation, species)
    db = enrich_variant(mutation, species, human_pos)

    article = db.get("article", "Não disponível")
    article_desc = db.get("article_desc", "esta mutação específica")
    treatments = db.get("treatments", ["Não disponível"])

    table = "\n".join([f"{d[0]} | {d[1]} | {d[2]}" for d in details])

    mouse_pos = pos if species == "Rato" else map_position(pos, from_mouse=False)

    return f"""RELATÓRIO DE ANÁLISE - p53

Mutação Analisada: {mutation}
Mutação humana usada para interpretação biológica: {canonical}
Posição Original: {pos}
Domínio: {get_domain(human_pos)}
Espécie de Origem: {species} ({CHROMOSOME_MAP[species]})

MAPEAMENTO INTERESPÉCIES
Equivalente em Rato: {equiv if species == "Humano" else mutation} | Posição: {mouse_pos} | Cromossoma: {CHROMOSOME_MAP["Rato"]}
Equivalente em Humano: {mutation if species == "Humano" else equiv} | Posição: {human_pos} | Cromossoma: {CHROMOSOME_MAP["Humano"]}

Cancros associados: {", ".join(db["cancers"])}
Fenótipos: {", ".join(db["phenotypes"])}
Expressão relevante: {", ".join(db["expression"])}
Frequência (gnomAD): {db["gnomad_freq"]}

Modelo de rato: {db["mouse_model"]}
Ensaios clínicos: {db["clinical_trials"]}
Tratamentos potenciais: {", ".join(treatments)}

Dados clínicos: {clinvar if clinvar else "Não disponível"}

SCORE
{table}

Score final: {score}/11
Classificação: {classify(score)}

FONTES
• ClinVar: Fornece a significância clínica, patogenicidade e fenótipos quando disponíveis.
• gnomAD: Fornece a frequência da mutação em populações humanas quando ficheiro local está disponível.
• UniProt: Fornece sequência proteica e permite anotação de domínios funcionais.
• PubMed/literatura aberta: Suporta artigos, tratamentos e interpretação funcional incluída na base curada.
• MGI / Alliance Genome: Suporta modelos de rato e ortologia quando estes dados são adicionados à base curada.
• COSMIC: Não é redistribuído nem exposto nesta aplicação devido a restrições de licenciamento.

ARTIGO
Se quiser mais informação, consulte: {article}
Este artigo aborda detalhadamente {article_desc}."""