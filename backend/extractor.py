"""
extractor.py

Entity + relationship extraction for graph building.
Runs locally using spaCy.
"""

import re
import spacy
from collections import defaultdict

# keep startup resilient if model is missing
# TODO maybe auto-download model in dev mode (currently we just warn)
try:
    _nlp = spacy.load("en_core_web_sm")
except OSError:
    print("spaCy model not found. Run: python -m spacy download en_core_web_sm")
    _nlp = None


def extract_entities_and_relations(text: str, doc_id: str) -> dict:
    """
    Return entities + relationships in a graph-ready structure.
    """
    if _nlp is None:
        print("Warning: spaCy not available, skipping entity extraction")
        return {"entities": [], "relationships": []}

    doc = _nlp(text)

    entities = []
    seen_entities = set()

    for ent in doc.ents:
        # skip overly noisy numeric/time style labels
        # not perfect, but reduces graph clutter a lot
        if ent.label_ in {"CARDINAL", "ORDINAL", "PERCENT", "MONEY", "QUANTITY", "DATE", "TIME"}:
            continue

        name = clean_entity_name(ent.text)
        if not name or len(name) < 2:
            continue

        entity_key = f"{name}_{ent.label_}"
        if entity_key not in seen_entities:
            seen_entities.add(entity_key)
            entities.append({
                "name": name,
                "type": ent.label_,
                "doc_id": doc_id
            })

    # relationship pass 1: entities in same sentence co-occur
    # this intentionally over-connects a bit; gives useful hints at query time
    relationships = []
    for sent in doc.sents:
        sent_entities = []
        for ent in sent.ents:
            if ent.label_ not in {"CARDINAL", "ORDINAL", "PERCENT", "MONEY", "QUANTITY", "DATE", "TIME"}:
                name = clean_entity_name(ent.text)
                if name and len(name) >= 2:
                    sent_entities.append({"name": name, "type": ent.label_})

        for i in range(len(sent_entities)):
            for j in range(i + 1, len(sent_entities)):
                relationships.append({
                    "source": sent_entities[i]["name"],
                    "target": sent_entities[j]["name"],
                    "relation": "CO_OCCURS_WITH",
                    "doc_id": doc_id
                })

    # relationship pass 2: simple subject-verb-object triples
    # FIXME dependency parsing here is basic; expect occasional weird relations
    svo_relations = extract_svo(doc, doc_id)
    relationships.extend(svo_relations)

    return {
        "entities": entities,
        "relationships": relationships
    }


def extract_svo(doc, doc_id: str) -> list[dict]:
    """
    Pull rough SVO triples from dependency parse.
    Example: "Apple acquired Beats" -> Apple -[ACQUIRE]-> Beats
    """
    relations = []  # [{source, target, relation, doc_id}]

    for token in doc:
        if token.pos_ == "VERB":
            subjects = []
            objects = []

            for child in token.children:
                if child.dep_ in ("nsubj", "nsubjpass"):
                    subjects.append(child.text)
                if child.dep_ in ("dobj", "pobj", "attr"):
                    objects.append(child.text)

            for subj in subjects:
                for obj in objects:
                    subj_clean = clean_entity_name(subj)
                    obj_clean = clean_entity_name(obj)
                    verb = token.lemma_.upper()  # acquired -> ACQUIRE

                    if subj_clean and obj_clean and len(subj_clean) > 1 and len(obj_clean) > 1:
                        relations.append({
                            "source": subj_clean,
                            "target": obj_clean,
                            "relation": verb,
                            "doc_id": doc_id
                        })

    return relations


def clean_entity_name(name: str) -> str:
    """Normalize entity text a bit before storing."""
    if not name:
        return ""
    # mildly opinionated cleanup; trying to avoid obvious duplicates
    name = name.strip()
    name = re.sub(r'\s+', ' ', name)
    name = name.strip('"\'')
    return name
