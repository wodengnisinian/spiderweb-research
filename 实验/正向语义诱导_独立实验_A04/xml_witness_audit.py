"""Independently trace archived questions and candidates to their chapter and XML ancestry."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote
from xml.etree.ElementTree import iterparse
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
EXCLUDED = frozenset(("notes", "note", "sourceCredit", "sourceCredits", "editorialNote",
                      "statutoryNote", "quotedContent", "toc", "footnote", "table", "endnote"))
BLOCK = frozenset(("content", "chapeau", "continuation"))

def normalize(value):
    return unicodedata.normalize("NFKC", unquote(value or "")).translate(
        str.maketrans(dict.fromkeys("–—−‑", "-"))).strip().casefold()

def section(identifier):
    match = re.match(r"^(/us/usc/t[0-9]+/s[^/ #?,;]+)(?:/|$)", normalize(identifier))
    return match.group(1) if match else None

def tag(element):
    return element.tag.rsplit("}", 1)[-1]

def lex(string):
    return re.findall(r"[a-z]+", unicodedata.normalize("NFKC", string).casefold())

def masked_tokens_present(query, text):
    # Every remaining word of the masked query must appear in order in this one raw block.
    tokens = iter(lex(text))
    return all(any(candidate == word for candidate in tokens) for word in lex(query))

def blocks(element):
    for child in element:
        name = tag(child)
        if name in BLOCK:
            yield child
        elif name != "section" and name not in EXCLUDED:
            yield from blocks(child)

def verify_split(group, docs, labels, receipts):
    with gzip.open(ROOT / "acquisition" / (group + "_provenance.jsonl.gz"), "rt", encoding="utf8") as f:
        provenance = [json.loads(line) for line in f]
    inventory = defaultdict(dict)
    queries = {}
    attributed = {}
    occurrences = defaultdict(list)
    for doc, lab, prov in zip(docs, labels, provenance, strict=True):
        assert doc["id"] == lab["id"] == prov["id"]
        ids = prov["section_ids"]
        chapter = normalize(prov["chapter"])
        bucket = inventory[doc["title_group"]]
        for ident in ids:
            key = (chapter, ident)
            assert key not in bucket
            bucket[key] = []
        for i, (source, gold, links, reported_origin) in enumerate(zip(
                doc["source_mask"], lab["gold"], prov["links"], prov["source_section"], strict=True)):
            qid = (doc["id"], i)
            origin, target = ids[source], ids[gold]
            assert source != gold and origin == reported_origin and links and all(section(x) == target for x in links)
            queries[qid] = (doc["title_group"], chapter, origin, target)
            bucket[chapter, origin].append((qid, doc["queries"][i], tuple(map(normalize, links))))
    for src in receipts:
        n = src["title"]
        eligible = inventory[n]
        file = ROOT / "acquisition" / "raw" / f"usc{n:02d}@119-149.zip"
        with file.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == src["zip_sha256"]
        with ZipFile(file) as z:
            members = [x for x in z.namelist() if x.lower().endswith(".xml")]
            assert len(members) == 1
            with z.open(members[0]) as stream:
                ancestors = []
                chapter_path = []
                section_path = []
                for event, el in iterparse(stream, events=("start", "end")):
                    name = tag(el)
                    if event == "start":
                        if name == "chapter":
                            chapter_path.append(normalize(el.get("identifier")))
                        if name == "section":
                            section_path.append(section(el.get("identifier")))
                        ancestors.append(name)
                        continue
                    if name == "section":
                        ident = section_path[-1]
                        chapter = chapter_path[-1] if chapter_path else ""
                        if (chapter, ident) in eligible:
                            outer = tuple(x for x in section_path[:-1] if x)
                            editorial = any(x in EXCLUDED for x in ancestors[:-1])
                            occurrences[n, chapter, ident].append((outer, editorial))
                            required = eligible[chapter, ident]
                            if required:
                                matching = defaultdict(list)
                                for block in blocks(el):
                                    refs = tuple(normalize(ref.get("href")) for ref in block.iter()
                                                 if tag(ref) == "ref")
                                    if refs:
                                        matching[refs].append(" ".join(block.itertext()))
                                for qid, query, links in required:
                                    if any(masked_tokens_present(query, s) for s in matching[links]):
                                        attributed.setdefault(qid, []).append((outer, editorial))
                        section_path.pop()
                        el.clear()
                    if name == "chapter":
                        chapter_path.pop()
                    assert ancestors.pop() == name
    assert set(attributed) == set(queries), sorted(set(queries) - set(attributed))[:5]
    assert len(occurrences) == sum(len(x) for x in inventory.values())
    ambiguous = {k for k, instances in occurrences.items() if len(instances) != 1}
    nonstandard = {k for k, instances in occurrences.items()
                   if not any(not parent and not editorial for parent, editorial in instances)}
    source_count = target_count = any_count = 0
    affected_docs = {chapter for _, chapter, _ in nonstandard | ambiguous}
    affected_examples = []
    for (did, i), (n, chapter, origin, target) in queries.items():
        source_issue = all(parent or editorial for parent, editorial in attributed[did, i])
        target_issue = (n, chapter, target) in nonstandard
        source_count += bool(source_issue)
        target_count += bool(target_issue)
        any_count += bool(source_issue or target_issue)
        if source_issue or target_issue:
            affected_examples.append({"chapter": chapter, "document": did, "query": i,
                                      "source": origin, "target": target,
                                      "source_nonstandard": bool(source_issue),
                                      "target_nonstandard": bool(target_issue)})
    return {"raw_citation_witnesses_verified": len(attributed), "candidate_nodes_verified": len(occurrences),
            "nonstandard_nodes": len(nonstandard), "same_chapter_id_collisions": len(ambiguous),
            "chapters_with_nonstandard_or_ambiguous_candidates": sorted(affected_docs),
            "queries_in_these_chapters": sum(1 for _, chapter, _, _ in queries.values() if chapter in affected_docs),
            "queries_with_nonstandard_source": source_count, "queries_with_nonstandard_target": target_count,
            "queries_with_either_nonstandard": any_count, "affected_queries": affected_examples,
            "nonstandard_paths": [{"title": n, "chapter": chapter, "identifier": ident,
                                   "xml_locations": occurrences[n, chapter, ident]}
                                  for n, chapter, ident in sorted(nonstandard | ambiguous)]}

if __name__ == "__main__":
    import sys
    from datetime import datetime, timezone
    grp = sys.argv[1]
    def load_jsonl(filename):
        with (ROOT / "data" / grp / filename).open(encoding="utf8") as f:
            return [json.loads(line) for line in f]
    with (ROOT / "acquisition" / (grp + "_receipt.json")).open(encoding="utf8") as f:
        receipt = json.load(f)
    result = verify_split(grp, load_jsonl("inputs.jsonl"), load_jsonl("labels.jsonl"), receipt["sources"])
    result["audit_utc"] = datetime.now(timezone.utc).isoformat()
    result["chapters"] = receipt["documents"]
    result["source_archives"] = len(receipt["sources"])
    with (ROOT / (grp + "_witness_check.json")).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ("affected_queries", "nonstandard_paths")}))
