import collections
import functools
import gzip
import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, STAGES, data_path, digest, digest_bytes, get, put, rows, salted, utc, write_rows

TWO = set("co.uk ac.uk org.uk gov.uk sch.uk net.uk com.au net.au gov.au org.au edu.au ac.nz co.nz govt.nz co.za com.br com.mx co.jp ac.jp co.in ac.in gov.in com.sg edu.sg com.cn edu.cn gov.cn com.hk org.hk edu.hk gc.ca on.ca qc.ca ca.us k12.ca.us k12.ny.us".split())
ACQ = ROOT / "acquisition"

def group_for(url):
    if not url:
        return ""
    u = urlsplit(url if "://" in url else "https://" + url)
    host = (u.hostname or "").lower().rstrip(".")
    if host in ("sec.gov", "www.sec.gov", "archives.sec.gov"):
        m = re.search(r"/(?:archives/)?edgar/data/0*(\d+)(?:/|$)", u.path, re.I)
        return "sec-cik-" + str(int(m[1])) if m else ""
    parts = host.split(".")
    if len(parts) < 2:
        return ""
    if host.endswith(".k12.ca.us") or host.endswith(".k12.ny.us"):
        return ".".join(parts[-4:])
    tail = ".".join(parts[-2:])
    return ".".join(parts[-3:]) if tail in TWO and len(parts) > 2 else tail

def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).lower()))
@functools.lru_cache(maxsize=150000)
def code(shingle):
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")

def signature(text):
    words = text.split()
    return {code(" ".join(words[i:i+5])) for i in range(len(words)-4)}

class Similar:
    def __init__(self, percentage):
        self.t = percentage
        self.items = []
        self.index = collections.defaultdict(list)

    def prefix(self, features):
        count = len(features) - (self.t * len(features) + 99) // 100 + 1
        return sorted(features)[:count]

    def has(self, features):
        if not features:
            return False
        candidates = {j for w in self.prefix(features) for j in self.index.get(w, ())}
        for j in candidates:
            b = self.items[j]
            if 100 * min(len(b), len(features)) < self.t * max(len(b), len(features)):
                continue
            overlap = len(b.intersection(features))
            if 100 * overlap >= self.t * (len(b) + len(features) - overlap):
                return True
        return False

    def add(self, features):
        if features:
            j = len(self.items)
            self.items.append(features)
            for w in self.prefix(features):
                self.index[w].append(j)

def which_stage(member, group):
    if member == "train":
        n = int(salted("A07-bank-reference-readout/", group), 16) % 100
        return "bank" if n < 56 else "reference" if n < 77 else "readout"
    if member == "dev":
        return "dev"
    return ("confirm_a","confirm_b")[int(salted("A07-confirm-pair/", group), 16) % 2]

def collect(stage):
    assert stage in STAGES
    assert (ROOT/"preanalysis_commitment.json").is_file()
    if stage in ("confirm_a","confirm_b"):
        assert get(ROOT/"results/dev.json")["gate"]["pass"]
    if stage == "dev":
        assert (ROOT/"checkpoints/seal.json").is_file()
    member = "train" if stage in STAGES[:3] else "dev" if stage == "dev" else "test"
    src = ACQ/"official_members"/(member+".json.gz")
    raw = gzip.decompress(src.read_bytes())
    assert digest_bytes(raw) == get(ACQ/"source_register.json")["members"][member]["raw_sha256"]
    original = json.loads(raw)
    keys = sorted(original["labels"])
    cold = set(sorted(keys, key=lambda k: salted("A07-cold-20261201", k))[:3])
    counts = collections.Counter()
    prev_groups, ids, urls, exact_docs, exact_spans = set(), set(), set(), set(), set()
    doc_near, span_near = Similar(80), Similar(85)
    for prior in STAGES[:STAGES.index(stage)]:
        for pr, inp in zip(rows(data_path(prior,"provenance")), rows(data_path(prior,"inputs")), strict=True):
            assert pr["id"] == inp["id"]
            prev_groups.add(pr["source"])
            ids.add(pr["author_id"])
            urls.add(pr["url"])
            doc_norm = normalized(pr["original"])
            exact_docs.add(digest_bytes(doc_norm.encode()))
            doc_near.add(signature(doc_norm))
            for node in inp["nodes"]:
                s = normalized(node)
                if s not in exact_spans:
                    exact_spans.add(s)
                    if len(s.split()) >= 12:
                        span_near.add(signature(s))
    near_gold_cache = {}
    def span_contaminated(s):
        if s in exact_spans:
            return "previous_gold_exact"
        if len(s.split()) >= 12:
            if s not in near_gold_cache:
                near_gold_cache[s] = span_near.has(signature(s))
            if near_gold_cache[s]:
                return "previous_gold_near"
        return ""
    inputs, labels, provenance = [], [], []
    docs = sorted(original["documents"], key=lambda d: salted("A07-contract-order/", d["id"]))
    for d in docs:
        group = group_for(d["url"])
        if not group:
            counts["no_source"] += 1
            continue
        if which_stage(member, group) != stage:
            continue
        counts["assigned"] += 1
        url = d["url"].strip().lower().split("#",1)[0]
        original_norm = normalized(d["text"])
        doc_hash = digest_bytes(original_norm.encode())
        if group in prev_groups or d["id"] in ids or url in urls or doc_hash in exact_docs:
            counts["previous_group_id_url_or_text"] += 1
            continue
        doc_sig = signature(original_norm)
        if doc_near.has(doc_sig):
            counts["near_document"] += 1
            continue
        assert len(d["annotation_sets"]) == 1
        annotations = d["annotation_sets"][0]["annotations"]
        spans = d["spans"]
        nodes = [d["text"][a:b] for a,b in spans]
        normalized_nodes = [normalized(n) for n in nodes]
        perm = sorted(range(len(nodes)), key=lambda i: salted("A07-node/", f"{d['id']}/{i}"))
        inverse = {v:i for i,v in enumerate(perm)}
        kept = []
        for key in keys:
            ann = annotations[key]
            if ann["choice"] == "NotMentioned" or not ann["spans"]:
                continue
            assert ann["choice"] in ("Entailment","Contradiction")
            if stage in STAGES[:3] and key in cold:
                counts["cold_fit_excluded"] += 1
                continue
            flags = {span_contaminated(normalized_nodes[i]) for i in ann["spans"]}
            if flags - {""}:
                counts["previous_gold_exact" if "previous_gold_exact" in flags else "previous_gold_near"] += 1
                continue
            if len(set(ann["spans"])) == len(nodes):
                counts["no_negative"] += 1
                continue
            kept.append((key, sorted({inverse[i] for i in ann["spans"]}), ann["choice"]))
        if len(kept) < 2:
            counts["fewer_than_two_questions"] += 1
            continue
        ids.add(d["id"])
        urls.add(url)
        exact_docs.add(doc_hash)
        doc_near.add(doc_sig)
        did = salted("A07-opaque-id/", d["id"])[:22]
        ins = {"id":did, "group":salted("A07-source/",group)[:24], "nodes":[nodes[i] for i in perm],
               "queries":[original["labels"][k]["hypothesis"] for k,_,_ in kept]}
        if stage not in STAGES[:3]:
            ins["aliases"] = [original["labels"][k]["short_description"] for k,_,_ in kept]
        inputs.append(ins)
        labels.append({"id":did, "gold":[g for _,g,_ in kept], "cold":[k in cold for k,_,_ in kept],
                       "choice":[choice for _,_,choice in kept]})
        provenance.append({"id":did,"source":group,"author_id":d["id"],"url":url,"original":d["text"],
                           "perm":perm,"offsets":spans,"keys":[k for k,_,_ in kept],"type":d["document_type"]})
    for name, recs in (("inputs",inputs),("labels",labels),("provenance",provenance)):
        write_rows(data_path(stage,name), recs)
    receipt = {"utc":utc(),"stage":stage,"member":member,"original_sha256":digest_bytes(raw),
               "documents":len(inputs),"groups":len({v["group"] for v in inputs}),"queries":sum(map(lambda x:len(x["queries"]),inputs)),
               "cold_questions":sum(sum(x["cold"]) for x in labels),"cold_keys":sorted(cold),"exclusions":dict(counts),
               "files":{n:digest(data_path(stage,n)) for n in ("inputs","labels","provenance")}}
    put(ACQ/(stage+"_receipt.json"),receipt)
    print(stage,{k:receipt[k] for k in ("documents","groups","queries","cold_questions")}, flush=True)

if __name__ == "__main__":
    collect(sys.argv[1])
