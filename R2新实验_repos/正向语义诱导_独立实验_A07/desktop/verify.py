"""Independent desktop reconstruction from author offsets and frozen rank permutations."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import datetime
import gzip
import json
import re
import unicodedata

import numpy as np

R = Path(__file__).resolve().parents[1]
PHASES = ("bank","reference","readout","dev","confirm_a","confirm_b")
SEEDS = (1091,1289,1451,1697,1879)

def read(path):
    return json.loads((R/path).read_text(encoding="utf8"))

def rowfile(path):
    with gzip.open(R/path,"rt",encoding="utf8") as f:
        return [json.loads(s) for s in f]

def filehash(p):
    h = sha256()
    with p.open("rb") as f:
        while part:=f.read(1<<20):
            h.update(part)
    return h.hexdigest()

def canonical(s):
    return tuple(re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",s).lower()))

def shingles(tokens):
    return frozenset(hash(gram) for gram in zip(tokens,tokens[1:],tokens[2:],tokens[3:],tokens[4:]))

class Index:
    def __init__(self, t):
        self.t = t
        self.index = defaultdict(list)
        self.entries = []

    def prefix(self, f):
        return sorted(f)[:1 + len(f) - (self.t*len(f)+99)//100]

    def assert_clear(self, f):
        if not f:
            return
        match = {i for w in self.prefix(f) for i in self.index.get(w,())}
        for i in match:
            x = self.entries[i]
            if 100*min(len(x),len(f)) >= self.t*max(len(x),len(f)):
                assert 100 * len(x&f) < self.t*len(x|f)

    def insert(self, f):
        if f:
            i = len(self.entries)
            self.entries.append(f)
            for w in self.prefix(f):
                self.index[w].append(i)

def dataset_checks(decisions):
    raw = read("acquisition/source_register.json")
    zpath = R/"acquisition/raw/contract-nli.zip"
    assert filehash(zpath)==raw["zip_sha256"]
    stages = [s for s in PHASES if s in PHASES[:3] or s in decisions]
    past_groups, past_spans, seen_ids, seen_urls, seen_contracts = (set() for _ in range(5))
    contract_index, node_index = Index(80),Index(85)
    output, truths = {},{}
    with ZipFile(zpath) as archive:
        objects = {}
        for stage in stages:
            receipt = read("acquisition/"+stage+"_receipt.json")
            member = receipt["member"]
            if member not in objects:
                reg = raw["members"][member]
                b = archive.read(reg["archive_path"])
                assert sha256(b).hexdigest()==reg["raw_sha256"]==receipt["original_sha256"]
                assert gzip.decompress((R/("acquisition/official_members/"+member+".json.gz")).read_bytes())==b
                author = json.loads(b)
                objects[member] = (author["labels"],{d["id"]:d for d in author["documents"]})
            templates, author_docs = objects[member]
            cold = set(sorted(templates,key=lambda k:sha256(("A07-cold-20261201"+k).encode()).hexdigest())[:3])
            assert cold==set(receipt["cold_keys"])
            path = "data/"+stage+"/"
            inputs, labels, provenance = (rowfile(path+n+".jsonl.gz") for n in ("inputs","labels","provenance"))
            groups, unique_nodes, records = set(),set(),{}
            near_checked = set()
            for d,l,p in zip(inputs,labels,provenance,strict=True):
                a = author_docs[p["author_id"]]
                source = sha256(("A07-source/"+p["source"]).encode()).hexdigest()[:24]
                assert source==d["group"] and source not in past_groups
                assert a["id"] not in seen_ids and p["url"] not in seen_urls
                seen_ids.add(a["id"])
                seen_urls.add(p["url"])
                groups.add(source)
                norm = canonical(a["text"])
                assert norm not in seen_contracts
                seen_contracts.add(norm)
                sig = shingles(norm)
                contract_index.assert_clear(sig)
                contract_index.insert(sig)
                assert a["text"]==p["original"] and a["spans"]==p["offsets"]
                perm = sorted(range(len(a["spans"])),key=lambda i:sha256(("A07-node/"+str(a["id"])+"/"+str(i)).encode()).hexdigest())
                assert perm==p["perm"] and d["id"]==p["id"]==l["id"]
                candidate = [a["text"][a["spans"][i][0]:a["spans"][i][1]] for i in perm]
                assert candidate == d["nodes"]
                rev = {j:i for i,j in enumerate(perm)}
                annotations = a["annotation_sets"][0]["annotations"]
                assert len(p["keys"])>=2
                reconstructed = []
                for qi,k in enumerate(p["keys"]):
                    annotation = annotations[k]
                    assert d["queries"][qi]==templates[k]["hypothesis"]
                    if stage in PHASES[:3]:
                        assert k not in cold and "aliases" not in d
                    else:
                        assert d["aliases"][qi]==templates[k]["short_description"]
                    expected = sorted({rev[i] for i in annotation["spans"]})
                    assert expected==l["gold"][qi] and (k in cold)==l["cold"][qi] and annotation["choice"]==l["choice"][qi]
                    assert expected and len(expected)<len(perm)
                    for j in expected:
                        t = canonical(candidate[j])
                        assert t not in past_spans
                        if len(t)>=12 and t not in near_checked:
                            node_index.assert_clear(shingles(t))
                            near_checked.add(t)
                    reconstructed.append((expected,k in cold,annotation["choice"]))
                records[d["id"]] = (source,len(candidate),reconstructed)
                unique_nodes.update(canonical(n) for n in candidate)
            for t in unique_nodes-past_spans:
                if len(t)>=12:
                    node_index.insert(shingles(t))
            past_spans.update(unique_nodes)
            past_groups.update(groups)
            nq = sum(len(x[2]) for x in records.values())
            assert (len(records),nq,len(groups))==(receipt["documents"],receipt["queries"],receipt["groups"])
            output[stage] = {"author_documents":len(records),"questions":nq,"source_groups":len(groups),
                             "distinct_gold_spans_near_checked":len(near_checked)}
            if stage in decisions:
                truths[stage] = records
    return output,truths

def scores(rank, gold):
    pos = np.empty(len(rank),dtype=int)
    pos[rank]=np.arange(1,len(rank)+1)
    goldpos = np.sort(pos[gold])
    return [(np.arange(1,len(goldpos)+1)/goldpos).mean(),float(goldpos[0]==1),
            np.count_nonzero(goldpos<=3)/len(goldpos),1/goldpos[0]]

def evaluate(stage, truth):
    expected = read("results/"+stage+".json")
    maxerr, norders = 0.,0
    for word in ("canonical","alias"):
        recorded = expected["wordings"][word]["subsets"]
        method_names = list(recorded["all"]["metrics"])
        cube = defaultdict(list)
        for seed in SEEDS:
            groups = defaultdict(lambda:defaultdict(list))
            path = f"predictions/{stage}/{seed}_{word}.jsonl.gz"
            pred = rowfile(path)
            assert {r["id"] for r in pred}==set(truth)
            for r in pred:
                g,n,annotations = truth[r["id"]]
                buf = defaultdict(list)
                rank = {m:np.array(r["ranks"][m]) for m in method_names}
                for mat in rank.values():
                    assert mat.shape==(len(annotations),n) and np.all(np.sort(mat,axis=1)==np.arange(n))
                for j,(gold,cold,choice) in enumerate(annotations):
                    result = np.array([scores(rank[m][j],gold) for m in method_names])
                    for subset in ("all","cold" if cold else "seen",choice.lower()):
                        buf[subset].append(result)
                norders += len(annotations)*len(method_names)
                for sub,series in buf.items():
                    groups[sub][g].append(np.mean(series,axis=0))
            for sub,bygroup in groups.items():
                cube[sub].append(np.stack([np.mean(bygroup[k],axis=0) for k in sorted(bygroup)]))
        for sub,values in cube.items():
            arr = np.stack(values)
            mean = arr.mean(axis=(0,1))
            expected_metrics = np.array([[recorded[sub]["metrics"][m][metric] for metric in ("map","top1","recall3","mrr")] for m in method_names])
            maxerr = max(maxerr,float(np.abs(mean-expected_metrics).max()))
            primary = arr[:,:,:,0]
            all_delta = primary[:,:,method_names.index("r2")][:,:,None]-primary
            groupdelta = all_delta.mean(axis=0)
            gen = np.random.default_rng(7071201)
            selected = gen.integers(0,groupdelta.shape[0],size=(10000,groupdelta.shape[0]))
            ci = np.quantile(groupdelta[selected].mean(axis=1),[.025,.975],axis=0)
            for m,pair in recorded[sub]["r2_minus"].items():
                i = method_names.index(m)
                maxerr = max(maxerr,abs(groupdelta[:,i].mean()-pair["delta"]),
                    float(np.abs(ci[:,i]-pair["ci95"]).max()),float(np.abs(all_delta[:,:,i].mean(axis=1)-pair["seed_deltas"]).max()))
    assert maxerr < 1e-10,maxerr
    return {"full_rankings_recomputed":norders,"max_metric_or_interval_error":float(maxerr)}

def main():
    decision = read("decision.json")
    manifest = read("manifest.json")["files"]
    for f,expected in manifest.items():
        assert filehash(R/f)==expected,f
    for f,expected in read("preanalysis_commitment.json")["sha256"].items():
        assert filehash(R/f)==expected,f
    d,truth = dataset_checks(decision["decisions"])
    for s in PHASES[4:]:
        if s not in truth:
            assert not (R/"data"/s).exists() and not (R/"predictions"/s).exists()
    evaluated = {s:evaluate(s,t) for s,t in truth.items()}
    train = read("checkpoints/seal.json")
    assert not train["access"]["denied"] and len(train["seeds"])==5
    for f in train["access"]["opened_round_paths"]:
        assert not f.startswith(("acquisition/","data/dev/","data/confirm","predictions/"))
    for stage in truth:
        pred = read("predictions/"+stage+"/seal.json")
        assert not pred["access"]["denied"] and not any("/labels." in f for f in pred["access"]["opened_round_paths"])
        assert not read("results/"+stage+".json")["access"]["denied"]
        assert pred["utc"] < read("results/"+stage+".json")["utc"]
    result = {"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"server_manifest_files":len(manifest),
              "source_and_fit_signatures_verified":True,"reconstructed_from_author_offsets":d,"verification":evaluated,
              "training_and_prediction_access_verified":True,"confirmation_opened":decision["confirmation_opened"]}
    with (R/"desktop_verification.json").open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))

if __name__=="__main__":
    main()
