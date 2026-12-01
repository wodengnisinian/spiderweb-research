"""Prospectively sampled records. Generation and scoring consume no external dataset."""
import hashlib
import itertools
import json
import random
import secrets
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROLES = (
    (("护封","外封"),("扉页","衬页"),("书脊","脊面")),
    (("门厅","前厅"),("侧馆","偏馆"),("展台","台面")),
)
YES = ("须核验","列入筛选","作为条件")
NO = ("供参照","仅备注","不参与筛选")
DOC = (
    ("{r} 登记 图案 {v}", "登记 {v} 于 {r}", "{r} 的 印记 是 {v}"),
    ("图案 {v} 见于 {r}", "在 {r} 记有 {v}", "{r} 记载 图案 {v}"),
    ("{v} 是 {r} 的 印记", "在 {r} 登记 图案 {v}", "登记 于 {r} 的 是 {v}"),
    ("{r} 所记 是 {v}", "{v} 记载 于 {r}", "印记 在 {r} 为 {v}"),
)
ASK = (
    ("{s} {r} 的 图案 {v}", "{r} 记为 {v} 此项 {s}", "{v} 对应 {r} 此项 {s}"),
    ("此项 {s} {v} 对应 {r}", "{r} 的 {v} {s}", "{s} 登记 于 {r} 的 {v}"),
    ("图案 {v} 于 {r} 此项 {s}", "{s} 图案 {v} 所在 {r}", "{r} 记载 {v} 此项 {s}"),
    ("{r} 所记 {v} 此项 {s}", "此项 {s} 在 {r} 的 {v}", "{v} 于 {r} {s}"),
)
SPLITS = {"train":(480,12,0),"dev":(160,12,1),"confirm_a":(240,12,2),"confirm_b":(240,24,3)}
def dumpx(p,value):
    with p.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def nonce(x):
    return "印"+f"{x:016x}"
def make_doc(rng, split, idx, n, style):
    genre=idx%2
    roles=ROLES[genre]
    values=[nonce(rng.getrandbits(64)) for _ in range(5)]
    desired=tuple(rng.sample(values,3))
    true=[]
    for k in range(3):
        vals=list(desired); vals[k]=rng.choice([v for v in values if v!=desired[k]])
        true.append(tuple(vals))
    decoys=[r for r in itertools.product(values,repeat=3) if sum(a==b for a,b in zip(r,desired))<2]
    while True:
        triples=true+rng.sample(decoys,n-3)
        if {v for row in triples for v in row} == set(values):
            break
    rng.shuffle(triples)
    cards=[]
    for triple in triples:
        chunks=[rng.choice(DOC[style]).format(r=rng.choice(aliases),v=v) for aliases,v in zip(roles,triple)]
        for _ in range(rng.randrange(3)):
            chunks.append(f"{rng.choice(('校对号','存档号','批注栏'))} 登记 {rng.choice(values)}")
        rng.shuffle(chunks)
        cards.append("；".join(chunks))
    # Scope changes only. The three renditions have exactly the same bag of tokens.
    perm=rng.sample(range(3),3)
    layouts=[rng.choice(ASK[style]) for _ in roles]
    aliases=[rng.choice(ali) for ali in roles]
    yes,no=rng.choice(YES),rng.choice(NO)
    qs=[]; labels=[]
    for skip in range(3):
        qs.append("；".join(layouts[k].format(s=no if k==skip else yes,r=aliases[k],v=desired[k]) for k in perm))
        labels.append(triples.index(true[skip]))
    # Randomize question order so its array index cannot identify the ignored slot.
    order=rng.sample(range(3),3)
    return {"id":f"{split}-{rng.getrandbits(128):032x}","genre":genre,"cards":cards,
            "questions":[qs[i] for i in order]},[labels[i] for i in order]
def oracle(doc):
    aliases={w:k for k,words in enumerate(ROLES[doc["genre"]]) for w in words}
    def decode(clause):
        tokens=clause.split()
        role=[aliases[w] for w in tokens if w in aliases]
        code=[w for w in tokens if len(w)==17 and w.startswith("印")]
        assert len(role)<=1 and len(code)==1
        return (role[0],code[0]) if role else None
    rows=[dict(pair for c in card.split("；") if (pair:=decode(c)) is not None) for card in doc["cards"]]
    assert all(len(r)==3 for r in rows)
    labels=[]
    for q in doc["questions"]:
        pairs=[decode(c) for c in q.split("；") if set(c.split())&set(YES)]
        assert len(pairs)==2
        hits=[j for j,r in enumerate(rows) if all(r[k]==v for k,v in pairs)]
        assert len(hits)==1
        labels.append(hits[0])
    assert len(set(labels))==3
    bags=[Counter(q.replace("；"," ").split()) for q in doc["questions"]]
    assert bags[0]==bags[1]==bags[2]
    return labels
def generate(split):
    directory=ROOT/"data"/split
    directory.mkdir(parents=True,exist_ok=False)
    seed=secrets.randbits(128);rng=random.Random(seed)
    dumpx(directory/"generation.json",{"split":split,"os_seed":str(seed),"design":"A01"})
    count,n,style=SPLITS[split]
    with (directory/"inputs.jsonl").open("x",encoding="utf-8",newline="\n") as a,(directory/"labels.jsonl").open("x",encoding="utf-8",newline="\n") as b:
        for i in range(count):
            doc,gold=make_doc(rng,split,i,n,style)
            assert oracle(doc)==gold
            a.write(json.dumps(doc,ensure_ascii=False)+"\n");b.write(json.dumps({"id":doc["id"],"gold":gold})+"\n")
def read(split):
    d=ROOT/"data"/split
    with (d/"inputs.jsonl").open(encoding="utf-8") as a,(d/"labels.jsonl").open(encoding="utf-8") as b:
        out=[]
        for la,lb in zip(a,b,strict=True):
            doc,y=json.loads(la),json.loads(lb)
            assert doc["id"]==y["id"]
            out.append((doc,y["gold"]))
    return out
def audit(splits):
    seen={k:set() for k in ("id","cards","questions","nonce")}; results={}
    for s in splits:
        local={k:set() for k in seen}
        for doc,y in read(s):
            assert oracle(doc)==y
            local["id"].add(doc["id"]);local["cards"].update(doc["cards"]);local["questions"].update(doc["questions"])
            local["nonce"].update(t for row in doc["cards"] for t in row.replace("；"," ").split() if len(t)==17 and t.startswith("印"))
        assert len(local["id"])==SPLITS[s][0] and len(local["nonce"])==5*SPLITS[s][0]
        results[s]={k:len(local[k]&seen[k]) for k in local}
        assert not any(results[s].values())
        for k in seen:seen[k].update(local[k])
    return results
