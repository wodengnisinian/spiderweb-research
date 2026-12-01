"""Stable candidate offsets and conservative recovery of verified excerpts."""
from bisect import bisect_right, bisect_left
from functools import lru_cache
import hashlib
import math
import re
import unicodedata

WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*",re.UNICODE)
SIGN=re.compile(r"\w+|[^\w\s]",re.UNICODE)
BREAK=re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9“"(])')
def digest(s):return hashlib.sha256(s.encode("utf8")).hexdigest()
def lf(s):return s.replace("\r\n","\n").replace("\r","\n")
def tokens(s):return [x.group().casefold() for x in WORD.finditer(unicodedata.normalize("NFKC",s))]
def plain(s):return " ".join(tokens(s))
def typed(s):return unicodedata.normalize("NFKC",s).casefold()
def values(s):return tuple(typed(x.group()) for x in SIGN.finditer(s))
def units(text):
    bounds=[]
    for ln in re.finditer(r"[^\n]+",text):
        line=ln.group()
        offsets=[0]+[m.end() for m in BREAK.finditer(line)]+[len(line)]
        combined=[]
        def flush():
            if combined:
                bounds.append((combined[0][0],combined[-1][1],sum(b[2] for b in combined)))
                combined.clear()
        for x,y in zip(offsets,offsets[1:]):
            ws=list(WORD.finditer(line[x:y]))
            if not ws:continue
            for j in range(0,len(ws),96):
                ww=ws[j:j+96]
                lo=ln.start()+x+(0 if j==0 else ww[0].start())
                hi=ln.start()+x+(y-x if j+96>=len(ws) else ws[j+96].start())
                while lo<hi and text[lo].isspace():lo+=1
                while hi>lo and text[hi-1].isspace():hi-=1
                if len(combined)==2 or sum(z[2] for z in combined)+len(ww)>96:flush()
                combined.append((lo,hi,len(ww)))
        flush()
    return bounds

def windows(s):
    w=tokens(s)
    if len(w)<12:return [" ".join(w)]
    size=(len(w)+1)//2
    last=len(w)-size
    return [" ".join(w[j:j+size]) for j in (0,last//2,last)]

class Locator:
    def __init__(self,text):
        self.text=text
        self.tokens=[(v.start(),v.end(),typed(v.group())) for v in SIGN.finditer(text)]
        self.words=[m.start() for m in WORD.finditer(text)]
        self.starts={}
        for j,(_,_,v) in enumerate(self.tokens):self.starts.setdefault(v,[]).append(j)
        self.boundaries=units(text)
        self.begins=[x for x,y,k in self.boundaries]
        self.ends=[y for x,y,k in self.boundaries]
    def locate(self,row):
        quote=lf(row["Annotations"]).strip()
        if len(tokens(quote))<4:return None,"short"
        val=values(quote)
        try:i,j=int(row["Evidence Start"]),int(row["Evidence End"])
        except (ValueError,TypeError):i,j=-1,-1
        if 0<=i<j<=len(self.text):
            for end in (j,min(len(self.text),j+1)):
                if values(self.text[i:end])==val:return (i,end),"offset_verified"
        found=self.text.find(quote)
        if found>=0 and self.text.find(quote,found+1)<0:return (found,found+len(quote)),"unique_verbatim"
        hits=[]
        for ix in self.starts.get(val[0],[]):
            if ix+len(val)>len(self.tokens):continue
            if all(self.tokens[ix+s][2]==v for s,v in enumerate(val)):
                hits.append((self.tokens[ix][0],self.tokens[ix+len(val)-1][1]))
                if len(hits)>1:return None,"ambiguous"
        return (hits[0],"unique_word_punctuation") if hits else (None,"not_aligned")
    def gold(self,span):
        i,j=span
        nw=bisect_left(self.words,j)-bisect_left(self.words,i)
        out=[]
        for n in range(bisect_right(self.ends,i),bisect_left(self.begins,j)):
            a,b,k=self.boundaries[n]
            hits=bisect_left(self.words,min(b,j))-bisect_left(self.words,max(a,i))
            if hits>=3 and (hits*100>=35*nw or hits*100>=35*k):out.append(n)
        return out
