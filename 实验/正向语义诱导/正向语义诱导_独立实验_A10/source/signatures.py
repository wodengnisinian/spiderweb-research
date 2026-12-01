from collections import defaultdict
from functools import lru_cache
import hashlib
import numpy as np

@lru_cache(maxsize=200000)
def wordhash(w):return int.from_bytes(hashlib.blake2b(w.encode(),digest_size=8).digest(),"little")
def shingles(w):
    if len(w)<5:return np.zeros(0,dtype=np.uint64)
    t=np.fromiter((wordhash(x) for x in w),dtype=np.uint64,count=len(w))
    v=t[:-4].copy()
    for k in range(1,5):v=v*np.uint64(1099511628211)+t[k:len(t)-4+k]
    return np.unique(v)
class Index:
    def __init__(self,threshold):
        self.t=threshold
        self.post=defaultdict(list)
        self.arrays=[]
        self.keys=[]
    def prefix(self,g):
        return g[:len(g)+1-(self.t*len(g)+99)//100]
    def add(self,g,ident):
        if len(g):
            n=len(self.arrays)
            for h in self.prefix(g):self.post[int(h)].append(n)
            self.arrays.append(g)
            self.keys.append(ident)
    def matches(self,g,first=False):
        out=[]
        if not len(g):return out
        candidates={j for h in self.prefix(g) for j in self.post.get(int(h),())}
        for j in candidates:
            b=self.arrays[j]
            if 100*min(len(b),len(g))<self.t*max(len(b),len(g)):continue
            n=np.intersect1d(b,g,assume_unique=True).size
            if 100*n>=self.t*(len(b)+len(g)-n):
                out.append(self.keys[j])
                if first:break
        return out
