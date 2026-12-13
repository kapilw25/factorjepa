"""Word check: prints every word run removed or added between a raw OpenReview paste and its formatted copy.
    python3 -I overleaf/official_review/check_review_words.py <raw paste> <formatted .md>
"""
import re, sys, difflib
def toks(p):
    t=open(p,encoding='utf-8').read()
    t=re.sub(r'\[([^\]]*)\]\([^)]*\)',r'\1',t)  # md links -> label
    return re.findall(r"\w+",t)
a,b=toks(sys.argv[1]),toks(sys.argv[2])
sm=difflib.SequenceMatcher(None,a,b,autojunk=False)
for op,i1,i2,j1,j2 in sm.get_opcodes():
    if op=='equal': continue
    print(f"{op:8s} REMOVED: {' '.join(a[i1:i2])[:160]!r}\n         ADDED:   {' '.join(b[j1:j2])[:160]!r}")
