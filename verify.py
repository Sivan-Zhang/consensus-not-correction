"""Cross-check independent archived tables against the numerical panel. Standard library only."""
from pathlib import Path
import csv
import gzip
import json
from statistics import mean, correlation
from collections import defaultdict
import re

root = Path(__file__).resolve().parent

def rows(name):
    with (root/name).open(encoding="utf-8-sig",newline="") as fh:
        yield from csv.DictReader(fh)

if not __debug__:
    raise SystemExit("Run verify.py without -O to enable the checks.")
if not (root/"results/results.csv").is_file():
    raise SystemExit("Run python paired.py first.")

data = {}
for r in rows("data/measurements.csv"):
    key = (r["model"],r["root"],r["condition"],r["agent"],r["round"],r["arm"])
    assert key not in data
    data[key] = float(r["stance"])
assert len(data)==24624
pairs_by_model = defaultdict(list)
seen = set()
n = 0
for r in rows("data/call_level_orig_vs_replay.csv"):
    key = (r["model"],r["root"],r["cond"],r["agent"],r["round"])
    a,b = ("D","A0") if r["process"]=="discussion" else ("R","R0")
    assert data[key+(a,)]==float(r["orig"]) and data[key+(b,)]==float(r["replay"])
    assert (key,a) not in seen
    seen.add((key,a))
    pairs_by_model[r["model"]].append((float(r["orig"]),float(r["replay"])))
    n+=1
assert n==7776
print("S12  model, n, exact, within 0.5, Pearson r")
for model, pairs in sorted(pairs_by_model.items()):
    x,y = zip(*pairs)
    print(model,len(pairs),f"{mean(i==j for i,j in pairs):.1%}",
          f"{mean(abs(i-j)<=0.5 for i,j in pairs):.1%}",f"{correlation(x,y):.3f}")
records = {}
december_jsonl = root/"data/december_retained.jsonl"
december_fh = (
    december_jsonl.open(encoding="utf8")
    if december_jsonl.is_file()
    else gzip.open(root/"data/december_retained.jsonl.gz", "rt", encoding="utf-8")
)
with december_fh as fh:
    for line in fh:
        x=json.loads(line)
        m=next(k for k in ("deepseek","glm","qwen","kimi") if k in x["model_requested"].lower())
        md=x["metadata"]
        rd=md.get("round") or md.get("measurement_after_round") or int(md["stage"][1])-1
        k=(m,md["root_id"],md["info_condition"],md["agent_id"],str(rd),x["arm"])
        assert k not in records and data[k]==x["parsed_response"]["stance"]
        records[k]=x["messages"]
assert len(records)==15552
for k,msg in records.items():
    if k[-1] not in ("A1","A2"):
        continue
    base=records[k[:-1]+("R0" if k[-1]=="A1" else "A0",)]
    assert msg[:-1]==base[:-1]
    ref=records[k[:-1]+("A0",)][-1]["content"]
    before=re.findall(r"^- Round (\d+), Agent_\d+: (.*)$",ref,re.M)
    after=re.findall(r"^- Round (\d+) note: (.*)$",msg[-1]["content"],re.M)
    assert before==after and len(before)==4*int(k[-2])
correct=defaultdict(list)
for r in rows("data/discussion_reflection_root_contrasts.csv"):
    correct[int(r["round"]),r["model"],r["direction"]].append(float(r["d_abs_discussion_better"]))
results={(int(r["round"]),r["metric"]):float(r["estimate"]) for r in rows("results/results.csv") if r["scope"]=="pool"}
for rd in (1,2,3):
    value=mean(mean(v) for k,v in correct.items() if k[0]==rd)
    assert abs(value-results[rd,"C_D-R"])<1e-6
    print("Original correction, round",rd,round(value,6))
ratings={(r["reviewer"],r["packet"]):r for r in rows("data/ratings.csv")}
assert len(ratings)==72
for field in ["direction","quality","credibility","tone","understandable","problem"]:
    pairs=[(x[field],ratings["2",k][field]) for (reviewer,k),x in ratings.items() if reviewer=="1"]
    assert len(pairs)==36
    ordinal = field not in ("understandable", "problem")
    def distance(a,b):
        return abs(int(a)-int(b)) if ordinal else int(a!=b)
    observed = mean(distance(a,b) for a,b in pairs)
    expected = mean(distance(a,b) for a,_ in pairs for _,b in pairs)
    kappa = f"{1-observed/expected:.3f}" if expected else "undefined"
    within = f"{mean(distance(a,b)<=1 for a,b in pairs):.1%}" if ordinal else "-"
    print("S7",field,f"exact {mean(a==b for a,b in pairs):.1%}",
          "within one",within,"kappa",kappa)
print("Panel, archived contrasts, replay pairs and control transcript checks passed.")
