"""Check independently produced prediction and metric tables against this release."""
import argparse
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent

def compare(original,replayed,relative):
    expected=pd.read_csv(original/relative)
    actual=pd.read_csv(replayed/relative)
    pd.testing.assert_frame_equal(expected,actual,check_exact=False,atol=1e-9,rtol=1e-8)
    return {"file":str(relative),"rows":len(expected),"columns":len(expected.columns)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",type=Path,help="Result directory from an independent run")
    p.add_argument("--reference",type=Path,default=HERE/"results")
    p.add_argument("--ribeiro-replay",type=Path,help="Optional published_ribeiro/results from a separate extraction")
    args=p.parse_args()
    rows=[]
    for stage in ("validation","internal","external","multirhythm/internal","multirhythm/external","waveform_controls"):
        for filename in ("metrics.csv","predictions.csv"):
            rows.append(compare(args.reference,args.replay,Path(stage)/filename))
    for stage in ("internal","external","multirhythm/internal","multirhythm/external"):
        rows.append(compare(args.reference,args.replay,Path(stage)/"paired.csv"))
    if args.ribeiro_replay:
        for name in ("metrics.csv","internal_predictions.csv","external_predictions.csv"):
            rows.append(compare(HERE/"published_ribeiro/results",args.ribeiro_replay,Path(name)))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Matched {len(rows)} equivalence checks at atol=1e-9, rtol=1e-8.")
