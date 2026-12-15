"""CPU reference oracle for Atlas/Zaolang camera metadata, not a world-model prediction."""
import math
def inspect_shots(plan):
    if plan.get("schema")!="bitstar.zaolang-shots.v1": raise ValueError("invalid shot list")
    shots=plan.get("shots",[])
    if not shots: raise ValueError("empty plan")
    last=None;rows=[];seen=set()
    for shot in shots:
        idx=shot["index"];c=shot["camera"];e=c["extrinsics"];i=c["intrinsics"];p=e["position"];q=e["quaternion"]
        if idx in seen or not isinstance(idx,int) or idx<0 or not all(math.isfinite(x) for x in p+q) or len(p)!=3 or len(q)!=4 or abs(math.hypot(*q)-1)>.001 or e["coordinateSystem"] not in ("rub","rdf"): raise ValueError("invalid camera")
        if (i["width"],i["height"]) not in [(1280,720),(720,1280),(960,720),(528,704)] or not all(math.isfinite(i[k]) for k in ("fx","fy","cx","cy")) or min(i["fx"],i["fy"])<=0: raise ValueError("bad intrinsics")
        seen.add(idx);step=angle=None
        if last:
            lp,lq,axes=last
            if axes!=e["coordinateSystem"]: raise ValueError("mixed camera basis requires explicit conversion")
            step=math.dist(lp,p);dot=abs(sum(a*b for a,b in zip(lq,q)));angle=2*math.degrees(math.acos(min(1,dot)))
        rows.append({"index":idx,"translation_scene_units":step,"rotation_degrees":angle})
        last=(p,q,e["coordinateSystem"])
    return {"measurement":"camera-metadata-only","shots":rows,"physical_consistency_verified":False}
