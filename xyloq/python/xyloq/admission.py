"""Structural requests. A passing probe never authorizes a device."""
from .dispatch import NONE,binding
from .validate import check,exact,integer,replacement,vector,Policy,state_bounds,size


def group(graph,entries):
    check(vector(entries) and len(set(entries))==len(entries),"reset entries")
    states=set()
    for k in entries:
        check(k in graph["entries"],"unknown entry")
        e=graph["entries"][k]
        states.update(e["read"]+e["write"])
    return states


def state_ports(g,entry,fn,slots,inputs,outputs):
    check(entry in g["entries"],"missing entry")
    e=g["entries"][entry]
    check(e["fn"]==fn,"entry function")
    for args,ports,effect in ((inputs,"in","read"),(outputs,"out","write")):
        for slot,key in zip(args[len(e[ports]):],e[effect],strict=True):
            dtype,shape,_=g["states"][key]
            capacity=size(dtype,state_bounds(shape)[1])
            # A permanently empty state still has a positive reservation.
            check(slots[slot].length==max(1,capacity),"state capacity")


def simultaneous(plan,chosen):
    """Collapse identical spans, then sweep across independent placements."""
    slots=plan["slots"]
    patched={p.image for p in plan["patches"]}
    ranges={}
    tables=set()
    for key,inputs,outputs,steps in chosen:
        used=set(inputs+outputs)
        rebound=set()
        for engine,reads,writes,_,detail in steps:
            used.update(reads+writes)
            if engine==0:
                _,table,members=detail
                if table!=NONE:
                    tables.add(table)
                    rebound.update(i for i,_,_ in plan["tables"][table][0][1])
                used.update(i for member in members for _,i,_ in member.phases)
        for i in used|rebound:
            s=slots[i]
            region=(*s[:3],s.offset,s.offset+s.length)
            fixed=s.row if i not in patched and i not in rebound else ""
            if region not in ranges:
                ranges[region]=(key,fixed)
                continue
            other,row=ranges[region]
            same=row if row==fixed else ""
            check(key==other or same,"simultaneous byte use")
            ranges[region]=(key if key==other else None,same)
    prev=None
    for region,(key,_) in sorted(ranges.items()):
        domain,start,end=region[:3],region[3],region[4]
        if prev==domain and start<stop:
            check(key is not None and owner==key,"simultaneous overlap")
            stop=max(stop,end)
        else:
            prev,owner,stop=domain,key,end
    return tables


def probe(file, request):
    graph=file.m["graph"]
    if "reset" in request:
        exact(request,"reset")
        return group(graph,request["reset"])
    if "state" in request:
        exact(request, "state dtype shape")
        check(request["state"] in graph["states"],"unknown state")
        replacement(graph["states"][request["state"]],request["dtype"],vector(request["shape"]))
        return
    exact(request,"program variants keys measurement"+(" entry" if "entry" in request else ""))
    name=request["program"]
    check(name in file.dispatch,"unknown program")
    program=file.m["programs"][name]
    plan=file.dispatch[name]
    check(type(request["measurement"]) is bool,"measurement permission")
    if program["promise"] is None and not request["measurement"]:raise Policy("unpromised program")
    variants={v[0]:v for v in plan["variants"]}
    keys=vector(request["variants"])
    check(keys and all(integer(k,0,NONE) and k in variants for k in keys) and len(keys)==len(set(keys)),"variant selection")
    chosen=[variants[k] for k in keys]
    if "entry" in request:
        for _,inputs,outputs,_ in chosen:
            state_ports(graph,request["entry"],program["fn"],plan["slots"],inputs,outputs)
    tables=simultaneous(plan,chosen)
    for pair in vector(request["keys"]):
        table,key=vector(pair,2)
        check(integer(table,0,NONE) and table in tables and integer(key,0,NONE),"binding table/key")
        binding(plan,table,key)
        tables.remove(table)
    check(not tables,"missing binding key")
