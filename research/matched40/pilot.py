"""Offline plan and guarded local entry points for the 40-step matched pilot."""
import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
from itertools import islice
from pathlib import Path
import random
import runpy
from statistics import mean

from lux_frontier.tinker_backend import load_renderer
from lux_frontier.v2 import rl
from lux_frontier.v2.benchmark import load_tasks, provenance, render, validate_splits, write_envelope, write_json
from lux_frontier.v2.evaluation import evaluate
from lux_frontier.v2.grading import digest, grade, load_envelope, submit

ROOT = Path("outputs/v25/matched40")
DEV = Path("outputs/v23/pilot/manifest.json")
SOURCES = (DEV, Path("outputs/v24/new-train/manifest.json"), Path("outputs/v24/precision-train/manifest.json"))
SCREEN = Path("outputs/v24/optical-screen.json")
BASE_FIXED = Path("outputs/v23/matched/development-fixed-choice/full-logprobs.jsonl")
ARMS = ("yield", "nominal", "random")
STEPS = (10, 20, 30, 40)
FIXED_CAP = 1.758
UPDATE_LIMIT = None
SAMPLED_BASELINE = None
EXTRA_INPUTS = ()
SCHEDULE_SUMMARY = None
EXPLORATION = None
OPTIMIZER_MILESTONES = ()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def settings():
    optical = rl.Settings.model_validate_json(Path("outputs/v24/matched.json").read_text())
    require(optical.groups_per_step == 4 and optical.steps == 6 and optical.matched_attempts
            and optical.shuffle_training and optical.curriculum is None and not optical.mixture.adaptive,
            "V2.4 settings changed")
    train = optical.model_copy(update=dict(steps=40, checkpoint_every=10, eval_every=10,
        eval_briefs=6, ttl_seconds=30*86400, max_completions=3400, budget_usd=33.0))
    sample = rl.Settings.model_validate_json(Path("research/v23-evaluation.json").read_text()).model_copy(
        update=dict(eval_samples=8, max_completions=384, budget_usd=1.60))
    return train, sample


def ancestry(task):
    names = {c["prescription"]["ancestry"] for c in task["candidates"]}
    require(len(names) == 1, "ambiguous ancestry")
    return next(iter(names))


def data():
    dev = load_tasks(DEV, split="development")
    a = load_envelope(DEV,"manifest")
    require(digest(a) == read(Path("research/v23-evidence.json"))["manifest_sha256"], "development freeze changed")
    screened = read(SCREEN)
    train = []
    for source in SOURCES:
        manifest = load_envelope(source,"manifest")
        require(manifest["protocol"] == a["protocol"], "optical protocol changed")
        require(all(r["split"] in ("train","development") for r in manifest["task_index"]),
                "a study input contains a reserved split")
        for t in load_tasks(source,split="train",distribution="capability"):
            s = screened["tasks"].get(t["task_id"])
            g = [grade(t,submit(c["id"]),phase="training") for c in t["candidates"]]
            span = max(x.reward for x in g)-min(x.reward for x in g)
            if s and t["group"] not in screened["disagreements"] and any(x.final_pass for x in g) and span >= .10:
                require(source == DEV or t["group"] in screened["checks"], "missing optical validation")
                train.append(t)
    validate_splits(train+dev)
    require(len(dev)==24 and len({ancestry(t) for t in dev})==6 and len({ancestry(t) for t in train})==3,
            "expected three training and six development lineages")
    require(all(t["yield_target"]==.625 for t in train+dev), "unexpected simulated yield threshold")
    return train, dev, a["protocol"]


@contextmanager
def lock(name):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/f".{name}.lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"{name} is already active") from error
        yield


def schedule_plan(train,s):
    groups = defaultdict(list)
    for t in train:
        groups[ancestry(t)].append(t)
    queues = {name:[] for name in groups}
    early = Counter()
    prior = Counter()
    result = []
    rng = random.Random(s.seed)
    for step in range(s.steps):
        pool = []
        for name, choices in groups.items():
            count = 2 if "Cooke" in name else 3
            for _ in range(count):
                q = queues[name]
                if not q:
                    # Cycle every available brief before reusing it within its lineage.
                    q.extend(choices)
                    rng.shuffle(q)
                    q.sort(key=lambda t: (early[t["task_id"]], prior[t["task_id"]]))
                    q.sort(key=lambda t: t in pool)
                pool.append(q.pop(0))
        require(len({t["task_id"] for t in pool})==8, "repeated brief within a step")
        candidates = []
        for _ in range(24):
            rng.shuffle(pool)
            order = rl.schedule(pool,s.mixture,[],seed=s.seed,step=step,attempts=8)[0]
            prefix = [t for t,_ in order[:s.groups_per_step]]
            score = (sum(early[t["task_id"]]==0 for t in prefix),
                     -sum(early[t["task_id"]] for t in prefix), len({ancestry(t) for t in prefix}),
                     sum(0<t["construction"]["nominally_feasible"]<8 for t in prefix))
            candidates.append((score,[t["task_id"] for t in pool],[[t["task_id"],family] for t,family in order]))
        _, ids, order = max(candidates,key=lambda r:r[0])
        early.update(t for t,_ in order[:s.groups_per_step])
        prior.update(t for t,_ in order)
        result.append(dict(pool=ids, order=order))
    require(len(prior)==len(train), "some qualified training briefs were omitted")
    return result, early, prior


def fingerprint():
    files = [Path(__file__), SCREEN, BASE_FIXED, Path("research/v23-fixed-choice.py"),
             Path("research/v23-evaluation.json"), Path("outputs/v24/matched.json"), *SOURCES, *EXTRA_INPUTS]
    return dict(inputs={str(p):digest(p.read_text()) for p in files}, source=provenance()["source_hashes"])


def fixed_setup(dev):
    old = runpy.run_path("research/v23-fixed-choice.py")
    cases = [old["Case"]("six_lineage_development",t,tuple(
        ids[o:]+ids[:o] for o in (0,4)),{},True) for t in dev
        for ids in [[c["id"] for c in t["candidates"]]]]
    forms, matrix = old["representations"](cases)
    base = rows(BASE_FIXED)
    frozen = {(r["task"],r["order"]):r for r in base if r["policy"]=="untouched"}
    require(len(frozen)==len(matrix)==48, "unexpected fixed-choice baseline coverage")
    require(all(frozen[c.name,o]["task_sha256"]==digest(c.task) and
                frozen[c.name,o]["prompt_tokens_sha256"]==digest(matrix[c.name,o])
                for c in cases for o in (0,4)), "fixed-choice baseline differs from planned prompts")
    return old,cases,forms,matrix


def preflight():
    with lock("preflight"):
        require(not (ROOT/"plan.json").exists(), "preflight already frozen")
        train,dev,protocol = data()
        s,u=settings()
        schedule,early,attempts=schedule_plan(train,s)
        by_id={t["task_id"]:t for t in train}
        # One fixed brief per lineage, chosen by task ID hash only.
        sentinels=[min((t for t in dev if ancestry(t)==name),key=lambda t:digest(t["task_id"]))
                   for name in sorted({ancestry(t) for t in dev})]
        _,renderer=load_renderer()
        lengths=[]
        for step,entry in enumerate(schedule):
            for index,(name,_) in enumerate(entry["order"]):
                task=by_id[name]
                c=list(task["candidates"])
                random.Random(rl.seed_for(s.seed,"training-order",step,index,name)).shuffle(c)
                prompt=render(dict(task,candidates=c),s.representation,format_example=s.format_example)
                lengths.append(len(renderer.build_generation_prompt([{"role":"user","content":prompt}]).to_ints()))
        require(max(lengths)<=s.max_prompt_tokens, "scheduled prompt exceeds cap")
        t=rl.training_plan(s,len(sentinels),update_limit=UPDATE_LIMIT,optimizer_milestones=OPTIMIZER_MILESTONES)
        v=rl.estimate(u,groups=0,other_samples=len(dev)*len(u.position_offsets)*u.eval_samples)
        rl.enforce(t,s)
        rl.enforce(v,u)
        old,cases,forms,matrix=fixed_setup(dev)
        old["quote"].__globals__["POLICIES"]=("yield",)
        f=old["quote"](cases,forms,matrix)
        require(f["application_3x_uncached_usd"]<=FIXED_CAP, "fixed-choice budget exceeded")
        sampled_policies = len(ARMS) + (SAMPLED_BASELINE is None)
        if SAMPLED_BASELINE is not None:
            cached = load_envelope(SAMPLED_BASELINE, "run")
            require(cached["status"] == "completed" and cached["sampled_completions"] == v["maximum_sampled_completions"]
                    and cached["settings"] == u.model_dump(mode="json") and cached["checkpoint"] is None
                    and cached["inputs"] == [digest(task) for task in dev], "sampled baseline does not match")
        cap=3*s.budget_usd+sampled_policies*u.budget_usd+3*FIXED_CAP
        require(cap<=120, "combined application cap exceeds $120")
        counts=Counter(ancestry(by_id[n]) for n in attempts.elements())
        stat=dict(qualified=len(train), qualified_by_ancestry=dict(Counter(map(ancestry,train))),
                  distinct_in_first_four=len(early), attempts_by_ancestry=dict(counts),
                  max_prompt_tokens=max(lengths), briefs_with_separated_nominal_labels=sum(
                      0<t["construction"]["nominally_feasible"]<8 for t in train))
        if SCHEDULE_SUMMARY:
            stat.update(SCHEDULE_SUMMARY(train,schedule))
        p=dict(settings=s.model_dump(mode="json"), update_limit=UPDATE_LIMIT, fingerprint=fingerprint(),protocol=protocol,dev_digests=[digest(t) for t in dev],
               train_digests=[digest(t) for t in train], schedule=schedule,sentinels=[t["task_id"] for t in sentinels],
               coverage=stat, training_plan_per_arm=t, unrestricted_plan_per_policy=v,fixed_plan_per_arm=f,
               application_estimate=round(3*t["budget_estimate_usd"]+sampled_policies*v["budget_estimate_usd"]+
                                         3*f["application_3x_uncached_usd"],8), application_cap=cap)
        if EXPLORATION is not None:
            p["exploration"] = EXPLORATION
        if OPTIMIZER_MILESTONES:
            p["optimizer_milestones"] = list(OPTIMIZER_MILESTONES)
        write_envelope(ROOT/"plan.json",p,"plan")
        print(json.dumps({k:p[k] for k in ("coverage","training_plan_per_arm","unrestricted_plan_per_policy",
                                          "fixed_plan_per_arm","application_estimate","application_cap")},indent=2))


def frozen():
    p=load_envelope(ROOT/"plan.json","plan")
    require(p["fingerprint"]==fingerprint() and p["application_cap"]<=120, "preflight or code changed")
    train,dev,_=data()
    require([digest(t) for t in train]==p["train_digests"] and [digest(t) for t in dev]==p["dev_digests"],
            "frozen inputs changed")
    return p,train,dev


def history(arm):
    parent=ROOT/"training"/arm
    dirs=sorted(parent.glob("attempt-*"))
    records=[]
    for folder in dirs:
        file=folder/"run.json"
        if file.exists():
            records.append((file,load_envelope(file,"run")))
        else:
            require(folder==dirs[-1], "reserved attempt has no ledger; review before proceeding")
    return dirs,records


def recoverable(run):
    return run["checkpoints"][-1] if run["checkpoints"] else run.get("original_checkpoint")


def check_expiry(checkpoint):
    expires=datetime.fromisoformat(checkpoint["created_utc"])+timedelta(seconds=checkpoint["ttl_seconds"])
    require(expires>datetime.now(timezone.utc), "checkpoint TTL has elapsed")


def training(arm,resume):
    with lock(f"train-{arm}"):
        p,train,dev=frozen()
        s=settings()[0].model_copy(update={"mode":arm})
        valid={t["task_id"]:t for t in train}
        dev=[t for t in dev if t["task_id"] in p["sentinels"]]
        original=rl.schedule
        for i, entry in enumerate(p["schedule"]):
            pool=[valid[n] for n in entry["pool"]]
            got=original(pool,s.mixture,[],seed=s.seed,step=i,attempts=s.max_attempts_per_step)[0]
            require([[t["task_id"],f] for t,f in got]==entry["order"], "schedule no longer reproduces")

        def scheduled(tasks,config,history,*,seed,step,attempts):
            pool=[valid[n] for n in p["schedule"][step]["pool"]]
            return original(pool,config,history,seed=seed,step=step,attempts=attempts)

        dirs,records=history(arm)
        old_path=None
        if resume:
            require(records and len(dirs)==len(records), "resume needs a complete prior ledger")
            old_path,old=records[-1]
            checkpoint=recoverable(old)
            require(old["status"] not in ("completed","no_learning_signal") and checkpoint and checkpoint["step"]<s.steps,
                    "arm is finished or lacks a recoverable intermediate checkpoint")
            check_expiry(checkpoint)
            remaining=s.steps-checkpoint["step"]
            updates=remaining if UPDATE_LIMIT is None else min(remaining,UPDATE_LIMIT-checkpoint["optimizer_updates_total"])
            evaluations=1+sum(i%s.eval_every==0 or i==s.steps for i in range(checkpoint["step"]+1,s.steps+1))
            quote=rl.estimate(s,groups=remaining*s.max_attempts_per_step,updates=updates,
                              other_samples=evaluations*len(dev)*len(s.position_offsets)*s.eval_samples,
                              probes=4,checkpoints=len(STEPS)+len(OPTIMIZER_MILESTONES))
            require(old["estimated_token_spend_usd"]+old.get("prior_estimated_token_spend_usd",0)
                    +quote["budget_estimate_usd"]<=s.budget_usd and
                    old["sampled_completions"]+old.get("prior_sampled_completions",0)
                    +quote["maximum_sampled_completions"]<=s.max_completions,
                    "remaining resume budget is insufficient; no calls started")
        else:
            require(not dirs,"arm already started; use explicit resume")
        folder=ROOT/"training"/arm/f"attempt-{len(dirs)+1:03d}"
        folder.mkdir(parents=True,exist_ok=False)
        rl.schedule=scheduled
        try:
            result=asyncio.run(rl.train(s,train,dev,folder/"run.json",resume=old_path,save_scheduled=True,
                                        update_limit=UPDATE_LIMIT,exploration=p.get("exploration"),
                                        optimizer_milestones=p.get("optimizer_milestones",())))
        finally:
            rl.schedule=original
        require(result["status"] in ("completed","no_learning_signal"),f"training ended with {result['status']}")
        print(result["status"],folder/"run.json")


def retained(arm, include_groups=False):
    _, records=history(arm)
    checkpoints, diagnostics, steps, journals = {},{},{},{}
    for path,run in records:
        cutoff=(run.get("original_checkpoint") or {}).get("step",0)
        checkpoints={i:v for i,v in checkpoints.items() if i<=cutoff}
        diagnostics={i:v for i,v in diagnostics.items() if i<=cutoff}
        steps={i:v for i,v in steps.items() if i<=cutoff}
        journals={i:v for i,v in journals.items() if i<=cutoff}
        checkpoints.update({v["step"]:v for v in run["checkpoints"]})
        diagnostics.update({v["step"]:v for v in run["evaluations"]})
        steps.update({v["step"]:v for v in run["steps"]})
        log=path.parent/run["group_journal"]
        if include_groups and run["group_count"]:
            # The writer appends a complete row before publishing group_count.
            with log.open() as stream:
                committed=[json.loads(line) for line in islice(stream,run["group_count"])]
            require(len(committed)==run["group_count"], "committed group journal is incomplete")
            for row in committed:
                if row["phase"]=="training":
                    journals.setdefault(row["step"],[]).append(row)
    return records,checkpoints,diagnostics,steps,journals


def evaluation_dose():
    if not OPTIMIZER_MILESTONES:
        return None
    common = set(OPTIMIZER_MILESTONES)
    for arm in ARMS:
        records, checkpoints, *_ = retained(arm)
        require(records and records[-1][1]["status"] in ("completed","no_learning_signal")
                and set(STEPS) <= checkpoints.keys(), "all three arms must complete before evaluation")
        common.intersection_update(c.get("optimizer_milestone") for c in checkpoints.values())
    return max(common, default=None)


def final_checkpoint(arm):
    records,checkpoints,*_=retained(arm)
    require(records and records[-1][1]["status"] in ("completed","no_learning_signal") and
            all(step in checkpoints for step in STEPS),"arm needs all scheduled checkpoints")
    dose=evaluation_dose()
    if OPTIMIZER_MILESTONES:
        require(dose is not None, "no shared optimizer milestone reached; no evaluation calls started")
        checkpoint=next(c for c in checkpoints.values() if c.get("optimizer_milestone")==dose)
    else:
        checkpoint=checkpoints[STEPS[-1]]
    check_expiry(checkpoint)
    return checkpoint["sampler_weights"]


def final_eval(method,arm):
    with lock(f"eval-{method}-{arm}"):
        p,_,dev=frozen()
        folder=ROOT/"evaluation"/f"{method}-{arm}"
        require(not folder.exists(),"evaluation output already reserved; no automatic retry")
        if method=="fixed":
            checkpoint=final_checkpoint(arm)
            old,cases,forms,matrix=fixed_setup(dev)
            old["execute"].__globals__["POLICIES"]=(arm,)
            quote=old["quote"](cases,forms,matrix)
            require(quote==p["fixed_plan_per_arm"] and quote["application_3x_uncached_usd"]<=FIXED_CAP,
                    "fixed-choice token quote changed")
            folder.mkdir(parents=True,exist_ok=False)
            write_json(folder/"reservation.json",dict(quote,budget_estimate_usd=quote["application_3x_uncached_usd"]))
            asyncio.run(old["execute"](cases,{arm:checkpoint},forms,matrix,folder))
        else:
            checkpoint=None if arm=="untouched" else final_checkpoint(arm)
            u=settings()[1]
            folder.mkdir(parents=True,exist_ok=False)
            write_json(folder/"reservation.json",p["unrestricted_plan_per_policy"])
            result=asyncio.run(rl.inference(u,dev,folder/"run.json",checkpoint=checkpoint))
            require(result["status"]=="completed","unrestricted evaluation failed")


def monitor():
    p=load_envelope(ROOT/"plan.json","plan")
    budget=0
    for arm in ARMS:
        dirs,recs=history(arm)
        if not recs:
            print(arm, "reserved before ledger creation" if dirs else "unstarted")
            continue
        last=recs[-1][1]
        spent=sum(v["estimated_token_spend_usd"] for _,v in recs)+p["training_plan_per_arm"]["storage_reserve_usd"]
        budget+=spent
        print(f"{arm} {last['status']}  step {max((s['step'] for s in last['steps']),default=(last.get('original_checkpoint') or {}).get('step',0))}/{STEPS[-1]}"
              f"  this segment {last['attempted']} attempted, {last['accepted']} accepted"
              f"  {(last.get('original_checkpoint') or {}).get('optimizer_updates_total',0)+last['optimizer_updates']} optimizer updates"
              f"  cumulative ${spent:.4f} across {len(recs)} ledger(s)")
    for folder in sorted((ROOT/"evaluation").glob("*")):
        receipt=folder/"reservation.json"
        if not receipt.exists():
            # A crash between directory creation and writing the reservation precedes provider use.
            print(folder.name,"reserved before ledger creation")
            continue
        quote=read(receipt)
        if (folder/"run.json").exists():
            run=load_envelope(folder/"run.json","run")
            budget+=run["estimated_token_spend_usd"]
            print(folder.name,run["status"],f"${run['estimated_token_spend_usd']:.4f}")
        else:
            budget+=quote["budget_estimate_usd"]
            completed=folder/"results.json"
            print(folder.name,"complete" if completed.exists() else "incomplete",
                  f"${quote['budget_estimate_usd']:.6f} reserved")
    print(f"Accounted or reserved ${budget:.4f}  |  planned maximum ${p['application_cap']:.3f}  |  approved only when you execute")


def intermediate(arm):
    for key in ((arm,) if arm else ARMS):
        _,checkpoints,evals,*_=retained(key)
        print(json.dumps(dict(arm=key,checkpoints=sorted(checkpoints),checks=[evals[i] for i in sorted(evals)])))


def fixed_report(dev):
    all_rows=defaultdict(list)
    hashes={(r["task"],r["order"]):r["prompt_tokens_sha256"] for r in rows(BASE_FIXED) if r["policy"]=="untouched"}
    tasks={t["task_id"]:t for t in dev}
    for arm in ("untouched",*ARMS):
        if arm=="untouched":
            records=[r for r in rows(BASE_FIXED) if r["policy"]==arm]
        else:
            folder=ROOT/"evaluation"/f"fixed-{arm}"
            require((folder/"results.json").is_file(), f"missing completed fixed scoring for {arm}")
            records=rows(folder/"full-logprobs.jsonl")
        require(len(records)==48 and {(r["task"],r["order"]) for r in records}==set(hashes), "incomplete fixed-choice matrix")
        for r in records:
            task=tasks[r["task"]]
            require(r["policy"]==arm and r["task_sha256"]==digest(task)
                    and r["prompt_tokens_sha256"]==hashes[task["task_id"],r["order"]], "scoring provenance mismatch")
            grades=[grade(task,submit(i),phase="development") for i in range(1,9)]
            stats=r["by_form"]["two_forms"]
            i=max(range(8),key=stats["normalized_choice_probabilities"].__getitem__)
            winner=grades[i]
            oracle=max(g.reward for g in grades)
            values=dict(expected_reward=stats["expected_reward"],expected_yield=stats["expected_simulated_yield"],
                expected_regret=stats["expected_oracle_regret"],expected_pass=stats["expected_pass"],
                oracle_mass=stats["oracle_choice_mass"],canonical_mass=stats["canonical_mass"],
                ranking_agreement=stats["reward_pair_concordance"],argmax_reward=winner.reward,
                argmax_yield=winner.yield_fraction,argmax_regret=oracle-winner.reward,argmax_pass=winner.final_pass)
            for group in ("overall",ancestry(task),f"order-{r['order']}"):
                all_rows[group,arm].append(values)
    output=defaultdict(dict)
    for (group,arm),rec in all_rows.items():
        result={k:mean(r[k] for r in rec if r[k] is not None) if any(r[k] is not None for r in rec) else None for k in rec[0]}
        output[group][arm]=dict(result, argmax_passes=sum(r["argmax_pass"] for r in rec), decisions=len(rec))
    return dict(output)


def report(training_only=False):
    with lock("report"):
        out=ROOT/("training-only.json" if training_only else "report.json")
        require(not out.exists(),"report already exists")
        p,train,dev=frozen()
        tasks={t["task_id"]:t for t in train}
        audit, paired, predictions={}, {}, {}
        shared_updates=evaluation_dose()
        training_cost=0
        for arm in ARMS:
            records,checkpoints,in_run,steps,groups=retained(arm,include_groups=True)
            require(records and records[-1][1]["status"] in ("completed","no_learning_signal")
                    and set(STEPS)<=checkpoints.keys() and sorted(steps)==list(range(1,STEPS[-1]+1)),
                    f"incomplete training chain for {arm}")
            full=[g for i in sorted(groups) for g in groups[i]]
            require([g["task_id"] for g in full]==[n for e in p["schedule"] for n,_ in e["order"]], "attempt schedule mismatch")
            paired[arm]=[(g["task_id"],g["requests"],g["candidate_order"],g["prompt_sha256"],g["temperature"]) for g in full]
            if "exploration" in p:
                require([g["temperature"] for g in full]==[t for step in p["exploration"] for t in step],
                        "attempt temperatures differ from the frozen plan")
            used=[g for g in full if steps[g["step"]]["updated"] and g["accepted_for_update"]]
            distinct={g["task_id"] for g in used}
            matched_coverage=None
            if shared_updates is not None:
                checkpoint_step=next(i for i,c in checkpoints.items() if c.get("optimizer_milestone")==shared_updates)
                matched_used={g["task_id"] for g in used if g["step"]<=checkpoint_step}
                matched_coverage={"round": checkpoint_step, "distinct_briefs": len(matched_used),
                                  "by_ancestry": dict(Counter(ancestry(tasks[n]) for n in matched_used))}
            spent=sum(v["estimated_token_spend_usd"] for _,v in records)+p["training_plan_per_arm"]["storage_reserve_usd"]
            training_cost+=spent
            blocks=[]
            start=0
            for end in STEPS:
                block=[g for g in full if start<g["step"]<=end]
                blocks.append({
                    "step": end,
                    "attempted": len(block),
                    "at_most_one_valid_starter": sum(g["diagnostics"]["unique_valid_actions"]<=1 for g in block),
                    "eligible": sum(g["diagnostics"]["informative"] and
                        g["valid_optical_reward_span"]>=p["settings"]["min_optical_reward_span"] for g in block),
                    "accepted": sum(g["accepted_for_update"] for g in block),
                    "capped_steps": sum(steps[i].get("skipped")=="optimizer update cap reached" for i in range(start+1,end+1)),
                })
                start=end
            exploration={}
            if "exploration" in p:
                for temperature in sorted({g["temperature"] for g in full}):
                    sampled=[g for g in full if g["temperature"]==temperature]
                    exploration[str(temperature)]={
                        "groups": len(sampled),
                        "eligible": sum(g["diagnostics"]["informative"] and
                            g["valid_optical_reward_span"]>=p["settings"]["min_optical_reward_span"] for g in sampled),
                        "invalid": sum(g["diagnostics"]["invalid"] for g in sampled),
                        "mean_distinct_valid_starters": mean(g["diagnostics"]["unique_valid_actions"] for g in sampled),
                    }
            audit[arm]=dict(attempted_groups=len(full),accepted_groups=len(used),distinct_briefs=len(distinct),
                unique_physical_groups=len({tasks[n]["group"] for n in distinct}),
                trained_by_ancestry=dict(Counter(ancestry(tasks[n]) for n in distinct)),
                optimizer_updates=sum(v["updated"] for v in steps.values()),
                optimizer_datums=sum(v.get("metrics",{}).get("datums",0) for v in steps.values() if v["updated"]),
                group_admission_by_checkpoint=blocks,
                exploration_by_temperature=exploration,
                gradient_coverage_at_evaluation=matched_coverage,
                invalid_rollouts=sum(g["diagnostics"]["invalid"] for g in full),
                mean_distinct_valid_starters=mean(g["diagnostics"]["unique_valid_actions"] for g in full),
                mean_optical_reward_variance=mean(g["diagnostics"]["optical_reward_variance"] for g in full),
                attempts=len(records),application_accounted_usd=spent,
                in_run_checks=[in_run[i] for i in sorted(in_run)])
        require(paired["yield"]==paired["nominal"]==paired["random"],"training arms were not matched")
        dose={"target": UPDATE_LIMIT, "counts": {arm:r["optimizer_updates"] for arm,r in audit.items()},
              "matched_at_target": UPDATE_LIMIT is not None and all(r["optimizer_updates"]==UPDATE_LIMIT for r in audit.values()),
              "shared_evaluation_updates": shared_updates}
        if training_only:
            values={"training": audit, "update_dose": dose, "application_training_total": training_cost}
            write_json(out,values)
            print(json.dumps(values,indent=2))
            return
        fixed = fixed_report(dev)
        sampled_cost=0
        for arm in ("untouched",*ARMS):
            cached = arm == "untouched" and SAMPLED_BASELINE is not None
            path = SAMPLED_BASELINE if cached else ROOT/"evaluation"/f"sampled-{arm}"/"run.json"
            run=load_envelope(path,"run")
            require(run["status"]=="completed" and run["sampled_completions"]==384
                    and run["settings"]==settings()[1].model_dump(mode="json"), "sampled evaluation is incomplete")
            predictions[arm]=run
            if not cached:
                sampled_cost+=run["estimated_token_spend_usd"]
        sample=evaluate(dev,phase="development",train_tasks=train,predictions=predictions,paired_reference="untouched")
        fixed_cost=3*p["fixed_plan_per_arm"]["application_3x_uncached_usd"]
        values=dict(training=audit,fixed_choice=fixed,unrestricted=sample,
                    update_dose=dose,
                    cost=dict(training=training_cost,fixed_uncached=fixed_cost,sampled=sampled_cost,
                              application_total=training_cost+fixed_cost+sampled_cost))
        write_json(out,values)
        print(out)
        print(json.dumps(dict(fixed=fixed["overall"],
                              sampled={k:v["mean"] for k,v in sample["overall"]["methods"].items()},
                              training=audit,cost=values["cost"]),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    commands.add_parser("preflight")
    commands.add_parser("monitor")
    t=commands.add_parser("train")
    t.add_argument("arm",choices=ARMS)
    t.add_argument("--resume",action="store_true")
    t.add_argument("--execute",action="store_true",required=True)
    mid=commands.add_parser("intermediate")
    mid.add_argument("arm",choices=ARMS,nargs="?")
    for name in ("fixed","sampled"):
        ev=commands.add_parser(name)
        ev.add_argument("arm",choices=ARMS if name=="fixed" or SAMPLED_BASELINE is not None else ("untouched",*ARMS))
        ev.add_argument("--execute",action="store_true",required=True)
    commands.add_parser("report").add_argument("--training-only", action="store_true")
    args=parser.parse_args()
    if args.command=="preflight":
        preflight()
    elif args.command=="monitor":
        monitor()
    elif args.command=="train":
        training(args.arm,args.resume)
    elif args.command=="intermediate":
        intermediate(args.arm)
    elif args.command=="report":
        report(args.training_only)
    else:
        final_eval(args.command,args.arm)


if __name__=="__main__":
    main()
