import asyncio
import json

request = """https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/overview Hey, I want you to go through this entire competition and then let's try to make one of the winning solution for this. So I want to test your ability to crack this solution. So the approach that I want you to try out is having a multi-agent, every single agent doing one single task and then you combine it and loop it over. So what I mean, try to mean is one start with like having an architecture where you have multiple sub-agents doing each task. Let's say researching about the problem, one seeing the exact problem, one going and doing the web search to find out relevant resources, relevant research papers, and one other agent going and web scraping about the latest research findings and then latest techniques on it. And similarly, other agents going and seeing, generating the code, and then the other agent evaluating the architecture, one agent making the architecture, and another agent critiquing the architecture. The loop goes on going and then the one agent evaluating the code results. And then, yeah, I mean, keep on looping it for like three, four times until you get a strong architecture and one agent trying to see the leaderboard and then making a submission over there. And yeah, so have a multi-agent, as many agents as possible. Try to interact with each other agents, swarm of agents, and then try to crack this problem."""
brief = request + """
You have ONE role below in this workflow. No existing repository. No delegating, uploading, submitting to Kaggle, use of credentials, publishing, or contacting anyone. Parent handles submission. Return structured output. For evidence use targeted public pages only. Organizer data files accessible via https://api.kaggle.com/v1/datasets/download/asimandia/rogii-wellbore-train/train_images_b01%2F0018ca82.tif (encode slash), train_curves_b01.csv (stream first lines only), train_masks_b01%2F0018ca82.png, and rogii-wellbore-test/metric.py. No redistribution. Each scoring window is 1600 rows. Parent builds separate trained foreground model. Your branch targets CPU-efficient instance decoding. No test labels or zones as inference inputs.
"""
jobs = {
    "Scans": "Inspect real b01 samples visually for distinctive tracing cues, artifacts, failure modes.",
    "Scoring": "Inspect the official metric source for scoring subtleties and implications for instance decoding.",
    "Literature": "Research peer-reviewed curve and line chart extraction papers and extract implementable ideas with primary links.",
    "Recent methods": "Find current public contest solutions, baselines, discussions and latest practical techniques via targeted web research with sources.",
    "Leaderboard": "Check public leaderboard, competitive thresholds, dates and public/private split. Cite sources.",
    "Rules": "Verify submission rules, licensing, code and data restrictions and format using competition sources.",
}
roles = ["Architect","Critic","Coder","Evaluator"]
contract = """
Implementable interface: one self-contained Python module with decode(rgb, prob=None) taking RGB uint8 HxWx3 and optional float32 HxW foreground probabilities. H<=1600 W~1500. Return list of curves (each list of local [x,y] points, optional None gaps), JSON serializable. Support prob=None with independent visual detection for a measured baseline. No training in this branch. numpy, scipy, opencv-python-headless, sklearn, optional numba only. Target <0.5s/window. Parent packs windows and can supply probability maps. Do not provide markdown in code. Keep code concise and maintainable.
"""

async def run(phase, role, instruction, context="", fields=("result",)):
    schema = {"type":"object","properties":{k:{"type":"string"} for k in fields},"required":list(fields)}
    try:
        result = await agent(brief + instruction + "\n" + context, phase=phase, label=role, schema=schema)
        log(f"{phase} {role}: {result['result'][:1800]}")
        return result
    except WorkflowAgentError as exc:
        log(f"{role} failed {exc}")
        return {"result":f"{role} unavailable"}

async def main():
    await register_workflow({
        "name":"ROGII tracing swarm",
        "description":"Research, develop and benchmark three generations of the window decoder.",
        "soft_time_limit_minutes":12,
        "phases":[{"title":"Research","detail":"Six independent investigations","labels":list(jobs)}]
            + [{"title":f"Round {i}","detail":"Design, critique, code, and score on real training windows","labels":roles} for i in range(1,4)]
            + [{"title":"Review","detail":"Select candidate and audit submission readiness","labels":["Reviewer"]}]
    })
    log("Investigations started")
    findings = await parallel([lambda name=n:run("Research",name,jobs[name]+" Limit to 250 words including source URLs.") for n in jobs])
    evidence = json.dumps(dict(zip(jobs,findings)))
    history = []
    for i in range(1,4):
        phase = f"Round {i}"
        log(phase + " design started")
        context = contract + evidence + json.dumps(history[-1:])
        design = await run(phase,"Architect","Design this round's concrete decoder improvement, using the last measured failures if present. Max 300 words.", context)
        critique = await run(phase,"Critic","Critique the proposed architecture, prioritize fixes and an ablation. Max 200 words.",context+json.dumps(design))
        code = await run(phase,"Coder","Write and smoke test the entire decoder per contract. Return full module source in code field and short rationale in result.",context+json.dumps([design,critique]),("result","code"))
        if not code.get("code") and history:
            code["code"] = history[-1]["code"]
        evaluation = await run(phase,"Evaluator","Run this decoder on first 3 annotated 1600-row windows each of the first 3 b01 wells, identical protocol across rounds. Use official metric, RGB alone and separately with binary train mask as prob for an explicitly labeled oracle decoder diagnostic. Score exactly these windows (trim GT to evaluated area via zones). Report measured scores, time, and highest-value failure analysis, max 300 words. If unable state error.",contract+json.dumps(code))
        history.append({"iteration":i,"design":design,"review":critique,"code":code.get("code",""),"evaluation":evaluation})
    final = await run("Review","Reviewer","Select a decoder based on the evidence, audit compatibility and flag concrete integration problems for parent before submission. Max 300 words.",contract+evidence+json.dumps(history))
    print(json.dumps({"research":findings,"rounds":history,"recommendation":final}))

asyncio.run(main())
