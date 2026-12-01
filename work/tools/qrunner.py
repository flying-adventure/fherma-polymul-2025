# 공식 서버 측정 큐: queue.tsv(라벨<TAB>커밋)를 위에서부터 하나씩 측정하고 results.tsv 에 적는다.
# 실행 중에도 queue.tsv 에 줄을 추가하면 이어서 처리한다. 같은 커밋이 이미 측정됐으면 건너뛴다.
import json, os, sys, time
from fherma.config import load
from fherma.api import Api

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE, RESULTS = os.path.join(HERE, "queue.tsv"), os.path.join(HERE, "results.tsv")
I = "/kernels/polynomial-multiplication/implementations/digit-rns-ntt-cuda"
REPO = "https://github.com/flying-adventure/fherma-polymul-batched"
POINT = {"points": [{"id": "B128-N65536-W1747", "point": {"B": 128, "N": 65536, "W": 1747}, "seeds": [0, 1, 2]}]}


def point(nseeds):
    return {"points": [{"id": "B128-N65536-W1747", "point": {"B": 128, "N": 65536, "W": 1747}, "seeds": list(range(nseeds))}]}


def key(commit, nseeds):
    # results.tsv 의 둘째 칸: 시드 3개면 커밋 그대로, 아니면 커밋#N (같은 커밋을 시드 수를 바꿔 다시 잴 수 있게)
    return commit if nseeds == 3 else f"{commit}#{nseeds}"
TOK = os.environ["FHERMA_GH_TOKEN"]  # 서버가 비공개 저장소를 받아 갈 때 쓰는 읽기 전용 토큰
_c = Api(load())._client


def call(m, *a, **k):
    for _ in range(40):
        try:
            return getattr(_c, m)(*a, **k)
        except Exception:
            time.sleep(20)
    raise RuntimeError("network")


def subs():
    d = call("get", I + "/submissions").json()
    return d.get("items", d) if isinstance(d, dict) else d


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def done_commits():
    if not os.path.exists(RESULTS):
        return set()
    return {l.split("\t")[1] for l in open(RESULTS) if l.strip() and not l.startswith("#")}


def finished_run(entry):
    for r in entry["runs"]:
        if r["status"] == "finished" and r["points"]:
            return r
    return None


def record(label, commit, r):
    p = r["points"][0]
    sec = p.get("seconds") or {}

    def ms(k):
        v = sec.get(k)
        return f"{v*1000:.3f}" if isinstance(v, (int, float)) else "-"

    try:
        clock = str(p["metrics"]["gpu_sm_clock_mhz"]["max"])
        h2d = f'{p["stages"]["h2d_s"]["median"]:.3f}'
    except Exception:
        clock, h2d = "-", "-"
    row = [label, commit, r["status"], f'{r["passed"]}/{r["cases"]}', ms("median"), ms("min"), ms("max"), clock, h2d,
           (r.get("finished_at") or "")[:16]]
    with open(RESULTS, "a") as f:
        f.write("\t".join(row) + "\n")
    log("RESULT " + " ".join(row))
    # 실패한 케이스의 메모 (측정용 빌드는 여기에 변형별 시간을 싣는다)
    notes = [str(c.get("note")) for c in p.get("cases", []) if c.get("note")]
    if notes:
        with open(os.path.join(HERE, "notes.tsv"), "a") as f:
            for n in notes:
                f.write(label + "\t" + commit + "\t" + n.replace("\n", " ") + "\n")
        log("NOTE " + label + " " + " || ".join(notes))


def record_fail(label, commit, why):
    with open(RESULTS, "a") as f:
        f.write("\t".join([label, commit, "FAILED", "", "", "", "", "", "", why.replace("\n", " ")[:600]]) + "\n")
    log(f"FAILED {label} {why[:300]}")


def measure(label, commit, nseeds=3):
    entry = next((s for s in subs() if s["submission"]["commit"] == commit), None)
    if nseeds == 3 and entry and finished_run(entry):
        record(label, commit, finished_run(entry)); return
    if entry:
        sid = entry["submission"]["id"]
    else:
        r = call("post", I + "/submissions", json={"source": {"kind": "git", "repo": REPO, "commit": commit, "path": "solution", "token": TOK},
                                                    "runtime": {"image": "cupqc", "language": "cpp"}})
        sid = r.json().get("id")
        if not sid:
            sid = next(s["submission"]["id"] for s in subs() if s["submission"]["commit"] == commit)
    job = None
    odd = 0
    if entry:
        live = [j for j in entry["jobs"] if j["status"] in ("queued", "running", "assigned", "accepted")]
        if live:
            job = live[0]["id"]
    while not job:
        r = call("post", f"/submissions/{sid}/run", json=point(nseeds))
        if r.status_code == 201:
            job = r.json()["id"]; log(f"started {label} job {job}"); break
        # 대기 규칙("Cooling period")이나 "이미 측정 중"도 400 으로 온다: 그런 거절은 계속 재시도한다.
        # 그 밖의 거절(예: 허용되지 않는 시드 수)이 3번 이어지면 기다려도 소용없으니 실패로 적는다
        txt = r.text[:400]
        retryable = r.status_code >= 500 or any(w in txt for w in ("Cooling period", "minutes ago", "already", "in progress",
                                                                    "being measured", "one run at a time"))
        if retryable or nseeds == 3:
            odd = 0
        else:
            odd += 1
            log(f"run request refused ({r.status_code}): {txt[:200]}")
            if odd >= 3:
                record_fail(label, key(commit, nseeds), f"run request rejected {r.status_code} {txt[:300]}"); return
        time.sleep(60)
    while True:
        e = next(s for s in subs() if s["submission"]["commit"] == commit)
        j = next((x for x in e["jobs"] if x["id"] == job), None)
        if j and j["status"] in ("done", "failed", "aborted", "cancelled", "error"):
            break
        time.sleep(30)
    run = next((r for r in e["runs"] if r["job_id"] == job), None)
    if run and run["status"] == "finished" and run["points"]:
        record(label, key(commit, nseeds), run)
    else:
        why = (run or {}).get("failure") or (run or {}).get("status") or j["status"]
        if run and run.get("points"):
            notes = [str(c.get("note")) for c in run["points"][0].get("cases", []) if c.get("note")]
            why = f"{why} {notes[:2]}"
            with open(os.path.join(HERE, "notes.tsv"), "a") as f:
                for n in notes:
                    f.write(label + "\t" + commit + "\t" + n.replace("\n", " ") + "\n")
        if run and run.get("build_log") and "error" in str(run["build_log"]).lower():
            why += " | " + str(run["build_log"])[-400:]
        record_fail(label, key(commit, nseeds), str(why))


idle = 0
while idle < 240:
    done = done_commits()
    todo = []
    for l in open(QUEUE):
        if not l.strip() or l.startswith("#"):
            continue
        f = [x.strip() for x in l.split("\t")]
        ns = 3
        for extra in f[2:]:
            if extra.startswith("seeds="):
                ns = int(extra[6:])
        if key(f[1], ns) not in done:
            todo.append((f[0], f[1], ns))
    if not todo:
        idle += 1; time.sleep(60); continue
    idle = 0
    label, commit, ns = todo[0]
    try:
        measure(label, commit, ns)
    except Exception as ex:
        record_fail(label, key(commit, ns), f"runner error {ex}")
log("queue empty for 4 hours, exiting")
