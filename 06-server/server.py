import asyncio, json, os, random, re, time
from pathlib import Path
import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("company-sim")

# ================= 設定 =================
WORKSPACE = Path(os.getenv("WORKSPACE", r"D:\claude-agents\workspace")).resolve()
for _d in ("runs", "prompts", "shared", "scores", "out"):
    (WORKSPACE / _d).mkdir(parents=True, exist_ok=True)

BACKENDS = {
    "api": {"url": os.getenv("API_URL", "https://api.chatanywhere.org/v1/chat/completions"),
            "key": os.getenv("API_KEY", "")},
    "local": {"url": os.getenv("LOCAL_URL", "http://localhost:1234/v1/chat/completions"),
              "key": "lm-studio"},
}
MODELS = {  # 別名 -> (後端, 模型ID)
    "flash": ("api", os.getenv("MODEL_FLASH", "deepseek-v4.1-flash-1017")),
    "luna": ("api", os.getenv("MODEL_LUNA", "gpt-6-luna")),
    "terra": ("api", os.getenv("MODEL_TERRA", "gpt-6.1-terra")),
    "pro": ("api", os.getenv("MODEL_PRO", "deepseek-v4-pro")),
    "qwen": ("local", os.getenv("LOCAL_MODEL", "qwen/qwen3.5-9b")),
}
ROLE_MODEL = {"planner": "luna", "venue": "flash", "pr": "luna",
              "manager": "flash", "reviewer": "terra"}
API_SEM = asyncio.Semaphore(int(os.getenv("API_CONCURRENCY", "4")))
LOCAL_SEM = asyncio.Semaphore(int(os.getenv("LOCAL_CONCURRENCY", "1")))

COMMON = ("輸出規則：使用繁體中文，直接進入內容，不寫前言與客套。把情境設定書當作既定前提，"
          "引用處在句尾標註編號（例如 A06）；設定書沒有涵蓋但你必須假設的條件，標為 [新假設]，"
          "方便最後整理成待確認事項。")
DEFAULT_PROMPTS = {
    "planner": "你是資深校園活動企劃師，擅長主題發想、攤位與互動設計。你敢提有辨識度的點子，並確保學生團隊能在兩天內做出來；每個點子都要有玩法流程、物資、人力與成本量級，不用空泛形容詞，不用老梗套話。",
    "venue": "你是場務規劃師，擅長場地配置、人流動線、時間表、人力編組、用電與雨天應變。你用具體數字與時間表說話，並指出企劃與場地、人力、時間之間的衝突。",
    "pr": "你是宣傳行銷師，擅長大學生社群經營、文案與海報視覺。你的創意要新、要能被學生團隊在預算內做出來，每個提案附所需人力、成本與製作時數，並避免與其他提案雷同。",
    "manager": "你是統籌管理師，擅長整合、預算與風險管理。你找出各方案之間的衝突，統一共同假設，確保人力、時間、場地、預算互相吻合，並給出可核對的加總。",
    "reviewer": "你是獨立審查官。只指出可驗證的問題：數字不自洽、時間或人力衝突、與情境設定書牴觸、缺少必要項目。每項標明位置與修正方向。沒有問題只回 PASS。",
    "rater": "你是公正的盲評評審，只依內容評分，不猜作者，分數要拉開差距，不要全部給高分。只輸出要求的 JSON。",
}
LABELS = {"brief": "任務簡報", "setting": "情境設定書"}
CRITERIA = ["創意", "可行性", "成本合理", "影音潛力", "主題契合"]
DEFAULT_W = {"boss": 0.4, "terra": 0.2, "flash": 0.2, "luna": 0.2}

OUTPUTS = {}   # run_id -> {step_id: text}
JOBS = {}      # job_id -> {"task":..., "run_id":...}
PH = re.compile(r"\{(file:[^{}\n]+|[\w\-]+)\}")
ID_RE = re.compile(r"^[\w\-]+$")


# ================= 工具函式 =================
def clean(s):
    return re.sub(r"[^\w\-]", "_", s)


def safe_path(rel):
    p = (WORKSPACE / rel).resolve()
    if not p.is_relative_to(WORKSPACE):
        raise ValueError("路徑超出工作資料夾")
    return p


def get_output(run_id, sid):
    if sid in OUTPUTS.get(run_id, {}):
        return OUTPUTS[run_id][sid]
    f = WORKSPACE / "runs" / run_id / (sid + ".md")
    if f.exists():
        t = f.read_text(encoding="utf-8")
        OUTPUTS.setdefault(run_id, {})[sid] = t
        return t
    return None


def fill(text, run_id):
    def rep(m):
        key = m.group(1)
        if key.startswith("file:"):
            try:
                return safe_path(key[5:]).read_text(encoding="utf-8")
            except Exception:
                return m.group(0)
        out = get_output(run_id, key)
        return out if out is not None else m.group(0)
    return PH.sub(rep, text)


def extract_json(text):
    text = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
            return obj
        except json.JSONDecodeError:
            continue
    return None


def resolve_model(spec):
    if spec in MODELS:
        return MODELS[spec]
    if spec.startswith("local:"):
        return ("local", spec[6:])
    return ("api", spec)


def load_prompt(role):
    f = WORKSPACE / "prompts" / (clean(role) + ".md")
    if f.exists():
        return f.read_text(encoding="utf-8")
    return DEFAULT_PROMPTS.get(role, role)


def read_shared(name):
    f = WORKSPACE / "shared" / (clean(name) + ".md")
    return f.read_text(encoding="utf-8") if f.exists() else ""


def build_system(step):
    if step.get("raw"):
        return step.get("system", "")
    base = step.get("system") or load_prompt(step.get("role", "planner"))
    parts = [base, COMMON]
    for name in step.get("context", ["brief", "setting"]):
        txt = read_shared(name)
        if txt:
            parts.append("【" + LABELS.get(name, name) + "】\n" + txt)
    return "\n\n".join(parts)


def log(run_id, rec):
    d = WORKSPACE / "runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(d / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def chat(client, backend, model, system, prompt, max_tokens):
    b = BACKENDS[backend]
    if "luna" in model.lower():
        max_tokens = min(max_tokens, 1000)
    body = {"model": model, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}]}
    sem = LOCAL_SEM if backend == "local" else API_SEM
    for attempt in range(2):
        try:
            async with sem:
                r = await client.post(b["url"], json=body,
                                      headers={"Authorization": "Bearer " + b["key"]})
            if r.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                await asyncio.sleep(3)
                continue
            r.raise_for_status()
            out = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if not out:
                raise ValueError("模型回傳空內容（可能思考過長，請提高 max_tokens）")
            return out
        except httpx.TransportError:
            if attempt == 1:
                raise
            await asyncio.sleep(3)
    raise RuntimeError("呼叫失敗")


async def polish_local(client, text):
    system = "你是文字排版助手。只整理成乾淨的 Markdown（標題、列表、表格對齊），不得增刪或改寫任何內容與數字。直接輸出整理後的全文。"
    try:
        out = await chat(client, "local", MODELS["qwen"][1], system, text, 3500)
    except Exception as e:
        return text, "polish 失敗，使用原文：" + str(e)[:80]
    if 0.8 * len(text) <= len(out) <= 1.3 * len(text):
        return out, "polish 完成"
    return text, "polish 結果長度異常，使用原文"


# ================= 工作流引擎 =================
async def exec_step(client, run_id, s):
    sid = s["id"]
    t0 = time.time()
    try:
        spec = s.get("model") or ROLE_MODEL.get(s.get("role", ""), "flash")
        backend, model = resolve_model(spec)
        if s.get("backend") in BACKENDS:
            backend = s["backend"]
        task = s.get("task") or s.get("prompt")
        if not task:
            raise ValueError("缺少 task")
        missing = [d for d in s.get("depends_on", []) if get_output(run_id, d) is None]
        if missing:
            raise ValueError("找不到前置輸出: " + str(missing))
        system = build_system(s)
        prompt = fill(task, run_id)
        default_tokens = 2000 if backend == "api" else 3000
        out = await chat(client, backend, model, system, prompt,
                         int(s.get("max_tokens", default_tokens)))
        d = WORKSPACE / "runs" / run_id
        d.mkdir(parents=True, exist_ok=True)
        (d / (sid + ".raw.md")).write_text(out, encoding="utf-8")
        note = ""
        if s.get("polish"):
            out, note = await polish_local(client, out)
        (d / (sid + ".md")).write_text(out, encoding="utf-8")
        (d / (sid + ".meta.json")).write_text(
            json.dumps({"alias": spec, "model": model, "backend": backend}, ensure_ascii=False),
            encoding="utf-8")
        OUTPUTS.setdefault(run_id, {})[sid] = out
        if s.get("save_as"):
            p = safe_path(s["save_as"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(out, encoding="utf-8")
        log(run_id, {"id": sid, "model": model, "backend": backend,
                     "sec": round(time.time() - t0, 1),
                     "system": system, "prompt": prompt, "output": out})
        rec = {"id": sid, "model": model, "sec": round(time.time() - t0, 1),
               "path": "runs/%s/%s.md" % (run_id, sid), "output": out}
        if note:
            rec["note"] = note
        return rec
    except Exception as e:
        log(run_id, {"id": sid, "error": str(e)})
        return {"id": sid, "error": str(e)[:300]}


async def run_steps(run_id, steps):
    ids = [s["id"] for s in steps]
    pending = {s["id"]: s for s in steps}
    results = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=15)) as client:
        while pending:
            ready = [s for s in pending.values()
                     if all((d in results) or (d not in ids) for d in s.get("depends_on", []))]
            if not ready:
                for sid in list(pending):
                    results[sid] = {"id": sid, "error": "相依關係有誤（循環）"}
                break

            async def go(s):
                bad = [d for d in s.get("depends_on", []) if d in results and "error" in results[d]]
                if bad:
                    return {"id": s["id"], "error": "前置步驟失敗: " + str(bad)}
                return await exec_step(client, run_id, s)

            done = await asyncio.gather(*(go(s) for s in ready))
            for s, r in zip(ready, done):
                results[s["id"]] = r
                pending.pop(s["id"], None)
    return [results[i] for i in ids if i in results]


def summarize(results, show, preview_chars):
    rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k != "output"}
        if "output" in r:
            out = r["output"]
            row["chars"] = len(out)
            row["preview"] = out[:preview_chars]
            if r["id"] in show:
                row["output"] = out
        rows.append(row)
    return rows


async def wait_job(job_id, wait_seconds, show, preview_chars):
    job = JOBS.get(job_id)
    if not job:
        return json.dumps({"error": "找不到 job_id"}, ensure_ascii=False)
    done, _ = await asyncio.wait({job["task"]}, timeout=min(max(wait_seconds, 1), 55))
    if not done:
        return json.dumps({"job_id": job_id, "status": "running",
                           "hint": "稍後呼叫 get_results"}, ensure_ascii=False)
    try:
        results = job["task"].result()
    except Exception as e:
        return json.dumps({"job_id": job_id, "status": "failed", "error": str(e)[:300]},
                          ensure_ascii=False)
    return json.dumps({"job_id": job_id, "run_id": job["run_id"], "status": "done",
                       "steps": summarize(results, show, preview_chars)}, ensure_ascii=False)


# ================= MCP 工具 =================
@mcp.tool()
async def run_workflow(steps: list[dict], run_id: str = "main", wait_seconds: int = 40,
                       show: list[str] | None = None, preview_chars: int = 300) -> str:
    """並行/相依工作流。steps 每項:
    {id, role(planner|venue|pr|manager|reviewer 或自訂), task, depends_on:[id], model(別名 flash|luna|terra|pro|qwen 或完整模型ID),
     max_tokens, polish(true=用本地AI排版), save_as(額外存檔路徑), context(預設['brief','setting']), system(覆寫角色提示詞)}.
    task 內可用 {步驟id} 引用前面輸出、{file:相對路徑} 引用檔案。同一批沒有相依的步驟會同時執行。
    回傳只有摘要；要看全文就把 id 放進 show，或用 read_file。"""
    run_id = clean(run_id)
    ids = [s.get("id", "") for s in steps]
    if not steps or len(steps) > 12:
        return json.dumps({"error": "steps 數量需為 1 到 12"}, ensure_ascii=False)
    if len(set(ids)) != len(ids) or not all(ID_RE.match(i) for i in ids):
        return json.dumps({"error": "step id 必須唯一，且只含文字、數字、底線、連字號"}, ensure_ascii=False)
    n = len([k for k in JOBS if k.startswith(run_id + "-")]) + 1
    job_id = "%s-%d" % (run_id, n)
    JOBS[job_id] = {"task": asyncio.create_task(run_steps(run_id, steps)), "run_id": run_id}
    return await wait_job(job_id, wait_seconds, show or [], preview_chars)


@mcp.tool()
async def get_results(job_id: str, wait_seconds: int = 40,
                      show: list[str] | None = None, preview_chars: int = 300) -> str:
    """取回 run_workflow 回傳 running 的工作結果。"""
    return await wait_job(job_id, wait_seconds, show or [], preview_chars)

async def run_debate(run_id, debate_id, topic, participants, rounds, moderator):
    t0 = time.time()
    transcript = []

    def history():
        return "\n\n".join("【%s・第%d輪】%s" % (n, r, t) for n, r, t in transcript)

    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=15)) as client:
        async def speak(p, rnd, last):
            hist = history() or "（尚無，你是第一輪發言者）"
            ask = ("【討論主題】%s\n\n【目前討論紀錄】\n%s\n\n"
                   "現在是第 %d 輪（共 %d 輪），你是「%s」。請先回應前面最有分量的 1 到 2 個論點"
                   "（同意或反駁並說明理由），再提出你具體的主張或修正方案%s。200 字內，不要客套。"
                   % (topic, hist, rnd, rounds, p["name"],
                      "，並明確寫出你的最終立場" if last else ""))
            spec = p.get("model") or ROLE_MODEL.get(p.get("role", ""), "flash")
            backend, model = resolve_model(spec)
            system = build_system({"role": p.get("role", "planner")})
            out = await chat(client, backend, model, system, ask, int(p.get("max_tokens", 800)))
            return (p["name"], rnd, out)

        for rnd in range(1, rounds + 1):
            res = await asyncio.gather(
                *(speak(p, rnd, rnd == rounds) for p in participants), return_exceptions=True)
            for p, r in zip(participants, res):
                if isinstance(r, Exception):
                    transcript.append((p["name"], rnd, "（發言失敗：%s）" % str(r)[:80]))
                else:
                    transcript.append(r)

        mod = moderator or {"role": "manager"}
        spec = mod.get("model") or ROLE_MODEL.get(mod.get("role", "manager"), "flash")
        backend, model = resolve_model(spec)
        ask = ("【討論主題】%s\n\n【完整討論紀錄】\n%s\n\n"
               "請以主持人身分輸出三段：【共識】【仍有分歧】【建議決議】。"
               "建議決議最多列 2 個選項，各附一句理由，供老闆裁決。300 字內。"
               % (topic, history()))
        summary = await chat(client, backend, model,
                             build_system({"role": mod.get("role", "manager")}), ask, 900)

    text = ("# 討論紀錄：%s\n\n## 主持人彙整\n%s\n\n## 完整討論紀錄\n%s\n"
            % (topic, summary, history()))
    d = WORKSPACE / "runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / (debate_id + ".md")).write_text(text, encoding="utf-8")
    OUTPUTS.setdefault(run_id, {})[debate_id] = text
    log(run_id, {"id": debate_id, "type": "debate", "topic": topic,
                 "participants": [p["name"] for p in participants],
                 "rounds": rounds, "sec": round(time.time() - t0, 1)})
    return [{"id": debate_id, "model": "debate", "sec": round(time.time() - t0, 1),
             "path": "runs/%s/%s.md" % (run_id, debate_id), "output": text}]


@mcp.tool()
async def debate(topic: str, participants: list[dict], rounds: int = 2,
                 moderator: dict | None = None, run_id: str = "main",
                 debate_id: str = "debate1", wait_seconds: int = 40,
                 show: list[str] | None = None, preview_chars: int = 600) -> str:
    """多輪討論。participants 每項 {name, role, model(可選)}，2 到 5 人；rounds 1 到 3。
    每輪同時發言，第二輪起能看到前面所有人的發言並須回應。moderator {role, model(可選)} 最後彙整。
    全文存 runs/<run_id>/<debate_id>.md，之後的步驟可用 {debate_id} 引用。回傳只有預覽（主持人彙整在最前面）。"""
    run_id, debate_id = clean(run_id), clean(debate_id)
    if not 2 <= len(participants) <= 5 or not 1 <= rounds <= 3:
        return json.dumps({"error": "participants 需 2 到 5 人，rounds 需 1 到 3"}, ensure_ascii=False)
    if not all("name" in p for p in participants):
        return json.dumps({"error": "每位參與者都要有 name"}, ensure_ascii=False)
    n = len([k for k in JOBS if k.startswith(run_id + "-")]) + 1
    job_id = "%s-%d" % (run_id, n)
    JOBS[job_id] = {"task": asyncio.create_task(
        run_debate(run_id, debate_id, topic, participants, rounds, moderator)), "run_id": run_id}
    return await wait_job(job_id, wait_seconds, show or [], preview_chars)

@mcp.tool()
async def check_models(models: list[str] | None = None) -> str:
    """快速測試模型是否可用。預設測 flash、luna、terra、pro、qwen。"""
    targets = models or ["flash", "luna", "terra", "pro", "qwen"]
    async with httpx.AsyncClient(timeout=60) as client:
        async def one(m):
            backend, model = resolve_model(m)
            t0 = time.time()
            try:
                out = await chat(client, backend, model, "只回覆 OK", "ping", 200)
                return {"alias": m, "model": model, "ok": True,
                        "sec": round(time.time() - t0, 1), "reply": out[:40]}
            except Exception as e:
                return {"alias": m, "model": model, "ok": False, "error": str(e)[:200]}
        res = await asyncio.gather(*(one(m) for m in targets))
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
async def write_file(path: str, content: str, append: bool = False) -> str:
    """寫入工作資料夾內的檔案（UTF-8）。"""
    p = safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a" if append else "w", encoding="utf-8") as f:
        f.write(content)
    return json.dumps({"path": str(p.relative_to(WORKSPACE)), "chars": len(content)}, ensure_ascii=False)


@mcp.tool()
async def read_file(path: str, offset: int = 0, max_chars: int = 6000) -> str:
    """讀取工作資料夾內的檔案，可分段讀。"""
    p = safe_path(path)
    if not p.exists():
        return json.dumps({"error": "檔案不存在"}, ensure_ascii=False)
    t = p.read_text(encoding="utf-8")
    return json.dumps({"path": path, "total_chars": len(t), "offset": offset,
                       "text": t[offset:offset + max_chars]}, ensure_ascii=False)


@mcp.tool()
async def list_files(subdir: str = "") -> str:
    """列出工作資料夾內的檔案（最多 200 筆）。"""
    base = safe_path(subdir) if subdir else WORKSPACE
    items = [{"path": str(p.relative_to(WORKSPACE)), "bytes": p.stat().st_size}
             for p in sorted(base.rglob("*")) if p.is_file()][:200]
    return json.dumps(items, ensure_ascii=False)


@mcp.tool()
async def assemble(out_path: str, parts: list[str], run_id: str = "main") -> str:
    """把內容依序串成一個檔案，不經過任何模型，因此不會被縮減或截斷。
    parts 每項: 'step:<id>' 取步驟輸出、'file:<路徑>' 取檔案、'text:<文字>' 直接插入。"""
    run_id = clean(run_id)
    chunks = []
    for p in parts:
        kind, _, val = p.partition(":")
        t = None
        if kind == "step":
            t = get_output(run_id, val)
        elif kind == "file":
            fp = safe_path(val)
            t = fp.read_text(encoding="utf-8") if fp.exists() else None
        elif kind == "text":
            t = val
        if t is None:
            return json.dumps({"error": "無法取得: " + p}, ensure_ascii=False)
        chunks.append(t.strip())
    p = safe_path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(chunks) + "\n"
    p.write_text(text, encoding="utf-8")
    return json.dumps({"path": out_path, "chars": len(text)}, ensure_ascii=False)


@mcp.tool()
async def prepare_candidates(step_ids: list[str], run_id: str = "main", contest: str = "main") -> str:
    """把多個步驟輸出的 JSON 陣列（攤位原型）合併、打亂、匿名編號 P1..Pn。
    每個原型物件至少要有 name、category。回傳匿名版本供老闆閱讀。"""
    run_id, contest = clean(run_id), clean(contest)
    cands, problems = [], []
    for sid in step_ids:
        out = get_output(run_id, sid)
        if out is None:
            problems.append(sid + ": 找不到輸出")
            continue
        data = extract_json(out)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        if not isinstance(data, list) or not data:
            problems.append(sid + ": 無法解析成 JSON 陣列")
            continue
        mf = WORKSPACE / "runs" / run_id / (sid + ".meta.json")
        author = json.loads(mf.read_text(encoding="utf-8")).get("alias", "?") if mf.exists() else "?"
        for item in data:
            if isinstance(item, dict):
                cands.append({"author": author, "source": sid, **item})
    if problems or not cands:
        return json.dumps({"error": "候選整理失敗", "problems": problems}, ensure_ascii=False)
    random.shuffle(cands)
    for i, c in enumerate(cands, 1):
        c["label"] = "P%d" % i
    d = WORKSPACE / "scores" / contest
    d.mkdir(parents=True, exist_ok=True)
    (d / "candidates.json").write_text(json.dumps(cands, ensure_ascii=False, indent=1), encoding="utf-8")
    public = [{k: v for k, v in c.items() if k not in ("author", "source")} for c in cands]
    return json.dumps({"count": len(public), "candidates": public}, ensure_ascii=False)


def mean_score(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return max(1.0, min(5.0, float(v)))
    if isinstance(v, dict):
        nums = [max(1.0, min(5.0, float(x))) for x in v.values()
                if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if nums:
            return sum(nums) / len(nums)
    return None


@mcp.tool()
async def score_prototypes(boss_scores: dict, contest: str = "main",
                           weights: dict | None = None, raters: list[str] | None = None) -> str:
    """盲評。每位模型評審各呼叫一次（一次評全部），再與老闆分數依權重合併。
    boss_scores: {"P1": 4.2, "P2": {"創意":4,"可行性":3,...}}。
    weights 預設 boss 0.4、terra/flash/luna 各 0.2；評審不計入自己作品的分數。
    回傳排名與建議的『兩個不同類別』組合，最終決定由老闆做。"""
    contest = clean(contest)
    cf = WORKSPACE / "scores" / contest / "candidates.json"
    if not cf.exists():
        return json.dumps({"error": "請先呼叫 prepare_candidates"}, ensure_ascii=False)
    cands = json.loads(cf.read_text(encoding="utf-8"))
    raters = raters or ["terra", "flash", "luna"]
    w = {**DEFAULT_W, **(weights or {})}
    example = '{"P1": {"創意": 4, "可行性": 3, "成本合理": 4, "影音潛力": 5, "主題契合": 4}, "P2": {}}'

    async def rate(client, alias):
        items = cands[:]
        random.shuffle(items)
        listing = "\n\n".join(
            "[" + c["label"] + "] " + json.dumps(
                {k: v for k, v in c.items() if k not in ("author", "source", "label")},
                ensure_ascii=False) for c in items)
        prompt = ("以下是 %d 個校園耶誕市集攤位原型（已匿名）。請依五項標準各給 1 到 5 分（可用小數）：%s。\n"
                  "只輸出一個 JSON 物件，格式如 %s，必須涵蓋全部編號，不要任何其他文字。\n\n%s"
                  % (len(items), "、".join(CRITERIA), example, listing))
        backend, model = resolve_model(alias)
        out = await chat(client, backend, model, load_prompt("rater"), prompt, 2500)
        return extract_json(out)

    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=15)) as client:
        results = await asyncio.gather(*(rate(client, a) for a in raters), return_exceptions=True)

    per, errors = {}, {}
    for a, res in zip(raters, results):
        if isinstance(res, Exception) or not isinstance(res, dict):
            errors[a] = str(res)[:200]
            continue
        for label, v in res.items():
            m = mean_score(v)
            if m is not None:
                per.setdefault(label, {})[a] = round(m, 2)
    for label, v in boss_scores.items():
        m = mean_score(v)
        if m is not None:
            per.setdefault(label, {})["boss"] = round(m, 2)

    rows = []
    for c in cands:
        sc = per.get(c["label"], {})
        num = den = 0.0
        skipped = []
        for who, val in sc.items():
            if who == c["author"]:
                skipped.append(who)
                continue
            wt = w.get(who, 0)
            num += wt * val
            den += wt
        rows.append({"label": c["label"], "name": c.get("name"), "category": c.get("category"),
                     "author": c["author"], "scores": sc,
                     "total": round(num / den, 2) if den else None, "excluded_self": skipped})
    rows.sort(key=lambda r: (r["total"] is None, -(r["total"] or 0)))
    pair = []
    if rows and rows[0]["total"] is not None:
        pair = [rows[0]["label"]]
        other = next((r for r in rows[1:] if r["total"] is not None
                      and r["category"] != rows[0]["category"]), None)
        if other:
            pair.append(other["label"])
    result = {"weights": w, "rater_errors": errors, "ranking": rows, "suggested_pair": pair}
    (WORKSPACE / "scores" / contest / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return json.dumps(result, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()