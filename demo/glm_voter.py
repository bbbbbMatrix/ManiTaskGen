"""
Optional GLM-based voting for outcome-based task candidates (text-only).

This is a lightweight replacement for the paper's VLM feasibility voting that
works anywhere (no SAPIEN render scene / Vulkan needed):

- Each candidate is judged by N independent voters over an OpenAI-compatible
  chat API (default: Z.AI `glm-5.3-flash`).
- Voters differ by persona (physical feasibility / instruction clarity /
  common-sense plausibility) and sampling temperature, so they act like
  independent annotators. The export always records the REAL model name for
  every vote - nothing is misrepresented as a different model.
- Majority vote (>= ceil(N/2) "Feasible") marks the candidate `approved`,
  otherwise `rejected`. Failed calls are recorded and excluded from the
  majority; if every call fails the candidate is marked `vote_failed`.
- Candidates without voting keep `voting_status: "not_run"`.

The API key is supplied per request (UI field or argument) and is never
logged, cached, or written to disk by this module.
"""

import json
import math
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_BASE_URL = "https://api.z.ai/api/coding/paas/v4"
DEFAULT_MODEL = "glm-5.3-flash"

VOTER_PERSONAS = [
    ("strict physical feasibility", 0.0),
    ("instruction clarity and actionability", 0.7),
    ("lenient common-sense plausibility", 1.0),
]
DEFAULT_TEMPERATURES = [0.0, 0.7, 1.0]

_SYSTEM_PROMPT = (
    "You are an expert annotator for embodied-AI (household robot) tasks. "
    "You will be given a scene inventory and a task. Judge whether the task "
    "is feasible in this scene. Respond with EXACTLY two lines:\n"
    "Line 1: the single word Feasible or Infeasible\n"
    "Line 2: one short reason (<= 25 words)."
)


def build_scene_inventory(graph, max_platforms=60, max_children=8):
    """Compact text inventory of platforms and their current objects."""
    lines = []
    for pname, platform in list(graph.platforms.items())[:max_platforms]:
        try:
            display = platform.get_name_for_interaction()
            children = [c for c in platform.get_child_name_list()][:max_children]
        except Exception:
            continue
        holds = ", ".join(children) if children else "(empty)"
        lines.append(f'- "{display}" holds: {holds}')
    if not lines:
        lines.append("- (no platforms found)")
    return "\n".join(lines)


def _voter_prompt(inventory: str, task_text: str, persona: str, voter_no: int) -> str:
    return (
        f"You are voter #{voter_no}, focusing on {persona}.\n\n"
        f"SCENE INVENTORY (from the scene graph):\n{inventory}\n\n"
        f'TASK: "{task_text}"\n\n'
        "Could a household robot plausibly carry out this task in this scene? "
        "Objects and platforms must exist as named, and the instruction must "
        "be actionable. Answer with exactly two lines:\nFeasible or Infeasible\n"
        "then one short reason."
    )


def _call_glm(api_key, base_url, model, system, user, temperature, timeout=90):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": 900,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage", {})
    return content, usage


_VOTE_RE = re.compile(r"\b(feasible|infeasible)\b", re.IGNORECASE)
_LINE_VOTE_RE = re.compile(r"^(feasible|infeasible)[.!]?$", re.IGNORECASE)


def _parse_vote(text: str):
    if not text:
        return None, None
    # prefer a line that is exactly Feasible/Infeasible (robust to reasoning
    # text that merely mentions the words)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in lines:
        m = _LINE_VOTE_RE.match(l)
        if m:
            reason = ""
            for later in lines[lines.index(l) + 1 :]:
                if not _LINE_VOTE_RE.match(later):
                    reason = later
                    break
            return m.group(1).capitalize(), reason[:160]
    m = _VOTE_RE.search(text)
    if not m:
        return None, None
    answer = m.group(1).capitalize()
    reason = ""
    for l in lines:
        if not _VOTE_RE.fullmatch(l) and not l.lower().startswith(answer.lower()):
            reason = l
            break
    return answer, reason[:160]


def vote_on_candidates(
    candidates,
    graph,
    api_key,
    base_url=DEFAULT_BASE_URL,
    model=DEFAULT_MODEL,
    n_voters=3,
    sample_size=20,
    max_workers=4,
    progress=None,
):
    """Vote on a diverse sample of outcome candidates, in place.

    Returns (voted_records, voting_summary_dict). Each voted record gets:
      voting_status: approved | rejected | vote_failed
      votes: [{voter, persona, temperature, answer, reason}]
      voter_model, voter_note, sampled_for_voting: True
    """
    n_voters = max(1, min(int(n_voters), 5))
    sample_size = max(1, int(sample_size))

    # diverse, template-balanced sampling: round-robin over pattern ids
    by_pattern = {}
    for i, rec in enumerate(candidates):
        by_pattern.setdefault(rec.get("pattern_id"), []).append(i)
    ordered = []
    while len(ordered) < sample_size and by_pattern:
        for pid in list(by_pattern.keys()):
            bucket = by_pattern[pid]
            if not bucket:
                del by_pattern[pid]
                continue
            ordered.append(bucket.pop(0))
            if len(ordered) >= sample_size:
                break
    targets = set(ordered)

    inventory = build_scene_inventory(graph)

    jobs = []
    for idx in sorted(targets):
        rec = candidates[idx]
        rec["sampled_for_voting"] = True
        for v in range(n_voters):
            persona, temp = (
                VOTER_PERSONAS[v]
                if v < len(VOTER_PERSONAS)
                else (f"voter #{v + 1}", DEFAULT_TEMPERATURES[-1])
            )
            jobs.append((idx, v, persona, temp))

    def run_one(job):
        idx, v, persona, temp = job
        rec = candidates[idx]
        prompt = _voter_prompt(inventory, rec["instruction"], persona, v + 1)
        try:
            content, usage = _call_glm(
                api_key, base_url, model, _SYSTEM_PROMPT, prompt, temp
            )
            answer, reason = _parse_vote(content)
            if answer is None:
                return idx, v, persona, temp, {
                    "answer": "error",
                    "reason": f"unparsable reply: {content[:80]}",
                }
            return idx, v, persona, temp, {
                "answer": answer,
                "reason": reason[:160],
            }
        except urllib.error.HTTPError as e:
            return idx, v, persona, temp, {
                "answer": "error",
                "reason": f"HTTP {e.code}",
            }
        except Exception as e:
            return idx, v, persona, temp, {"answer": "error", "reason": str(e)[:120]}

    votes_by_rec = {}
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for fut in as_completed(futures):
            idx, v, persona, temp, vote = fut.result()
            votes_by_rec.setdefault(idx, []).append(
                {
                    "voter": f"voter_{v + 1}",
                    "persona": persona,
                    "temperature": temp,
                    **vote,
                }
            )
            done += 1
            if progress:
                progress(done, len(jobs))

    summary = {
        "model": model,
        "n_voters": n_voters,
        "voted": 0,
        "approved": 0,
        "rejected": 0,
        "failed": 0,
        "voter_note": (
            f"{n_voters} voters, all {model} (same model, distinct personas & "
            "sampling temperatures; recorded truthfully per vote)"
        ),
    }
    majority = math.ceil(n_voters / 2)
    for idx in sorted(targets):
        rec = candidates[idx]
        votes = sorted(votes_by_rec.get(idx, []), key=lambda x: x["voter"])
        rec["votes"] = votes
        rec["voter_model"] = model
        answers = [
            v["answer"] for v in votes if v["answer"] in ("Feasible", "Infeasible")
        ]
        rec["votes_received"] = len(answers)
        if not answers:
            # every call errored -> keep the true state, candidate unvoted
            rec["voting_status"] = "vote_failed"
            summary["failed"] += 1
        elif answers.count("Feasible") >= majority:
            rec["voting_status"] = "approved"
            summary["approved"] += 1
        else:
            rec["voting_status"] = "rejected"
            summary["rejected"] += 1
        summary["voted"] += 1

    return summary
