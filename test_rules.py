"""Tests for the critical AI rule. Run:  python test_rules.py
Each MCQ must have exactly 4 unique options, exactly one correct answer, supported by its fact."""
import json
import types

import app

GOOD = {"fact_id": "F1", "question": "Which protocol is connectionless?", "correct_answer": "UDP",
        "distractors": ["TCP", "FTP", "SMTP"], "explanation": "UDP does not set up a connection."}


def bad(**kw):
    q = dict(GOOD); q.update(kw); return q


def test_validate():
    assert app.validate(GOOD)[1] is None
    cases = {
        "duplicate options": bad(distractors=["TCP", "tcp.", "FTP"]),
        "duplicate options ": bad(distractors=["UDP", "FTP", "SMTP"]),          # repeats the answer
        "missing correct answer": bad(correct_answer="  "),
        "missing field: correct_answer": {k: v for k, v in GOOD.items() if k != "correct_answer"},
        "need exactly 3 non-empty wrong options": bad(distractors=["TCP", "FTP"]),
        "need exactly 3 non-empty wrong options ": bad(distractors=["TCP", "FTP", "SMTP", "HTTP"]),
        "need exactly 3 non-empty wrong options  ": bad(distractors=["TCP", "FTP", ""]),
        "distractors must be a list of text": bad(distractors="TCP, FTP, SMTP"),
        "'all/none of the above' option": bad(distractors=["TCP", "FTP", "None of the above"]),
        "entry is not a JSON object": "not a dict",
        "field has the wrong type": bad(correct_answer=5),
        "missing explanation": bad(explanation=""),
    }
    for want, q in cases.items():
        got = app.validate(q)
        assert got[0] is None and got[1] == want.strip(), (want, got)


def test_final_check():
    assert app.final_check(["a", "b", "c", "d"], 2, "c")
    assert not app.final_check(["a", "b", "c"], 2, "c")                 # 3 options
    assert not app.final_check(["a", "b", "c", "C"], 2, "c")            # duplicate
    assert not app.final_check(["a", "b", "c", "d"], None, "c")         # missing answer index
    assert not app.final_check(["a", "b", "c", "d"], 1, "c")            # index points to wrong option


class R:
    def __init__(s, c): s.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=c))]


class Fake:
    """Returns a mix of good and broken questions, and a fact checker that rejects F6 and F7 outright."""
    def __init__(s): s.chat = types.SimpleNamespace(completions=s)
    def create(s, **k):
        system, user = k["messages"][0]["content"], json.loads(k["messages"][1]["content"])
        if system.startswith("You check"):
            return R(json.dumps({"checks": [
                {"fact_id": q["fact_id"], "answer_supported": q["fact_id"] != "F6",
                 "distractors_wrong": q["fact_id"] != "F7"} for q in user["questions"] if q["fact_id"] != "F8"]}))
        out = []
        for i in user["facts"]:
            q = dict(GOOD, fact_id=i["fact_id"], question="Q " + i["fact_id"])
            if i["fact_id"] == "F2": q["distractors"] = ["TCP", "TCP", "FTP"]
            if i["fact_id"] == "F3": del q["correct_answer"]
            if i["fact_id"] == "F4": q["distractors"] = ["TCP", "FTP"]
            out.append(q)
        out.append("garbage")
        return R(json.dumps({"questions": out}))


def test_generate():
    import pandas as pd
    df = pd.DataFrame([{"fact_id": f"F{n}", "subject": "S", "topic": "T", "fact": "UDP is connectionless and fast.",
                        "difficulty": "Easy"} for n in range(1, 10)])
    app.facts_all = df
    quiz, errors, info = app.generate_quiz(Fake(), "m", 0.2, df, lambda p: None)
    ids = {q["fact_id"] for q in quiz}
    assert ids == {"F1", "F5", "F9"}, ids          # F2-F4 invalid JSON rules, F6-F8 failed the fact check
    for q in quiz:
        assert app.final_check(q["options"], q["answer_index"], "UDP")
        assert len({o.lower() for o in q["options"]}) == 4
    assert info["rejected"]["duplicate options"] and info["rejected"]["missing field: correct_answer"]
    print("rejected:", info["rejected"], "| rewritten:", info["regenerated"], "dropped:", info["dropped"])


# ---------------------------------------------------------------- technical constraints
import os
import re
from pathlib import Path

import httpx
import pandas as pd
import groq


def make_err(cls, status):
    resp = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com/x"))
    return cls("boom", response=resp, body=None)


def bank(n_topics=6, per=10):
    return pd.DataFrame([{"fact_id": f"F{t}_{i}", "subject": "SECRET_SUBJECT", "topic": f"T{t}",
                          "fact": f"Unique fact {t}-{i} about UDP.", "difficulty": "Easy"}
                         for t in range(n_topics) for i in range(per)])


class Recorder(Fake):
    def __init__(s): super().__init__(); s.prompts = []
    def create(s, **k):
        s.prompts.append(json.loads(k["messages"][1]["content"])); return super().create(**k)


def test_no_hardcoded_key():
    for f in Path(__file__).parent.glob("*.py"):
        assert not re.search(r"gsk_[A-Za-z0-9]{10,}", f.read_text(encoding="utf-8")), f.name
    assert "text_input" not in Path(app.__file__).read_text(encoding="utf-8").split("def get_api_key")[1][:900]


def test_api_key_sources():
    os.environ.pop("GROQ_API_KEY", None)
    assert app.get_api_key() == ("", "")
    os.environ["GROQ_API_KEY"] = "your_groq_api_key_here"
    assert app.get_api_key() == ("", "")                      # placeholder is not a key
    os.environ["GROQ_API_KEY"] = "abc"
    assert app.get_api_key() == ("abc", ".env")
    os.environ.pop("GROQ_API_KEY")


def test_prompts_are_minimal():
    df = bank(); app.facts_all = df
    rec = Recorder()
    app.generate_quiz(rec, "m", 0.2, df.sample(10, random_state=1), lambda p: None)
    allowed = {"fact_id", "topic", "fact", "target_difficulty", "related_facts", "reviewer_note"}
    for pr in rec.prompts:
        assert "SECRET_SUBJECT" not in json.dumps(pr)                       # unused column never sent
        for it in pr.get("facts", []):
            assert set(it) <= allowed
            assert len(it["related_facts"]) <= app.MAX_RELATED
            assert all(f"Unique fact {it['topic'][1:]}-" in r for r in it["related_facts"])  # same topic only
        n = len(pr.get("facts", [])) * (1 + app.MAX_RELATED) or len(pr.get("questions", []))
        assert n <= app.BATCH_SIZE * (1 + app.MAX_RELATED) < len(df)        # never the whole bank


class Boom(Fake):
    def __init__(s, exc): super().__init__(); s.exc, s.calls = exc, 0
    def create(s, **k): s.calls += 1; raise s.exc


class Text(Fake):
    def __init__(s, text): super().__init__(); s.text = text
    def create(s, **k): return R(s.text)


def test_error_messages():
    df = bank(2, 6); app.facts_all = df; facts = df.head(6)
    b = Boom(make_err(groq.AuthenticationError, 401))
    quiz, errs, _ = app.generate_quiz(b, "m", 0.2, facts, lambda p: None)
    assert quiz == [] and len(errs) == 1 and "API key" in errs[0] and b.calls == 1   # stops at the first fatal error
    quiz, errs, _ = app.generate_quiz(Boom(make_err(groq.RateLimitError, 429)), "m", 0.2, facts, lambda p: None)
    assert quiz == [] and errs == ["Groq rate limit reached. Wait a minute or two, or generate fewer questions."]
    quiz, errs, _ = app.generate_quiz(Text("not json at all"), "m", 0.2, facts, lambda p: None)
    assert quiz == [] and any("not valid JSON" in e for e in errs)
    quiz, errs, _ = app.generate_quiz(Text('{"questions": "oops"}'), "m", 0.2, facts, lambda p: None)
    assert quiz == [] and any("wrong structure" in e for e in errs)
    quiz, errs, info = app.generate_quiz(Text('{"questions": []}'), "m", 0.2, facts, lambda p: None)
    assert quiz == [] and errs == []                                                 # empty result: UI explains it


def test_pandas_numbers():
    df = bank(3, 4); df.loc[0, "difficulty"] = "Hard"
    t = app.dataset_summary(df)
    assert int(t["Total"].sum()) == len(df) == 12
    assert int(t["Hard"].sum()) == int((df.difficulty == "Hard").sum()) == 1
    assert (t["Avg words per fact"] == df.fact.str.split().str.len().mean()).all()
    quiz = [{"topic": "A", "difficulty": "Easy", "answer_index": 1}, {"topic": "A", "difficulty": "Easy", "answer_index": 2}]
    res = app.score_quiz(quiz, [1, None])
    assert int(res.correct.sum()) == 1 and res.correct.mean() == 0.5


if __name__ == "__main__":
    test_validate(); test_final_check(); test_generate()
    test_no_hardcoded_key(); test_api_key_sources(); test_prompts_are_minimal()
    test_error_messages(); test_pandas_numbers()
    print("All rule and constraint tests passed")
