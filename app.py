"""AI-30 | MCQ Quiz Generator from Question Bank
Streamlit UI + Groq LLM + Pandas.

Run:  streamlit run app.py
"""
import io
import json
import os
import random
import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import pandas as pd
import streamlit as st


try:
    import groq as groq_sdk
    from groq import Groq
except ImportError:  # shown as a friendly error in the UI
    groq_sdk, Groq = None, None

try:
    from dotenv import load_dotenv
    load_dotenv()
    st.write("API key loaded:", bool(os.getenv("GROQ_API_KEY")))  # reads GROQ_API_KEY from a local .env file (never committed)
except ImportError:
    pass

REQUIRED_COLS = ["fact_id", "subject", "topic", "fact", "difficulty"]
LEVELS = ["Easy", "Medium", "Hard"]
LETTERS = "ABCDE"
MODELS = [ "openai/gpt-oss-20b"]
N_OPTIONS = 4  # assignment rule: exactly 4 options, exactly 1 correct
BATCH_SIZE = 5
PROMPT_COLUMNS = ["fact_id", "topic", "fact", "difficulty"]  # the only dataset columns ever sent to the LLM
MAX_RELATED = 3  # extra same-topic facts sent per fact, to help write wrong options
MAX_FACT_CHARS = 600
DEFAULT_CSV = Path(__file__).with_name("topic_facts.csv")

PROMPT_HEAD = """You are an experienced exam setter writing multiple-choice questions for trainees.
For EACH fact you receive, write exactly ONE new question.

Rules:
1. The correct answer must come from the given fact only. Never add outside claims to it.
2. Write a self-contained question. Do not say "according to the fact" or copy the fact word for word.
3. Provide exactly n_distractors wrong options. They must be plausible, of the same kind and similar length
   as the correct answer. Each must be clearly wrong when checked against the fact, never a debatable or
   partly true statement. Use related_facts for ideas, but never use a correct statement.
4. Never use "All of the above", "None of the above" or "Both A and B".
5. Match target_difficulty:
   Easy = direct recall of the fact.
   Medium = understanding, such as which concept fits a described situation.
   Hard = telling apart similar concepts or reasoning from a short scenario, still answerable from the fact.
6. The explanation is ONE short sentence (under 30 words) saying why the answer is right, using the fact.
7. If a fact has a reviewer_note, fix that problem in your new question.

8. Exactly one option is correct. No two options may mean the same thing."""

PROMPT_TAIL = """Reply with JSON only, in this shape:
{"questions":[{"fact_id":"...","question":"...","correct_answer":"...","distractors":["..."],
"explanation":"...","difficulty":"Easy|Medium|Hard"}]}"""

# The ONE prompt change under test (see test-log.md): version B adds this single rule.
SKIP_RULE = """9. If the fact is too short or vague to stand alone, is an opinion rather than a checkable fact, or contradicts
   any of its related_facts, do NOT write a question for it. Instead return
   {"fact_id":"...","skip":true,"reason":"<one short sentence>"} for that fact."""

PROMPT_A = PROMPT_HEAD + "\n\n" + PROMPT_TAIL                          # baseline
PROMPT_B = PROMPT_HEAD + "\n" + SKIP_RULE + "\n\n" + PROMPT_TAIL        # baseline + skip rule
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "A").strip().upper()        # set to B only after run_tests.py shows it helps
SYSTEM_PROMPT = PROMPT_B if PROMPT_VERSION == "B" else PROMPT_A


# ----------------------------------------------------------------- data (Pandas)
def load_dataset(uploaded) -> pd.DataFrame:
    """Read the uploaded CSV (or the bundled sample) and validate it."""
    if uploaded is not None:
        source = io.BytesIO(uploaded.getvalue())  # fresh buffer on every Streamlit rerun
    elif DEFAULT_CSV.exists():
        source = DEFAULT_CSV
    else:
        raise ValueError("No file uploaded. Upload a CSV with columns: " + ", ".join(REQUIRED_COLS))
    try:
        df = pd.read_csv(source, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty. Upload a CSV that has a header row and at least one fact.")
    except (UnicodeDecodeError, pd.errors.ParserError):
        raise ValueError("This does not look like a valid CSV file. Save it as CSV (UTF-8) and upload it again.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError("Wrong file format. Missing column(s): " + ", ".join(missing)
                         + ". Found: " + ", ".join(df.columns) + ". Required: " + ", ".join(REQUIRED_COLS) + ".")
    total = len(df)
    df = df[REQUIRED_COLS].dropna(subset=["fact", "topic"]).copy()
    n_blank = total - len(df)
    for c in REQUIRED_COLS:
        df[c] = df[c].astype(str).str.strip()
    df["difficulty"] = df["difficulty"].str.capitalize()
    df.loc[~df["difficulty"].isin(LEVELS), "difficulty"] = "Medium"
    short = df["fact"].str.len() < 15
    n_short = int(short.sum())
    df = df[~short]
    dup = df.duplicated(subset="fact")
    n_dup = int(dup.sum())
    df = df[~dup]
    if df.empty:
        raise ValueError("The file has no usable rows. Each fact needs a topic and at least 15 characters of text.")
    df = df.reset_index(drop=True)
    df.attrs["dropped"] = {"with a blank fact or topic": n_blank, "too short (under 15 characters)": n_short,
                           "duplicate facts": n_dup}
    return df


def pick_facts(df: pd.DataFrame, n: int, seed: int | None) -> pd.DataFrame:
    """Take facts round-robin across topics so every chosen topic is covered."""
    rng = random.Random(seed)
    groups = []
    for _, g in df.groupby(["subject", "topic"]):
        idx = list(g.index)
        rng.shuffle(idx)
        groups.append(idx)
    rng.shuffle(groups)
    order = [i for tup in zip_longest(*groups) for i in tup if i is not None]
    return df.loc[order[:n]]




# ----------------------------------------------------------------- AI-generated source facts (no CSV required)
SUBJECT_TOPICS = {
    "Computer Networks": [
        "IP Addressing", "OSI Model", "TCP/IP", "Routing", "Switching",
        "DNS", "HTTP and HTTPS", "Network Security", "Subnetting", "Wireless Networks"
    ],
    "DBMS": [
        "Database Keys", "Normalization", "SQL", "Transactions", "ACID Properties",
        "Joins", "Indexing", "ER Model", "Concurrency Control", "Database Recovery"
    ],
    "Data Structures": [
        "Arrays", "Linked Lists", "Stacks", "Queues", "Trees", "Graphs",
        "Hashing", "Searching", "Sorting", "Heaps"
    ],
    "Operating Systems": [
        "Process Management", "CPU Scheduling", "Memory Management", "Deadlocks",
        "File Systems", "Paging", "Virtual Memory", "Synchronization"
    ],
    "Python": [
        "Data Types", "Control Flow", "Functions", "OOP", "Exception Handling",
        "Modules", "File Handling", "Collections", "Comprehensions"
    ],
    "Software Engineering": [
        "SDLC", "Agile", "Testing", "Requirements Engineering", "Design Patterns",
        "Version Control", "Software Maintenance"
    ],
    "Cyber Security": [
        "Cryptography", "Authentication", "Access Control", "Web Security",
        "Malware", "Firewalls", "Network Attacks", "Security Basics"
    ],
    "Artificial Intelligence": [
        "Machine Learning", "Neural Networks", "NLP", "Search Algorithms",
        "Knowledge Representation", "Computer Vision", "AI Ethics"
    ],
    "Java": [
        "OOP Concepts", "Inheritance", "Interfaces", "Collections", "JVM",
        "Exception Handling", "Multithreading", "Generics"
    ],
    "Computer Organization": [
        "CPU", "Memory Hierarchy", "Number Systems", "Instruction Cycle",
        "Pipelining", "I/O Organization", "Boolean Algebra"
    ],
}


def generate_ai_facts(client, model, temperature, subjects, topics, n, difficulty):
    """Ask the LLM to create a small, checkable source-fact bank for the selected topics."""
    prompt = f"""
Create exactly {n} accurate, distinct, self-contained educational source facts for an MCQ quiz.
Selected subjects: {subjects}
Selected topics: {topics}
Difficulty target: {difficulty}
Return JSON only in this exact shape:
{{"facts":[{{"fact_id":"AI001","subject":"...","topic":"...","fact":"...","difficulty":"Easy|Medium|Hard"}}]}}
Requirements:
- Use only the selected subjects and topics; every fact's subject/topic must match a selection.
- Cover the selected topics as evenly as possible.
- Facts must be objectively correct, specific, independently understandable, and useful for exam questions.
- Do not write questions, answers, opinions, or vague statements.
- Keep each fact to 1-3 sentences. Do not repeat facts.
- If difficulty is Mixed, vary Easy, Medium and Hard. Otherwise use the requested difficulty.
"""
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You are a careful subject-matter expert and exam-content author. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    )
    payload = json.loads(response.choices[0].message.content)
    items = payload.get("facts", []) if isinstance(payload, dict) else []
    cleaned = []
    allowed_subjects, allowed_topics = set(subjects), set(topics)
    for i, item in enumerate(items[:n], 1):
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject", "")).strip()
        topic = str(item.get("topic", "")).strip()
        fact = str(item.get("fact", "")).strip()
        level = str(item.get("difficulty", "Medium")).capitalize()
        if subject not in allowed_subjects or topic not in allowed_topics or len(fact) < 25:
            continue
        if level not in LEVELS:
            level = "Medium"
        cleaned.append({
            "fact_id": f"AI{i:03d}", "subject": subject, "topic": topic,
            "fact": fact, "difficulty": level
        })
    if not cleaned:
        raise ValueError("AI did not return usable facts. Try another topic or model.")
    return pd.DataFrame(cleaned, columns=REQUIRED_COLS).drop_duplicates(subset="fact").reset_index(drop=True)


# ----------------------------------------------------------------- Groq calls
def norm(text) -> str:
    """Comparison form of an option: lower-case, spaces collapsed, trailing punctuation removed.
    Symbols and non-Latin letters are kept, so '//' vs '%' and Telugu words stay distinct."""
    return " ".join(str(text).casefold().split()).rstrip(".,;:!?")


def call_groq(client, model, temperature, items):
    payload = {"n_distractors": N_OPTIONS - 1, "facts": items}
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError('Model reply is not {"questions": [...]}')
    return data["questions"]


def validate(q):
    """Strict structure check of one model question. Returns (clean, None) or (None, reason).
    Nothing is repaired: any broken question is rejected."""
    if not isinstance(q, dict):
        return None, "entry is not a JSON object"
    for key in ("fact_id", "question", "correct_answer", "distractors", "explanation"):
        if key not in q:
            return None, "missing field: " + key
    question, correct, expl = q["question"], q["correct_answer"], q["explanation"]
    if not all(isinstance(x, str) for x in (question, correct, expl)):
        return None, "field has the wrong type"
    question, correct, expl = question.strip(), correct.strip(), " ".join(expl.split())
    if not correct:
        return None, "missing correct answer"
    if not question:
        return None, "empty question"
    if not expl:
        return None, "missing explanation"
    wrong = q["distractors"]
    if not isinstance(wrong, list) or not all(isinstance(x, str) for x in wrong):
        return None, "distractors must be a list of text"
    wrong = [x.strip() for x in wrong]
    if len(wrong) != N_OPTIONS - 1 or any(not x for x in wrong):
        return None, f"need exactly {N_OPTIONS - 1} non-empty wrong options"
    options = [correct] + wrong
    if len({norm(o) for o in options}) != N_OPTIONS:
        return None, "duplicate options"
    if any(re.match(r"(?i)^(all|none|both) of the", o) for o in options):
        return None, "'all/none of the above' option"
    return {"question": question, "correct": correct, "distractors": wrong,
            "explanation": expl, "difficulty": q.get("difficulty")}, None


def final_check(options, answer_index, correct) -> bool:
    """Last guard before display: 4 unique options, one valid answer that matches exactly one option."""
    return (
        len(options) == N_OPTIONS
        and len({norm(o) for o in options}) == N_OPTIONS
        and isinstance(answer_index, int) and 0 <= answer_index < N_OPTIONS
        and options[answer_index] == correct
        and sum(norm(o) == norm(correct) for o in options) == 1
    )


VERIFY_PROMPT = """You check multiple-choice questions against the source fact they were written from.
For each question decide:
- answer_supported: true only if the fact clearly supports the correct_answer for this question.
- distractors_wrong: true only if EVERY distractor is clearly wrong or unsupported when judged against the fact.
  If any distractor could also be considered correct, answer false.
Reply with JSON only: {"checks":[{"fact_id":"...","answer_supported":true,"distractors_wrong":true}]}"""


def check_questions(client, model, pairs):
    """Judge each question against its fact. Returns ONLY the fact_ids that explicitly passed."""
    payload = [{"fact_id": fid, "fact": fact, "question": c["question"],
                "correct_answer": c["correct"], "distractors": c["distractors"]} for fid, fact, c in pairs]
    resp = client.chat.completions.create(
        model=model, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": VERIFY_PROMPT},
                  {"role": "user", "content": json.dumps({"questions": payload})}])
    checks = json.loads(resp.choices[0].message.content).get("checks", [])
    return {str(c.get("fact_id")) for c in checks if isinstance(c, dict)
            and c.get("answer_supported") is True and c.get("distractors_wrong") is True}


def friendly_error(e):
    """Turn an exception into (message for the UI, is_fatal). Fatal errors stop further API calls."""
    g = groq_sdk

    def is_a(*names):
        return g is not None and any(isinstance(e, getattr(g, n)) for n in names if hasattr(g, n))

    if isinstance(e, json.JSONDecodeError):
        return "The AI returned text that is not valid JSON, so it was ignored.", False
    if isinstance(e, ValueError):
        return "The AI reply had the wrong structure, so it was ignored.", False
    if is_a("AuthenticationError", "PermissionDeniedError"):
        return "Groq rejected the API key. Check GROQ_API_KEY in .env or .streamlit/secrets.toml.", True
    if is_a("RateLimitError"):
        return "Groq rate limit reached. Wait a minute or two, or generate fewer questions.", False
    if is_a("APITimeoutError"):
        return "Groq took too long to answer. Try again.", False
    if is_a("APIConnectionError"):
        return "Cannot reach Groq. Check your internet connection and try again.", True
    if is_a("NotFoundError", "BadRequestError"):
        return "Groq rejected the request. The selected model may be unavailable, so choose another model in the sidebar.", True
    if is_a("APIStatusError"):
        return f"Groq returned an error (HTTP {getattr(e, 'status_code', '?')}). Try again later.", False
    return f"Unexpected error ({type(e).__name__}).", False


def generate_quiz(client, model, temperature, facts: pd.DataFrame, on_progress):
    """One MCQ per fact. Every question must pass validate(), the fact check and final_check().
    Only PROMPT_COLUMNS of the chosen rows (plus a few same-topic facts) are sent to the LLM."""
    rows = {r.fact_id: r for r in facts.itertuples()}
    slim = {r.fact_id: r for r in facts[PROMPT_COLUMNS].itertuples()}
    related, notes, rejects = {}, {}, Counter()
    for r in slim.values():
        pool = facts_all.loc[(facts_all.topic == r.topic) & (facts_all.fact_id != r.fact_id), "fact"]
        related[r.fact_id] = [t[:300] for t in pool.sample(min(MAX_RELATED, len(pool))).tolist()]

    def item(fid):
        r = slim[fid]
        d = {"fact_id": fid, "topic": r.topic, "fact": r.fact[:MAX_FACT_CHARS],
             "target_difficulty": r.difficulty, "related_facts": related[fid]}
        if fid in notes:
            d["reviewer_note"] = notes[fid]
        return d

    done, errors, ids, state = {}, [], list(rows), {"abort": False}
    skipped = {}  # fact_id -> reason the AI gave for not writing a question

    def note_error(e):
        msg, fatal = friendly_error(e)
        errors.append(msg)
        state["abort"] = state["abort"] or fatal

    def run(batch):
        if state["abort"]:
            return
        try:
            for q in call_groq(client, model, temperature, [item(f) for f in batch]):
                if isinstance(q, dict) and q.get("skip") is True and str(q.get("fact_id")) in rows:
                    skipped[str(q["fact_id"])] = " ".join(str(q.get("reason", "no reason given")).split())[:150]
                    continue
                clean, why = validate(q)
                if why:
                    rejects[why] += 1
                    continue
                fid = str(q["fact_id"])
                if fid not in rows:
                    rejects["unknown fact_id"] += 1
                elif fid not in done:
                    done[fid] = clean
        except Exception as e:  # network, rate limit, bad JSON
            note_error(e)

    def passed_check(fids):
        ok = set()
        for s0 in range(0, len(fids), BATCH_SIZE):
            part = fids[s0:s0 + BATCH_SIZE]
            for attempt in range(2):
                if state["abort"]:
                    return ok
                try:
                    ok |= check_questions(client, model, [(f, rows[f].fact[:MAX_FACT_CHARS], done[f]) for f in part])
                    break
                except Exception as e:
                    if attempt == 1:
                        note_error(e)
        return ok

    for start in range(0, len(ids), BATCH_SIZE):
        run(ids[start:start + BATCH_SIZE])
        on_progress(min(start + BATCH_SIZE, len(ids)) / len(ids) * 0.7)
    for fid in [f for f in ids if f not in done and f not in skipped]:  # one retry, one fact at a time
        run([fid])

    # Mandatory fact check: a question is kept only if the checker explicitly confirms it.
    ok = passed_check(list(done))
    failed = [f for f in done if f not in ok]
    for fid in failed:
        done.pop(fid)
        notes[fid] = ("Your earlier question was rejected: the answer was not clearly supported by the fact, "
                      "or a wrong option could also be correct. Write a different question with clearly wrong options.")
        run([fid])
    ok2 = passed_check([f for f in failed if f in done])
    for fid in failed:
        if fid in done and fid not in ok2:
            done.pop(fid)
    info = {"regenerated": len(failed), "dropped": len([f for f in failed if f not in done]),
            "rejected": dict(rejects), "skipped": dict(skipped)}
    on_progress(1.0)

    quiz, seen_q = [], set("no.of questions",1,30,10)
    for fid in ids:
        c = done.get(fid)
        if not c or c["question"].lower() in seen_q:
            continue
        options = [c["correct"]] + c["distractors"]
        random.shuffle(options)  # Python shuffles, so the answer position is never biased
        idx = options.index(c["correct"])
        if not final_check(options, idx, c["correct"]):
            info["rejected"]["failed final check"] = info["rejected"].get("failed final check", 0) + 1
            continue
        seen_q.add(c["question"].lower())
        r = rows[fid]
        quiz.append({
            "fact_id": fid, "subject": r.subject, "topic": r.topic,
            "question": c["question"], "options": options, "answer_index": idx,
            "explanation": c["explanation"],
            "difficulty": c["difficulty"] if c["difficulty"] in LEVELS else r.difficulty,
            "source_fact": r.fact,
        })
    return quiz, list(dict.fromkeys(errors)), info


# ----------------------------------------------------------------- export helpers
def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Facts per subject/topic/difficulty and average words per fact. Computed by pandas, never by the LLM."""
    keys = ["subject", "topic"]
    t = df.pivot_table(index=keys, columns="difficulty", values="fact_id", aggfunc="count", fill_value=0)
    t = t.reindex(columns=LEVELS, fill_value=0)
    t["Total"] = t.sum(axis=1)
    t["Avg words per fact"] = df["fact"].str.split().str.len().groupby([df["subject"], df["topic"]]).mean().round(1)
    return t.reset_index()


def score_quiz(quiz, picks) -> pd.DataFrame:
    """One row per question with a boolean 'correct' column. Totals and averages are taken from it with pandas."""
    res = pd.DataFrame({"topic": [q["topic"] for q in quiz], "difficulty": [q["difficulty"] for q in quiz],
                        "picked": pd.Series(list(picks), dtype="object"),
                        "answer": [q["answer_index"] for q in quiz]})
    res["correct"] = res["picked"].eq(res["answer"])  # an unanswered question counts as wrong
    return res


def quiz_to_df(quiz):
    rows = []
    for i, q in enumerate(quiz, 1):
        row = {"q_no": i, "subject": q["subject"], "topic": q["topic"],
               "difficulty": q["difficulty"], "question": q["question"]}
        for j, o in enumerate(q["options"]):
            row[f"option_{LETTERS[j]}"] = o
        row.update({"correct_option": LETTERS[q["answer_index"]],
                    "correct_answer": q["options"][q["answer_index"]],
                    "explanation": q["explanation"], "source_fact_id": q["fact_id"]})
        rows.append(row)
    return pd.DataFrame(rows)


def quiz_to_text(quiz, with_key=True):
    out = []
    for i, q in enumerate(quiz, 1):
        out.append(f"Q{i}. [{q['topic']} | {q['difficulty']}] {q['question']}")
        out += [f"   {LETTERS[j]}. {o}" for j, o in enumerate(q["options"])]
        if with_key:
            out.append(f"   Answer: {LETTERS[q['answer_index']]}")
            out.append(f"   Explanation: {q['explanation']}")
        out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------- UI
def get_api_key():
    """Return (key, source). Reads st.secrets first, then .env / environment. Nothing is hardcoded."""
    try:
        key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if key and not key.startswith("your_"):
            return key, "st.secrets"
    except Exception:  # no secrets.toml file
        pass
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key and not key.startswith("your_"):
        return key, ".env"
    return "", ""


def main():
    global facts_all
    st.set_page_config(page_title="AI MCQ Quiz Generator", page_icon="📝", layout="wide")
    st.title("AI MCQ Quiz Generator")
    st.caption("Choose a subject and topics. Groq AI creates the learning facts and generates your quiz — no CSV dataset needed.")

    with st.sidebar:
        st.header("AI Settings")
        key, key_source = get_api_key()
        if key:
            st.success(f"Groq API key loaded from {key_source}")
        else:
            st.error("GROQ_API_KEY not found. Add it to .env or .streamlit/secrets.toml.")
        model = st.selectbox("Model", MODELS)
        temperature = st.slider("Creativity", 0.0, 1.0, 0.4, 0.1)
        st.caption("Each question has 4 unique options, exactly 1 correct answer, and an AI fact-check.")
        st.divider()
        st.info("Dataset upload is not required. AI creates source facts automatically.")

    c1, c2, c3 = st.columns(3)
    subjects = c1.multiselect(
        "Subjects", list(SUBJECT_TOPICS.keys()),
        default=["Computer Networks", "DBMS", "Data Structures"]
    )
    available_topics = sorted({
        topic for subject in subjects for topic in SUBJECT_TOPICS.get(subject, [])
    })
    topics = c2.multiselect(
        "Topics", available_topics,
        default=available_topics[:min(3, len(available_topics))]
    )
    level = c3.selectbox("Difficulty", ["Mixed"] + LEVELS)
    n_q = st.slider("Number of questions", 1, 30, 10)
    seed_on = st.checkbox("Repeatable selection (fixed seed)")

    if st.button("Generate quiz with AI", type="primary", disabled=(not subjects or not topics)):
        if Groq is None:
            st.error("The groq package is missing. Run: pip install -r requirements.txt")
            return
        if not key:
            st.error("No Groq API key found. Add GROQ_API_KEY to .env or .streamlit/secrets.toml, then restart the app.")
            return
        client = Groq(api_key=key, max_retries=2, timeout=60.0)
        bar = st.progress(0.0, text="AI is creating source facts...")
        try:
            facts_all = generate_ai_facts(client, model, temperature, subjects, topics, n_q, level)
            if level != "Mixed":
                facts_all = facts_all[facts_all.difficulty == level]
            if facts_all.empty:
                raise ValueError("AI did not create facts for the selected difficulty. Choose Mixed and try again.")
            chosen = pick_facts(facts_all, min(n_q, len(facts_all)), 42 if seed_on else None)
            bar.progress(0.15, text="AI facts created. Writing and checking MCQs...")
            quiz, errs, info = generate_quiz(
                client, model, temperature, chosen,
                lambda p: bar.progress(0.15 + 0.85 * p, text="Generating and checking questions...")
            )
            bar.empty()
        except Exception as e:
            bar.empty()
            msg, _ = friendly_error(e)
            st.error(f"Could not generate the quiz: {msg} Details: {str(e)[:300]}")
            return

        if not quiz:
            rej = ", ".join(f"{n} x {why}" for why, n in info["rejected"].items())
            st.error("No quiz was created. " + (" ".join(errs) if errs else
                     "AI facts were created, but the generated questions did not pass validation."
                     + (f" Rejected: {rej}." if rej else "")) + " Try again, choose another model, or select different topics.")
        else:
            st.session_state.update(
                quiz=quiz, qid=st.session_state.get("qid", 0) + 1,
                submitted=False, info=info, errs=errs
            )
            st.success(f"Created {len(quiz)} questions directly with AI. No dataset was used.")
            if len(quiz) < n_q:
                st.warning(f"{len(quiz)} of {n_q} questions passed the quality checks. Generate again for more.")

    quiz = st.session_state.get("quiz")
    if not quiz:
        st.info("Select subjects and topics, then press Generate quiz with AI.")
        return
    qid = st.session_state["qid"]
    counts = pd.Series([q["difficulty"] for q in quiz]).value_counts()
    st.subheader(f"{len(quiz)} questions: " + ", ".join(f"{counts.get(l, 0)} {l.lower()}" for l in LEVELS))

    info = st.session_state.get("info")
    if info:
        rej = ", ".join(f"{n} x {why}" for why, n in info["rejected"].items()) or "none"
        st.caption(f"Quality checks: 4 unique options, one correct answer, source-fact check. "
                   f"Rewritten: {info['regenerated']}. Dropped: {info['dropped']}. Rejected: {rej}.")
    skipped = (info or {}).get("skipped") or {}
    if skipped:
        with st.expander(f"{len(skipped)} AI fact(s) skipped"):
            st.dataframe(pd.DataFrame({"fact_id": list(skipped), "reason": list(skipped.values())}),
                         hide_index=True, width="stretch")
    for msg in st.session_state.get("errs", []):
        st.warning(msg)

    kdf = quiz_to_df(quiz)
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Download CSV for LMS", kdf.to_csv(index=False).encode("utf-8-sig"),
                       "quiz_lms.csv", "text/csv", type="primary")
    d2.download_button("Download JSON", kdf.to_json(orient="records", indent=2), "quiz.json", "application/json")
    d3.download_button("Question paper (.txt)", quiz_to_text(quiz, False), "quiz_paper.txt")
    d4.download_button("Paper with key (.txt)", quiz_to_text(quiz, True), "quiz_with_key.txt")

    tab_prev, tab_quiz, tab_key = st.tabs(["Preview", "Take the quiz", "Answer key"])
    with tab_prev:
        reveal_all = st.toggle("Reveal all answers", key=f"reveal_{qid}")
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            st.caption(f"{q['subject']} / {q['topic']}  |  Difficulty: {q['difficulty']}")
            st.markdown("\n".join(f"- **{LETTERS[j]}.** {o}" for j, o in enumerate(q["options"])))
            ans = f"Answer: {LETTERS[q['answer_index']]}. {q['options'][q['answer_index']]}"
            if reveal_all:
                st.success(ans)
                st.write(q["explanation"])
            else:
                with st.expander("Reveal answer"):
                    st.success(ans)
                    st.write(q["explanation"])
            st.divider()

    with tab_quiz:
        submitted = st.session_state.get("submitted", False)
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            st.caption(f"{q['subject']} / {q['topic']}  |  Difficulty: {q['difficulty']}")
            pick = st.radio("Choose one", range(len(q["options"])), index=None, key=f"a_{qid}_{i}",
                            format_func=lambda j, o=q["options"]: f"{LETTERS[j]}. {o[j]}",
                            disabled=submitted, label_visibility="collapsed")
            if submitted:
                right = LETTERS[q["answer_index"]] + ". " + q["options"][q["answer_index"]]
                if pick == q["answer_index"]:
                    st.success("Correct. " + q["explanation"])
                else:
                    st.error(f"{'Not answered' if pick is None else 'Incorrect'}. Answer: {right}. " + q["explanation"])
            st.divider()
        if not submitted:
            if st.button("Submit quiz"):
                st.session_state["submitted"] = True
                st.rerun()
        else:
            res = score_quiz(quiz, [st.session_state.get(f"a_{qid}_{i}") for i in range(len(quiz))])
            m1, m2 = st.columns(2)
            m1.metric("Score", f"{int(res['correct'].sum())} / {len(res)}")
            m2.metric("Percentage", f"{res['correct'].mean() * 100:.0f}%")
            st.dataframe(res.groupby("topic")["correct"].agg(correct="sum", asked="count").reset_index(),
                         hide_index=True, width="stretch")

    with tab_key:
        st.dataframe(kdf, width="stretch", hide_index=True)
        st.caption("Questions by topic and difficulty")
        st.dataframe(pd.crosstab(kdf["topic"], kdf["difficulty"]).reindex(columns=LEVELS, fill_value=0), width="stretch")


facts_all = pd.DataFrame()

if __name__ == "__main__":
    main()
