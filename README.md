# AI-30: MCQ Quiz Generator from Question Bank

Trainers upload short facts per topic and get a ready quiz with answers, explanations and difficulty tags.
Stack: **Streamlit** (UI), **Groq API** (question writing), **Pandas** (dataset and export).

## Run
```bash
pip install -r requirements.txt
```
Add your Groq key in **one** of these places (the app has no key box and the key is never in the code):
- **`.env`** in the project folder: copy `.env.example` to `.env` and set `GROQ_API_KEY=...`
- **`.streamlit/secrets.toml`**: copy `.streamlit/secrets.toml.example` and set `GROQ_API_KEY = "..."`

Both files are listed in `.gitignore`, so they are not committed. Then:
```bash
streamlit run app.py
```
Keep `topic_facts.csv` in the same folder as `app.py`. It loads by default and you can upload your own.

## Technical constraints and how they are met
| Constraint | How |
|---|---|
| Streamlit UI in `app.py`, LLM only through Groq | One file, one Groq client (`max_retries=2`, 30 s timeout). No other LLM or web call. |
| Key from `st.secrets` or `.env` | `get_api_key()` checks `st.secrets`, then `.env`. Placeholder values are ignored. `test_rules.py` scans the code for hardcoded `gsk_` keys. |
| Counts, totals, averages and filters by pandas | Subject, topic and difficulty filters, the dataset summary table (facts per topic and difficulty, average words per fact), quiz counts and the quiz score and percentage all use pandas. The LLM is never asked to count or calculate. |
| Send only the rows and columns a prompt needs | Only `fact_id, topic, fact, difficulty` of the chosen facts go out, in batches of 5, plus up to 3 other facts from the same topic. Facts are cut at 600 characters. The CSV and the `subject` column are never sent. |
| Clear messages for API errors, empty results and bad AI output | See below. |

## Error messages shown in the UI
- No key, rejected key, rate limit, timeout, no internet, unavailable model, other HTTP errors: each has its own plain message. A bad key or no connection stops the run after the first failure instead of repeating the call.
- AI output that is not valid JSON or has the wrong structure: ignored and reported.
- Empty result: if no question passes the checks, the app says so and lists why each output was rejected.
- Partial result: a warning shows how many questions were valid.
- Dataset problems: empty file, header-only file, wrong columns, not a CSV.

## Dataset format (`topic_facts.csv`, 96 rows)
`fact_id, subject, topic, fact, difficulty` (Easy / Medium / Hard)

## How it works
1. **Load and validate (Pandas):** checks columns, trims text, drops blanks and duplicates, fixes unknown difficulty to Medium.
2. **Select facts:** filter by subject, topic and difficulty. Facts are picked round-robin across topics so every chosen topic appears.
3. **Generate (Groq):** facts go to the model in batches of 5 as JSON, together with 3 related facts from the same topic to help it write believable wrong options. The model returns the question, the correct answer, the wrong options, an explanation and a difficulty.
4. **Strict validation in Python (critical AI rule):** the reply must be `{"questions": [...]}`. Each question is rejected, never repaired, if it:
   - is not a JSON object, or has a missing or wrongly typed field;
   - has a missing or empty correct answer;
   - does not have exactly 3 wrong options (so exactly 4 options in total);
   - has duplicate options (compared ignoring case and punctuation, including a wrong option that repeats the answer);
   - uses "All / None / Both of the above".
   Rejected facts are retried once on their own.
5. **Mandatory fact check:** a second Groq call judges every question against its source fact. A question is kept only if the checker explicitly confirms that the answer is supported and every wrong option is clearly wrong. Missing or failed checks count as a fail. Failed questions are rewritten once, then dropped.
6. **Shuffle and final guard:** Python shuffles the options, then `final_check()` confirms 4 unique options and that the answer index points at exactly one matching option.
7. **Show and export:**
   - **Preview:** each question with a "Reveal answer" expander, or one toggle to reveal all.
   - **Take the quiz:** pick answers, press Submit, and see the score with an explanation for each question.
   - **Answer key:** a table of every question, option, answer and explanation.
   - **LMS CSV:** `quiz_lms.csv` (UTF-8 with BOM, so Excel and most LMS importers read it), plus JSON and text papers.

## Upload errors handled
Empty file, header-only file, wrong columns (the message lists what was found and what is required), and a file that is not a CSV.

## Design notes
- Questions are grounded in the given fact only, so explanations can be checked against the dataset.
- Difficulty tag = the model's rating of the question it wrote, falling back to the dataset's tag if it returns something invalid.
- Lower "Creativity" gives safer, more literal questions. Raise it for more varied wording.

## Automated tests
`python test_rules.py` checks duplicate options, missing answers, wrong option counts, bad JSON types, and questions that fail the fact check.

## Quick test checklist
- Run `python test_rules.py`.
- Generate 10 questions from all topics and confirm 4 unique options, one correct answer and an explanation each. The caption under the heading shows how many outputs were rejected.
- Filter to one topic or one difficulty and confirm only those facts are used.
- Submit the quiz and confirm the score and explanations.
- Open Preview and reveal one answer, then reveal all.
- Upload an empty file and a file with wrong columns and confirm each shows a clear error.
- Download the LMS CSV and open it in Excel.
- Remove the API key and confirm a clear error appears.

## Ideas to extend
Add a true/false question type, a "regenerate this question" button, difficulty calibration from learner results, or saving quizzes to a question bank file.
