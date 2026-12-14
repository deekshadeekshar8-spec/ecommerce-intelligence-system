# AI-Powered E-Commerce Intelligence System

**Live app:** <https://deeksha-ecommerce-intelligence.streamlit.app>  ·  **Code:** <https://github.com/deekshadeekshar8-spec/ecommerce-intelligence-system>

## Assignment answers at a glance

| Task | Answer | Details |
|------|--------|---------|
| **A1. Revenue per category** | Fitness **105** · Electronics **100** · Home **25** (total 230) | [Section 13](#13-expected-sales-analytics-results) |
| **A2. Top 2 products by quantity** | **Yoga Mat** (7 units) · **Wireless Mouse** (5 units) | [Section 13](#13-expected-sales-analytics-results) |
| **A. Cleaning** | Casing standardised ("wireless mouse" → "Wireless Mouse", "electronics" → "Electronics"); O3's missing category inferred as **Fitness** from O5 and flagged as inferred | [Section 13](#13-expected-sales-analytics-results) |
| **B1. Accuracy of the LLM labels** | **2 / 4 = 50%**. Wrong: R1 (Mixed → Positive), R4 (Neutral → Positive). Both are borderline; see the discussion | [Section 14](#14-the-50-baseline-accuracy) |
| **B2. Graph + query** | `(Customer)-[:PURCHASED]->(Product)-[:BELONGS_TO]->(Category)`. The query returns **Rahul → Wireless Mouse, Yoga Mat** (verified on a live Neo4j Aura database) | [Section 15](#15-the-synthetic-knowledge-graph-data) |

All numbers are calculated by the code from `data/*.csv`, not hardcoded, and are checked by the test suite (99 tests).

---

A beginner-friendly Streamlit dashboard that demonstrates four skills in one app:

| # | Section | What it shows | Main tool |
|---|---------|---------------|-----------|
| 1 | **Sales Analytics** | Cleans 5 orders, calculates revenue, top products, charts | Pandas, Plotly |
| 2 | **AI Sentiment Analysis** | Classifies product reviews as Positive / Negative / Neutral / Mixed | Google Gemini (`google-genai`) |
| 3 | **Model Evaluation** | Accuracy, confusion matrix, error analysis of supplied predictions | scikit-learn |
| 4 | **Knowledge Graph** | Customers, products, categories and reviews as a graph + a Cypher query | Neo4j |

---

## 1. Project overview

The app answers four questions:

1. *How much did we sell, and what sells best?* → clean the raw order data and compute metrics.
2. *What do customers feel about our products?* → ask Gemini to classify each review, with a structured JSON answer.
3. *How good were some earlier AI predictions?* → compare them with human reference labels using scikit-learn.
4. *Which products did unhappy customers buy?* → model customers, purchases and reviews as a graph in Neo4j and query it.

## 2. Main features

- **Overview page** (landing page): revenue, orders, reviews and baseline accuracy cards, a revenue-by-category donut, the top-2 products and quick links to the four sections. A sidebar menu switches between pages.
- Data validation with clear error messages (missing columns, bad quantities, negative prices, duplicate IDs).
- Safe inference of a missing category, with the reason shown in the dashboard.
- Gemini sentiment analysis with **JSON schema output**, strict validation, and friendly errors for missing keys, rate limits, network problems and invalid answers.
- Batch analysis with pauses between calls and automatic retry after rate limits.
- Baseline evaluation (50%) kept strictly separate from any live Gemini evaluation.
- Neo4j graph built with `MERGE` (safe to rerun), clearly labelled synthetic data, and real query results only.
- 97 automated tests that run **without** an API key or a database.

## 3. Technologies used and why

| Technology | Why it is used |
|------------|----------------|
| **Python 3.11+** | The programming language. (Developed and tested on Python 3.14.) |
| **Pandas** | Reading CSV files and doing table calculations (group by, sum, sort). |
| **Streamlit** | Turns a Python script into a web dashboard, with no HTML/JavaScript needed. |
| **Plotly** | Interactive charts (hover to see values). |
| **google-genai** | Google's official SDK for calling Gemini models. |
| **scikit-learn** | Standard, trusted implementations of accuracy, confusion matrix and classification report. |
| **neo4j** | Official driver for talking to a Neo4j graph database. |
| **python-dotenv** | Loads secrets from a local `.env` file so they never go in the code. |
| **pytest** | Runs the automated tests. |

## 4. Project folder structure

```
ecommerce-intelligence-system/
├── app.py                  # Streamlit dashboard (user interface only)
├── config.py               # Settings: file paths, model name, labels, env variables
├── data_cleaning.py        # Part A: load, validate, clean orders; sales metrics
├── sentiment_analysis.py   # Part B: Gemini sentiment analysis + JSON validation
├── evaluation.py           # Part C: accuracy, confusion matrix, error analysis
├── knowledge_graph.py      # Part D: Neo4j connection, demo graph, Cypher query
├── utils.py                # Shared chart styling and number formatting
├── data/
│   ├── orders.csv          # The 5 orders
│   └── reviews.csv         # The 4 reviews with reference labels and supplied predictions
├── tests/
│   ├── conftest.py              # Test setup (removes real secrets from the test environment)
│   ├── test_data_cleaning.py
│   ├── test_sentiment_analysis.py
│   ├── test_evaluation.py
│   └── test_knowledge_graph.py  # Offline tests with a fake Neo4j driver
├── .streamlit/config.toml  # Pink/green light theme for the dashboard (no secrets)
├── .env.example            # Template for your .env file (placeholders only)
├── .gitignore
├── requirements.txt
└── README.md
```

**Design idea:** the business logic (calculations, AI calls, database code) lives in separate modules, and `app.py` only displays things. That is why the logic can be tested without opening a browser.

## 5. Install Python

1. Download Python 3.11 or newer from <https://www.python.org/downloads/>.
2. During installation on Windows, tick **"Add python.exe to PATH"**.
3. Check it works (in PowerShell or Command Prompt):

```
python --version
```

## 6. Create a virtual environment (Windows)

A *virtual environment* is a private folder of packages just for this project, so it does not clash with other projects.

Open a terminal **inside the `ecommerce-intelligence-system` folder**, then:

Create environment:
```
python -m venv .venv
```

Activate environment:
```
.venv\Scripts\activate
```

You should now see `(.venv)` at the start of your prompt.

> If PowerShell says *"running scripts is disabled"*, run this once and try again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 7. Install dependencies

Install dependencies:
```
pip install -r requirements.txt
```

## 8. Configure environment variables

1. Copy `.env.example` and name the copy `.env` (in the same folder).
2. Open `.env` in a text editor and replace the placeholder values with your own.
3. Save, then restart the app.

```
GEMINI_API_KEY=...your key...
# GEMINI_MODEL=gemini-3.5-flash-lite   (optional)
NEO4J_URI=neo4j://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...your password...
NEO4J_DATABASE=neo4j
```

Both Gemini and Neo4j are **optional**. The app still runs without them; those sections then explain what is missing.

## 9. Get a Gemini API key

1. Go to <https://aistudio.google.com/apikey> and sign in with a Google account.
2. Click **Create API key**.
3. Paste the key into `.env` as `GEMINI_API_KEY=...`. Never paste it into a `.py` file.

**Changing the model:** set `GEMINI_MODEL` in `.env`, or change `DEFAULT_GEMINI_MODEL` in `config.py`. The default is `gemini-3.5-flash-lite`. In testing (December 2026) it answered in about 1 second and labelled all 4 sample reviews correctly, while `gemini-3.8-flash` took 35–260 seconds per review because of its built-in "thinking" step. Each call stops after 60 seconds (`GEMINI_TIMEOUT_SECONDS` in `config.py`) and shows an error instead of waiting forever. Model names change over time, so if you get a "model not found (HTTP 404)" error, pick a current name from <https://ai.google.dev/gemini-api/docs/models>.

## 10. Configure Neo4j

Pick **one** option:

**Option A – Neo4j Desktop (local, free)**
1. Install from <https://neo4j.com/download/>.
2. Create a new local database, set a password, and click **Start**.
3. In `.env`: `NEO4J_URI=neo4j://localhost:7687`, `NEO4J_USERNAME=neo4j`, your password, `NEO4J_DATABASE=neo4j`.

**Option B – Neo4j Aura (cloud, free tier)**
1. Create a free instance at <https://neo4j.com/cloud/aura/>.
2. Download the credentials file it gives you (the password is shown only once).
3. Use the `neo4j+s://xxxx.databases.neo4j.io` URI, username and password in `.env`. Copy the values exactly from the credentials file Aura gives you: on newer Aura Free instances the username **and** the database name are the instance ID (for example `6348be2d`), not `neo4j`.
4. Free instances pause after a few days without use; resume them at <https://console.neo4j.io>.

Then, in the dashboard: **Knowledge Graph → Check connection → Initialize demo graph → Run negative-review query**.

## 11. Run the Streamlit application

Run application:
```
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. Stop the app with `Ctrl + C` in the terminal.

## 12. Run the tests

Run tests:
```
python -m pytest -v
```

Expected: **97 passed**. The tests need no API key, no internet and no database: they use a fake Gemini client and a fake Neo4j driver. You may see one `DeprecationWarning` from inside the `google-genai` package on Python 3.14; it is harmless and not from this project's code.

You can also run each module on its own to see its output in the terminal:

```
python data_cleaning.py
python evaluation.py
python knowledge_graph.py
```

## 13. Expected sales analytics results

Calculated from `data/orders.csv` (nothing is hardcoded). The dashboard shows amounts in ₹; the CSV has no currency column, so the symbol is a display setting (`CURRENCY_SYMBOL` in `config.py`).

| Metric | Value |
|--------|-------|
| Total revenue | 230 |
| Total orders | 5 |
| Units sold | 13 |
| Electronics revenue | 100 (3×20 + 2×20) |
| Fitness revenue | 105 (5×15 + 2×15) |
| Home revenue | 25 (1×25) |
| Top product #1 | Yoga Mat, 7 units |
| Top product #2 | Wireless Mouse, 5 units |

**Cleaning steps:** `"wireless mouse"` → `"Wireless Mouse"` and `"electronics"` → `"Electronics"` (trim spaces + Title Case), so they count as the same product and category.

**Missing category (order O3, Yoga Mat):** the only other Yoga Mat order (O5) says *Fitness*, so O3 is filled with *Fitness* and marked **inferred**. This is an inference, not confirmed source data. If a product's known categories disagreed, or none existed, the row would get *Unknown* and be flagged for review instead.

## 14. The 50% baseline accuracy

| Review | Reference label | Supplied prediction | Correct? |
|--------|-----------------|---------------------|----------|
| R1 "Works fine but the battery died in a week." | Mixed | Positive | ❌ |
| R2 "Exactly what I needed, five stars!" | Positive | Positive | ✅ |
| R3 "Arrived broken, waste of money." | Negative | Negative | ✅ |
| R4 "It's okay, nothing special." | Neutral | Positive | ❌ |

Accuracy = correct ÷ total = **2 ÷ 4 = 50%**.

### Ambiguous and borderline cases

**Clear-cut (the LLM is right):**
- **R2** "Exactly what I needed, five stars!" is unambiguously **Positive**: explicit praise plus a top rating.
- **R3** "Arrived broken, waste of money." is unambiguously **Negative**: a defect plus explicit regret about the purchase.

**R1 "Works fine but the battery died in a week." (reference *Mixed*, LLM *Positive*): borderline, but the LLM is still wrong.**
- The review has a positive clause ("works fine") **and** a negative one (battery died). That is the definition of *Mixed*.
- Labelling it *Positive* ignores the second half entirely, so this is a real error and not just a matter of taste.
- It is still debatable whether *Mixed* or *Negative* fits best. The word "but" usually shifts emphasis to what follows, and a battery failing within a week is a serious defect: many customers would rate this 1–2 stars. Two careful annotators could reasonably disagree between *Mixed* and *Negative*.
- The LLM probably anchored on the opening words "Works fine".

**R4 "It's okay, nothing special." (reference *Neutral*, LLM *Positive*): the most ambiguous case.**
- "Okay" is mildly positive on its own, but "nothing special" cancels it out. The overall tone is lukewarm, which most annotation guidelines call *Neutral*.
- On a 5-star scale this would usually be a 3: satisfied enough not to complain, not enough to recommend.
- The Neutral/weak-Positive boundary is where human annotators disagree most, and LLMs are known to lean towards Positive on polite, mild wording.
- Calling *Positive* here is a defensible near-miss, not an absurd answer, but it does not match the reference label.

**What this means for the score:**
- The 50% depends heavily on **where the label boundaries are drawn**. With a 3-class scheme (no *Mixed*), R1 could be scored differently. If borderline errors were given partial credit, the score would be higher.
- Both errors go **in the same direction** (towards *Positive*). That suggests a positivity bias, which matters more than the raw number: a system using these labels would over-report customer satisfaction.
- With only **4 reviews**, one changed answer moves accuracy by 25 points. The result shows the kind of mistakes made, not a reliable accuracy estimate. A fair evaluation needs many more reviews, clear written labelling guidelines, and ideally two human annotators, so their agreement can be measured.
- For comparison, the dashboard can also run Gemini on the same reviews. That result is shown **separately** and never replaces the supplied labels.

The confusion matrix uses the fixed label order **Mixed, Negative, Neutral, Positive** (rows = reference, columns = prediction).

**Important:** the supplied predictions come from `reviews.csv` and are never replaced. If you run Gemini on the reviews (batch button), its accuracy is shown in a **separate** section. Four reviews are far too few to say how good any model is in general: one changed answer moves accuracy by 25 points.

## 15. The synthetic knowledge graph data

The CSV files contain **no customer IDs**, so real customer relationships cannot be built from them. The graph therefore uses a small **invented** demo dataset:

- Customers: Rahul, Priya
- Purchases: Rahul → Wireless Mouse, Rahul → Yoga Mat, Priya → Desk Lamp
- Reviews: Rahul → negative review about Wireless Mouse; Priya → positive review about Desk Lamp
- Categories: Wireless Mouse → Electronics, Yoga Mat → Fitness, Desk Lamp → Home

Every node and purchase is stored with `synthetic: true`. These are **not real transactions**.

Graph shape:
```
(Customer)-[:PURCHASED]->(Product)-[:BELONGS_TO]->(Category)
(Customer)-[:WROTE]->(Review)-[:ABOUT]->(Product)
```

The query:
```cypher
MATCH (c:Customer)-[:WROTE]->(r:Review)          // customers and the reviews they wrote
WHERE toLower(r.sentiment) = "negative"          // only negative reviews (case-insensitive)
MATCH (c)-[:PURCHASED]->(p:Product)              // everything those customers bought
RETURN DISTINCT c.name AS Customer, p.name AS Product   // no duplicate rows
ORDER BY Customer, Product;                      // predictable order
```

Expected output with the demo data: `Rahul | Wireless Mouse` and `Rahul | Yoga Mat`. The dashboard only shows rows that Neo4j actually returns.

`MERGE` means "find it, or create it if it doesn't exist", so clicking **Initialize demo graph** several times never creates duplicates.

## 16. Common errors and solutions

| Message | Cause | Fix |
|---------|-------|-----|
| `'python' is not recognized` | Python not on PATH | Reinstall Python and tick "Add to PATH". |
| `running scripts is disabled on this system` | PowerShell policy blocks `activate` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: No module named 'streamlit'` | Virtual environment not active | Run `.venv\Scripts\activate`, then `pip install -r requirements.txt`. |
| `[WinError 206] The filename or extension is too long` during install | The project folder path is very long (Windows 260-character limit) | Move the project to a short path such as `C:\projects\ecommerce-intelligence-system`. |
| `GEMINI_API_KEY is not set` | No `.env` file or placeholder value | Create `.env` from `.env.example` and restart the app. On Streamlit Cloud, add it under Settings → Secrets. |
| `Gemini did not answer within 60 seconds` | Model busy or slow | Try again, or set `GEMINI_MODEL` to a faster model. |
| `Gemini rejected the API key (HTTP 401/403)` | Wrong or revoked key | Create a new key in Google AI Studio. |
| `Gemini model '…' was not found (HTTP 404)` | Model name retired | Set `GEMINI_MODEL` to a current model name. |
| `Gemini rate limit or quota reached (HTTP 429)` | Too many requests (free tier) | Wait a minute and try again. |
| `Cannot reach the Neo4j server` | Neo4j not running or wrong URI | Start the database; check `NEO4J_URI`. |
| `Neo4j rejected the username or password` | Wrong credentials | Check `NEO4J_USERNAME` / `NEO4J_PASSWORD`. |
| `Database 'x' does not exist` | Wrong `NEO4J_DATABASE` | Local Neo4j: usually `neo4j`. Aura Free: often the instance ID; check your credentials file. |
| Query returns 0 rows | Graph not initialized yet | Click **Initialize demo graph** first. |

## 17. Security instructions

- Secrets live **only** in `.env`, which is listed in `.gitignore` and must never be committed.
- **Deployed on Streamlit Community Cloud?** Put the same values under the app's **Settings → Secrets** instead. That box uses TOML, so every value needs quotes (in `.env` they don't):

  ```toml
  GEMINI_API_KEY = "your-key"
  NEO4J_URI = "neo4j+s://xxxx.databases.neo4j.io"
  NEO4J_USERNAME = "xxxx"
  NEO4J_PASSWORD = "your-password"
  NEO4J_DATABASE = "xxxx"
  ```
- Never share screenshots that show a key or password. If one leaks, create a new one and delete the old one.
- `.env.example` contains placeholders only. Values starting with `your-` are treated as "not set".
- The API key and the Neo4j password are never printed, logged or shown in the dashboard. Error messages are cleaned (`_redact`) in case a service echoes them back.
- Cypher queries use **parameters** (`$customers`, …) rather than string concatenation, which prevents injection.
- If a key is ever exposed, delete it in Google AI Studio and create a new one.

## 18. Limitations and assumptions

- **Tiny datasets:** 5 orders and 4 reviews are for demonstration. The metrics show that the method works, not real business performance.
- **Category inference** is a reasoned guess, labelled as such. It is not confirmed source data.
- **Title Case cleaning** would turn names like "iPhone" into "Iphone"; a real system would use a product master list.
- **Gemini** output can vary between model versions, and live calls need internet access and a valid key. Live Gemini calls were tested with a real key in December 2026 (`gemini-3.5-flash-lite`: 4/4 sample reviews matched the reference labels). Model output can change over time.
- **Neo4j** behaviour is tested offline with a fake driver, plus a real driver against an unreachable address (to check error handling). In December 2026 the demo graph and query were also run against a live Neo4j Aura Free instance, locally and from the deployed app. The query returned Rahul | Wireless Mouse and Rahul | Yoga Mat, and running the setup twice did not create duplicate nodes.
- **Knowledge-graph data is synthetic** and unrelated to the order CSV's (customer-less) transactions.
- Live Gemini results are stored only for the current browser session.
