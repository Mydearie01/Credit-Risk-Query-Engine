# =============================================================================
# Northbridge Bank - Credit Risk Natural-Language Query Engine (Streamlit app)
#
# Converted from: Learner_Notebook_Project_3_Credit_Risk_Query_Engine.ipynb
#
# Pipeline: classify intent -> verified template OR generated SQL -> validation
#           gate (5 checks) -> retry once (generated track) -> escalate if still
#           failing -> execute (read-only) -> narrative response + confidence.
#
# Required files next to this script:
#   - credit_risk_portfolio.db   (SQLite database, opened read-only)
#   - test_queries.csv           (ground-truth test cases, used for examples + evaluation)
#
# Credentials (any ONE of these):
#   - .streamlit/secrets.toml  ->  OPENAI_API_KEY = "...", OPENAI_API_BASE = "..."
#   - environment variables    ->  OPENAI_API_KEY, OPENAI_API_BASE (or OPENAI_BASE_URL)
#   - config.json              ->  {"OPENAI_API_KEY": "...", "OPENAI_API_BASE": "..."}
# =============================================================================

import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import sqlparse
import streamlit as st
from langchain_openai import ChatOpenAI


# =============================================================================
# Configuration
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = os.environ.get("DB_PATH", str(BASE_DIR / "credit_risk_portfolio.db"))
CSV_PATH = os.environ.get("TEST_QUERIES_PATH", str(BASE_DIR / "test_queries.csv"))
CONFIG_JSON_PATH = str(BASE_DIR / "config.json")

DEFAULT_MODEL = "gpt-4o-mini"
MAX_ROWS_FOR_NARRATIVE = 200   # cap on rows sent to the LLM for the narrative step

# Shown only if test_queries.csv is not found (so the UI is still usable).
FALLBACK_EXAMPLES = [
    ("Sector-specific NPA", "What is the total NPA exposure in the Real Estate sector?"),
    ("DPD aging profile", "Show me the aging profile of the portfolio by days-past-due bucket."),
    ("Restructured portfolio", "What is the total outstanding on restructured loans by sector?"),
    ("Average interest rate", "What is the average interest rate by sector?"),
    ("Stage 3 trend", "How has Stage 3 exposure trended over the last four quarters?"),
]


# =============================================================================
# Credentials and LLM setup
# =============================================================================
def get_setting(name, default=None):
    """Looks up a setting in st.secrets, then environment variables."""
    try:
        value = st.secrets.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name, default)


def load_credentials():
    """
    Loads OpenAI credentials from st.secrets / environment / config.json and
    stores them as environment variables (same behaviour as the notebook).
    Returns (api_key, api_base).
    """
    api_key = get_setting("OPENAI_API_KEY")
    api_base = get_setting("OPENAI_API_BASE") or get_setting("OPENAI_BASE_URL")

    if not api_key and os.path.exists(CONFIG_JSON_PATH):
        with open(CONFIG_JSON_PATH, "r") as file:
            config = json.load(file)
            api_key = config.get("OPENAI_API_KEY")
            api_base = api_base or config.get("OPENAI_API_BASE")

    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    if api_base:
        os.environ["OPENAI_BASE_URL"] = api_base
    return api_key, api_base


@st.cache_resource(show_spinner=False)
def get_llms(model_name, evaluator_model_name, api_base):
    """Creates the generation LLM and the evaluator (relevance-check) LLM."""
    kwargs = {"temperature": 0}
    if api_base:
        kwargs["base_url"] = api_base
    llm_ = ChatOpenAI(model=model_name, **kwargs)
    evaluator_llm_ = ChatOpenAI(model=evaluator_model_name, **kwargs)
    return llm_, evaluator_llm_


# Module-level handles used by the tool functions (set in main()).
llm = None
evaluator_llm = None


# =============================================================================
# Database loading (read-only)
# =============================================================================
@st.cache_resource(show_spinner=False)
def get_connection(db_path):
    """Read-only SQLite connection (URI mode with ?mode=ro blocks all writes)."""
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    # check_same_thread=False: Streamlit may run reruns on different threads.
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


@st.cache_data(show_spinner=False)
def load_ground_truth(csv_path):
    """Loads test_queries.csv (ground-truth test cases)."""
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


# Database schema that is provided to the LLM in the prompts
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""
DATABASE_SCHEMA = database_schema


# =============================================================================
# Verified Query Template Library
# =============================================================================

# VQ1: Sector-wise Outstanding and NPA Breakdown
sql_1 = """
SELECT
    s.sector_name,
    ROUND(SUM(l.total_outstanding) / 1e6, 2) AS total_outstanding_mn,
    ROUND(SUM(CASE WHEN l.asset_classification IN ('Substandard', 'Doubtful', 'Loss')
                   THEN l.total_outstanding ELSE 0 END) / 1e6, 2) AS npa_outstanding_mn
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
GROUP BY s.sector_name
ORDER BY total_outstanding_mn DESC
"""

# VQ2: Portfolio Outstanding by Loan Category
sql_2 = """
SELECT
    l.loan_category,
    COUNT(*) AS loan_count,
    ROUND(SUM(l.total_outstanding) / 1e6, 2) AS total_outstanding_mn
FROM loan_master l
GROUP BY l.loan_category
ORDER BY total_outstanding_mn DESC
"""

# VQ3: IFRS 9 Stage-wise ECL Summary (latest reporting quarter)
sql_3 = """
SELECT
    p.ifrs9_stage,
    COUNT(*) AS loan_count,
    ROUND(SUM(p.ead_amount) / 1e6, 2) AS total_ead_mn,
    ROUND(SUM(p.ecl_amount) / 1e6, 2) AS total_ecl_mn
FROM provisioning p
WHERE p.reporting_date = '2025-09-30'
GROUP BY p.ifrs9_stage
ORDER BY p.ifrs9_stage
"""

# VQ4: Provision Coverage Ratio by Sector (latest reporting quarter)
sql_4 = """
SELECT
    s.sector_name,
    ROUND(AVG(p.provision_coverage_ratio), 2) AS avg_provision_coverage_ratio
FROM provisioning p
JOIN loan_master l ON p.loan_account_number = l.loan_account_number
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY s.sector_name
ORDER BY avg_provision_coverage_ratio DESC
"""

# VQ5: Top 10 Loan Exposures
sql_5 = """
SELECT
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1e6, 2) AS total_outstanding_mn,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
ORDER BY l.total_outstanding DESC
LIMIT 10
"""

# VQ6: Top 5 Business Group Exposures
sql_6 = """
SELECT
    l.group_name,
    COUNT(*) AS loan_count,
    ROUND(SUM(l.total_outstanding) / 1e6, 2) AS total_exposure_mn
FROM loan_master l
WHERE l.group_name IS NOT NULL AND TRIM(l.group_name) <> ''
GROUP BY l.group_name
ORDER BY total_exposure_mn DESC
LIMIT 5
"""

# VQ7: All Overdue Loan Accounts
sql_7 = """
SELECT
    l.loan_account_number,
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1e6, 2) AS total_outstanding_mn,
    l.days_past_due,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE l.days_past_due > 0
ORDER BY l.days_past_due DESC
"""

# VQ8: DPD Bucket Distribution
sql_8 = """
SELECT
    CASE
        WHEN l.days_past_due = 0 THEN '0 (Current)'
        WHEN l.days_past_due BETWEEN 1 AND 30 THEN '1-30'
        WHEN l.days_past_due BETWEEN 31 AND 60 THEN '31-60'
        WHEN l.days_past_due BETWEEN 61 AND 90 THEN '61-90'
        WHEN l.days_past_due > 90 THEN '90+'
    END AS dpd_bucket,
    COUNT(*) AS loan_count,
    ROUND(SUM(l.total_outstanding) / 1e6, 2) AS total_outstanding_mn
FROM loan_master l
WHERE l.days_past_due IS NOT NULL
GROUP BY dpd_bucket
ORDER BY MIN(l.days_past_due)
"""

# VQ9: Latest Rating Downgrades
sql_9 = """
SELECT
    r.borrower_id,
    r.previous_rating,
    r.internal_rating,
    r.pd_estimate
FROM borrower_rating r
WHERE r.rating_date = '2025-09-30'
  AND r.rating_direction = 'Downgraded'
ORDER BY r.pd_estimate DESC
"""

# VQ10: ECL Trend Across Reporting Quarters
sql_10 = """
SELECT
    p.reporting_date,
    ROUND(SUM(p.ecl_amount) / 1e6, 2) AS total_ecl_mn
FROM provisioning p
GROUP BY p.reporting_date
ORDER BY p.reporting_date
"""

verified_query_library = {
    'VQ1': {
        'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors',
        'sql': sql_1
    },
    'VQ2': {
        'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)',
        'sql': sql_2
    },
    'VQ3': {
        'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter',
        'sql': sql_3
    },
    'VQ4': {
        'description': 'Average provision coverage ratio by sector for the latest reporting quarter',
        'sql': sql_4
    },
    'VQ5': {
        'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level',
        'sql': sql_5
    },
    'VQ6': {
        'description': 'Top 5 largest exposures aggregated at the business group level',
        'sql': sql_6
    },
    'VQ7': {
        'description': 'All overdue loan accounts with their days past due and asset classification',
        'sql': sql_7
    },
    'VQ8': {
        'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio',
        'sql': sql_8
    },
    'VQ9': {
        'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle',
        'sql': sql_9
    },
    'VQ10': {
        'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time',
        'sql': sql_10
    }
}


# =============================================================================
# Tool Definitions
# =============================================================================
def _strip_sql_fences(text):
    """Removes markdown code fences from an LLM SQL response."""
    text = re.sub(r'^```sql\s*|\s*```$', '', text, flags=re.IGNORECASE | re.MULTILINE).strip()
    text = re.sub(r'^```\s*|\s*```$', '', text, flags=re.MULTILINE).strip()
    return text


# ----------------------------- Intent Classification -------------------------
def classify_intent(user_question, query_library):
    '''
    Classifies the user question and decides which route to take.

    Returns:
    - dict: Contains 'route' (verified or generated),
                     'query_id' (template ID or None),
                     'match_reason' (short explanation of the decision).
    '''

    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
You are the intent router for Northbridge Bank's commercial-lending credit-risk query engine.
Decide whether the user's question can be answered by one of the pre-approved VERIFIED query
templates listed below, or whether fresh SQL must be GENERATED.

### ROUTING RULES
- Choose "verified" only when ONE template already returns the metric, the grouping/dimension
  and the time basis that the question needs. A template may return more rows than the user
  asked about (for example all sectors when the user asks about a single sector); that is
  acceptable because a later step narrows the answer to the relevant rows.
- Choose "generated" when the question needs a metric, column, filter, dimension, time period
  or calculation that NO template provides (for example interest rates, restructured loans,
  one specific IFRS 9 stage across several quarters, branch or relationship-manager cuts), or
  when it would need several templates combined.
- Do NOT force-fit. A template that is merely on a similar topic is not a match. If you are
  unsure between a partial match and no match, choose "generated".
- When the route is "generated", query_id must be null.

### USER QUESTION
{user_question}

### VERIFIED QUERY TEMPLATES
{library_descriptions}

### OUTPUT

Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


# ----------------------------- Query Generation ------------------------------
def generate_query(user_question, schema_context):
    '''
    Generates a candidate SQL query for a novel question using the database schema.

    Returns:
    - str: Candidate SQL query as a string.
    '''

    generation_prompt = f"""
You are a senior credit-risk data analyst at a commercial bank. Write ONE read-only SQLite query
that answers the user's question using only the tables and columns in the schema below.

### RULES
- Output a single SELECT statement (a WITH ... SELECT is allowed). Never write INSERT, UPDATE,
  DELETE, DROP, ALTER, REPLACE, TRUNCATE or ATTACH, and never write more than one statement.
- Use only tables and columns that appear in the schema. Do not invent columns.
- Use SQLite syntax and functions only.
- Join sector_master to loan_master on sector_code whenever a sector name is needed; join
  provisioning to loan_master on loan_account_number; join borrower_rating to loan_master on
  borrower_id.
- NPA means asset_classification IN ('Substandard', 'Doubtful', 'Loss').
- "Latest" provisioning quarter is reporting_date = '2025-09-30'; "latest" rating cycle is
  rating_date = '2025-09-30'. For trend / over-time / quarterly questions, do NOT filter to a
  single date: group by reporting_date (provisioning) or rating_date (borrower_rating) and
  order chronologically.
- Report monetary amounts in USD millions: divide by 1e6, ROUND to 2 decimals, and name the
  alias with an _mn suffix (for example total_outstanding_mn). Keep percentages and rates as
  stored, rounded to 2 decimals.
- Give every output column a clear alias, and add an ORDER BY that makes the result easy to read.
- Do not add a LIMIT unless the question asks for a top-N or a specific number of rows.
- Return ONLY the SQL. No explanation, no comments, no markdown fences.

### USER QUESTION
{user_question}

### DATABASE SCHEMA
{schema_context}

"""

    sql = llm.invoke(generation_prompt).content.strip()
    return _strip_sql_fences(sql)   # Strip markdown fences if present


# ----------------------------- Query Validation ------------------------------
def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):
    '''
    Validates a candidate SQL query through five checks before execution.

    Returns:
    - dict: Contains 'passed' (bool), 'failed_check' (str or None), 'details' (str),
            and 'relevance_confidence' (float, 0-1).
    '''

    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None
    }

    # Check 1: Read-only shape check
    sql_upper = candidate_sql.upper().strip()
    forbidden_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE', 'REPLACE', 'ATTACH']
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result
    if ';' in candidate_sql.rstrip(';').rstrip():
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result

    # Check 2: Schema conformance check
    cur = db_connection.cursor()
    real_tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    real_columns = set()
    for t in real_tables:
        for col_info in cur.execute(f"PRAGMA table_info({t})").fetchall():
            real_columns.add(col_info[1].lower())
    parsed = sqlparse.parse(candidate_sql)[0]
    tokens = [str(t).strip().lower() for t in parsed.flatten() if t.ttype is None or 'Name' in str(t.ttype)]
    referenced_identifiers = re.findall(r'\b[a-z_][a-z0-9_]*\b', candidate_sql.lower())
    sql_keywords = {'select', 'from', 'where', 'and', 'or', 'group', 'by', 'order', 'having', 'limit', 'join', 'on', 'as', 'case',
                    'when', 'then', 'else', 'end', 'sum', 'count', 'avg', 'min', 'max', 'round', 'desc', 'asc', 'left', 'right',
                    'inner', 'outer', 'distinct', 'null', 'is', 'not', 'in', 'like', 'with', 'union', 'all', 'between', 'coalesce'}
    unknown = [tok for tok in referenced_identifiers
               if tok not in sql_keywords and tok not in real_columns and tok not in real_tables
               and not tok.isdigit() and tok not in ('s', 'l', 'p', 'r', 'e6')]
    # NOTE (kept from the notebook): `unknown` is computed for inspection but is not
    # enforced, because legitimate aliases (e.g. total_outstanding_mn) would be flagged.
    # Real schema errors are caught by Check 3 (EXPLAIN) below.

    # Check 3: Parse-and-plan dry run using EXPLAIN
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result

    # Check 4: LLM relevance check
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage — judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""
You are a senior credit-risk SQL reviewer at a commercial bank. Decide whether the SQL query
below correctly answers the user's question against the SQLite database described in the schema.

### WHAT TO CHECK
1. Tables and joins: the right tables are used and joined on the correct keys.
2. Metric: the measure that is calculated is the one the question asks for (for example
   total_outstanding vs. outstanding_principal, ecl_amount vs. provision_held).
3. Aggregation and grouping: the GROUP BY level, filters and ordering match the question.
4. NPA logic: NPA means asset_classification IN ('Substandard', 'Doubtful', 'Loss').
5. Date logic: the latest provisioning reporting_date and latest rating_date are 2025-09-30;
   trend / over-time questions must NOT be restricted to a single date.
6. The query is a read-only SELECT.

### TRACK CONTEXT
{track_context}

### USER QUESTION
{user_question}

### CANDIDATE SQL
{candidate_sql}

### DATABASE SCHEMA
{DATABASE_SCHEMA}

### SCORING GUIDE
- 0.90 to 1.00: fully answers the question with correct tables, metric, grouping and date logic.
- 0.70 to 0.89: answers the question; only minor, non-material imperfections.
- 0.60 to 0.69: borderline; partially answers the question.
- below 0.60 (verdict "no"): wrong metric, wrong tables, wrong date or NPA logic, or does not
  answer the question.

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}

"""
    relevance_response = evaluator_llm.invoke(relevance_prompt).content.strip()
    json_match = re.search(r'\{.*\}', relevance_response, re.DOTALL)
    if json_match:
        try:
            relevance_json = json.loads(json_match.group())
        except json.JSONDecodeError:
            relevance_json = None
        if relevance_json is not None:
            confidence = relevance_json.get('confidence', 0.0)
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = 0.0
            result['relevance_confidence'] = confidence
            if relevance_json.get('verdict') == 'no' or confidence < 0.6:
                result['failed_check'] = 'llm_relevance'
                result['details'] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
                return result

    # Check 5: Verified template integrity check (verified track only)
    if query_id and query_id in query_library:
        expected_sql = query_library[query_id]['sql']
        try:
            # Wrapped in a sub-select so templates that already end in ORDER BY / LIMIT
            # (VQ5, VQ6) can still be probed for their column structure with LIMIT 0.
            expected_inner = expected_sql.strip().rstrip(';').strip()
            actual_inner = candidate_sql.strip().rstrip(';').strip()
            expected_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({expected_inner}) LIMIT 0").description]
            actual_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({actual_inner}) LIMIT 0").description]
            if len(expected_cols) != len(actual_cols):
                result['failed_check'] = 'template_integrity'
                result['details'] = f'Expected {len(expected_cols)} columns, got {len(actual_cols)}'
                return result
        except sqlite3.Error as e:
            result['failed_check'] = 'template_integrity'
            result['details'] = f'Template integrity check failed: {str(e)}'
            return result

    result['passed'] = True
    result['details'] = 'All validation checks passed'
    return result


# ----------------------------- Retry Generation ------------------------------
def retry_generation(user_question, failed_sql, error_message, schema_context):
    '''
    Regenerates SQL after a validation failure, feeding the error back to the LLM.

    Returns:
    - str: Revised SQL as a string.
    '''

    retry_prompt = f"""
You are a senior credit-risk data analyst at a commercial bank. A SQLite query that you wrote
failed validation. Correct it so that it answers the user's question and passes validation,
while preserving the user's original intent.

### RULES
- Output ONE read-only SQLite statement: a SELECT (or WITH ... SELECT). Never use INSERT, UPDATE,
  DELETE, DROP, ALTER, REPLACE, TRUNCATE or ATTACH, and never write more than one statement.
- Use only tables and columns that appear in the schema. Do not invent columns.
- Fix the specific problem named in the validation error. If the error says the query did not
  answer the question, re-check the metric, tables, joins, grouping and date logic.
- NPA means asset_classification IN ('Substandard', 'Doubtful', 'Loss'). The latest
  reporting_date / rating_date is 2025-09-30; trend questions must not be limited to one date.
- Report monetary amounts in USD millions (divide by 1e6, ROUND to 2 decimals, alias ending _mn).
- Return ONLY the corrected SQL. No explanation, no comments, no markdown fences.

User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

"""

    revised_sql = llm.invoke(retry_prompt).content.strip()
    return _strip_sql_fences(revised_sql)


# ----------------------------- Query Execution -------------------------------
def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Reasonableness checks
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    for col in df.select_dtypes(include='number').columns:
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    if len(result['warnings']) > 2:
        result['reasonable'] = False

    return result


# ----------------------------- Response Generation ---------------------------
def generate_response(user_question, dataframe, route, query_id=None):
    '''
    Generates a focused natural language response from the query result.

    Returns:
    - str: Natural language response focused on what the user asked.
    '''

    total_rows = len(dataframe)
    shown = dataframe.head(MAX_ROWS_FOR_NARRATIVE)
    truncation_note = (
        f"(Only the first {MAX_ROWS_FOR_NARRATIVE} of {total_rows} rows are shown here; "
        f"say so if the answer depends on the omitted rows.)"
        if total_rows > MAX_ROWS_FOR_NARRATIVE else ""
    )

    response_prompt = f"""
You are a credit-risk analyst at Northbridge Bank answering a business user's question about the
commercial lending portfolio. Use ONLY the query result below; do not use outside knowledge.

### RULES
- Answer exactly what was asked and nothing more. If the result contains more rows than the
  question needs (for example all sectors when one sector was asked about), focus on the
  relevant rows and mention others only if they help (for example a ranking or comparison).
- Quote exact figures from the result. Columns ending in _mn are in USD millions; say "USD ... million".
  Do not recalculate, round differently or invent numbers.
- Lead with the direct answer in the first sentence, then add at most 2-3 supporting sentences
  or short bullet points. Keep it concise and in plain business English (no SQL jargon).
- If the question asks for something the result does not contain (for example a specific sector
  that is missing), say that plainly instead of guessing.
- If the result is empty, say that no matching records were found.

### USER QUESTION
{user_question}

### QUERY RESULT ({total_rows} rows)
{shown.to_string()}
{truncation_note}

"""

    narrative = llm.invoke(response_prompt).content.strip()
    return narrative


# =============================================================================
# Pipeline Orchestration
# =============================================================================
def run_pipeline(user_question, db_connection, query_library, schema_context, verbose=True):
    '''
    Runs the complete query engine pipeline for a single user question.

    Parameters:
    - user_question (str): The natural language question.
    - db_connection: SQLite connection object.
    - query_library (dict): Verified query template library.
    - schema_context (str): Database schema description.
    - verbose (bool): If True, also prints the stages to the server console.

    Returns:
    - dict: Complete pipeline output including narrative, SQL, data, log and trace.
            The 'trace' list holds the stage-by-stage messages (shown in the UI).
    '''

    log = {
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'confidence': None,
        'narrative': None,
        'execution_warnings': []
    }
    trace = []

    def emit(message):
        trace.append(message)
        if verbose:
            print(message)

    # Step 1: Intent classification
    classification = classify_intent(user_question, query_library)
    log['route'] = classification['route']
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')

    emit(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
    emit(f"    Reason: {log['match_reason']}")

    # Step 2: Query construction
    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql']
    else:
        candidate_sql = generate_query(user_question, schema_context)
    log['candidate_sql'] = candidate_sql

    emit(f"[2] Query Construction: {'loaded from library' if log['route'] == 'verified' else 'generated fresh SQL'}")

    # Step 3: Validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])
    log['gate_result'] = gate

    emit(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
    if not gate['passed']:
        emit(f"    Failed check: {gate.get('failed_check')}")
        emit(f"    Details: {gate.get('details')}")

    # Step 4: Retry once on generated track if validation fails
    if not gate['passed'] and log['route'] == 'generated':
        emit(f"    Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate

        emit(f"    Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
        if not gate['passed']:
            emit(f"    Retry failed check: {gate.get('failed_check')}")
            emit(f"    Retry details: {gate.get('details')}")

    # Step 5: Escalate if still failing
    if not gate['passed']:
        log['escalated'] = True
        log['narrative'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = 'ESCALATED'
        emit(f"[!] Escalated to human: {gate['details']}")
        return {'log': log, 'dataframe': None, 'trace': trace, **log}

    # Step 6: Execute
    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)
    log['execution_warnings'] = exec_result['warnings']

    emit(f"[4] Execute: {len(df)} rows returned")
    if exec_result['warnings']:
        emit(f"    Warnings: {exec_result['warnings']}")

    # Step 7: Response generation
    narrative = generate_response(user_question, df, log['route'], log['query_id'])
    log['narrative'] = narrative

    # Confidence: carried directly from the validation gate's relevance check (0-1)
    log['confidence'] = gate.get('relevance_confidence')

    emit(f"[6] Response Generation: confidence={log['confidence']}")

    return {'log': log, 'dataframe': df, 'trace': trace, **log}


# =============================================================================
# Evaluation Against Ground Truth
# =============================================================================
def evaluate_results(ground_truth, test_results):
    """Compares pipeline outputs with the ground-truth test cases."""
    evaluation_rows = []

    for i, (_, gt) in enumerate(ground_truth.iterrows()):
        tr = test_results[i]
        expected_route = str(gt['Expected Route']).strip().lower()
        actual_route = str(tr['route']).strip().lower()

        evaluation_rows.append({
            'Test Case': gt['Test Case'],
            'Expected Route': gt['Expected Route'],
            'Actual Route': tr['route'],
            'Route Match': actual_route == expected_route,
            'Expected Query ID': gt['Expected Query ID'],
            'Actual Query ID': tr['query_id'],
            'Query ID Match': (
                pd.isna(gt['Expected Query ID']) and pd.isna(tr['query_id'])
            ) or tr['query_id'] == gt['Expected Query ID'],
            'Confidence': tr['confidence'],
            'Rows Returned': tr['row_count']
        })

    evaluation_df = pd.DataFrame(evaluation_rows)

    path_accuracy = evaluation_df['Route Match'].mean() * 100

    verified = evaluation_df['Expected Route'].astype(str).str.strip().str.lower() == 'verified'
    query_accuracy = evaluation_df.loc[verified, 'Query ID Match'].mean() * 100 if verified.any() else float('nan')

    # Escalated cases carry the string 'ESCALATED' instead of a number -> ignore them in the mean
    average_confidence = pd.to_numeric(evaluation_df['Confidence'], errors='coerce').mean()

    return evaluation_df, path_accuracy, query_accuracy, average_confidence


# =============================================================================
# Streamlit UI helpers
# =============================================================================
def set_question(text):
    st.session_state["question_input"] = text


def safe_markdown(text):
    """Escapes $ so dollar amounts are not rendered as LaTeX."""
    return str(text).replace("$", "\\$")


def confidence_label(confidence):
    if isinstance(confidence, (int, float)):
        return f"{confidence:.2f}"
    if confidence is None:
        return "n/a"
    return str(confidence)


def render_result(result, show_trace=True, key_prefix="res"):
    """Renders one pipeline result: answer, SQL, data, confidence and audit details."""
    gate = result.get('gate_result') or {}

    if result.get('escalated'):
        st.warning(
            "**Escalated to a human analyst.** The engine could not produce a query "
            "that passed validation, so no data was returned."
        )
        st.write(safe_markdown(result.get('narrative')))
        c1, c2, c3 = st.columns(3)
        c1.metric("Route", str(result.get('route')))
        c2.metric("Query ID", str(result.get('query_id') or "None"))
        c3.metric("Retry used", "Yes" if result.get('retry_used') else "No")
        st.markdown("**Last SQL attempted (not executed)**")
        st.code(result.get('candidate_sql') or "", language="sql")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Confidence", confidence_label(result.get('confidence')))
        c2.metric("Route", str(result.get('route')))
        c3.metric("Query ID", str(result.get('query_id') or "Generated"))
        c4.metric("Rows returned", result.get('row_count'))

        st.markdown("#### Answer")
        st.write(safe_markdown(result.get('narrative')))

        st.markdown("#### SQL used")
        st.code(result.get('executed_sql') or "", language="sql")

        st.markdown("#### Raw data returned")
        df = result.get('dataframe')
        if df is not None:
            st.dataframe(df)
            st.download_button(
                "Download result as CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="query_result.csv",
                mime="text/csv",
                key=f"{key_prefix}_download",
            )
        for w in result.get('execution_warnings') or []:
            st.warning(w)

    with st.expander("Audit details (routing, validation, trace)"):
        st.write(f"**Routing reason:** {safe_markdown(result.get('match_reason'))}")
        st.write(
            f"**Validation:** {'passed' if gate.get('passed') else 'failed'}"
            f" — {safe_markdown(gate.get('details'))}"
        )
        if gate.get('failed_check'):
            st.write(f"**Failed check:** `{gate.get('failed_check')}`")
        st.write(f"**Retry used:** {result.get('retry_used')}")
        if show_trace:
            st.code("\n".join(result.get('trace') or []), language="text")
        st.json(result.get('log', {}), expanded=False)


def history_record(result):
    """Builds a JSON-serialisable audit record for one run."""
    log = dict(result.get('log', {}))
    log['timestamp'] = datetime.now().isoformat(timespec="seconds")
    log['trace'] = result.get('trace')
    return log


# =============================================================================
# Streamlit app
# =============================================================================
def main():
    global llm, evaluator_llm

    st.set_page_config(page_title="Credit Risk Query Engine", layout="wide")

    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem;}
        div[data-testid="stMetricValue"] {font-size: 1.35rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Credit risk query engine")
    st.caption(
        "Northbridge Bank · Commercial lending portfolio · Ask in plain English. "
        "Every answer shows the SQL used, the raw data and a confidence score. Read-only."
    )

    # ---- Session state ------------------------------------------------------
    st.session_state.setdefault("question_input", "")
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("eval_results", None)

    # ---- Credentials / models ----------------------------------------------
    api_key, api_base = load_credentials()
    model_name = get_setting("OPENAI_MODEL", DEFAULT_MODEL)
    evaluator_model_name = get_setting("EVALUATOR_MODEL", model_name)

    ground_truth = load_ground_truth(CSV_PATH)
    db_exists = os.path.exists(DB_PATH)

    # ---- Sidebar ------------------------------------------------------------
    with st.sidebar:
        st.header("System status")
        st.write(f"Database: {'found' if db_exists else 'MISSING'}")
        st.write(f"Test cases CSV: {'found' if ground_truth is not None else 'not found (optional)'}")
        st.write(f"API key: {'set' if api_key else 'MISSING'}")
        st.write(f"Model: `{model_name}`")
        st.write(f"Verified templates: {len(verified_query_library)}")
        show_trace = st.checkbox("Show pipeline trace in audit details", value=True)
        if st.button("Clear session history"):
            st.session_state["history"] = []
            st.session_state["last_result"] = None
            st.session_state["eval_results"] = None
        st.divider()
        st.caption(
            "Routine questions use pre-approved SQL templates. Other questions get "
            "generated SELECT-only SQL, validated before it runs, retried once, and "
            "escalated to an analyst if it still fails."
        )

    if not db_exists:
        st.error(f"Database file not found at `{DB_PATH}`. Place `credit_risk_portfolio.db` next to app.py.")
        st.stop()
    if not api_key:
        st.error(
            "No OpenAI API key found. Add `OPENAI_API_KEY` (and optionally `OPENAI_API_BASE`) to "
            "`.streamlit/secrets.toml` / Streamlit Cloud secrets, set it as an environment variable, "
            "or provide a `config.json`."
        )
        st.stop()

    conn = get_connection(DB_PATH)
    llm, evaluator_llm = get_llms(model_name, evaluator_model_name, api_base)

    tab_ask, tab_library, tab_eval, tab_audit = st.tabs(
        ["Ask a question", "Verified query library", "Evaluation", "Audit trail"]
    )

    # ---- Tab 1: Ask ---------------------------------------------------------
    with tab_ask:
        st.markdown("**Try an example**")
        if ground_truth is not None and 'User Query' in ground_truth.columns:
            examples = [(str(row['Test Case']), str(row['User Query'])) for _, row in ground_truth.iterrows()]
        else:
            examples = FALLBACK_EXAMPLES
        cols = st.columns(len(examples))
        for i, (label, text) in enumerate(examples):
            cols[i].button(label, key=f"example_{i}", on_click=set_question, args=(text,), help=text)

        st.text_area(
            "Your question",
            key="question_input",
            height=100,
            placeholder="e.g. What is the total NPA exposure in the Real Estate sector?",
        )
        run_clicked = st.button("Run query", type="primary")

        if run_clicked:
            question = st.session_state["question_input"].strip()
            if not question:
                st.warning("Enter a question first.")
            else:
                try:
                    with st.spinner("Routing, validating and running your question..."):
                        result = run_pipeline(question, conn, verified_query_library, DATABASE_SCHEMA, verbose=False)
                    st.session_state["last_result"] = result
                    st.session_state["history"].append(history_record(result))
                except Exception as exc:
                    st.session_state["last_result"] = None
                    st.error(f"The pipeline hit an error and nothing was returned: {exc}")

        if st.session_state["last_result"] is not None:
            st.divider()
            render_result(st.session_state["last_result"], show_trace=show_trace, key_prefix="ask")

    # ---- Tab 2: Verified query library -------------------------------------
    with tab_library:
        st.write(
            "Pre-approved, tested SQL templates. These run without modification when a question "
            "matches their intent."
        )
        for qid, entry in verified_query_library.items():
            with st.expander(f"{qid} — {entry['description']}"):
                st.code(entry['sql'].strip(), language="sql")

    # ---- Tab 3: Evaluation --------------------------------------------------
    with tab_eval:
        st.write(
            "Runs every case in `test_queries.csv` through the pipeline and compares the selected "
            "route and verified query with the expected values."
        )
        if ground_truth is None:
            st.info("`test_queries.csv` was not found next to app.py, so evaluation is unavailable.")
        else:
            st.dataframe(ground_truth)
            if st.button("Run all test cases"):
                test_results = []
                progress = st.progress(0.0)
                try:
                    for i, (_, gt) in enumerate(ground_truth.iterrows()):
                        test_results.append(
                            run_pipeline(gt['User Query'], conn, verified_query_library, DATABASE_SCHEMA, verbose=False)
                        )
                        progress.progress((i + 1) / len(ground_truth))
                    st.session_state["eval_results"] = test_results
                    for tr in test_results:
                        st.session_state["history"].append(history_record(tr))
                except Exception as exc:
                    st.error(f"Evaluation stopped early: {exc}")

            if st.session_state["eval_results"]:
                test_results = st.session_state["eval_results"]
                evaluation_df, path_acc, query_acc, avg_conf = evaluate_results(ground_truth, test_results)
                m1, m2, m3 = st.columns(3)
                m1.metric("Selected path accuracy", f"{path_acc:.1f}%")
                m2.metric("Selected query accuracy", "n/a" if pd.isna(query_acc) else f"{query_acc:.1f}%")
                m3.metric("Average confidence score", "n/a" if pd.isna(avg_conf) else f"{avg_conf:.2f}")
                st.dataframe(evaluation_df)

                for i, tr in enumerate(test_results):
                    label = str(ground_truth['Test Case'].iloc[i])
                    with st.expander(f"{label}: {tr['user_question']}"):
                        render_result(tr, show_trace=show_trace, key_prefix=f"eval_{i}")

    # ---- Tab 4: Audit trail -------------------------------------------------
    with tab_audit:
        st.write("Every run in this session, with routing, validation outcome and the SQL that was executed.")
        history = st.session_state["history"]
        if not history:
            st.info("Nothing here yet. Run a question and it will be logged.")
        else:
            audit_df = pd.DataFrame([
                {
                    'Time': h.get('timestamp'),
                    'Question': h.get('user_question'),
                    'Route': h.get('route'),
                    'Query ID': h.get('query_id'),
                    'Confidence': confidence_label(h.get('confidence')),
                    'Retry used': h.get('retry_used'),
                    'Escalated': h.get('escalated'),
                    'Rows': h.get('row_count'),
                    'Executed SQL': h.get('executed_sql'),
                }
                for h in history
            ])
            st.dataframe(audit_df)
            st.download_button(
                "Download full audit log (JSON)",
                data=json.dumps(history, indent=2, default=str).encode("utf-8"),
                file_name="query_audit_log.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
