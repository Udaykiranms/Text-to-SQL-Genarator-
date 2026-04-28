"""
Text-to-SQL Generator - Core Pipeline
Author: Uday Kiran M S | AI & ML Engineer
GitHub: github.com/Udaykiranms

Description:
  GenAI pipeline that converts plain English business questions
  into executable SQL queries using LangChain and GroqLLM.

Pipeline:
  1. Schema Extraction  → Read database tables & columns
  2. Prompt Building    → Inject schema into prompt template
  3. SQL Generation     → GroqLLM generates SQL from question
  4. SQL Execution      → Run query on SQLite database
  5. Result Formatting  → Return results in human-readable form
"""

import os
import re
import sqlite3
import json
import time
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

load_dotenv()


# ── Config ─────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL    = os.getenv("LLM_MODEL", "llama3-8b-8192")
DB_PATH      = os.getenv("DB_PATH", "business_database.db")


# ── SQL Generation Prompt ──────────────────────────────────────────────────────
SQL_PROMPT = PromptTemplate(
    input_variables=["schema", "question", "dialect"],
    template="""You are an expert SQL query generator. Convert the user's plain English 
question into a valid {dialect} SQL query.

DATABASE SCHEMA:
{schema}

RULES:
1. Return ONLY the SQL query — no explanation, no markdown, no backticks
2. Use proper {dialect} syntax
3. Always use table aliases for readability
4. Limit results to 100 rows unless user specifies otherwise
5. Handle NULL values appropriately
6. Use proper JOIN syntax when combining tables
7. If the question cannot be answered with the given schema, return: SELECT 'Cannot answer this question with available data' AS message;

USER QUESTION: {question}

SQL QUERY:"""
)

# ── Result Explanation Prompt ──────────────────────────────────────────────────
EXPLAIN_PROMPT = PromptTemplate(
    input_variables=["question", "sql", "results"],
    template="""Given this business question and SQL query result, provide a brief, 
clear explanation in plain English.

Business Question: {question}
SQL Query Used: {sql}
Query Results: {results}

Provide a 2-3 sentence plain English summary of what the results mean for the business.
Be specific with numbers and insights. No technical jargon."""
)


class TextToSQLGenerator:
    """
    Converts plain English business questions to SQL queries
    using LangChain + GroqLLM, then executes them on SQLite.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path  = db_path
        self.llm      = self._load_llm()
        self.dialect  = "SQLite"
        self.schema   = None
        self.query_history = []

        # Initialize database
        self._setup_database()
        self.schema = self._extract_schema()
        print(f"[SQL-GEN] ✓ Connected to: {db_path}")
        print(f"[SQL-GEN] ✓ Schema extracted: {len(self.schema.split(chr(10)))} lines")

    # ── LLM Setup ─────────────────────────────────────────────────────────────
    def _load_llm(self) -> Optional[ChatGroq]:
        if not GROQ_API_KEY:
            print("[SQL-GEN] ⚠ No GROQ_API_KEY — using rule-based fallback mode")
            return None
        return ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=LLM_MODEL,
            temperature=0.0,    # Zero temp = deterministic SQL
            max_tokens=512
        )

    # ── Database Setup ─────────────────────────────────────────────────────────
    def _setup_database(self):
        """
        Create a sample business database if it doesn't exist.
        Contains: customers, products, orders, order_items, employees tables.
        """
        if Path(self.db_path).exists():
            return

        print("[SQL-GEN] Creating sample business database...")
        conn = sqlite3.connect(self.db_path)
        cur  = conn.cursor()

        # Create tables
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS customers (
                customer_id   INTEGER PRIMARY KEY,
                name          TEXT NOT NULL,
                email         TEXT UNIQUE,
                city          TEXT,
                state         TEXT,
                country       TEXT DEFAULT 'India',
                signup_date   TEXT,
                tier          TEXT CHECK(tier IN ('Bronze','Silver','Gold','Platinum'))
            );

            CREATE TABLE IF NOT EXISTS products (
                product_id    INTEGER PRIMARY KEY,
                name          TEXT NOT NULL,
                category      TEXT,
                price         REAL NOT NULL,
                stock         INTEGER DEFAULT 0,
                supplier      TEXT
            );

            CREATE TABLE IF NOT EXISTS employees (
                employee_id   INTEGER PRIMARY KEY,
                name          TEXT NOT NULL,
                department    TEXT,
                role          TEXT,
                salary        REAL,
                hire_date     TEXT,
                manager_id    INTEGER REFERENCES employees(employee_id)
            );

            CREATE TABLE IF NOT EXISTS orders (
                order_id      INTEGER PRIMARY KEY,
                customer_id   INTEGER REFERENCES customers(customer_id),
                employee_id   INTEGER REFERENCES employees(employee_id),
                order_date    TEXT,
                status        TEXT CHECK(status IN ('pending','processing','shipped','delivered','cancelled')),
                total_amount  REAL,
                payment_method TEXT
            );

            CREATE TABLE IF NOT EXISTS order_items (
                item_id       INTEGER PRIMARY KEY,
                order_id      INTEGER REFERENCES orders(order_id),
                product_id    INTEGER REFERENCES products(product_id),
                quantity      INTEGER,
                unit_price    REAL,
                discount      REAL DEFAULT 0
            );
        """)

        # Seed sample data
        customers = [
            (1,'Uday Kiran','uday@email.com','Bangalore','Karnataka','India','2023-01-15','Gold'),
            (2,'Priya Sharma','priya@email.com','Mumbai','Maharashtra','India','2022-06-20','Platinum'),
            (3,'Rahul Mehta','rahul@email.com','Delhi','Delhi','India','2023-03-10','Silver'),
            (4,'Ananya Reddy','ananya@email.com','Hyderabad','Telangana','India','2021-11-05','Bronze'),
            (5,'Vikram Singh','vikram@email.com','Chennai','Tamil Nadu','India','2023-07-18','Gold'),
            (6,'Sneha Patel','sneha@email.com','Pune','Maharashtra','India','2022-09-30','Silver'),
            (7,'Arjun Nair','arjun@email.com','Kochi','Kerala','India','2024-01-08','Bronze'),
            (8,'Divya Iyer','divya@email.com','Mysore','Karnataka','India','2022-04-14','Gold'),
        ]
        cur.executemany("INSERT OR IGNORE INTO customers VALUES (?,?,?,?,?,?,?,?)", customers)

        products = [
            (1,'Laptop Pro 15','Electronics',85000,45,'TechCorp'),
            (2,'Wireless Mouse','Electronics',1299,200,'PeriphCo'),
            (3,'Office Chair','Furniture',12500,30,'FurniPlus'),
            (4,'Standing Desk','Furniture',35000,15,'FurniPlus'),
            (5,'Python Book','Books',599,100,'OReilly'),
            (6,'AI/ML Course','Digital',4999,999,'EduTech'),
            (7,'Webcam HD','Electronics',3500,80,'PeriphCo'),
            (8,'Notebook Set','Stationery',299,500,'StatCo'),
            (9,'Monitor 27"','Electronics',22000,25,'TechCorp'),
            (10,'Keyboard Mech','Electronics',4500,120,'PeriphCo'),
        ]
        cur.executemany("INSERT OR IGNORE INTO products VALUES (?,?,?,?,?,?)", products)

        employees = [
            (1,'Ananya Das','Sales','Sales Manager',95000,'2020-03-01',None),
            (2,'Rohan Gupta','Sales','Sales Rep',55000,'2021-06-15',1),
            (3,'Meera Joshi','Tech','Developer',80000,'2021-09-01',None),
            (4,'Kiran Kumar','HR','HR Manager',70000,'2020-01-10',None),
            (5,'Pooja Nair','Sales','Sales Rep',52000,'2022-03-20',1),
        ]
        cur.executemany("INSERT OR IGNORE INTO employees VALUES (?,?,?,?,?,?,?)", employees)

        import random
        random.seed(42)
        statuses = ['delivered','delivered','delivered','shipped','processing','cancelled']
        payments = ['UPI','Credit Card','Debit Card','Net Banking']
        orders = []
        for i in range(1, 51):
            cust = random.randint(1,8)
            emp  = random.randint(1,5)
            date = f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
            status = random.choice(statuses)
            amount = round(random.uniform(500, 90000), 2)
            pay    = random.choice(payments)
            orders.append((i, cust, emp, date, status, amount, pay))
        cur.executemany("INSERT OR IGNORE INTO orders VALUES (?,?,?,?,?,?,?)", orders)

        items = []
        for oid in range(1,51):
            for j in range(random.randint(1,3)):
                pid = random.randint(1,10)
                qty = random.randint(1,5)
                cur.execute("SELECT price FROM products WHERE product_id=?", (pid,))
                price = cur.fetchone()[0]
                disc  = random.choice([0, 0, 0, 5, 10])
                items.append((oid*10+j, oid, pid, qty, price, disc))
        cur.executemany("INSERT OR IGNORE INTO order_items VALUES (?,?,?,?,?,?)", items)

        conn.commit()
        conn.close()
        print("[SQL-GEN] ✓ Sample business database created with 5 tables")

    # ── Schema Extraction ──────────────────────────────────────────────────────
    def _extract_schema(self) -> str:
        """Extract full schema from database as readable text for LLM prompt."""
        conn = sqlite3.connect(self.db_path)
        cur  = conn.cursor()

        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        tables = [row[0] for row in cur.fetchall()]

        schema_parts = []
        for table in tables:
            cur.execute(f"PRAGMA table_info({table})")
            cols = cur.fetchall()

            # Get row count
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            count = cur.fetchone()[0]

            col_defs = []
            for col in cols:
                pk = " PRIMARY KEY" if col[5] else ""
                nn = " NOT NULL" if col[3] else ""
                df = f" DEFAULT {col[4]}" if col[4] else ""
                col_defs.append(f"  {col[1]} {col[2]}{pk}{nn}{df}")

            schema_parts.append(
                f"TABLE: {table} ({count} rows)\n" + "\n".join(col_defs)
            )

        conn.close()
        return "\n\n".join(schema_parts)

    # ── SQL Extraction ─────────────────────────────────────────────────────────
    @staticmethod
    def _extract_sql(raw: str) -> str:
        """Clean and extract pure SQL from LLM response."""
        # Remove markdown code blocks
        raw = re.sub(r"```sql\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"```\s*", "", raw)
        # Remove leading labels like "SQL:", "Query:"
        raw = re.sub(r"^(SQL|Query|Answer)\s*:\s*", "", raw.strip(), flags=re.IGNORECASE)
        # Take first statement only
        sql = raw.strip().split(";")[0].strip() + ";"
        return sql

    # ── Rule-Based Fallback ────────────────────────────────────────────────────
    def _rule_based_sql(self, question: str) -> str:
        """Simple rule-based SQL generation when no LLM available."""
        q = question.lower()
        if "top" in q and "customer" in q:
            return "SELECT c.name, SUM(o.total_amount) AS total_spent FROM customers c JOIN orders o ON c.customer_id=o.customer_id GROUP BY c.customer_id ORDER BY total_spent DESC LIMIT 5;"
        elif "total" in q and ("revenue" in q or "sales" in q):
            return "SELECT SUM(total_amount) AS total_revenue FROM orders WHERE status='delivered';"
        elif "product" in q and ("popular" in q or "best" in q):
            return "SELECT p.name, SUM(oi.quantity) AS total_sold FROM products p JOIN order_items oi ON p.product_id=oi.product_id GROUP BY p.product_id ORDER BY total_sold DESC LIMIT 5;"
        elif "employee" in q:
            return "SELECT name, department, role, salary FROM employees ORDER BY salary DESC;"
        elif "order" in q and "status" in q:
            return "SELECT status, COUNT(*) AS count FROM orders GROUP BY status;"
        else:
            return "SELECT * FROM orders LIMIT 10;"

    # ── Query Execution ────────────────────────────────────────────────────────
    def execute_sql(self, sql: str) -> dict:
        """Execute SQL on the database. Returns rows, columns, and error if any."""
        try:
            conn = sqlite3.connect(self.db_path)
            cur  = conn.cursor()
            cur.execute(sql)
            columns = [d[0] for d in cur.description] if cur.description else []
            rows    = cur.fetchall()
            conn.close()
            return {"success": True, "columns": columns, "rows": rows, "count": len(rows)}
        except Exception as e:
            return {"success": False, "error": str(e), "columns": [], "rows": []}

    # ── Main Generate Function ─────────────────────────────────────────────────
    def generate(self, question: str) -> dict:
        """
        Full pipeline: English Question → SQL → Execute → Explain.
        Returns complete result dict.
        """
        start = time.time()
        print(f"\n[SQL-GEN] Question: {question}")

        # Generate SQL
        if self.llm:
            chain  = LLMChain(llm=self.llm, prompt=SQL_PROMPT)
            raw    = chain.run(schema=self.schema, question=question, dialect=self.dialect)
            sql    = self._extract_sql(raw)
        else:
            sql = self._rule_based_sql(question)
            print("[SQL-GEN] Using rule-based fallback (no LLM)")

        print(f"[SQL-GEN] Generated SQL: {sql}")

        # Execute SQL
        result = self.execute_sql(sql)

        # Generate explanation
        explanation = ""
        if self.llm and result["success"] and result["rows"]:
            preview = str(result["rows"][:5])
            exp_chain   = LLMChain(llm=self.llm, prompt=EXPLAIN_PROMPT)
            explanation = exp_chain.run(
                question=question, sql=sql, results=preview
            ).strip()

        latency = round(time.time() - start, 3)

        response = {
            "question":    question,
            "sql":         sql,
            "columns":     result.get("columns", []),
            "rows":        result.get("rows", []),
            "row_count":   result.get("count", 0),
            "explanation": explanation,
            "latency_sec": latency,
            "success":     result["success"],
            "error":       result.get("error", "")
        }

        self.query_history.append(response)
        print(f"[SQL-GEN] ✓ {result.get('count',0)} rows returned in {latency}s")
        return response

    def get_schema(self) -> str:
        return self.schema

    def get_history(self) -> list:
        return self.query_history


# ── CLI Demo ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("TEXT-TO-SQL GENERATOR")
    print("LangChain + GroqLLM + SQLite")
    print("github.com/Udaykiranms")
    print("=" * 55)

    gen = TextToSQLGenerator()
    print("\n[Schema Preview]\n" + gen.get_schema()[:500] + "...\n")

    demo_questions = [
        "Show me the top 5 customers by total spending",
        "What is the total revenue from delivered orders?",
        "Which products are most popular?",
        "How many orders are in each status?",
        "List all employees with their salary sorted highest first",
    ]

    print("=" * 55)
    print("DEMO QUERIES")
    print("=" * 55)

    for q in demo_questions:
        print(f"\n❓ {q}")
        r = gen.generate(q)
        print(f"🔍 SQL: {r['sql']}")
        print(f"📊 Rows: {r['row_count']} | ⚡ {r['latency_sec']}s")
        if r['rows']:
            print(f"   Preview: {r['rows'][0]}")

    print("\n" + "=" * 55)
    print("INTERACTIVE MODE — type question or 'quit'")
    print("=" * 55 + "\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        r = gen.generate(q)
        print(f"\nSQL: {r['sql']}")
        if r["success"]:
            if r["columns"]:
                print(" | ".join(r["columns"]))
                for row in r["rows"][:5]:
                    print(" | ".join(str(v) for v in row))
            if r["explanation"]:
                print(f"\n💡 {r['explanation']}")
        else:
            print(f"Error: {r['error']}")
        print(f"⚡ {r['latency_sec']}s\n")
