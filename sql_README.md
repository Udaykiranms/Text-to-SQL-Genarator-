# 🔍 Text-to-SQL Generator

> GenAI pipeline that converts plain English business questions into executable SQL queries using LangChain and GroqLLM — reducing business data query time **from hours to under 10 seconds**.

## Tech Stack
Python · LangChain · GroqLLM (LLaMA3) · SQLite · Streamlit · Pandas

## Setup
```bash
pip install -r sql_requirements.txt
cp sql_env.example .env  # Add your free Groq API key
streamlit run sql_streamlit_app.py  # http://localhost:8501
python sql_generator.py             # CLI mode
```

## GitHub Repo
github.com/Udaykiranms/text-to-sql-generator

## Author
Uday Kiran M S | github.com/Udaykiranms
