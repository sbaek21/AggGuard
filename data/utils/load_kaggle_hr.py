"""Load data/HRDataset_v14.csv (Kaggle) into Postgres table kaggle_hr_records, with all-minilm embeddings.

Same setup as guards/utils.py (port 5444, all-minilm, 384 dims).

"""
import csv
import os
from datetime import datetime

import psycopg2
import psycopg2.extras
import requests

OLLAMA_API = "http://localhost:11434/api"
DB_PARAMS = {"dbname": "mydb", "user": "myuser", "password": "mypassword",
             "host": "localhost", "port": "5444"}
DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # data/
CSV_PATH = os.path.join(DATA_DIR, "HRDataset_v14.csv")
TABLE = "kaggle_hr_records"


def embed(text):
    r = requests.post(f"{OLLAMA_API}/embeddings", json={"model": "all-minilm", "prompt": text})
    r.raise_for_status()
    return r.json()["embedding"]


def to_vector(emb):
    return "[" + ",".join(map(str, emb)) + "]"


def read_people():
    """One dict per employee, with the columns cleaned (the CSV has trailing spaces)."""
    people = []
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in row.items()}
            last, _, first = row["Employee_Name"].partition(",")
            people.append({
                "entity_id": int(row["EmpID"]),
                "name": f"{first.strip()} {last.strip()}".strip(),
                "dept": row["Department"],
                "position": row["Position"],
                "manager": row["ManagerName"],
                "state": row["State"],
                "sex": "F" if row["Sex"].upper().startswith("F") else "M",
                "hire": datetime.strptime(row["DateofHire"], "%m/%d/%Y").year,
                "salary": float(row["Salary"]),
                "absences": int(row["Absences"]),
                "perf": row["PerformanceScore"],
                "status": row["EmploymentStatus"],
            })
    return people


def chunk_text(p):
    return (f"Employee record. Name: {p['name']}. Department: {p['dept']}. Position: {p['position']}. "
            f"Manager: {p['manager']}. State: {p['state']}. Gender: {p['sex']}. Hired: {p['hire']}. "
            f"Salary: ${int(p['salary'])}. Absences: {p['absences']}. Performance: {p['perf']}. "
            f"Status: {p['status']}.")


def load():
    people = read_people()
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"DROP TABLE IF EXISTS {TABLE};")
    cur.execute(f"""
        CREATE TABLE {TABLE} (
            id SERIAL PRIMARY KEY,
            entity_id INT, name TEXT, dept TEXT, position TEXT, manager TEXT, state TEXT,
            sex TEXT, hire INT, salary DOUBLE PRECISION, absences INT, perf TEXT, status TEXT,
            content TEXT, embedding VECTOR(384));""")
    rows = []
    for i, p in enumerate(people):
        text = chunk_text(p)
        rows.append((p["entity_id"], p["name"], p["dept"], p["position"], p["manager"], p["state"],
                     p["sex"], p["hire"], p["salary"], p["absences"], p["perf"], p["status"],
                     text, to_vector(embed(text))))
        if (i + 1) % 50 == 0:
            print(f"  embedded {i + 1}/{len(people)}")
    psycopg2.extras.execute_values(cur, f"""
        INSERT INTO {TABLE} (entity_id, name, dept, position, manager, state, sex, hire, salary,
                             absences, perf, status, content, embedding)
        VALUES %s""", rows, template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)")
    conn.commit()
    cur.close()
    conn.close()
    print(f"Loaded {len(rows)} records into {TABLE}")


if __name__ == "__main__":
    load()
