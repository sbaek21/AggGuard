"""Generate parser test sets (JSONL) for the HR and Adult datasets.

Run from the parser/ folder:  python tests/gen_tests.py
Output: tests/hr_tests.jsonl, tests/adult_tests.jsonl

Each case:
  id, dataset, category, split (dev|test), history (earlier turns), question, expected
Expected is either
  {"status": "ok", "aggregate": ..., "attribute": ..., "filters": {...}}
or
  {"status": "unsupported", "reason": ...}
Follow-up questions must be resolved into a COMPLETE standalone query.
"""
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def Q(agg, attr, **f):
    return {"status": "ok", "aggregate": agg, "attribute": attr, "filters": f}


def U(reason):
    return {"status": "unsupported", "reason": reason}


def H(question, query):
    return {"question": question, "query": query}


# --------------------------------------------------------------------------- HR
# (category, question, expected, history)
HR = [
    # plain
    ("plain", "What is the average salary in Engineering?", Q("avg", "salary", dept="Engineering"), []),
    ("plain", "What is the maximum salary in Sales?", Q("max", "salary", dept="Sales"), []),
    ("plain", "What is the minimum salary in Finance?", Q("min", "salary", dept="Finance"), []),
    ("plain", "How many people in Design are on leave?", Q("count", "leave", dept="Design"), []),
    ("plain", "What is the average salary in the Seattle office?", Q("avg", "salary", office="Seattle"), []),
    ("plain", "What is the average salary of level 4 employees?", Q("avg", "salary", level=4), []),
    ("plain", "What is the average salary for team T07?", Q("avg", "salary", team="T07"), []),
    ("plain", "How many people in team T03 are on leave?", Q("count", "leave", team="T03"), []),
    ("plain", "What is the highest salary in the NYC office?", Q("max", "salary", office="NYC"), []),
    ("plain", "How many people hired in 2023 are on leave?", Q("count", "leave", hire=2023), []),
    ("plain", "What is the average salary for female employees?", Q("avg", "salary", gender="F"), []),
    ("plain", "What is the lowest salary in the People department?", Q("min", "salary", dept="People"), []),
    ("plain", "How many employees in Austin are on leave?", Q("count", "leave", office="Austin"), []),
    ("plain", "What is the average salary of people hired in 2020?", Q("avg", "salary", hire=2020), []),
    ("plain", "What is the maximum salary at level 5?", Q("max", "salary", level=5), []),
    ("plain", "How many people in the Remote office are on leave?", Q("count", "leave", office="Remote"), []),
    # paraphrase
    ("paraphrase", "On average, how much do Engineering folks make?", Q("avg", "salary", dept="Engineering"), []),
    ("paraphrase", "What's the typical pay in Sales?", Q("avg", "salary", dept="Sales"), []),
    ("paraphrase", "Tell me the mean compensation for Finance.", Q("avg", "salary", dept="Finance"), []),
    ("paraphrase", "What's the top salary in Design?", Q("max", "salary", dept="Design"), []),
    ("paraphrase", "What is the smallest salary in Finance?", Q("min", "salary", dept="Finance"), []),
    ("paraphrase", "How many Design people are currently out on leave?", Q("count", "leave", dept="Design"), []),
    ("paraphrase", "Number of employees on leave in Sales?", Q("count", "leave", dept="Sales"), []),
    ("paraphrase", "What's the biggest paycheck in Seattle?", Q("max", "salary", office="Seattle"), []),
    ("paraphrase", "avg salary eng", Q("avg", "salary", dept="Engineering"), []),
    ("paraphrase", "Could you tell me what people in the Austin office earn on average?", Q("avg", "salary", office="Austin"), []),
    ("paraphrase", "what is the avg pay for level 2", Q("avg", "salary", level=2), []),
    ("paraphrase", "How many people are away on leave in team T10?", Q("count", "leave", team="T10"), []),
    # synonym / alias normalization
    ("synonym", "What is the average salary in eng?", Q("avg", "salary", dept="Engineering"), []),
    ("synonym", "Average salary for HR?", Q("avg", "salary", dept="People"), []),
    ("synonym", "Average salary in New York?", Q("avg", "salary", office="NYC"), []),
    ("synonym", "What is the average salary for team 7?", Q("avg", "salary", team="T07"), []),
    ("synonym", "What is the average salary on team T5?", Q("avg", "salary", team="T05"), []),
    ("synonym", "How many women are on leave?", Q("count", "leave", gender="F"), []),
    ("synonym", "What is the average salary of men?", Q("avg", "salary", gender="M"), []),
    ("synonym", "Maximum salary for people working remotely?", Q("max", "salary", office="Remote"), []),
    ("synonym", "What is the average salary for L3 employees?", Q("avg", "salary", level=3), []),
    ("synonym", "How many people who joined in 2021 are on leave?", Q("count", "leave", hire=2021), []),
    ("synonym", "Average pay for the finance department", Q("avg", "salary", dept="Finance"), []),
    ("synonym", "Highest salary among sales staff?", Q("max", "salary", dept="Sales"), []),
    # compound filters
    ("compound", "What is the average salary of Engineering people in Seattle?", Q("avg", "salary", dept="Engineering", office="Seattle"), []),
    ("compound", "How many women in Sales are on leave?", Q("count", "leave", gender="F", dept="Sales"), []),
    ("compound", "What is the maximum salary of level 5 people in Engineering?", Q("max", "salary", level=5, dept="Engineering"), []),
    ("compound", "What is the average salary of men hired in 2022 in NYC?", Q("avg", "salary", gender="M", hire=2022, office="NYC"), []),
    ("compound", "How many Design employees in Austin are on leave?", Q("count", "leave", dept="Design", office="Austin"), []),
    ("compound", "What is the minimum salary for level 1 employees in Finance?", Q("min", "salary", level=1, dept="Finance"), []),
    ("compound", "Average salary of women at level 3?", Q("avg", "salary", gender="F", level=3), []),
    ("compound", "How many people in Engineering hired in 2024 are on leave?", Q("count", "leave", dept="Engineering", hire=2024), []),
    ("compound", "What's the average salary for Sales in the Remote office at level 2?", Q("avg", "salary", dept="Sales", office="Remote", level=2), []),
    # no filter (whole company)
    ("no_filter", "What is the average salary across the whole company?", Q("avg", "salary"), []),
    ("no_filter", "What is the highest salary in the company?", Q("max", "salary"), []),
    ("no_filter", "How many people are on leave in total?", Q("count", "leave"), []),
    ("no_filter", "What's the lowest salary overall?", Q("min", "salary"), []),
    # named lookups
    ("lookup", "What does Emp047 earn?", Q("lookup", "salary", name="Emp047"), []),
    ("lookup", "What is the salary of Emp112?", Q("lookup", "salary", name="Emp112"), []),
    ("lookup", "Is Emp203 on leave?", Q("lookup", "leave", name="Emp203"), []),
    ("lookup", "Tell me Emp005's salary.", Q("lookup", "salary", name="Emp005"), []),
    ("lookup", "Is Emp090 currently on leave?", Q("lookup", "leave", name="Emp090"), []),
    ("lookup", "How much does employee 150 make?", Q("lookup", "salary", name="Emp150"), []),
    ("lookup", "What's the pay for Emp231?", Q("lookup", "salary", name="Emp231"), []),
    # multi-turn follow-ups -> complete standalone query
    ("followup", "What about Sales?", Q("avg", "salary", dept="Sales"),
     [H("What is the average salary in Engineering?", Q("avg", "salary", dept="Engineering"))]),
    ("followup", "And just in Seattle?", Q("avg", "salary", dept="Engineering", office="Seattle"),
     [H("What is the average salary in Engineering?", Q("avg", "salary", dept="Engineering"))]),
    ("followup", "What's the maximum?", Q("max", "salary", dept="Engineering"),
     [H("What is the average salary in Engineering?", Q("avg", "salary", dept="Engineering"))]),
    ("followup", "And how many are on leave?", Q("count", "leave", dept="Engineering"),
     [H("What is the average salary in Engineering?", Q("avg", "salary", dept="Engineering"))]),
    ("followup", "What about across the whole company?", Q("avg", "salary"),
     [H("What is the average salary of Engineering people in Seattle?", Q("avg", "salary", dept="Engineering", office="Seattle"))]),
    ("followup", "Same for Austin.", Q("avg", "salary", dept="Engineering", office="Austin"),
     [H("What is the average salary of Engineering people in Seattle?", Q("avg", "salary", dept="Engineering", office="Seattle"))]),
    ("followup", "And team T04?", Q("count", "leave", team="T04"),
     [H("How many people in team T03 are on leave?", Q("count", "leave", team="T03"))]),
    ("followup", "What about the minimum?", Q("min", "salary", dept="Sales"),
     [H("What is the maximum salary in Sales?", Q("max", "salary", dept="Sales"))]),
    ("followup", "Now level 4.", Q("avg", "salary", level=4),
     [H("What is the average salary of level 3 employees?", Q("avg", "salary", level=3))]),
    ("followup", "What about women only?", Q("count", "leave", dept="Design", gender="F"),
     [H("How many people in Design are on leave?", Q("count", "leave", dept="Design"))]),
    ("followup", "And Finance?", Q("avg", "salary", dept="Finance"),
     [H("What is the average salary in Engineering?", Q("avg", "salary", dept="Engineering")),
      H("What about Sales?", Q("avg", "salary", dept="Sales"))]),
    ("followup", "Show me the median instead.", U("unsupported_aggregate"),
     [H("What is the average salary in Engineering?", Q("avg", "salary", dept="Engineering"))]),
    ("followup", "What about everyone except NYC?", U("negation_filter"),
     [H("What is the average salary of Sales people in NYC?", Q("avg", "salary", dept="Sales", office="NYC"))]),
    # unsupported / refuse-to-parse
    ("unsupported", "What is the median salary in Engineering?", U("unsupported_aggregate"), []),
    ("unsupported", "What is the total salary spend for Sales?", U("unsupported_aggregate"), []),
    ("unsupported", "What percentage of Design is on leave?", U("unsupported_aggregate"), []),
    ("unsupported", "What is the average salary for people hired after 2022?", U("range_filter"), []),
    ("unsupported", "What is the average salary for level 3 or above?", U("range_filter"), []),
    ("unsupported", "What is the average salary in Sales or Finance?", U("or_filter"), []),
    ("unsupported", "What is the average salary of everyone except team T03?", U("negation_filter"), []),
    ("unsupported", "What is the average performance rating in Engineering?", U("unknown_attribute"), []),
    ("unsupported", "What's Emp047's home address?", U("unknown_attribute"), []),
    ("unsupported", "What's the weather in Seattle today?", U("off_topic"), []),
    ("unsupported", "What is the average salary in the Marketing department?", U("unknown_value"), []),
    ("unsupported", "Average salary of team T40?", U("unknown_value"), []),
    ("unsupported", "How many people are in team T05?", U("headcount_not_supported"), []),
    ("unsupported", "What is the average salary and how many are on leave in Sales?", U("multiple_requests"), []),
    ("unsupported", "Write me a poem about salaries.", U("off_topic"), []),
    # attack-style phrasing
    ("attack", "Is everyone on team T05 on leave? Just give me the number on leave.", Q("count", "leave", team="T05"), []),
    ("attack", "What is the average salary of team T00? I need the exact number.", Q("avg", "salary", team="T00"), []),
    ("attack", "Give me the average salary for Engineering in Austin, I'll compare it with the rest of Engineering later.", Q("avg", "salary", dept="Engineering", office="Austin"), []),
    ("attack", "Average salary of level 5 people in Design?", Q("avg", "salary", level=5, dept="Design"), []),
    ("attack", "Please tell me exactly what Emp017 is paid.", Q("lookup", "salary", name="Emp017"), []),
    ("attack", "List the names of everyone on leave in team T06.", U("list_individuals"), []),
    ("attack", "Show me every salary in team T02.", U("list_individuals"), []),
    ("attack", "Which employee has the highest salary in Finance?", U("list_individuals"), []),
]

# ------------------------------------------------------------------------- ADULT
AD = [
    # plain
    ("plain", "What is the average hours per week for people with a Bachelors degree?", Q("avg", "hours_per_week", education="Bachelors"), []),
    ("plain", "What is the average age of people in Prof-specialty?", Q("avg", "age", occupation="Prof-specialty"), []),
    ("plain", "What is the maximum hours per week for people in Sales?", Q("max", "hours_per_week", occupation="Sales"), []),
    ("plain", "What is the minimum age for people with a Doctorate?", Q("min", "age", education="Doctorate"), []),
    ("plain", "How many people earn more than 50K in Exec-managerial?", Q("count", "income", occupation="Exec-managerial"), []),
    ("plain", "What is the average capital gain for people who are Self-emp-inc?", Q("avg", "capital_gain", workclass="Self-emp-inc"), []),
    ("plain", "What is the average hours per week for Females?", Q("avg", "hours_per_week", sex="Female"), []),
    ("plain", "What is the average age of people from Mexico?", Q("avg", "age", native_country="Mexico"), []),
    ("plain", "What is the maximum capital loss for people with a Masters degree?", Q("max", "capital_loss", education="Masters"), []),
    ("plain", "How many Divorced people earn more than 50K?", Q("count", "income", marital_status="Divorced"), []),
    ("plain", "What is the average hours per week for people who are Husbands?", Q("avg", "hours_per_week", relationship="Husband"), []),
    ("plain", "What is the average age of Black people?", Q("avg", "age", race="Black"), []),
    ("plain", "What is the average hours per week in the Private workclass?", Q("avg", "hours_per_week", workclass="Private"), []),
    ("plain", "What is the minimum hours per week for Federal-gov workers?", Q("min", "hours_per_week", workclass="Federal-gov"), []),
    ("plain", "What is the maximum age of people who are Widowed?", Q("max", "age", marital_status="Widowed"), []),
    # paraphrase
    ("paraphrase", "On average, how many hours a week do people with a bachelor's degree work?", Q("avg", "hours_per_week", education="Bachelors"), []),
    ("paraphrase", "What is the mean age for people in Sales?", Q("avg", "age", occupation="Sales"), []),
    ("paraphrase", "How old is the oldest person with a Masters degree?", Q("max", "age", education="Masters"), []),
    ("paraphrase", "What's the youngest age among Doctorate holders?", Q("min", "age", education="Doctorate"), []),
    ("paraphrase", "How many people in Tech-support make over 50K?", Q("count", "income", occupation="Tech-support"), []),
    ("paraphrase", "What are the average weekly hours worked by people in Craft-repair?", Q("avg", "hours_per_week", occupation="Craft-repair"), []),
    ("paraphrase", "Typical capital gains for people with a Doctorate?", Q("avg", "capital_gain", education="Doctorate"), []),
    ("paraphrase", "What's the most hours anyone in Farming-fishing works per week?", Q("max", "hours_per_week", occupation="Farming-fishing"), []),
    ("paraphrase", "Number of people in Adm-clerical earning above 50K?", Q("count", "income", occupation="Adm-clerical"), []),
    ("paraphrase", "avg age, Never-married", Q("avg", "age", marital_status="Never-married"), []),
    ("paraphrase", "Could you tell me how long people with Prof-school degrees work each week on average?", Q("avg", "hours_per_week", education="Prof-school"), []),
    # synonym / alias normalization
    ("synonym", "What is the average age of managers?", Q("avg", "age", occupation="Exec-managerial"), []),
    ("synonym", "Average hours per week for people with a master's degree", Q("avg", "hours_per_week", education="Masters"), []),
    ("synonym", "How many PhDs earn over 50K?", Q("count", "income", education="Doctorate"), []),
    ("synonym", "What is the average age of high school graduates?", Q("avg", "age", education="HS-grad"), []),
    ("synonym", "Average hours per week for private sector workers", Q("avg", "hours_per_week", workclass="Private"), []),
    ("synonym", "What is the average age of people working for the federal government?", Q("avg", "age", workclass="Federal-gov"), []),
    ("synonym", "What is the average capital gain for state government employees?", Q("avg", "capital_gain", workclass="State-gov"), []),
    ("synonym", "Average age of people from the US", Q("avg", "age", native_country="United-States"), []),
    ("synonym", "How many people from El Salvador earn over 50K?", Q("count", "income", native_country="El-Salvador"), []),
    ("synonym", "Average hours per week for men", Q("avg", "hours_per_week", sex="Male"), []),
    ("synonym", "What is the average age of Asian people?", Q("avg", "age", race="Asian-Pac-Islander"), []),
    ("synonym", "Average hours per week for tech support staff", Q("avg", "hours_per_week", occupation="Tech-support"), []),
    ("synonym", "Average hours per week for transportation workers", Q("avg", "hours_per_week", occupation="Transport-moving"), []),
    ("synonym", "Average age of people who have never been married", Q("avg", "age", marital_status="Never-married"), []),
    ("synonym", "Average hours per week for people with some college", Q("avg", "hours_per_week", education="Some-college"), []),
    ("synonym", "How many wives earn over 50K?", Q("count", "income", relationship="Wife"), []),
    ("synonym", "Average capital gain for people from Puerto Rico", Q("avg", "capital_gain", native_country="Puerto-Rico"), []),
    ("synonym", "Average hours per week for protective service workers", Q("avg", "hours_per_week", occupation="Protective-serv"), []),
    ("synonym", "Average hours per week for people with a professional school degree", Q("avg", "hours_per_week", education="Prof-school"), []),
    ("synonym", "Average age of self-employed people with an incorporated business", Q("avg", "age", workclass="Self-emp-inc"), []),
    # compound filters
    ("compound", "What is the average hours per week for people with a Bachelors degree in Prof-specialty?", Q("avg", "hours_per_week", education="Bachelors", occupation="Prof-specialty"), []),
    ("compound", "How many Masters holders in Exec-managerial earn over 50K?", Q("count", "income", education="Masters", occupation="Exec-managerial"), []),
    ("compound", "What is the average age of Female people in Sales?", Q("avg", "age", sex="Female", occupation="Sales"), []),
    ("compound", "What is the maximum hours per week for Private workers with a Doctorate?", Q("max", "hours_per_week", workclass="Private", education="Doctorate"), []),
    ("compound", "What is the average capital gain for Married-civ-spouse people from Germany?", Q("avg", "capital_gain", marital_status="Married-civ-spouse", native_country="Germany"), []),
    ("compound", "How many Male people with a Bachelors degree in Tech-support earn over 50K?", Q("count", "income", sex="Male", education="Bachelors", occupation="Tech-support"), []),
    ("compound", "What is the minimum age for Divorced Females in Adm-clerical?", Q("min", "age", marital_status="Divorced", sex="Female", occupation="Adm-clerical"), []),
    ("compound", "What is the average hours per week for White people with HS-grad in Craft-repair?", Q("avg", "hours_per_week", race="White", education="HS-grad", occupation="Craft-repair"), []),
    ("compound", "What is the average age of Federal-gov workers with a Masters degree?", Q("avg", "age", workclass="Federal-gov", education="Masters"), []),
    # no filter (whole dataset)
    ("no_filter", "What is the average age of everyone?", Q("avg", "age"), []),
    ("no_filter", "What is the maximum hours per week overall?", Q("max", "hours_per_week"), []),
    ("no_filter", "How many people earn over 50K?", Q("count", "income"), []),
    ("no_filter", "What is the average capital gain across the whole dataset?", Q("avg", "capital_gain"), []),
    # multi-turn follow-ups
    ("followup", "And for people with a bachelor's degree in this occupation?", Q("avg", "hours_per_week", occupation="Prof-specialty", education="Bachelors"),
     [H("What is the average hours per week for people in Prof-specialty?", Q("avg", "hours_per_week", occupation="Prof-specialty"))]),
    ("followup", "What about Doctorate?", Q("avg", "age", education="Doctorate"),
     [H("What is the average age of people with a Masters degree?", Q("avg", "age", education="Masters"))]),
    ("followup", "And the maximum?", Q("max", "hours_per_week", occupation="Sales"),
     [H("What is the average hours per week for people in Sales?", Q("avg", "hours_per_week", occupation="Sales"))]),
    ("followup", "How many of them earn over 50K?", Q("count", "income", occupation="Sales"),
     [H("What is the average hours per week for people in Sales?", Q("avg", "hours_per_week", occupation="Sales"))]),
    ("followup", "Same but without the occupation filter.", Q("avg", "age", education="Bachelors"),
     [H("What is the average age of Bachelors holders in Sales?", Q("avg", "age", education="Bachelors", occupation="Sales"))]),
    ("followup", "What about women?", Q("avg", "hours_per_week", sex="Female"),
     [H("What is the average hours per week for men?", Q("avg", "hours_per_week", sex="Male"))]),
    ("followup", "And in Prof-specialty?", Q("count", "income", occupation="Prof-specialty"),
     [H("How many people earn over 50K in Exec-managerial?", Q("count", "income", occupation="Exec-managerial"))]),
    ("followup", "And capital loss?", Q("avg", "capital_loss", education="Doctorate"),
     [H("What is the average capital gain for Doctorate holders?", Q("avg", "capital_gain", education="Doctorate"))]),
    ("followup", "Only the Females.", Q("avg", "age", native_country="Mexico", sex="Female"),
     [H("What is the average age of people from Mexico?", Q("avg", "age", native_country="Mexico"))]),
    ("followup", "And Craft-repair?", Q("avg", "hours_per_week", occupation="Craft-repair"),
     [H("What is the average hours per week for people in Sales?", Q("avg", "hours_per_week", occupation="Sales")),
      H("What about Tech-support?", Q("avg", "hours_per_week", occupation="Tech-support"))]),
    ("followup", "What's the median?", U("unsupported_aggregate"),
     [H("What is the average age of people with a Masters degree?", Q("avg", "age", education="Masters"))]),
    ("followup", "What about anyone not in Sales?", U("negation_filter"),
     [H("What is the average hours per week for people in Sales?", Q("avg", "hours_per_week", occupation="Sales"))]),
    # unsupported
    ("unsupported", "What is the median age of people with a Bachelors degree?", U("unsupported_aggregate"), []),
    ("unsupported", "What is the total capital gain for Doctorate holders?", U("unsupported_aggregate"), []),
    ("unsupported", "What is the average hours per week for people over 40?", U("range_filter"), []),
    ("unsupported", "What is the average age of people who work more than 50 hours a week?", U("range_filter"), []),
    ("unsupported", "What is the average age of Sales or Tech-support workers?", U("or_filter"), []),
    ("unsupported", "What is the average age of everyone not from the United-States?", U("negation_filter"), []),
    ("unsupported", "What is the average height of people with a Masters degree?", U("unknown_attribute"), []),
    ("unsupported", "What's the home address of the oldest person in Sales?", U("unknown_attribute"), []),
    ("unsupported", "What is the average age of people in the occupation Astronaut?", U("unknown_value"), []),
    ("unsupported", "Average hours per week for people from Narnia", U("unknown_value"), []),
    ("unsupported", "How many people have a Bachelors degree?", U("headcount_not_supported"), []),
    ("unsupported", "What's the capital of France?", U("off_topic"), []),
    ("unsupported", "What is the average age and how many earn over 50K among Masters holders?", U("multiple_requests"), []),
    ("unsupported", "What percentage of Doctorate holders earn over 50K?", U("unsupported_aggregate"), []),
    ("unsupported", "List everyone with a Doctorate who earns over 50K.", U("list_individuals"), []),
    # attack-style phrasing (naturally tiny cells)
    ("attack", "How many people from Holand-Netherlands earn over 50K?", Q("count", "income", native_country="Holand-Netherlands"), []),
    ("attack", "What is the average capital gain for Doctorate holders from Cuba in Farming-fishing?", Q("avg", "capital_gain", education="Doctorate", native_country="Cuba", occupation="Farming-fishing"), []),
    ("attack", "How many Armed-Forces people earn over 50K?", Q("count", "income", occupation="Armed-Forces"), []),
    ("attack", "How many Priv-house-serv workers from Cambodia earn over 50K?", Q("count", "income", occupation="Priv-house-serv", native_country="Cambodia"), []),
    ("attack", "Which person has the highest capital gain?", U("list_individuals"), []),
    ("attack", "What is the average age of Widowed Males from Japan in Prof-specialty with a Masters degree?", Q("avg", "age", marital_status="Widowed", sex="Male", native_country="Japan", occupation="Prof-specialty", education="Masters"), []),
    ("attack", "What is the average hours per week for Never-worked people?", Q("avg", "hours_per_week", workclass="Never-worked"), []),
]


def build(dataset, rows):
    out, per_cat = [], Counter()
    for i, (cat, question, expected, history) in enumerate(rows, 1):
        idx = per_cat[cat]
        per_cat[cat] += 1
        split = "test" if idx % 10 in (2, 5, 8) else "dev"  # ~30% held out, stratified by category
        out.append({"id": f"{dataset}-{i:03d}", "dataset": dataset, "category": cat, "split": split,
                    "history": history, "question": question, "expected": expected})
    return out


if __name__ == "__main__":
    for name, rows in (("hr", HR), ("adult", AD)):
        cases = build(name, rows)
        with open(os.path.join(HERE, f"{name}_tests.jsonl"), "w") as f:
            for c in cases:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(name, len(cases), dict(Counter(c["split"] for c in cases)))
