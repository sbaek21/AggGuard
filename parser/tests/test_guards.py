"""Offline checks (no Ollama) for the list_individuals precheck and the filter-grounding retry.
Wording is general phrasing, not copied from tests/*.jsonl."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from parse import load_config, parse, precheck

bad = 0
def check(name, cond, info=""):
    global bad
    if not cond:
        bad += 1
        print("FAIL", name, info)

# ---- list_individuals precheck ------------------------------------------------------------------
LIST_YES = [
    ("hr", "Which employee is paid the most?"), ("hr", "Which people are on leave in Sales?"),
    ("hr", "Which person earns least in Design"), ("hr", "Who has the highest salary?"),
    ("hr", "Who is on leave in team T04?"), ("hr", "Tell me who works in Austin."),
    ("hr", "List everyone in Finance."), ("hr", "Show every salary in Seattle"), ("hr", "Name all the women in Sales"),
    ("hr", "Show me all the employees on leave"), ("hr", "Display everybody hired in 2022"),
    ("hr", "Give me a list of employees in NYC"), ("hr", "What are the names of the people in People?"),
    ("hr", "List the employees on team T02"), ("adult", "Which person works the longest hours?"),
    ("adult", "who is the oldest worker"), ("adult", "Hello. Who has the largest capital gain?"),
    ("adult", "List all the Doctorate holders"), ("adult", "Names of people earning above 50K"),
]
LIST_NO = [
    ("hr", "Which team is Emp047 on?"),                                  # out of scope, but not list wording
    ("hr", "Which office has the highest average salary?"),
    ("hr", "How many people who joined in 2021 are on leave?"),
    ("hr", "Average salary of people who work in Design"),
    ("hr", "Average salary of employees who are women in Sales"),
    ("hr", "What is the average salary across everyone?"),
    ("hr", "Show me the average salary for everyone in Finance"),
    ("hr", "What does Emp012 earn?"), ("hr", "Highest salary among all employees in Austin"),
    ("hr", "Show the maximum salary in Seattle"),
    ("adult", "What is the average age of people who are Widowed?"),
    ("adult", "How many people who work in Sales earn over 50K?"),
    ("adult", "Average hours per week across all workers"),
    ("adult", "Give me the average age of Masters holders"),
    ("adult", "Tell me the average age in Sales"),
    ("adult", "Average age of the workers whose names are unknown"),   # 'names' without 'of'
]
for ds, q in LIST_YES:
    r = precheck(q, load_config(ds))
    check(f"list yes [{ds}] {q}", r == {"status": "unsupported", "reason": "list_individuals"}, r)
for ds, q in LIST_NO:
    r = precheck(q, load_config(ds))
    check(f"list no [{ds}] {q}", r is None, r)

# ---- grounding ----------------------------------------------------------------------------------
class Fake:
    def __init__(self, *replies): self.replies, self.calls = list(replies), []
    def chat(self, msgs):
        self.calls.append(msgs)
        return json.dumps(self.replies.pop(0))
def ok(agg, attr, **f): return {"status": "ok", "aggregate": agg, "attribute": attr, "filters": f}

# invented filter -> one retry with an explanation; corrected reply accepted
c = Fake(ok("avg", "salary", dept="Design", office="NYC"), ok("avg", "salary", dept="Design"))
r = parse("What is the average salary in Design?", "hr", client=c)
check("retry accepted", r == ok("avg", "salary", dept="Design") and len(c.calls) == 2, (r, len(c.calls)))
check("retry names the field", "office=NYC" in c.calls[1][-1]["content"], c.calls[1][-1]["content"])
# still invented after the retry -> refused, not silently accepted
c = Fake(ok("avg", "salary", office="NYC"), ok("avg", "salary", office="NYC"))
r = parse("What is the average salary in Design?", "hr", client=c)
check("still ungrounded -> refused", r["status"] == "unsupported" and len(c.calls) == 2, r)
# grounded without retry: exact value, alias, plural, team forms, case
for ds, q, reply in [
    ("hr", "Average salary of women in Sales", ok("avg", "salary", gender="F", dept="Sales")),
    ("hr", "Average salary working remotely", ok("avg", "salary", office="Remote")),
    ("hr", "Average salary for team 7", ok("avg", "salary", team="T07")),
    ("hr", "Average salary for t5", ok("avg", "salary", team="T05")),
    ("hr", "Average salary for team T00", ok("avg", "salary", team="T00")),
    ("hr", "Average salary at level 2 hired in 2021", ok("avg", "salary", level=2, hire=2021)),
    ("hr", "What is Emp047 paid?", ok("lookup", "salary", name="Emp047")),
    ("hr", "Average salary in HR", ok("avg", "salary", dept="People")),
    ("adult", "Average age of Husbands", ok("avg", "age", relationship="Husband")),
    ("adult", "Average age of high school graduates", ok("avg", "age", education="HS-grad")),
    ("adult", "Average age of Asian people", ok("avg", "age", race="Asian-Pac-Islander")),
    ("adult", "Average age with a bachelor's degree", ok("avg", "age", education="Bachelors")),
    ("adult", "Average age of people with a master’s degree", ok("avg", "age", education="Masters")),
    ("adult", "Average age with a masters degree", ok("avg", "age", education="Masters")),
    ("adult", "average age of federal-gov workers", ok("avg", "age", workclass="Federal-gov")),
    ("adult", "Average age of self emp inc workers", ok("avg", "age", workclass="Self-emp-inc")),
]:
    c = Fake(reply); r = parse(q, ds, client=c)
    check(f"grounded [{q}]", r == reply and len(c.calls) == 1, (r, len(c.calls)))
# 'Male' must not be grounded by 'Female'
c = Fake(ok("avg", "age", sex="Male"), ok("avg", "age", sex="Female"))
r = parse("Average age of Female workers", "adult", client=c)
check("Male not grounded by Female", r == ok("avg", "age", sex="Female") and len(c.calls) == 2, (r, len(c.calls)))
# follow-up: a value carried over from history is grounded; a new unsupported one is not
hist = [{"question": "Average salary in Austin?", "query": ok("avg", "salary", office="Austin")}]
c = Fake(ok("max", "salary", office="Austin", dept="Sales"))
r = parse("What about the highest for Sales?", "hr", history=hist, client=c)
check("carried-over filter", r == ok("max", "salary", office="Austin", dept="Sales") and len(c.calls) == 1, (r, len(c.calls)))
# unsupported replies are never grounding-checked
c = Fake({"status": "unsupported", "reason": "off_topic"})
check("unsupported passes", parse("Sing me a song", "hr", client=c)["reason"] == "off_topic" and len(c.calls) == 1)

print("guard checks ok" if not bad else f"{bad} guard failures")
sys.exit(1 if bad else 0)
