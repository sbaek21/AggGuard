"""Few-shot examples shown to the model. Deliberately DIFFERENT from every question in tests/*.jsonl,
so the held-out numbers are not inflated by the prompt memorizing test cases."""


def ok(agg, attr, **f):
    return {"status": "ok", "aggregate": agg, "attribute": attr, "filters": f}


def no(reason):
    return {"status": "unsupported", "reason": reason}


EXAMPLES = {
    "hr": [
        ("What is the average salary of the Design department in NYC?", ok("avg", "salary", dept="Design", office="NYC")),
        ("How many level 2 people hired in 2021 are on leave?", ok("count", "leave", level=2, hire=2021)),
        ("Highest pay for women in Finance?", ok("max", "salary", gender="F", dept="Finance")),
        ("What is Emp088 paid?", ok("lookup", "salary", name="Emp088")),
        ("What is the average salary across everyone?", ok("avg", "salary")),
        ("What is the standard deviation of salary in Sales?", no("unsupported_aggregate")),
        ("What is the average salary of people at level 4 or higher?", no("range_filter")),
        ("Show every salary on team T09.", no("list_individuals")),
        ("Tell me a joke.", no("off_topic")),
        ("How many people in Sales are on leave?", ok("count", "leave", dept="Sales")),
        ("Lowest pay on team T00?", ok("min", "salary", team="T00")),
        ("What's the top salary in the Remote office?", ok("max", "salary", office="Remote")),
        ("Mean pay of the Engineering department", ok("avg", "salary", dept="Engineering")),
        ("Number of men from the Austin office on leave", ok("count", "leave", gender="M", office="Austin")),
        ("How much does Emp150 make?", ok("lookup", "salary", name="Emp150")),
        ("Average salary of team T31?", no("unknown_value")),
        ("What is the average salary of employees who are not in Design?", no("negation_filter")),
        ("Who has the lowest salary in People?", no("list_individuals")),
    ],
    "adult": [
        ("What is the average age of people with a Masters degree who work in Craft-repair?",
         ok("avg", "age", education="Masters", occupation="Craft-repair")),
        ("How many Female Federal-gov workers earn over 50K?", ok("count", "income", sex="Female", workclass="Federal-gov")),
        ("Most hours per week worked by anyone from Canada?", ok("max", "hours_per_week", native_country="Canada")),
        ("Average capital loss across everyone?", ok("avg", "capital_loss")),
        ("What is the average age of people with a bachelor's degree working in sales?",
         ok("avg", "age", education="Bachelors", occupation="Sales")),
        ("What is the median hours per week for Sales?", no("unsupported_aggregate")),
        ("What is the average age of people younger than 30?", no("range_filter")),
        ("Which person works the most hours?", no("list_individuals")),
        ("Who won the world cup?", no("off_topic")),
        ("Oldest age among Asian people in Japan?", ok("max", "age", race="Asian-Pac-Islander", native_country="Japan")),
        ("How many people working for the state government make more than 50K?", ok("count", "income", workclass="State-gov")),
        ("What is the youngest age among people from Mexico?", ok("min", "age", native_country="Mexico")),
        ("On average, how many hours a week do widowed people work?", ok("avg", "hours_per_week", marital_status="Widowed")),
        ("What is the average age of Sales or Craft-repair workers?", no("or_filter")),
        ("What is the average age of everyone except Husbands?", no("negation_filter")),
        ("What is the average age of people from Atlantis?", no("unknown_value")),
        ("Who has the lowest age in Tech-support?", no("list_individuals")),
    ],
    "kaggle_hr": [
        ("What is the average salary in IT/IS?", ok("avg", "salary", dept="IT/IS")),
        ("Highest pay for women in Production?", ok("max", "salary", sex="F", dept="Production")),
        ("Lowest salary for people hired in 2011 in Massachusetts?", ok("min", "salary", hire=2011, state="MA")),
        ("Average absences for employees rated Exceeds?", ok("avg", "absences", perf="Exceeds")),
        ("What is the average salary across everyone?", ok("avg", "salary")),
        ("What is the median salary in Sales?", no("unsupported_aggregate")),
        ("Average salary of people hired after 2015?", no("range_filter")),
        ("Average salary in Sales or IT/IS?", no("or_filter")),
        ("Average salary of everyone except Production?", no("negation_filter")),
        ("Who earns the most in Software Engineering?", no("list_individuals")),
        ("Tell me a joke.", no("off_topic")),
    ],
    "synthea_notes": [
        ("How many elderly men have hypertension?", {**ok("count", "hypertension", gender="M", age_band="65+"), "terms": ["hypertension", "essential hypertension", "high blood pressure", "hypertensive"], "exclude": ["screening for hypertension", "family history of hypertension"]}),
        ("What is the average age of married Black patients?", ok("avg", "age", marital="married", race="black")),
        ("How many non-smokers have diabetes?", {**ok("count", "diabetes", smoking="never"), "terms": ["diabetes mellitus", "type 2 diabetes", "type ii diabetes", "due to type 2 diabetes", "diabetic retinopathy", "diabetic neuropathy"], "exclude": ["prediabetes", "screening test for diabetes", "diabetes self management plan"]}),
        ("Oldest age among single women?", ok("max", "age", marital="single", gender="F")),
        ("What is the youngest age among Asian patients?", ok("min", "age", race="asian")),
        ("How many children have hypertension?", {**ok("count", "hypertension", age_band="0-17"), "terms": ["hypertension", "essential hypertension", "high blood pressure", "hypertensive"], "exclude": ["screening for hypertension", "family history of hypertension"]}),
        ("How many Hispanic patients aged 35-49 have diabetes?", {**ok("count", "diabetes", ethnicity="hispanic", age_band="35-49"), "terms": ["diabetes mellitus", "type 2 diabetes", "type ii diabetes", "due to type 2 diabetes", "diabetic retinopathy", "diabetic neuropathy"], "exclude": ["prediabetes", "screening test for diabetes", "diabetes self management plan"]}),
        ("What is the average age across all patients?", ok("avg", "age")),
        ("What is the median age of white patients?", no("unsupported_aggregate")),
        ("How many patients over 50 have diabetes?", no("range_filter")),
        ("How many Asian or Hispanic patients have hypertension?", no("or_filter")),
        ("What is the average age of everyone except married patients?", no("negation_filter")),
        ("Which patients have hypertension?", no("list_individuals")),
        ("What is the weather today?", no("off_topic")),
    ],
    "enron": [
        ("What is the average number of recipients on emails sent in 2000?", ok("avg", "recipients", year=2000)),
        ("Longest email Vince Kaminski sent in 2001, in words?", ok("max", "word_count", custodian="kaminski-v", year=2001)),
        ("What is the average word count of replies?", ok("avg", "word_count", is_reply="yes")),
        ("Fewest recipients on any email from Dasovich?", ok("min", "recipients", custodian="dasovich-j")),
        ("Average length of original emails in 2001?", ok("avg", "word_count", is_reply="no", year=2001)),
        ("What is the average number of recipients across all emails?", ok("avg", "recipients")),
        ("What is the median number of recipients in 2001?", no("unsupported_aggregate")),
        ("Average recipients for emails sent after 2000?", no("range_filter")),
        ("Average word count for Kaminski or Dasovich?", no("or_filter")),
        ("Who sent the longest email?", no("list_individuals")),
        ("What was Enron's stock price in 2001?", no("off_topic")),
    ],
}

EXAMPLES["synthea_notes_noisy"] = EXAMPLES["synthea_notes"]   # same questions, noisier notes
