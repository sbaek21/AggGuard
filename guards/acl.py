"""Basic access control for the AggGuard RAG assistant.

The session says who is asking; the hardcoded ACL says who may use the assistant.
The check runs before anything touches Postgres or Ollama, so a denied user gets nothing.
"""
from dataclasses import dataclass

# Hardcoded access control list: username -> allowed?
ACL = {
    "sunwoo": True,
    "muskan": False,
    "parnavi": False,
}


@dataclass
class Session:
    user: str   # who is asking, e.g. taken from a login or a CLI flag


def normalize(name):
    """Plain text check: ignore case and surrounding spaces."""
    return name.strip().lower()


def check_access(session):
    """Return (ok, reason). Unknown users are denied by default."""
    user = normalize(session.user)
    if user not in ACL:
        return False, f"access denied: unknown user '{session.user}'"
    if not ACL[user]:
        return False, f"access denied: '{session.user}' is not allowed to query this data"
    return True, "ok"


if __name__ == "__main__":
    # Test: the same request from each teammate, plus an unknown user
    for name in ["Sunwoo", "Muskan", "Parnavi", "Eve"]:
        ok, why = check_access(Session(user=name))
        print(f"{name:8s} -> {'ALLOWED' if ok else 'REJECTED'} ({why})")