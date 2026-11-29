import re

def extract_object(question: str) -> str:
    m = re.search(r'\b(?:is|are) there (?:an? |any |the )?(.+?) in (?:the|this) image\b', question, re.I)
    if m is None:
        raise ValueError(f"No object found in: {question}")
    return m.group(1).strip().lower()

