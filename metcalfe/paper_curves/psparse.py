"""Minimal interpreter for SM (SuperMongo) PostScript: paths with dash patterns, and text."""
import re

TOKEN = re.compile(r"\((?:[^()\\]|\\.)*\)|\[|\]|[^\s\[\]()]+")

def parse(path):
    text = open(path, encoding="latin-1").read()
    start = text.find("translate")
    body = text[start + len("translate"):]
    stack, paths, texts = [], [], []
    dash, cur, current = (), None, None
    in_dash = None
    def finish():
        nonlocal current
        if current and len(current["pts"]) > 1:
            paths.append(current)
        current = None
    for tok in TOKEN.findall(body):
        if in_dash is not None:
            if tok == "]":
                dash = tuple(in_dash); in_dash = None
            else:
                try: in_dash.append(float(tok))
                except ValueError: in_dash = None; stack.clear()
            continue
        if tok == "[":
            in_dash = []; continue
        try:
            stack.append(float(tok)); continue
        except ValueError:
            pass
        if tok.startswith("("):
            stack.append(tok[1:-1]); continue
        if tok == "M" and len(stack) >= 2:
            finish(); y = stack.pop(); x = stack.pop(); cur = (x, y)
            current = {"dash": dash, "pts": [cur]}
        elif tok == "L" and len(stack) >= 2:
            y = stack.pop(); x = stack.pop(); cur = (x, y)
            if current is None: current = {"dash": dash, "pts": [cur]}
            else: current["pts"].append(cur)
        elif tok == "l" and len(stack) >= 2 and cur is not None:
            dy = stack.pop(); dx = stack.pop(); cur = (cur[0] + dx, cur[1] + dy)
            if current is None: current = {"dash": dash, "pts": [cur]}
            current["pts"].append(cur)
        elif tok == "m" and len(stack) >= 2 and cur is not None:
            dy = stack.pop(); dx = stack.pop(); finish(); cur = (cur[0] + dx, cur[1] + dy)
            current = {"dash": dash, "pts": [cur]}
        elif tok == "F" and len(stack) >= 2:
            finish(); y = stack.pop(); x = stack.pop(); cur = (x, y)
        elif tok == "T" and stack and isinstance(stack[-1], str):
            texts.append((stack.pop(), cur)); stack.clear()
        elif tok == "setdash":
            finish(); stack.clear()
        elif tok == "C":
            finish(); del stack[-3:]
        elif tok in ("CS", "stroke", "B", "CF"):
            finish(); stack.clear()
        else:
            stack.clear()
    finish()
    return paths, texts

