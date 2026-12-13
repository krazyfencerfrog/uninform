"""
Shared helpers, dataclasses, and Inform 7 formatting utilities for Glulx and Z-code lifters.
"""

from dataclasses import dataclass, field
import re
import struct
from typing import Any, Dict, List, Optional, Set, Tuple

from uninform.codegen import _safe_i7_string


def _format_i7_cond(lhs: str, cmp_op: str, rhs: Any) -> str:
    """Format an Inform 7 comparison condition from canonical operator (lt/le/gt/ge/eq/ne)."""
    if cmp_op == "ge":
        return f"{lhs} is at least {rhs}"
    if cmp_op == "le":
        return f"{lhs} is at most {rhs}"
    if cmp_op == "gt":
        return f"{lhs} is greater than {rhs}"
    if cmp_op == "lt":
        return f"{lhs} is less than {rhs}"
    if cmp_op == "ne":
        return f"{lhs} is not {rhs}"
    return f"{lhs} is {rhs}"


_INVERT_CMP = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}


def _canonicalize_scene_name(sc_name: str, model: Any) -> str:
    """Match compiler scene trace name to canonical scene casing in model.scenes."""
    if model and hasattr(model, "scenes"):
        for m_sc in model.scenes:
            if m_sc.lower() == sc_name.lower() or m_sc.lower() == f"the {sc_name.lower()}":
                return m_sc
    return sc_name


def _parse_scene_trace_string(s_trace: str) -> Optional[Tuple[str, str, Optional[str], bool]]:
    """Parse '[Scene ... begins/ends...]' -> (scene_name, base_action, outcome, has_in_prefix)."""
    m_tr = re.search(r"\[Scene '([^']+)'\s+(begins|ends)(?:\s+(in\s+)?([^\]]+))?\]", s_trace)
    if not m_tr:
        return None
    sc_name = m_tr.group(1).strip()
    act_base = m_tr.group(2).strip()
    has_in = bool(m_tr.group(3))
    outcome = m_tr.group(4).strip() if m_tr.group(4) else None
    return sc_name, act_base, outcome, has_in


def _extract_recurring_scenes_from_vph(story: Any, scene_by_idx: Dict[int, str], is_zcode: bool) -> List[str]:
    """Read ValuePropertyHolder_43 p59_recurring boolean table to find recurring scenes."""
    data = getattr(story, "raw_data", b"")
    if not data:
        return []
    vph = next(
        (o for o in getattr(story, "objects", []) if (getattr(o, "short_name", "") or "") == "(ValuePropertyHolder_43)"),
        None,
    )
    if not vph:
        return []
    rec_arr = None
    indiv = getattr(story, "indiv_props", {})
    for pid, pr in vph.properties.items():
        if not pr.words:
            continue
        pname = indiv.get(pid, "")
        if "recurring" in pname:
            rec_arr = pr.words[0]
            break
    word_sz = 2 if is_zcode else 4
    fmt = ">H" if is_zcode else ">I"
    n_scenes = max(scene_by_idx.keys(), default=0) + 1
    if rec_arr is None:
        for pid, pr in vph.properties.items():
            if not pr.words:
                continue
            cand = pr.words[0]
            if 0x100 <= cand < len(data) - (3 + n_scenes) * word_sz:
                first_w = struct.unpack(fmt, data[cand : cand + word_sz])[0]
                if first_w >= n_scenes + 2:
                    vals = [
                        struct.unpack(fmt, data[cand + (3 + k) * word_sz : cand + (4 + k) * word_sz])[0]
                        for k in range(n_scenes)
                    ]
                    if all(v in (0, 1) for v in vals):
                        rec_arr = cand
                        break
    if rec_arr is None or rec_arr + (3 + n_scenes) * word_sz > len(data):
        return []
    out: List[str] = []
    for sc_idx, sc_name in sorted(scene_by_idx.items()):
        if sc_name == "Entire Game" or sc_idx <= 0:
            continue
        flag = struct.unpack(fmt, data[rec_arr + (3 + sc_idx) * word_sz : rec_arr + (4 + sc_idx) * word_sz])[0]
        if flag == 1 and sc_name not in out:
            out.append(sc_name)
    return out


def _merge_say_statements(stmts: List[str]) -> List[str]:
    """Merges consecutive say statements and paragraph breaks into unified Inform 7 strings."""
    while stmts and (stmts[0] == "say paragraph break" or (stmts[0] == "say line break" and not (len(stmts) > 1 and stmts[1].startswith('say "')))):
        stmts = stmts[1:]
    while stmts and stmts[-1] in ("say paragraph break", "say line break"):
        stmts = stmts[:-1]

    if len(stmts) >= 2 and stmts[-1] == "rule succeeds" and all(s.startswith('say "') or s in ("say paragraph break", "say line break") for s in stmts[:-1]):
        stmts = stmts[:-1]
        while stmts and stmts[-1] in ("say paragraph break", "say line break"):
            stmts = stmts[:-1]

    res = []
    curr_say = []
    for s in stmts:
        if s.startswith('say "') and s.endswith('"'):
            curr_say.append(s[5:-1])
        elif s == "say paragraph break":
            if curr_say:
                curr_say.append("[paragraph break]")
            else:
                if not (res and res[-1] == "say paragraph break"):
                    res.append(s)
        elif s == "say line break":
            curr_say.append("[line break]")
        else:
            if curr_say:
                merged = "".join(curr_say)
                merged = re.sub(r'(\[paragraph break\])+', '[paragraph break]', merged)
                merged = re.sub(r'(\[line break\])+', '[line break]', merged)
                merged = re.sub(r'[ \t]+', ' ', merged)
                while merged.endswith("[paragraph break]"):
                    merged = merged[:-len("[paragraph break]")].rstrip()
                merged = merged.replace("[explicit_pb]", "[paragraph break]")
                merged = merged.strip("\r\n")
                merged = merged.replace("[explicit_pb]", "[paragraph break]")
                if merged == "[line break]":
                    res.append("say line break")
                elif merged:
                    res.append(f'say "{merged}"')
                curr_say = []
            res.append(s)
    if curr_say:
        merged = "".join(curr_say)
        merged = re.sub(r'(\[paragraph break\])+', '[paragraph break]', merged)
        merged = re.sub(r'(\[line break\])+', '[line break]', merged)
        merged = re.sub(r'[ \t]+', ' ', merged)
        while merged.endswith("[paragraph break]"):
            merged = merged[:-len("[paragraph break]")].rstrip()
        merged = merged.strip("\r\n")
        merged = merged.replace("[explicit_pb]", "[paragraph break]")
        if merged == "[line break]":
            res.append("say line break")
        elif merged:
            res.append(f'say "{merged}"')

    while res and res[-1] in ("say paragraph break", "say line break"):
        res = res[:-1]

    return res



@dataclass
class LiftedRule:
    heading: str
    body_text: Optional[str] = None
    code_actions: List[str] = field(default_factory=list)
    multiline_body: Optional[List[str]] = None
    end_story: bool = False
    end_story_saying: Optional[str] = None
    end_story_finally: bool = False
    is_unlikely: bool = False
    say_instead: bool = False


ZERO_ARG_ACTIONS = {
    "looking", "waiting", "taking inventory", "jumping", "sleeping",
    "waving hands", "singing", "saying yes", "saying no", "saying sorry",
    "thinking", "quipping"
}


_VIEWPOINT_NAMES: Dict[int, str] = {
    1: "first person singular",
    2: "second person singular",
    3: "third person singular",
    4: "first person plural",
    5: "second person plural",
    6: "third person plural",
}

_TENSE_NAMES: Dict[int, str] = {
    1: "present tense",
    2: "past tense",
    3: "perfect tense",
    4: "past perfect tense",
    5: "future tense",
}

def _match_pronoun_strings(strs: Set[str]) -> Optional[str]:
    """Identify an I7 adaptive pronoun substitution routine from its printed literals."""
    if {"I", "You", "We"} <= strs:
        return "[We]"
    if {"I", "you", "we"} <= strs:
        return "[we]"
    if {"My", "Your", "Our"} <= strs:
        return "[Our]"
    if {"my", "your", "our"} <= strs:
        return "[our]"
    if {"Me", "You", "Us"} <= strs:
        return "[Us]"
    if {"me", "you", "us"} <= strs:
        return "[us]"
    if {"Mine", "Yours", "Ours"} <= strs:
        return "[Ours]"
    if {"mine", "yours", "ours"} <= strs:
        return "[ours]"
    if {"Myself", "Yourself", "Ourselves"} <= strs:
        return "[Ourselves]"
    if {"myself", "yourself", "ourselves"} <= strs:
        return "[ourselves]"
    if {"They", "He", "She"} <= strs:
        return "[They]"
    if {"they", "he", "she"} <= strs:
        return "[they]"
    if {"Them", "Him", "Her"} <= strs:
        return "[Them]"
    if {"them", "him", "her"} <= strs:
        return "[them]"
    if {"Their", "His", "Her"} <= strs:
        return "[Their]"
    if {"their", "his", "her"} <= strs:
        return "[their]"
    if {"Theirs", "His", "Hers"} <= strs:
        return "[Theirs]"
    if {"theirs", "his", "hers"} <= strs:
        return "[theirs]"
    if {"Themselves", "Himself", "Herself"} <= strs:
        return "[Themselves]"
    if {"themselves", "himself", "herself"} <= strs:
        return "[themselves]"
    return None

def _conjugate_verb_tag(inf: str, neg: bool = False) -> str:
    """Map an infinitive verb from ConjugateVerb_N (fn==1) to its I7 adaptive text substitution."""
    inf_l = inf.strip().lower()
    if inf_l == "be":
        return "[aren't]" if neg else "[are]"
    if inf_l == "have":
        return "[haven't]" if neg else "[have]"
    if inf_l == "can":
        return "[can't]" if neg else "[can]"
    return f"[don't {inf_l}]" if neg else f"[{inf_l}]"



def _past_participle(v3: str) -> str:
    """Derive a regular English past participle from a 3rd-person singular verb."""
    base = v3[:-1] if v3.endswith("s") else v3
    if base.endswith("lie"):
        return base[:-3] + "laid"
    if base.endswith("e"):
        return base + "d"
    return base + "ed"


def format_article_say(expr: str, mode: str) -> str:
    """Format an Inform 7 say substitution token for a printing veneer routine.

    ``mode`` is one of ``"the"`` (DefArt), ``"The"`` (CDefArt), ``"a"``
    (InDefArt), ``"A"`` (CInDefArt), or ``"bare"`` (PrintShortName).
    """
    raw = expr.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1].strip()
    bare = raw
    for pfx in ("the ", "The ", "a ", "A ", "an ", "An "):
        if bare.startswith(pfx):
            bare = bare[len(pfx):]
            break
    if mode == "bare":
        return f"[{bare}]"
    if mode in ("the", "The", "a", "A"):
        return f"[{mode} {bare}]"
    return f"[{raw}]"
