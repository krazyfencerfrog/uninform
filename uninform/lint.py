"""
Inform 7 Compile-Readiness Static Validator (lint.py).

Audits generated Inform 7 source text (.ni) for syntax, operator, quoting,
and symbol-declaration issues that would block compilation under `ni`:
  - C-style function calls (`fn_xxxx(...)`)
  - Invalid comparison/negation operators (`<=`, `>=`, `==`, `!=`, `is <`, `is >`, `not (...)`)
  - Raw Inform 6 parenthesized or internal class names (`the (Inform Library)`, `VPH_Class`, `K15_...`)
  - Leaked internal lifter sentinels (`__BOOL__:`, `[bracket]if`, etc.) and I6 debug traces (`[stopped: success]`, `*** Fatal programming error`)
  - Undeclared `phrase_<hex>`, `fn_<hex>`, `rule_<hex>`, `event_<hex>`, `action_N`, `global_N`, or `gvar_N` references
  - Standalone malformed `;` lines or empty rule blocks
  - File-level unbalanced double quotes, blank lines inside quotes, and unbalanced inline `[if ...]` / `[end if]` substitutions
"""

from dataclasses import dataclass, field
import re
from typing import Dict


@dataclass
class LintReport:
    story_name: str
    issue_counts: Dict[str, int] = field(default_factory=dict)
    total_issues: int = 0

    @property
    def is_clean(self) -> bool:
        return self.total_issues == 0


def validate_i7_source(source_text: str, story_name: str = "story.ni") -> LintReport:
    """Run static Inform 7 compile-readiness checks on generated source text."""
    lines = source_text.splitlines()
    no_q = re.sub(r'"[^"]*"', '""', source_text)

    # 1. C-style fn_<hex>(...) calls
    c_style_fns = len(re.findall(r"\bfn_[0-9a-f]+\([^)]*\)", no_q))

    # 2. Invalid I7 condition operators (<=, >=, ==, !=, is <, is >, not (...) in if/while)
    bad_ops = len(re.findall(r"(?m)^\s*(?:if|while)\s+.*(?:<=|>=|==|!=|\bis\s*[<>]|(?<!is )\bnot \()", no_q))

    # 3. Raw Inform 6 parenthesized or internal class/library object names
    raw_i6_objs = len(re.findall(r"\bthe \([A-Za-z0-9_ ]+\)", no_q)) + len(
        re.findall(
            r"\b(?:VPH_Class|ValuePropertyHolder[A-Za-z0-9_]*|K\d+_[A-Za-z0-9_]+|InformLibrary|InformParser|thedark)\b",
            no_q,
        )
    )

    # 4. Leaked internal lifter sentinels & Inform 6 debug traces
    leaked_sentinels = len(re.findall(r"__[A-Z][A-Z0-9_]+__:?|\[bracket\]if\b", source_text))
    leaked_i6_traces = len(
        re.findall(
            r"\[(?:stopped|failed|succeeded):[^\]]*\]|\*\*\*\s*Fatal programming error",
            source_text,
            re.IGNORECASE,
        )
    )

    # 5. Undeclared phrase_<hex>
    phrase_defs = set(re.findall(r"(?m)^To run (phrase_[0-9a-f]+)", no_q))
    phrase_uses = set(re.findall(r"\b(phrase_[0-9a-f]+)\b", no_q))
    undef_phrases = len(phrase_uses - phrase_defs)

    # 6. Undeclared fn_<hex>
    fn_defs = set(re.findall(r"(?m)^To decide which [a-zA-Z0-9_ ]+ is result of (fn_[0-9a-f]+)", no_q))
    fn_uses = set(re.findall(r"\b(fn_[0-9a-f]+)\b", no_q))
    undef_fns = len(fn_uses - fn_defs)

    # 7. Undeclared rule_<hex>
    rule_defs = set(re.findall(r"(?m)^This is the (rule_[0-9a-f]+) rule", no_q))
    rule_uses = set(re.findall(r"\b(rule_[0-9a-f]+)\b", no_q))
    undef_rules = len(rule_uses - rule_defs)

    # 8. Undeclared event_<hex>
    event_defs = set(re.findall(r"(?m)^At the time when (event_[0-9a-f]+) triggers", no_q))
    event_uses = set(re.findall(r"\b(event_[0-9a-f]+)\b", no_q))
    undef_events = len(event_uses - event_defs)

    # 9. Undeclared action_N
    act_defs = {a.lower() for a in re.findall(r"(?m)^(action_\d+) is an action", no_q, re.IGNORECASE)}
    act_uses = {a.lower() for a in re.findall(r"\btry\s+(action_\d+)\b", no_q)}
    undef_actions = len(act_uses - act_defs)

    # 10. Undeclared global_N & gvar_N
    glob_defs = set(re.findall(r"(?m)^(?:The )?(global_\d+) is a ", no_q))
    glob_uses = set(re.findall(r"\b(global_\d+)\b", no_q))
    undef_globals = len(glob_uses - glob_defs)

    gvar_defs = set(re.findall(r"(?m)^(?:The )?(gvar_\d+) is a ", no_q))
    gvar_uses = set(re.findall(r"\b(gvar_\d+)\b", no_q)) | set(re.findall(r"\[(?:the\s+)?(gvar_\d+)\b", source_text))
    undef_gvars = len(gvar_uses - gvar_defs)

    # 11. Standalone `;` lines & empty rule blocks
    standalone_semi = sum(1 for l in lines if l.strip() == ";")
    empty_rules = sum(
        1 for i in range(len(lines) - 1)
        if lines[i].rstrip().endswith(":") and not lines[i].startswith("\t") and lines[i + 1].strip() == ""
    )

    # 12. File-level unbalanced quotes, blank lines inside quotes, and unbalanced inline [if ...]/[end if]
    unbalanced_file_quotes = 1 if (source_text.count('"') % 2 != 0) else 0
    quoted_lits = re.findall(r'"([^"]*)"', source_text)
    blank_lines_in_quotes = sum(1 for lit in quoted_lits if re.search(r"\n[ \t]*\n", lit))
    unbalanced_inline_ifs = sum(
        1
        for lit in quoted_lits
        if len(re.findall(r"\[if\b", lit, re.IGNORECASE)) != len(re.findall(r"\[end if\]", lit, re.IGNORECASE))
    )

    # 13. Semantic quality & CFG fidelity checks (Issue #34)
    tautological_conditions = len(
        re.findall(
            r"(?m)^\s*(?:if|otherwise if|while)\s+(?:0\s+is\s+(?:not\s+)?0|1\s+is\s+(?:not\s+)?1|0\s+is\s+1|1\s+is\s+0)\b",
            no_q,
        )
    )
    degenerate_loops = len(
        re.findall(r"(?m)^\s*repeat\s+with\s+\S+\s+running\s+from\s+1\s+to\s+0:", no_q)
    )
    brackets_outside_quotes = len(
        re.findall(r"(?m)^\s*(?:if|otherwise if|while|now|let|decide on)\b[^\n]*\[[^\]\n]+\]", no_q)
    )
    literal_say_vars = len(
        re.findall(
            r'\bsay\s+"(?:a\d+|local_\d+|global_\d+|gvar_\d+|entry\s+\d+\s+of\s+row\s+[^"]+)"',
            source_text,
        )
    )
    self_assignments = len(
        re.findall(r"(?m)^\s*now\s+([a-zA-Z0-9_ ]+?)\s+is\s+\1\s*[;.]?\s*$", no_q)
    )

    counts = {
        "c_style_fns": c_style_fns,
        "bad_i7_ops": bad_ops,
        "raw_i6_objs": raw_i6_objs,
        "leaked_sentinels": leaked_sentinels,
        "leaked_i6_traces": leaked_i6_traces,
        "undef_phrases": undef_phrases,
        "undef_fns": undef_fns,
        "undef_rules": undef_rules,
        "undef_events": undef_events,
        "undef_actions": undef_actions,
        "undef_globals": undef_globals,
        "undef_gvars": undef_gvars,
        "standalone_semi": standalone_semi,
        "empty_rules": empty_rules,
        "unbalanced_file_quotes": unbalanced_file_quotes,
        "blank_lines_in_quotes": blank_lines_in_quotes,
        "unbalanced_inline_ifs": unbalanced_inline_ifs,
        "tautological_conditions": tautological_conditions,
        "degenerate_loops": degenerate_loops,
        "brackets_outside_quotes": brackets_outside_quotes,
        "literal_say_vars": literal_say_vars,
        "self_assignments": self_assignments,
    }
    return LintReport(story_name=story_name, issue_counts=counts, total_issues=sum(counts.values()))
