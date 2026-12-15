# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Strictly rule-gradable MMR1-RL dataset filtering and deterministic reward grader.

Zero LLM-as-a-Judge calls; depends strictly on Python stdlib + ``mathruler==0.1.0``
and implements VeRL's portable ``compute_boxed_score`` custom-reward interface.
"""

from __future__ import annotations

from fractions import Fraction
import math
import re
from typing import Any


# =============================================================================
# Constants & Patterns
# =============================================================================

MAX_CLEAN_MATH_LEN = 55
_MAX_SCI_EXPONENT = 30
MMR1_DECIMAL_REL_TOL = 0.01
MMR1_DECIMAL_ABS_TOL = 1e-9

_PRECISION_SPEC_RE = re.compile(
    r"(?:"
    r"\bround(?:ed|ing)?\s+(?:your\s+(?:final\s+)?answer\s+|computations?\s+|the\s+\w+\s+|it\s+)?to\b"
    r"|\bround\s+(?:up|down|off)\b"
    r"|\b(?:to\s+the\s+)?nearest\s+(?:tenth|hundredth|thousandth|ten-thousandth|integer|whole|percent|cent|degree|unit|\d)"
    r"|\b(?:\d+|one|two|three|four|five)\s+decimal\s+places?\b"
    r"|\bsignificant\s+(?:figures?|digits?)\b"
    r"|\bcorrect\s+to\s+(?:\d+|one|two|three|four)\b"
    r"|\b(?:use|take|assume|let)\s+\$?(?:\\pi|pi|π)\$?\s*(?:=|≈|\\approx|\bas\b|\bto\s+be\b)\s*\$?3\.14\d*\b"
    r")",
    re.IGNORECASE,
)
_PURE_DECIMAL_CORE_RE = re.compile(r"^[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+|\.\d+)$")
_CONST_NUM_TOKEN_RE = re.compile(r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+")
_IMPLICIT_MUL_STARTERS: frozenset[str] = frozenset({"PI", "SQRT", "("})

_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_SUPERSCRIPT_RUN_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+")

# Hard-reject markers on raw dataset answers before canonicalization.
_HTML_TAG_RE = re.compile(r"<[A-Za-z/][^>]*>")
_CIRCLED_NUMERAL_RE = re.compile(r"[\u2460-\u2473]")
_DASH_RANGE_RE = re.compile(r"\d\s*[–—~～]\s*\d")
_TRAILING_OPTION_PAREN_RE = re.compile(r"\(\s*Option\s+[A-Ha-h]\s*\)", re.IGNORECASE)
_GEOM_LATEX_REJECT_RE = re.compile(
    r"\\(?:angle|triangle|parallel|cong|perp|perpendicular|sim|begin|end|"
    r"overrightarrow|overparen|overset|exists|neg|land|in)\b"
)
_HARD_REJECT_CHARS: frozenset[str] = frozenset(
    {"∠", "△", "∥", "≌", "⊥", "∴", "∵", "—", "→", "↔", "℃", "≈"}
)

_TRAILING_APPROX_PAREN_RE = re.compile(
    r"\s*\(\s*approximately\b[^)]*\)\s*\.?$", re.IGNORECASE
)
_TRAILING_APPROX_OR_RE = re.compile(
    r"\s+(?:or\s+approximately)\b.*$", re.IGNORECASE
)
_TRAILING_APPROX_COMMA_RE = re.compile(
    r"\s*,\s*approximately\b.*$", re.IGNORECASE
)

_MIXED_CHOICE_PREFIX_RE = re.compile(
    r"^(?:[A-Ha-h][.)]\s+\S|\([A-Ha-h]\)\s*\S)"
)
_PREFIX_MC_FULL_RE = re.compile(
    r"^(?:Graph|Figure|Option|Choice|Box|Answer)\s+\(?([A-Ha-h])\)?\.?$",
    re.IGNORECASE,
)
_PREFIX_MC_HEAD_RE = re.compile(
    r"^(?:Graph|Figure|Option|Choice|Box|Answer)\b", re.IGNORECASE
)
_SINGLE_LETTER_MC_RE = re.compile(r"^\(?([A-H])\)?\.?$")
_YES_NO_BOOL_RE = re.compile(r"^(yes|no|true|false)[.!]?$", re.IGNORECASE)

# Standard physical / angle / compound units: (regex_pattern, canonical_unit_key, display_unit).
# Ordered longest / most specific first so compound units beat prefixes or single letters.
_UNIT_SPECS: tuple[tuple[str, str, str], ...] = (
    # Angle
    (r"\^\{\\circ\}", "deg", r"^\circ"),
    (r"\^\\circ", "deg", r"^\circ"),
    (r"degrees", "deg", r"^\circ"),
    (r"degree", "deg", r"^\circ"),
    (r"degs", "deg", r"^\circ"),
    (r"deg", "deg", r"^\circ"),
    (r"rad/s", "rad/s", "rad/s"),
    (r"radians", "rad", "rad"),
    (r"radian", "rad", "rad"),
    (r"rad", "rad", "rad"),
    # Multi-word area / volume
    (r"square\s+centimeters?", "cm^2", "cm^2"),
    (r"square\s+centimetres?", "cm^2", "cm^2"),
    (r"square\s+cm", "cm^2", "cm^2"),
    (r"sq\.?\s*cm", "cm^2", "cm^2"),
    (r"cubic\s+centimeters?", "cm^3", "cm^3"),
    (r"cubic\s+cm", "cm^3", "cm^3"),
    (r"square\s+millimeters?", "mm^2", "mm^2"),
    (r"square\s+mm", "mm^2", "mm^2"),
    (r"square\s+decimeters?", "dm^2", "dm^2"),
    (r"square\s+dm", "dm^2", "dm^2"),
    (r"square\s+meters?", "m^2", "m^2"),
    (r"square\s+metres?", "m^2", "m^2"),
    (r"square\s+m", "m^2", "m^2"),
    (r"sq\.?\s*m", "m^2", "m^2"),
    (r"cubic\s+meters?", "m^3", "m^3"),
    (r"cubic\s+m", "m^3", "m^3"),
    (r"square\s+kilometers?", "km^2", "km^2"),
    (r"square\s+km", "km^2", "km^2"),
    (r"square\s+units?", "units^2", "units^2"),
    (r"sq\.?\s*units?", "units^2", "units^2"),
    (r"cubic\s+units?", "units^3", "units^3"),
    (r"square\s+feet", "ft^2", "ft^2"),
    (r"sq\.?\s*ft", "ft^2", "ft^2"),
    (r"square\s+inches?", "in^2", "in^2"),
    # Compound SI units
    (r"kg/m\^\{?3\}?", "kg/m^3", "kg/m^3"),
    (r"g/cm\^\{?3\}?", "g/cm^3", "g/cm^3"),
    (r"g/mL", "g/mL", "g/mL"),
    (r"g/ml", "g/mL", "g/mL"),
    (r"m/s\^\{?2\}?", "m/s^2", "m/s^2"),
    (r"m/s", "m/s", "m/s"),
    (r"cm/s", "cm/s", "cm/s"),
    (r"km/h", "km/h", "km/h"),
    (r"km/hr", "km/h", "km/h"),
    (r"mol/L", "mol/L", "mol/L"),
    (r"mg/L", "mg/L", "mg/L"),
    (r"kJ/mol", "kJ/mol", "kJ/mol"),
    # Power length / area / volume units
    (r"cm\^\{?3\}?", "cm^3", "cm^3"),
    (r"cm\^\{?2\}?", "cm^2", "cm^2"),
    (r"mm\^\{?3\}?", "mm^3", "mm^3"),
    (r"mm\^\{?2\}?", "mm^2", "mm^2"),
    (r"dm\^\{?3\}?", "dm^3", "dm^3"),
    (r"dm\^\{?2\}?", "dm^2", "dm^2"),
    (r"km\^\{?2\}?", "km^2", "km^2"),
    (r"m\^\{?3\}?", "m^3", "m^3"),
    (r"m\^\{?2\}?", "m^2", "m^2"),
    (r"ft\^\{?2\}?", "ft^2", "ft^2"),
    (r"in\^\{?2\}?", "in^2", "in^2"),
    (r"units\^\{?2\}?", "units^2", "units^2"),
    (r"units\^\{?3\}?", "units^3", "units^3"),
    # Spelled-out & multi-character units
    (r"centimeters?", "cm", "cm"),
    (r"centimetres?", "cm", "cm"),
    (r"millimeters?", "mm", "mm"),
    (r"millimetres?", "mm", "mm"),
    (r"decimeters?", "dm", "dm"),
    (r"kilometers?", "km", "km"),
    (r"kilometres?", "km", "km"),
    (r"meters?", "m", "m"),
    (r"metres?", "m", "m"),
    (r"kilograms?", "kg", "kg"),
    (r"milligrams?", "mg", "mg"),
    (r"grams?", "g", "g"),
    (r"milliliters?", "mL", "mL"),
    (r"liters?", "L", "L"),
    (r"litres?", "L", "L"),
    (r"moles?", "mol", "mol"),
    (r"seconds?", "s", "s"),
    (r"secs?", "s", "s"),
    (r"minutes?", "min", "min"),
    (r"mins?", "min", "min"),
    (r"hours?", "h", "h"),
    (r"hrs?", "h", "h"),
    (r"units?", "units", "units"),
    (r"inches?", "in", "in"),
    (r"feet", "ft", "ft"),
    (r"foot", "ft", "ft"),
    (r"yards?", "yd", "yd"),
    (r"miles?", "mi", "mi"),
    (r"pounds?", "lb", "lb"),
    (r"lbs?", "lb", "lb"),
    (r"ounces?", "oz", "oz"),
    (r"newtons?", "N", "N"),
    (r"joules?", "J", "J"),
    (r"watts?", "W", "W"),
    (r"volts?", "V", "V"),
    (r"amperes?", "A", "A"),
    (r"amps?", "A", "A"),
    (r"hertz", "Hz", "Hz"),
    (r"pascals?", "Pa", "Pa"),
    (r"ohms?", "ohm", r"\Omega"),
    (r"\\Omega", "ohm", r"\Omega"),
    (r"mmol", "mmol", "mmol"),
    (r"mol", "mol", "mol"),
    (r"cm", "cm", "cm"),
    (r"mm", "mm", "mm"),
    (r"dm", "dm", "dm"),
    (r"km", "km", "km"),
    (r"kg", "kg", "kg"),
    (r"mg", "mg", "mg"),
    (r"mL", "mL", "mL"),
    (r"ml", "mL", "mL"),
    (r"ms", "ms", "ms"),
    (r"kJ", "kJ", "kJ"),
    (r"kW", "kW", "kW"),
    (r"kN", "kN", "kN"),
    (r"kPa", "kPa", "kPa"),
    (r"MPa", "MPa", "MPa"),
    (r"Pa", "Pa", "Pa"),
    (r"kHz", "kHz", "kHz"),
    (r"MHz", "MHz", "MHz"),
    (r"GHz", "GHz", "GHz"),
    (r"Hz", "Hz", "Hz"),
    (r"mA", "mA", "mA"),
    (r"mV", "mV", "mV"),
    (r"ft", "ft", "ft"),
    (r"in", "in", "in"),
    (r"yd", "yd", "yd"),
    (r"mi", "mi", "mi"),
    (r"oz", "oz", "oz"),
    # Single-letter case-sensitive SI symbols (NEVER matched on algebraic expressions)
    (r"m", "m", "m"),
    (r"g", "g", "g"),
    (r"s", "s", "s"),
    (r"h", "h", "h"),
    (r"N", "N", "N"),
    (r"W", "W", "W"),
    (r"V", "V", "V"),
    (r"A", "A", "A"),
    (r"J", "J", "J"),
    (r"L", "L", "L"),
)

_SINGLE_LETTER_UNIT_KEYS: frozenset[str] = frozenset(
    {"m", "g", "s", "h", "N", "W", "V", "A", "J", "L"}
)
_UNIT_COMPILED: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(rf"^{pat}$"), canon, disp) for pat, canon, disp in _UNIT_SPECS
)
_UNIT_ALTERNATION = "|".join(f"(?:{pat})" for pat, _, _ in _UNIT_SPECS)

_NUMBER_PAT = r"(?:[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+)"
_PLAIN_NUM_FULL_RE = re.compile(rf"^{_NUMBER_PAT}(?:\\?%)?$")
_NUM_SCI_PAT = (
    rf"{_NUMBER_PAT}"
    r"(?:\s*(?:\\times|\\cdot|\*)\s*10\^\{\s*[-+]?\d+\s*\}"
    r"|\s*(?:\\times|\\cdot|\*)\s*10\^[-+]?\d+"
    r"|\s*(?:\\times|\\cdot|\*)\s*10)?"
)
_NUM_PLUS_UNIT_RE = re.compile(rf"^({_NUM_SCI_PAT})(\s*)({_UNIT_ALTERNATION})$")
_ATTACHED_NUM_UNIT_RE = re.compile(rf"^({_NUMBER_PAT})({_UNIT_ALTERNATION})$")
_SPACED_TRAILING_UNIT_RE = re.compile(rf"^(.+?)\s+({_UNIT_ALTERNATION})$")
_DEGREE_TRAILING_RE = re.compile(r"^(.+?)\s*(?:\^\{\s*\\circ\s*\}|\^\\circ|°)$")

_TRAILING_OP_RE = re.compile(
    r"(?:[+\-*/^=<>,(\[{_]|\\(?:times|cdot|div|pm|mp|leq|geq|neq|le|ge|cup|cap))$"
)
_SAFE_SINGLE_LETTER_UNIT_LHS_END_RE = re.compile(r"(?:\d|[)\]}%]|\\pi)$")
_SAFE_MULTI_UNIT_LHS_SIGNAL_RE = re.compile(r"(?:\d|\\pi|\\frac|\\dfrac|\\tfrac|\\sqrt)")

# Strict math / LaTeX / unit word whitelist for [A-Za-z]{3,} tokens in clean_math_expr.
_MATH_WORDS_WHITELIST: frozenset[str] = frozenset(
    {
        "frac",
        "dfrac",
        "tfrac",
        "sqrt",
        "times",
        "cdot",
        "div",
        "pm",
        "mp",
        "leq",
        "geq",
        "neq",
        "le",
        "ge",
        "infty",
        "cup",
        "cap",
        "emptyset",
        "varnothing",
        "circ",
        "pi",
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "arcsin",
        "arccos",
        "arctan",
        "log",
        "ln",
        "exp",
        "max",
        "min",
        "mod",
        "left",
        "right",
        "alpha",
        "beta",
        "gamma",
        "theta",
        "omega",
        "Omega",
        "phi",
        "psi",
        "lambda",
        "mu",
        "sigma",
        "delta",
        "rho",
        "tau",
        "eta",
        "overline",
        "widehat",
        "tilde",
        "vec",
        "abs",
        "inf",
        "sup",
        # Standard unit words
        "mol",
        "mmol",
        "cm",
        "mm",
        "dm",
        "km",
        "kg",
        "mg",
        "mL",
        "ml",
        "ms",
        "kJ",
        "kW",
        "kN",
        "Pa",
        "kPa",
        "MPa",
        "Hz",
        "kHz",
        "MHz",
        "GHz",
        "mA",
        "mV",
        "rad",
        "deg",
        "degs",
        "degree",
        "degrees",
        "sec",
        "secs",
        "hr",
        "hrs",
        "units",
        "unit",
        "meters",
        "meter",
        "metres",
        "metre",
        "centimeters",
        "centimeter",
        "millimeters",
        "millimeter",
        "decimeters",
        "decimeter",
        "kilometers",
        "kilometer",
        "kilograms",
        "kilogram",
        "grams",
        "gram",
        "seconds",
        "second",
        "minutes",
        "minute",
        "hours",
        "hour",
        "square",
        "cubic",
        "feet",
        "foot",
        "inches",
        "inch",
        "yards",
        "yard",
        "miles",
        "mile",
        "ohm",
        "ohms",
    }
)
_TWO_LETTER_PROSE_STOPWORDS: frozenset[str] = frozenset(
    {
        "is",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "or",
        "an",
        "as",
        "be",
        "do",
        "go",
        "if",
        "it",
        "no",
        "so",
        "up",
        "we",
        "he",
        "me",
        "my",
        "us",
        "am",
        "pm",
    }
)
_REAL_MATH_WORD_RE = re.compile(
    r"\b(?:sqrt|pi|sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|log|ln|infty|emptyset)\b"
)
_MATH_OP_OR_LATEX_RE = re.compile(
    r"[+\-*/^=<>]|\\[A-Za-z]+|^\(?[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\)?$|\d+:\d+"
)
_RELATION_RE = re.compile(r"(?:[=<>]|\\(?:leq|geq|neq|le|ge)\b)")
_FISCAL_OR_YEAR_RANGE_RE = re.compile(
    r"\b(?:18|19|20)\d{2}\s*[-/]\s*(?:(?:18|19|20)?\d{2})\b"
)
_ROMAN_HYPHEN_LABEL_RE = re.compile(r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X)-\d+$")
_GEOM_SEGMENT_EQ_RE = re.compile(r"^[A-Z]{2}\s*=\s*")
_MULTIPART_PREFIX_RE = re.compile(r"^\(\s*(?:1|I|i)\s*\)\s+")
_SINGLE_VAR_ASSIGN_RE = re.compile(r"^([A-Za-z])\s*=\s*([^=]+)$")
_CONCRETE_RHS_SIGNAL_RE = re.compile(r"(?:\d|\\pi|\\infty)")
_KNOWN_MATH_CONST_OR_FUNC_RE = re.compile(
    r"\b(?:sqrt|pi|sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|log|ln|exp|inf|infty)\b"
)

# Safe numeric / scientific / fraction parser patterns.
_SCI_TIMES_RE = re.compile(
    r"^\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)\s*"
    r"(?:\\times|\\cdot|\*)\s*10(?:\^\{\s*([+-]?\d+)\s*\}|\^([+-]?\d+))?\s*$"
)
_POW10_RE = re.compile(r"^\s*([+-])?\s*10(?:\^\{\s*([+-]?\d+)\s*\}|\^([+-]?\d+))\s*$")
_PLAIN_SCI_E_RE = re.compile(
    r"^\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)(?:[eE]([+-]?\d+))?\s*$"
)
_LATEX_FRAC_RE = re.compile(
    r"^\s*([+-])?\s*\\(?:d|t)?frac\s*\{\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*\}\s*"
    r"\{\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*\}\s*$"
)
_SLASH_FRAC_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*/\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*$"
)


# =============================================================================
# Internal Helpers
# =============================================================================


def _load_mathruler_grader():
    try:
        from mathruler.grader import extract_boxed_content, grade_answer
    except ImportError as exc:  # pragma: no cover - depends on runtime extras
        raise RuntimeError(
            "MMR1-RL reward requires mathruler==0.1.0; initialize the frozen RL "
            "environment with tools/init_rl_node.sh"
        ) from exc
    return extract_boxed_content, grade_answer


def _replace_superscripts(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        ascii_sup = match.group(0).translate(_SUPERSCRIPT_MAP)
        return f"^{ascii_sup}" if len(ascii_sup) == 1 else f"^{{{ascii_sup}}}"

    return _SUPERSCRIPT_RUN_RE.sub(_sub, text)


def _convert_unicode_sqrt(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "√":
            j = i + 1
            while j < n and text[j] == " ":
                j += 1
            if j < n and text[j] == "(":
                depth = 0
                k = j
                while k < n:
                    if text[k] == "(":
                        depth += 1
                    elif text[k] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                if k < n and depth == 0:
                    inner = _convert_unicode_sqrt(text[j + 1 : k].strip())
                    out.append(r"\sqrt{" + inner + "}")
                    i = k + 1
                    continue
            match = re.match(r"(\d+(?:\.\d+)?|[A-Za-z])", text[j:])
            if match:
                out.append(r"\sqrt{" + match.group(1) + "}")
                i = j + match.end()
                continue
            if j < n and text[j] == "{":
                out.append(r"\sqrt")
                i = j
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _strip_outer_math_delimiters(text: str) -> str:
    prev: str | None = None
    s = text
    while prev != s:
        prev = s
        s = s.strip()
        if s.startswith("$$") and s.endswith("$$") and len(s) >= 4 and "$$" not in s[2:-2]:
            s = s[2:-2].strip()
        elif s.startswith("$") and s.endswith("$") and len(s) >= 2 and "$" not in s[1:-1]:
            s = s[1:-1].strip()
        elif s.startswith(r"\(") and s.endswith(r"\)") and len(s) >= 4 and r"\)" not in s[2:-2]:
            s = s[2:-2].strip()
        elif s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4 and r"\]" not in s[2:-2]:
            s = s[2:-2].strip()
    return s


def _strip_trailing_approx_gloss(text: str) -> str:
    s = _TRAILING_APPROX_PAREN_RE.sub("", text)
    s = _TRAILING_APPROX_OR_RE.sub("", s)
    s = _TRAILING_APPROX_COMMA_RE.sub("", s)
    s = s.strip()
    return s if s else text.strip()


def _unwrap_latex_wrappers(text: str) -> str:
    # Unwrap inline $\mathrm{...}^{2}$ / $\text{...}$ unit fragments cleanly without splitting unit^exp.
    s = re.sub(
        r"\$\s*\\(?:mathrm|text)\{([^{}]+)\}(\s*\^\{?[-+]?\d+\}?)?\s*\$",
        lambda m: " "
        + m.group(1).replace("~", " ").strip()
        + (m.group(2) or "").replace(" ", "")
        + " ",
        text,
    )
    s = re.sub(
        r"\\(?:mathrm|text)\{([^{}]+)\}(\s*\^\{?[-+]?\d+\}?)?",
        lambda m: " "
        + m.group(1).replace("~", " ").strip()
        + (m.group(2) or "").replace(" ", "")
        + " ",
        s,
    )
    s = re.sub(r"\\textit\{([A-Za-z0-9]+)\}", r"\1", s)
    s = re.sub(r"\\[,;!]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _convert_unicode_math_to_latex(text: str) -> str:
    s = _convert_unicode_sqrt(text)
    s = _replace_superscripts(s)
    s = s.replace("°", r"^\circ")
    s = re.sub(r"\s*\^\s*\{\s*\\circ\s*\}", lambda _: r"^\circ", s)
    s = re.sub(r"\s*\^\s*\\circ", lambda _: r"^\circ", s)
    s = re.sub(r"π(?=[A-Za-z])", lambda _: r"\pi ", s)
    s = s.replace("π", r"\pi")
    s = s.replace("×", r"\times ")
    s = s.replace("÷", r"\div ")
    s = s.replace("±", r"\pm ")
    s = s.replace("≤", r"\leq ").replace("⩽", r"\leq ")
    s = s.replace("≥", r"\geq ").replace("⩾", r"\geq ")
    s = s.replace("≠", r"\neq ")
    s = s.replace("∞", r"\infty")
    s = s.replace("∪", r"\cup ")
    s = s.replace("∩", r"\cap ")
    s = s.replace("∅", r"\emptyset")
    s = s.replace("−", "-")
    # Only convert en-dash when it is not a numeric range (ranges rejected earlier).
    if not _DASH_RANGE_RE.search(s):
        s = s.replace("–", "-")
    s = s.replace("⋅", r"\cdot ").replace("·", r"\cdot ")
    s = s.replace("∶", ":")
    s = s.replace("Ω", r"\Omega")
    s = s.replace(r"\leqslant", r"\leq").replace(r"\geqslant", r"\geq")
    s = s.replace("<=", r"\leq ").replace(">=", r"\geq ").replace("!=", r"\neq ")
    return re.sub(r"\s+", " ", s).strip()


def _strip_trailing_sentence_period(text: str) -> str:
    if text.endswith(".") and not text.endswith(".."):
        return text[:-1].strip()
    return text


def _match_unit(raw_unit: str) -> tuple[str | None, str | None]:
    candidate = raw_unit.strip()
    for pattern, canon, disp in _UNIT_COMPILED:
        if pattern.match(candidate):
            return canon, disp
    return None, None


def _has_top_level_non_thousands_comma(expr: str) -> bool:
    """Return True if ``expr`` has a top-level comma outside ()/[]/{} that is not a thousands separator."""
    depth = 0
    n = len(expr)
    for i, ch in enumerate(expr):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            is_thousands = (
                i > 0
                and expr[i - 1].isdigit()
                and i + 3 < n
                and expr[i + 1 : i + 4].isdigit()
                and (i + 4 == n or not expr[i + 4].isdigit())
            )
            if not is_thousands:
                return True
    return False


def _parse_decimal_fraction(token: str) -> Fraction | None:
    cleaned = token.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return Fraction(cleaned)
    except (ValueError, ZeroDivisionError):
        return None


def _parse_exact_numeric(expr: str) -> Fraction | None:
    """Safely parse pure numeric, scientific, or simple fraction expressions into an exact Fraction."""
    s = expr.strip()
    if not s or "%" in s:
        return None
    while s.startswith("(") and s.endswith(")") and len(s) >= 2:
        # Only strip matching outer parens.
        depth = 0
        wraps_all = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            s = s[1:-1].strip()
        else:
            break

    m_sci = _SCI_TIMES_RE.match(s)
    if m_sci:
        mantissa = _parse_decimal_fraction(m_sci.group(1))
        exp_str = m_sci.group(2) if m_sci.group(2) is not None else m_sci.group(3)
        exp = int(exp_str) if exp_str is not None else 1
        if mantissa is None or abs(exp) > _MAX_SCI_EXPONENT:
            return None
        return mantissa * (Fraction(10, 1) ** exp)

    m_pow10 = _POW10_RE.match(s)
    if m_pow10:
        sign = -1 if m_pow10.group(1) == "-" else 1
        exp_str = m_pow10.group(2) if m_pow10.group(2) is not None else m_pow10.group(3)
        exp = int(exp_str)
        if abs(exp) > _MAX_SCI_EXPONENT:
            return None
        return sign * (Fraction(10, 1) ** exp)

    m_plain = _PLAIN_SCI_E_RE.match(s)
    if m_plain:
        mantissa = _parse_decimal_fraction(m_plain.group(1))
        exp = int(m_plain.group(2)) if m_plain.group(2) is not None else 0
        if mantissa is None or abs(exp) > _MAX_SCI_EXPONENT:
            return None
        return mantissa * (Fraction(10, 1) ** exp)

    m_lfrac = _LATEX_FRAC_RE.match(s)
    if m_lfrac:
        sign = -1 if m_lfrac.group(1) == "-" else 1
        num = _parse_decimal_fraction(m_lfrac.group(2))
        den = _parse_decimal_fraction(m_lfrac.group(3))
        if num is None or den is None or den == 0:
            return None
        return sign * (num / den)

    m_sfrac = _SLASH_FRAC_RE.match(s)
    if m_sfrac:
        num = _parse_decimal_fraction(m_sfrac.group(1))
        den = _parse_decimal_fraction(m_sfrac.group(2))
        if num is None or den is None or den == 0:
            return None
        return num / den

    return None


def _safe_numeric_equal(pred: str, gt: str) -> bool:
    p_val = _parse_exact_numeric(pred)
    if p_val is None:
        return False
    g_val = _parse_exact_numeric(gt)
    if g_val is None:
        return False
    return p_val == g_val


class _MathParseError(Exception):
    pass


def question_specifies_precision(question: str | None) -> bool:
    """Return True iff question text explicitly specifies rounding or pi approximation."""
    if question is None:
        return False
    s = str(question).strip()
    if not s:
        return False
    return bool(_PRECISION_SPEC_RE.search(s))


def _is_pure_decimal_literal(expr: str) -> bool:
    """Return True iff ``expr`` is a pure decimal literal (never an integer, fraction, or symbol)."""
    return bool(_PURE_DECIMAL_CORE_RE.fullmatch(str(expr).strip()))


def _tokenize_constant_math(expr: str) -> list[tuple[str, str]]:
    s = re.sub(r"\\(?:left|right)(?![A-Za-z])", " ", expr)
    s = re.sub(r"\\(?:d|t)frac(?![A-Za-z])", lambda _: r"\frac", s)
    s = re.sub(r"\\(?:cdot|times)(?![A-Za-z])", " * ", s)
    s = re.sub(r"\\div(?![A-Za-z])", " / ", s)
    s = re.sub(r"\\pi(?![A-Za-z])", " pi ", s)
    s = s.replace("π", " pi ")

    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+-*/^(){}":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch == "\\":
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i:j]
            if cmd == r"\frac":
                tokens.append(("FRAC", cmd))
            elif cmd == r"\sqrt":
                tokens.append(("SQRT", cmd))
            else:
                raise _MathParseError(f"Unsupported LaTeX command: {cmd!r}")
            i = j
            continue
        if ch.isdigit() or ch == ".":
            m = _CONST_NUM_TOKEN_RE.match(s, i)
            if m is None:
                raise _MathParseError(f"Invalid numeric literal at index {i}")
            tokens.append(("NUM", m.group(0).replace(",", "")))
            i = m.end()
            continue
        if ch.isalpha():
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            ident = s[i:j]
            if ident == "pi":
                tokens.append(("PI", ident))
            else:
                raise _MathParseError(f"Unsupported identifier: {ident!r}")
            i = j
            continue
        raise _MathParseError(f"Unexpected character: {ch!r}")
    return tokens


def _eval_constant_math_float(expr: str) -> float | None:
    """Safely evaluate a bounded constant-math expression to a finite float without ``eval()``."""
    s = str(expr).strip()
    if not s or "%" in s:
        return None

    exact = _parse_exact_numeric(s)
    if exact is not None:
        try:
            val = float(exact)
        except OverflowError:
            return None
        return val if math.isfinite(val) else None

    if len(s) > MAX_CLEAN_MATH_LEN * 2:
        return None

    try:
        tokens = _tokenize_constant_math(s)
    except _MathParseError:
        return None
    if not tokens:
        return None

    pos = 0
    n_tok = len(tokens)

    def peek() -> str | None:
        return tokens[pos][0] if pos < n_tok else None

    def consume(expected: str) -> str:
        nonlocal pos
        if pos >= n_tok or tokens[pos][0] != expected:
            raise _MathParseError(f"Expected {expected!r}")
        val = tokens[pos][1]
        pos += 1
        return val

    def parse_expr() -> float:
        left = parse_mul()
        while True:
            tok = peek()
            if tok == "+":
                consume("+")
                left += parse_mul()
            elif tok == "-":
                consume("-")
                left -= parse_mul()
            else:
                break
            if not math.isfinite(left):
                raise _MathParseError("Non-finite sum")
        return left

    def parse_mul() -> float:
        left = parse_unary()
        while True:
            tok = peek()
            if tok == "*":
                consume("*")
                left *= parse_unary()
            elif tok == "/":
                consume("/")
                right = parse_unary()
                if right == 0.0:
                    raise _MathParseError("Division by zero")
                left /= right
            elif tok in _IMPLICIT_MUL_STARTERS:
                left *= parse_power()
            else:
                break
            if not math.isfinite(left):
                raise _MathParseError("Non-finite product")
        return left

    def parse_unary() -> float:
        tok = peek()
        if tok == "+":
            consume("+")
            return parse_unary()
        if tok == "-":
            consume("-")
            return -parse_unary()
        return parse_power()

    def parse_power() -> float:
        base = parse_primary()
        if peek() == "^":
            consume("^")
            if peek() == "{":
                consume("{")
                exp = parse_expr()
                consume("}")
            else:
                exp = parse_unary()
            if not math.isfinite(exp) or abs(exp) > _MAX_SCI_EXPONENT:
                raise _MathParseError("Exponent out of bounds")
            if base == 0.0 and exp < 0.0:
                raise _MathParseError("Zero to negative power")
            if base < 0.0:
                if not exp.is_integer():
                    raise _MathParseError("Negative base with non-integer exponent")
                exp_val: int | float = int(exp)
            else:
                exp_val = exp
            try:
                res = float(base**exp_val)
            except (OverflowError, ZeroDivisionError, ValueError) as exc:
                raise _MathParseError("Power error") from exc
            if not math.isfinite(res):
                raise _MathParseError("Non-finite power")
            return res
        return base

    def parse_primary() -> float:
        tok = peek()
        if tok == "NUM":
            val = float(consume("NUM"))
            if not math.isfinite(val):
                raise _MathParseError("Non-finite numeric literal")
            return val
        if tok == "PI":
            consume("PI")
            return math.pi
        if tok == "(":
            consume("(")
            val = parse_expr()
            consume(")")
            return val
        if tok == "FRAC":
            consume("FRAC")
            consume("{")
            num = parse_expr()
            consume("}")
            consume("{")
            den = parse_expr()
            consume("}")
            if den == 0.0:
                raise _MathParseError("Division by zero in \\frac")
            res = num / den
            if not math.isfinite(res):
                raise _MathParseError("Non-finite fraction")
            return res
        if tok == "SQRT":
            consume("SQRT")
            if peek() == "{":
                consume("{")
                arg = parse_expr()
                consume("}")
            else:
                arg = parse_primary()
            if arg < 0.0 or not math.isfinite(arg):
                raise _MathParseError("Negative or non-finite sqrt argument")
            return math.sqrt(arg)
        raise _MathParseError(f"Unexpected token: {tok!r}")

    try:
        result = parse_expr()
        if pos != n_tok or not math.isfinite(result):
            return None
        return result
    except _MathParseError:
        return None


def _decimal_approx_equal(
    pred: str,
    gt: str,
    *,
    rel_tol: float = MMR1_DECIMAL_REL_TOL,
    abs_tol: float = MMR1_DECIMAL_ABS_TOL,
) -> bool:
    """Compare ``pred`` against an unspecified-precision pure-decimal ``gt`` within ``rel_tol``."""
    p = str(pred).strip()
    g = str(gt).strip()
    if not p or not g:
        return False

    p_pct = p.endswith("%")
    g_pct = g.endswith("%")
    if p_pct != g_pct:
        return False
    if g_pct:
        p = p[:-1].strip()
        g = g[:-1].strip()

    if not _is_pure_decimal_literal(g):
        return False

    g_val = _eval_constant_math_float(g)
    if g_val is None or not math.isfinite(g_val):
        return False
    p_val = _eval_constant_math_float(p)
    if p_val is None or not math.isfinite(p_val):
        return False
    return abs(p_val - g_val) <= max(abs_tol, rel_tol * abs(g_val))


# =============================================================================
# Public Filtering, Normalization & Grading API
# =============================================================================


def classify_and_canonicalize_mmr1_answer(raw_answer: str) -> tuple[str | None, str | None]:
    """Classify a raw MMR1-RL answer into one of 6 strictly rule-gradable buckets.

    Returns ``(category, canonical_answer)`` for cleanly gradable answers, or
    ``(None, None)`` when the row is prose, multi-part, proof-like, HTML-tagged,
    range-valued, mixed choice+value, or otherwise ambiguous under rule grading.
    """
    if raw_answer is None:
        return None, None
    s = str(raw_answer).strip()
    if not s:
        return None, None

    # Hard rejects on raw text (multi-line, corrupt prompts, multi-part, HTML, proofs, ranges).
    if "\n" in s or "\r" in s or "##" in s or ";" in s:
        return None, None
    if _HTML_TAG_RE.search(s) or _CIRCLED_NUMERAL_RE.search(s):
        return None, None
    if any(ch in _HARD_REJECT_CHARS for ch in s):
        return None, None
    if _GEOM_LATEX_REJECT_RE.search(s):
        return None, None
    if "/\\!/" in s or "//" in s:
        return None, None
    if _DASH_RANGE_RE.search(s):
        return None, None
    if _TRAILING_OPTION_PAREN_RE.search(s):
        return None, None
    if _MULTIPART_PREFIX_RE.match(s):
        return None, None

    # Strip trailing parenthetical / "or approximately ..." glosses when an exact prefix exists.
    s = _strip_trailing_approx_gloss(s)

    # Reject mixed choice + value (e.g. "C. 4π", "A) ...", "(D)$994$").
    if _MIXED_CHOICE_PREFIX_RE.match(s):
        return None, None

    # Bucket 2: prefix_mc ("Graph C", "Option B.", "Figure A", "Choice D", "Box A", "Answer C").
    m_prefix_mc = _PREFIX_MC_FULL_RE.fullmatch(s)
    if m_prefix_mc:
        return "prefix_mc", m_prefix_mc.group(1).upper()
    if _PREFIX_MC_HEAD_RE.match(s):
        return None, None

    # Strip matching outer math delimiters & trailing non-decimal sentence period.
    s = _strip_outer_math_delimiters(s)
    s = _strip_trailing_sentence_period(s)
    s = _strip_outer_math_delimiters(s)
    if not s:
        return None, None

    # Reject multi-fragment internal math delimiters remaining after outer strip.
    if any(tok in s for tok in (r"\(", r"\)", r"\[", r"\]")):
        return None, None

    # Bucket 1: single_letter_mc ("[A-H]").
    m_single_mc = _SINGLE_LETTER_MC_RE.fullmatch(s)
    if m_single_mc:
        return "single_letter_mc", m_single_mc.group(1).upper()

    # Bucket 3: yes_no_bool ("yes"/"no"/"true"/"false").
    m_bool = _YES_NO_BOOL_RE.fullmatch(s)
    if m_bool:
        return "yes_no_bool", m_bool.group(1).lower()

    # Unwrap \mathrm / \text / \textit and convert Unicode math -> ASCII LaTeX.
    s_norm = _unwrap_latex_wrappers(s)
    s_norm = _convert_unicode_math_to_latex(s_norm)
    s_norm = _strip_trailing_sentence_period(s_norm)

    # Reject any remaining non-ASCII characters.
    if not s_norm or any(ord(ch) > 127 for ch in s_norm):
        return None, None

    # Bucket 4: plain_number (integer / decimal / comma-grouped / optional %).
    s_pct = s_norm.replace(r"\%", "%").strip()
    if _PLAIN_NUM_FULL_RE.fullmatch(s_pct):
        return "plain_number", s_pct

    # Bucket 5: num_plus_unit (single number or scientific number + standard physical/angle unit).
    m_num_unit = _NUM_PLUS_UNIT_RE.fullmatch(s_norm)
    if m_num_unit:
        num_part = m_num_unit.group(1).strip()
        raw_unit = m_num_unit.group(3).strip()
        canon_unit, disp_unit = _match_unit(raw_unit)
        if canon_unit is not None and disp_unit is not None:
            if disp_unit == r"^\circ":
                return "num_plus_unit", f"{num_part}^\\circ"
            return "num_plus_unit", f"{num_part} {disp_unit}"

    # Bucket 6: clean_math_expr.
    if len(s_norm) > MAX_CLEAN_MATH_LEN:
        return None, None
    if re.search(r"\)\s+\(", s_norm):
        return None, None
    if s_norm.count("=") > 1:
        return None, None
    if "," in s_norm and _RELATION_RE.search(s_norm):
        return None, None
    if _has_top_level_non_thousands_comma(s_norm):
        return None, None
    if _MIXED_CHOICE_PREFIX_RE.match(s_norm):
        return None, None
    if any(ch in s_norm for ch in ("$", '"', "'", "?", "#")):
        return None, None
    if _FISCAL_OR_YEAR_RANGE_RE.search(s_norm) or _ROMAN_HYPHEN_LABEL_RE.fullmatch(s_norm):
        return None, None
    if ":" in s_norm and "=" in s_norm:
        return None, None
    # Reject 2-uppercase-letter geometry segment identity proofs (e.g. "AB = CD", "AC - BC = BD - BC").
    if "=" in s_norm and _GEOM_SEGMENT_EQ_RE.match(s_norm):
        return None, None
    if "=" in s_norm and len(re.findall(r"\b[A-Z]{2}\b", s_norm)) >= 2:
        lhs, _, rhs = s_norm.partition("=")
        if re.search(r"\b[A-Z]{2}\b", lhs) and re.search(r"\b[A-Z]{2}\b", rhs):
            return None, None

    # Strict math/LaTeX whitelist on [A-Za-z]{3,} (prevents "Pinterest", "caterpillar", "Spinner", etc.).
    for word in re.findall(r"[A-Za-z]{3,}", s_norm):
        if word not in _MATH_WORDS_WHITELIST and word.lower() not in _MATH_WORDS_WHITELIST:
            return None, None

    # Reject standalone 2-letter English prose stopwords (ignoring LaTeX commands).
    for m_two in re.finditer(r"(?<![\\A-Za-z0-9])([A-Za-z]{2})(?![A-Za-z0-9])", s_norm):
        if m_two.group(1).lower() in _TWO_LETTER_PROSE_STOPWORDS:
            return None, None

    # Require real math signal (operator, LaTeX command, ratio/pair, or word-boundary math keyword).
    if not (_MATH_OP_OR_LATEX_RE.search(s_norm) or _REAL_MATH_WORD_RE.search(s_norm)):
        return None, None

    if s_norm.count("{") != s_norm.count("}"):
        return None, None

    return "clean_math_expr", s_norm


def normalize_mmr1_answer(text: str) -> str:
    """Symmetrically normalize predicted or ground-truth MMR1-RL answers before grading."""
    if text is None:
        return ""
    s = str(text).strip()
    if not s:
        return ""

    s = _strip_trailing_approx_gloss(s)
    s = _strip_outer_math_delimiters(s)
    s = _unwrap_latex_wrappers(s)
    s = _strip_trailing_sentence_period(s)
    s = _strip_outer_math_delimiters(s)

    m_prefix_mc = _PREFIX_MC_FULL_RE.fullmatch(s)
    if m_prefix_mc:
        return m_prefix_mc.group(1).upper()

    m_single_mc = _SINGLE_LETTER_MC_RE.fullmatch(s)
    if m_single_mc:
        return m_single_mc.group(1).upper()

    m_bool = _YES_NO_BOOL_RE.fullmatch(s)
    if m_bool:
        return m_bool.group(1).lower()

    s = _convert_unicode_math_to_latex(s)
    s = _strip_trailing_sentence_period(s)
    s = s.replace(r"\%", "%")
    return re.sub(r"\s+", " ", s).strip()


def split_trailing_unit(expr: str) -> tuple[str, str | None]:
    """Split a trailing standard physical/angle/compound unit from ``expr``.

    Returns ``(value_part, canonical_unit)`` or ``(expr.strip(), None)``.

    Safety invariant: NEVER strips trailing single-letter algebraic variables from
    expressions such as ``P = IU``, ``3a``, ``2m + 1``, ``338\\pi``, or
    ``\\frac{3c}{\\sqrt{13}a}``. Units are stripped ONLY when:
      1. Degree symbol (``^\\circ`` / ``^{\\circ}`` / ``°``) attached to a valid expression;
      2. Preceded by whitespace after a numeric/scientific/math value (and for
         single-letter units, the LHS must contain a digit and end with a digit,
         closing delimiter, ``%``, or ``\\pi``); OR
      3. Attached directly to a standalone numeric literal (e.g. ``0.3s``, ``10N``).
    """
    s = str(expr).strip()
    if not s:
        return "", None

    # 1. Angle degree marker (attached or spaced, e.g. 61^\circ, 61^{\circ}, 61°).
    m_deg = _DEGREE_TRAILING_RE.match(s)
    if m_deg:
        lhs = m_deg.group(1).strip()
        if lhs and not _TRAILING_OP_RE.search(lhs):
            return lhs, "deg"

    # 2. Trailing unit preceded by whitespace (e.g. "1\times 10^3 W", "2.5\times 10^3 kg/m^3", "1.8 mol").
    m_spaced = _SPACED_TRAILING_UNIT_RE.match(s)
    if m_spaced:
        lhs = m_spaced.group(1).strip()
        raw_unit = m_spaced.group(2).strip()
        canon_unit, _ = _match_unit(raw_unit)
        if canon_unit is not None and lhs and not _TRAILING_OP_RE.search(lhs):
            if raw_unit in _SINGLE_LETTER_UNIT_KEYS:
                if (
                    any(ch.isdigit() for ch in lhs)
                    and _SAFE_SINGLE_LETTER_UNIT_LHS_END_RE.search(lhs)
                ):
                    return lhs, canon_unit
            elif _SAFE_MULTI_UNIT_LHS_SIGNAL_RE.search(lhs):
                return lhs, canon_unit

    # 3. Trailing unit attached directly to a standalone numeric literal (e.g. "0.3s", "10N", "25kg").
    m_attached = _ATTACHED_NUM_UNIT_RE.fullmatch(s)
    if m_attached:
        lhs = m_attached.group(1).strip()
        raw_unit = m_attached.group(2).strip()
        canon_unit, _ = _match_unit(raw_unit)
        if canon_unit is not None:
            return lhs, canon_unit

    return s, None


def _is_concrete_rhs(rhs: str) -> bool:
    """Return True iff ``rhs`` is a concrete value (not a relation or purely symbolic variable)."""
    s = rhs.strip()
    if not s or _RELATION_RE.search(s):
        return False
    val_part, _ = split_trailing_unit(s)
    if not _CONCRETE_RHS_SIGNAL_RE.search(val_part):
        return False
    stripped = re.sub(r"\\[A-Za-z]+", " ", val_part)
    stripped = _KNOWN_MATH_CONST_OR_FUNC_RE.sub(" ", stripped)
    return not bool(re.search(r"[A-Za-z]", stripped))


def _compare_normalized_values(
    pred: str,
    gt: str,
    grade_answer: Any,
    *,
    allow_decimal_rel_tol: bool = True,
) -> bool:
    """Compare unit-stripped normalized expressions without ``=`` assignment handling."""
    if not pred or not gt:
        return False
    if pred == gt:
        return True
    if grade_answer(pred, gt):
        return True
    if _safe_numeric_equal(pred, gt):
        return True
    if allow_decimal_rel_tol and _decimal_approx_equal(pred, gt):
        return True
    return False


def _compare_with_units(
    pred: str,
    gt: str,
    grade_answer: Any,
    *,
    allow_decimal_rel_tol: bool = True,
) -> bool:
    """Compare normalized expressions with assignment-equivalence and unit-aware checks."""
    if not pred or not gt:
        return False

    pred_has_eq = "=" in pred
    gt_has_eq = "=" in gt
    if pred_has_eq or gt_has_eq:
        m_pred = _SINGLE_VAR_ASSIGN_RE.fullmatch(pred) if pred_has_eq else None
        m_gt = _SINGLE_VAR_ASSIGN_RE.fullmatch(gt) if gt_has_eq else None

        if pred_has_eq and gt_has_eq:
            if m_pred and m_gt:
                if m_pred.group(1) != m_gt.group(1):
                    return False
                return _compare_with_units(
                    m_pred.group(2).strip(),
                    m_gt.group(2).strip(),
                    grade_answer,
                    allow_decimal_rel_tol=allow_decimal_rel_tol,
                )
            return pred == gt or bool(grade_answer(pred, gt))

        # Single-sided "<var> = <rhs>" stripping is gated strictly to concrete RHS values
        # (never strips symbolic/relational identities like "G = F", "P = IU", or "a = b > c").
        if gt_has_eq:
            if m_gt and _is_concrete_rhs(m_gt.group(2)):
                return _compare_with_units(
                    pred,
                    m_gt.group(2).strip(),
                    grade_answer,
                    allow_decimal_rel_tol=allow_decimal_rel_tol,
                )
            return False
        if m_pred and _is_concrete_rhs(m_pred.group(2)):
            return _compare_with_units(
                m_pred.group(2).strip(),
                gt,
                grade_answer,
                allow_decimal_rel_tol=allow_decimal_rel_tol,
            )
        return False

    pred_val, pred_unit = split_trailing_unit(pred)
    gt_val, gt_unit = split_trailing_unit(gt)

    if pred_unit is not None and gt_unit is not None:
        if pred_unit != gt_unit:
            return False
        return _compare_normalized_values(
            pred_val, gt_val, grade_answer, allow_decimal_rel_tol=allow_decimal_rel_tol
        )

    if gt_unit is not None and pred_unit is None:
        if _compare_normalized_values(
            pred, gt_val, grade_answer, allow_decimal_rel_tol=allow_decimal_rel_tol
        ):
            return True
        return bool(grade_answer(pred, gt))

    return _compare_normalized_values(
        pred, gt, grade_answer, allow_decimal_rel_tol=allow_decimal_rel_tol
    )


def boxed_format_reward(solution_str: str) -> float:
    pattern = re.compile(r".*\\boxed\{.*\}.*", re.DOTALL)
    return 1.0 if re.fullmatch(pattern, str(solution_str)) else 0.0


def acc_reward(
    solution_str: str,
    ground_truth: Any,
    use_boxed: bool = True,
    *,
    question: str | None = None,
) -> float:
    extract_boxed_content, grade_answer = _load_mathruler_grader()
    raw_solution = str(solution_str)
    if use_boxed:
        if r"\boxed{" not in raw_solution:
            return 0.0
        raw_pred = extract_boxed_content(raw_solution)
        if raw_pred == "None" and r"\boxed{None}" not in raw_solution:
            return 0.0
    else:
        raw_pred = raw_solution

    pred = normalize_mmr1_answer(raw_pred)
    gt = normalize_mmr1_answer(str(ground_truth))
    allow_decimal_rel_tol = not question_specifies_precision(question)
    return (
        1.0
        if _compare_with_units(
            pred, gt, grade_answer, allow_decimal_rel_tol=allow_decimal_rel_tol
        )
        else 0.0
    )


def compute_boxed_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    use_boxed: bool = True,
    format_score: float = 0.1,
) -> dict[str, float]:
    """Score an MMR1-RL boxed response with deterministic rule grading."""
    del data_source
    raw_q = extra_info.get("question") if isinstance(extra_info, dict) else None
    question = str(raw_q) if raw_q is not None else None
    format_part = boxed_format_reward(solution_str)
    acc_part = acc_reward(solution_str, ground_truth, use_boxed=use_boxed, question=question)
    score = (1.0 - float(format_score)) * acc_part + float(format_score) * format_part
    return {
        "score": float(score),
        "acc": float(acc_part),
        "format": float(format_part),
    }
