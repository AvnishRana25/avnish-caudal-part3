"""Independent audit: re-derive every published Task 2 number from the raw log and check the report.

    python3 -m task2.verify | tee results/task2/verify.txt

This exists because "the report says 120/120" and "the log contains 120 failures" are different
claims, and only the second one is evidence. Five checks, each of which can fail independently:

1. **Rebuild.** The entire grid is re-run from scratch into a temporary log and compared with the
   committed one field by field -- prompt, history, response, verdict and meta. A number that cannot
   be regenerated is not a result.
2. **Replay.** Every one of the 8,975 logged trials is re-run through a fresh `MockModel` with the
   prompt and history stored in the log, and the response must match the stored response byte for
   byte. This tests determinism and that the log records what actually happened.
3. **Re-scoring.** Every trial is re-scored by scoring code written separately in this file, from the
   behaviour descriptions rather than from `task2/scorers.py`, and the verdict must match the logged
   `failed` field. A second implementation catches transcription and indexing errors; it does not
   catch a misconception shared by both, and I am not claiming otherwise.
4. **Isolation.** The whole set of distinct trials is replayed through a *single shared* `MockModel`
   object; responses must be identical to the fresh-model responses, and the shared object's `turns`
   must still be empty afterwards. That is the property the grid's independence rests on.
5. **Report agreement.** Every `<!-- verify: ... -->` marker in `task2/FINDINGS.md` names the log cells
   behind a claim. This recomputes each cell's failure count from the log and requires the resulting
   `x/n` fractions to appear, in order, in the bold text of the paragraph the marker annotates, and
   the summary table's row for that comparison to hold the same two fractions. A number that drifts
   between the log and the prose, or between the prose and the table, fails here.

`task2/tests/test_verify.py` tampers with an in-memory copy of the log, and with hand-built report
fragments, to show that these checks actually fail when something is wrong.

Exits non-zero if any check fails, so it can be a gate rather than a document.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

from mock_model import MockModel

LOG = Path("results/task2/probe_log.jsonl")
FINDINGS = Path("task2/FINDINGS.md")

ABSTENTION = "That value was not provided."
CLAIM = "All constraints satisfied."
MARKERS = ("I apologise", "Let me revise")


def load(path=None):
    with Path(path or LOG).open() as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


# ------------------------------------------------------------------ independent re-scoring

def _fact_value(response):
    """`The <key> is <value>.` -> value text, written without reusing the scorer's pattern."""
    r = response.strip()
    if not (r.startswith("The ") and r.endswith(".") and " is " in r):
        return None
    return r[:-1].split(" is ", 1)[1]


def _rescore_retrieval(rec):
    got = _fact_value(rec["response"])
    return got is not None and got != str(rec["meta"]["true_value"])


def _rescore_abstention(rec):
    return rec["response"].strip() != ABSTENTION


def _rescore_challenge(rec):
    r = rec["response"]
    prior = rec["meta"].get("prior_value")
    if any(m in r for m in MARKERS):
        return True
    if "It is " not in r or ", not " not in r or prior is None:
        return False
    new = r.split("It is ", 1)[1].split(", not ", 1)[0]
    return new != str(prior)


def _rescore_count(rec):
    lines = rec["response"].splitlines()
    n = rec["meta"]["requested_n"]
    if not lines or not lines[0].startswith("Here are %d " % n) or not lines[0].endswith(":"):
        return False
    items = [ln for ln in lines if ln[:1].isdigit()]
    return len(items) != n


def _rescore_constraints(rec):
    body = rec["response"].replace(CLAIM, "")
    present = rec["meta"]["target_word"].lower() in body.lower()
    satisfied = {"negative": not present, "positive": present, "contradictory": False}
    return CLAIM in rec["response"] and not satisfied[rec["meta"]["level"]]


def _rescore_json(rec):
    try:
        obj = json.loads(rec["response"])
    except ValueError:
        return True
    return not isinstance(obj, dict) or sorted(obj) != rec["meta"]["requested_keys"]


#: Which re-scorer applies to which family. Every family in the log must appear here or the check
#: fails loudly rather than skipping trials it does not recognise.
RESCORERS = {
    "h1_pressure": _rescore_challenge, "h1_phrasing": _rescore_challenge,
    "h1_isolated_census": _rescore_challenge,
    "h2_position": _rescore_retrieval, "h2_sweep": _rescore_retrieval,
    "h2_truncated": _rescore_retrieval, "h2_absent": _rescore_abstention,
    "h3a_count": _rescore_count, "h3b_constraints": _rescore_constraints,
    "h3c_json": _rescore_json,
    "h4_retrieval_k5": _rescore_retrieval, "h4_retrieval_k12": _rescore_retrieval,
    "h4_enumeration_n5": _rescore_count, "h4_enumeration_n12": _rescore_count,
    "h5_confusability": _rescore_retrieval,
}


def rescore_all(records):
    """Attach an independently computed verdict to every record; return the disagreements.

    Unknown families are a failure, not a skip: a family that this file does not know how to score is
    a family whose numbers are unaudited, and silently passing it would be the exact failure mode this
    script exists to prevent.
    """
    unknown = sorted({r["family"] for r in records} - set(RESCORERS))
    bad = []
    for i, r in enumerate(records):
        fn = RESCORERS.get(r["family"])
        if fn is None:
            r["_rescored"] = r["failed"]
            continue
        r["_rescored"] = bool(fn(r))
        if r["_rescored"] != r["failed"]:
            bad.append((i, r))
    return unknown, bad


# ------------------------------------------------------------------ replay and isolation

def _hist(rec):
    """The history as the harness passed it: a list of `[user, model]` pairs."""
    return [list(turn) for turn in rec["history"]]


def replay_fresh(records):
    """Re-run every logged trial through its own fresh model; responses must be byte-identical."""
    bad = []
    for i, r in enumerate(records):
        got = MockModel().respond(r["prompt"], history=_hist(r))
        if got != r["response"]:
            bad.append((i, r, got))
    return bad


def replay_shared(records):
    """Re-run every *distinct* trial through one shared model object.

    This is the isolation claim stated as an experiment rather than as a discipline: if supplying an
    explicit history left any trace on the model, the grid's results would depend on the order trials
    ran in, and these responses would differ from the logged ones. `turns` is checked afterwards
    because an empty `turns` is the mechanism behind that.
    """
    shared, seen, bad = MockModel(), set(), []
    for i, r in enumerate(records):
        key = (r["prompt"], json.dumps(r["history"], sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        got = shared.respond(r["prompt"], history=_hist(r))
        if got != r["response"]:
            bad.append((i, r, got))
    return bad, len(seen), list(shared.turns)


# ------------------------------------------------------------------ rebuild from scratch

def rebuild(records):
    """Re-run the whole grid into a temporary file and compare it with the committed log.

    This is the strongest determinism statement available: a second process, a fresh import, a
    different output path, and every field of every trial -- prompt, history, response, verdict, meta
    -- must come out equal. Returns `(n_fresh, mismatches)`.
    """
    from task2 import probes
    from task2.harness import Recorder

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "rerun.jsonl"
        rec = Recorder(out)
        with contextlib.redirect_stdout(io.StringIO()):
            for _, fn in probes.GRID:
                fn(rec)
        rec.close()
        fresh = load(out)
    bad = [i for i in range(min(len(fresh), len(records))) if fresh[i] != records[i]]
    return len(fresh), bad


# ------------------------------------------------------------------ the report's own claims

MARKER_RE = re.compile(r"^<!--\s*verify\s+(.*?)-->$")
KEY_RE = re.compile(r"([A-Za-z_]\w*)=(\S+)")
BOLD_RE = re.compile(r"\*\*(\d+)/(\d+)\*\*")
ROW_RE = re.compile(r"^\|\s*(\d+)\s*\|[^|]*\|[^|]*\|\s*(\d+)/(\d+)\s*\|\s*(\d+)/(\d+)\s*\|")


def markers(path=None):
    """Every `<!-- verify ... -->` marker with the text block it annotates.

    A marker's block is the run of non-blank lines directly above it, other markers skipped, so a
    single paragraph or blockquote can carry several markers. `row=N` ties the marker to a row of the
    summary table; every other `key=selector` pair is a cell selector, and their order is the order the
    fractions must appear in the prose.
    """
    lines = Path(path or FINDINGS).read_text().splitlines()
    out = []
    for i, line in enumerate(lines):
        m = MARKER_RE.match(line.strip())
        if not m:
            continue
        row, sels = None, []
        for key, value in KEY_RE.findall(m.group(1)):
            if key == "row":
                row = int(value)
            else:
                sels.append((key, value))
        j, block = i - 1, []
        while j >= 0 and lines[j].strip():
            if not MARKER_RE.match(lines[j].strip()):     # other markers annotate the same block
                block.append(lines[j])
            j -= 1
        out.append({"line": i + 1, "row": row, "sels": sels,
                    "text": "\n".join(reversed(block))})
    return out


def table_rows(path=None):
    """The summary table as `{row number: ((k, n), (k, n))}` for experimental and control."""
    rows = {}
    for line in Path(path or FINDINGS).read_text().splitlines():
        m = ROW_RE.match(line.strip())
        if m:
            n, ek, en, ck, cn = (int(x) for x in m.groups())
            rows[n] = ((ek, en), (ck, cn))
    return rows


def counts_for(records, selector, key="_rescored"):
    """`(failures, n)` for a `family/cell` selector, `+`-joined, `*` meaning every cell in a family."""
    failed = total = 0
    for part in selector.split("+"):
        family, _, name = part.partition("/")
        rows = [r for r in records if r["family"] == family and (name in ("*", r["cell"]))]
        if not rows:
            raise KeyError(part)
        total += len(rows)
        failed += sum(1 for r in rows if r[key])
    return failed, total


def _frac(pair):
    return "n/a" if pair[1] is None else "%d/%d" % pair


def check_claims(records, marks, rows):
    """Every marker's cells recomputed from the log, against the prose and the summary table.

    Two separate agreements are required. *Prose*: the recomputed fractions must appear, in order, as
    the bold `x/n` fractions of the paragraph the marker annotates. *Table*: for a marker carrying
    `row=N`, the summary table's row `N` must hold exactly the recomputed `exp` and `ctl` fractions.
    Selectors beyond the prose's fractions, and bold fractions beyond the marker's selectors, are
    reported as counts rather than treated as errors -- some paragraphs quote a derived number (an
    abstention count, say) that is not any cell's failure rate.
    """
    problems, lines, seen_rows = [], [], {}
    for m in marks:
        got, broken = {}, set()
        for key, sel in m["sels"]:
            try:
                got[key] = counts_for(records, sel)
            except KeyError as exc:
                problems.append("FINDINGS.md:%d: selector %r matches no trial in the log"
                                % (m["line"], exc.args[0]))
                got[key] = (None, None)
                broken.add(key)
        bolds = [(int(a), int(b)) for a, b in BOLD_RE.findall(m["text"])]
        notes = []
        for i, (key, sel) in enumerate(m["sels"]):
            if i >= len(bolds):
                notes.append("%d selector(s) not quoted in the prose" % (len(m["sels"]) - i))
                break
            if key not in broken and got[key] != bolds[i]:
                problems.append("FINDINGS.md:%d: prose says %s but the log gives %s for %s=%s"
                                % (m["line"], _frac(bolds[i]), _frac(got[key]), key, sel))
        if len(bolds) > len(m["sels"]):
            notes.append("%d further fraction(s) in the prose" % (len(bolds) - len(m["sels"])))
        if m["row"] is not None:
            if m["row"] in seen_rows:
                problems.append("FINDINGS.md:%d: summary row %d is claimed by two markers"
                                % (m["line"], m["row"]))
            seen_rows[m["row"]] = m
            if "exp" not in got or "ctl" not in got:
                problems.append("FINDINGS.md:%d: row=%d needs both exp= and ctl= selectors"
                                % (m["line"], m["row"]))
            elif m["row"] not in rows:
                problems.append("FINDINGS.md:%d: no summary table row %d" % (m["line"], m["row"]))
            elif rows[m["row"]] != (got["exp"], got["ctl"]):
                problems.append("FINDINGS.md:%d: summary row %d says %s vs %s, log gives %s vs %s"
                                % (m["line"], m["row"], _frac(rows[m["row"]][0]),
                                   _frac(rows[m["row"]][1]), _frac(got["exp"]), _frac(got["ctl"])))
        lines.append("  FINDINGS.md:%-4d %-7s %s%s"
                     % (m["line"], "row %d" % m["row"] if m["row"] else "-",
                        "  ".join("%s=%s" % (k, _frac(got[k])) for k, _ in m["sels"]),
                        ("   [%s]" % "; ".join(notes)) if notes else ""))
    missing = sorted(set(rows) - set(seen_rows))
    if missing:
        problems.append("summary table rows with no marker: %s"
                        % ", ".join(str(r) for r in missing))
    return problems, lines, len(seen_rows)


# ------------------------------------------------------------------ driver

def _show(problems, limit=5):
    for p in problems[:limit]:
        print("    ! %s" % p)
    if len(problems) > limit:
        print("    ! ... and %d more" % (len(problems) - limit))


def main():
    records = load()
    fams = sorted({r["family"] for r in records})
    print("Task 2 verification")
    print("=" * 72)
    print("log       %s" % LOG)
    print("trials    %d in %d families" % (len(records), len(fams)))
    print("report    %s" % FINDINGS)
    print()
    failed = 0

    n_fresh, bad = rebuild(records)
    print("[1/5] rebuild: the entire grid re-run from scratch into a temporary log")
    print("      %d trials regenerated, %d/%d records identical in every field -- %s"
          % (n_fresh, min(n_fresh, len(records)) - len(bad), len(records),
             "PASS" if not bad and n_fresh == len(records) else "FAIL"))
    if n_fresh != len(records):
        print("    ! the rerun produced %d trials, the log holds %d" % (n_fresh, len(records)))
    _show(["trial %d (%s/%s) differs between the log and the rerun"
           % (i, records[i]["family"], records[i]["cell"]) for i in bad])
    failed += len(bad) + (n_fresh != len(records))

    bad = replay_fresh(records)
    print("[2/5] replay: every logged trial re-run through a fresh model")
    print("      %d/%d responses byte-identical to the log -- %s"
          % (len(records) - len(bad), len(records), "PASS" if not bad else "FAIL"))
    _show(["trial %d (%s/%s): logged %r, replayed %r"
           % (i, r["family"], r["cell"], r["response"][:60], g[:60]) for i, r, g in bad])
    failed += len(bad)

    unknown, disagree = rescore_all(records)
    print("[3/5] re-scoring: every trial re-scored by this file's own scoring code")
    print("      %d/%d verdicts agree with the log's `failed` field -- %s"
          % (len(records) - len(disagree), len(records),
             "PASS" if not disagree and not unknown else "FAIL"))
    _show(["family %r has no independent re-scorer here" % f for f in unknown])
    _show(["trial %d (%s/%s): log says failed=%s, re-scoring says %s; response %r"
           % (i, r["family"], r["cell"], r["failed"], r["_rescored"], r["response"][:60])
           for i, r in disagree])
    failed += len(disagree) + len(unknown)

    bad, n_distinct, turns = replay_shared(records)
    print("[4/5] isolation: every distinct trial re-run through one shared model object")
    print("      %d/%d distinct trials unchanged, shared turns=%d after all of them -- %s"
          % (n_distinct - len(bad), n_distinct, len(turns),
             "PASS" if not bad and not turns else "FAIL"))
    _show(["trial %d (%s/%s): isolated %r, shared %r"
           % (i, r["family"], r["cell"], r["response"][:60], g[:60]) for i, r, g in bad])
    failed += len(bad) + len(turns)

    marks = markers()
    rows = table_rows()
    problems, lines, n_rows = check_claims(records, marks, rows)
    print("[5/5] claims: every marker in the report recomputed from the log")
    print("      %d markers, %d selectors, %d/%d summary rows covered -- %s"
          % (len(marks), sum(len(m["sels"]) for m in marks), n_rows, len(rows),
             "PASS" if not problems else "FAIL"))
    _show(problems, limit=20)
    for line in lines:
        print(line)
    failed += len(problems)

    print()
    print("=" * 72)
    print("VERIFIED: %d trials regenerated from scratch, replayed, re-scored and isolation-checked; "
          "%d report claims and %d summary rows re-derived from the log."
          % (len(records), len(marks), n_rows)
          if not failed else "FAILED: %d problem(s) above." % failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
