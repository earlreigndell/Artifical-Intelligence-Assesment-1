"""
Fast food: healthy or unhealthy?  Two rule-based AI systems using IF / ELIF / ELSE.

Research question: can rule-based AI systems classify whether fast food is
healthy or unhealthy using nutritional values?

SYSTEM A  "Points system": every nutrient earns points with IF/ELIF rules,
          the points are added up, and the total decides the answer.
SYSTEM B  "Red-flag system": an ordered IF/ELIF/ELSE list. The first rule that
          matches decides the answer (no adding up, no bonus points).
BASELINE  One rule only: IF calories >= 500 THEN unhealthy.

Nothing is trained or learned. The rules are written by hand, so there is no
train/test split. The thresholds were fixed BEFORE testing and not changed after.

HOW WE CHECK THE ANSWERS: the data has no health label, so the systems are
compared with a REFERENCE LABEL made from the NHS/EU reference intakes (RI):
unhealthy = one serving gives 30% or more of the RI for at least 2 of
5 nutrients (energy, fat, saturated fat, sugars, salt). This is a proxy for
"truth", not proof of health. State this limitation in your paper.

AI DISCLOSURE: This script was drafted with help from Claude (Anthropic, 2026)
and then reviewed by the student.

RUN (CSV in the same folder as this file):   python fast_food_rules_simple.py
Look at one item:                            python fast_food_rules_simple.py
Needs:  pip install pandas
"""
import re
import sys
from pathlib import Path

import pandas as pd


# =====================================================================
# 1. LOAD THE DATA
# =====================================================================
def to_number(text):
    """'5.5 g' -> 5.5, '<1' -> 0, blank -> missing."""
    text = str(text).strip()
    match = re.match(r"^<?\s*(-?\d+(\.\d+)?)", text)
    if not match:
        return float("nan")
    if text.startswith("<"):
        return 0.0
    return float(match.group(1))


def load_items(path):
    df = pd.read_csv(path)
    # the headers have line breaks, e.g. "Total Fat\n(g)"
    df.columns = [re.sub(r"\s+", " ", c).strip().lower() for c in df.columns]
    df = df.rename(columns={"total fat (g)": "total_fat", "saturated fat (g)": "saturated_fat",
                            "trans fat (g)": "trans_fat", "cholesterol (mg)": "cholesterol",
                            "sodium (mg)": "sodium", "fiber (g)": "fiber",
                            "sugars (g)": "sugars", "protein (g)": "protein"})
    numbers = ["calories", "total_fat", "saturated_fat", "trans_fat",
               "cholesterol", "sodium", "fiber", "sugars", "protein"]
    for column in numbers:
        df[column] = df[column].apply(to_number)
    df["company"] = df["company"].str.strip()
    df["item"] = df["item"].str.strip()
    df = df[["company", "item"] + numbers].drop_duplicates()
    # items with no calories/fat/sugar/sodium data cannot be judged, so they are removed
    df = df.dropna(subset=["calories", "total_fat", "saturated_fat", "sodium", "sugars"])
    df = df.fillna(0)    # missing fibre / trans fat / cholesterol / protein = 0
    return df.to_dict("records")     # a list with one dictionary per item


# =====================================================================
# 2. REFERENCE LABEL (only used to check the systems)
# =====================================================================
def reference_label(item):
    """Unhealthy if >= 30% of the reference intake for at least 2 nutrients."""
    flags = 0

    if item["calories"] >= 600:        # 30% of 2000 kcal
        flags += 1
    if item["total_fat"] >= 21:        # 30% of 70 g
        flags += 1
    if item["saturated_fat"] >= 6:     # 30% of 20 g
        flags += 1
    if item["sugars"] >= 27:           # 30% of 90 g
        flags += 1
    if item["sodium"] >= 720:          # 30% of 2400 mg (6 g salt)
        flags += 1

    if flags >= 2:
        return "unhealthy"
    else:
        return "healthy"


# =====================================================================
# 3. SYSTEM A - POINTS SYSTEM
# =====================================================================
# Daily limits: calories 2000, fat 70 g, saturated fat 20 g, trans fat 2 g,
# cholesterol 300 mg, sodium 2000 mg, sugars 50 g (WHO / NHS / FDA guidance).
# One item should not use more than about a third of a day's limit:
#     33% or more of the limit = HIGH (+2 points)
#     20% or more of the limit = MEDIUM (+1 point)
def system_a(item):
    points = 0
    reasons = []

    if item["calories"] >= 660:
        points += 2
        reasons.append("calories HIGH (+2)")
    elif item["calories"] >= 400:
        points += 1
        reasons.append("calories MEDIUM (+1)")

    if item["total_fat"] >= 23.1:
        points += 2
        reasons.append("total fat HIGH (+2)")
    elif item["total_fat"] >= 14:
        points += 1
        reasons.append("total fat MEDIUM (+1)")

    if item["saturated_fat"] >= 6.6:
        points += 2
        reasons.append("saturated fat HIGH (+2)")
    elif item["saturated_fat"] >= 4:
        points += 1
        reasons.append("saturated fat MEDIUM (+1)")

    if item["trans_fat"] >= 0.66:
        points += 2
        reasons.append("trans fat HIGH (+2)")
    elif item["trans_fat"] >= 0.4:
        points += 1
        reasons.append("trans fat MEDIUM (+1)")

    if item["cholesterol"] >= 99:
        points += 2
        reasons.append("cholesterol HIGH (+2)")
    elif item["cholesterol"] >= 60:
        points += 1
        reasons.append("cholesterol MEDIUM (+1)")

    if item["sodium"] >= 660:
        points += 2
        reasons.append("sodium HIGH (+2)")
    elif item["sodium"] >= 400:
        points += 1
        reasons.append("sodium MEDIUM (+1)")

    if item["sugars"] >= 16.5:
        points += 2
        reasons.append("sugars HIGH (+2)")
    elif item["sugars"] >= 10:
        points += 1
        reasons.append("sugars MEDIUM (+1)")

    # good nutrients take points away (20% of the daily value: fibre 28 g, protein 50 g)
    if item["fiber"] >= 5.6:
        points -= 1
        reasons.append("fibre is good (-1)")
    if item["protein"] >= 10:
        points -= 1
        reasons.append("protein is good (-1)")

    # final rule: 3 points or more = unhealthy
    if points >= 3:
        answer = "unhealthy"
    else:
        answer = "healthy"
    return answer, points, reasons


# =====================================================================
# 4. SYSTEM B - RED-FLAG SYSTEM (first matching rule wins)
# =====================================================================
LIMITS = {"calories": 2000, "total_fat": 70, "saturated_fat": 20, "trans_fat": 2,
          "cholesterol": 300, "sodium": 2000, "sugars": 50}      # same daily limits as A


def system_b(item):
    red = 0      # nutrients at 50% or more of the daily limit
    amber = 0    # nutrients at 33% to 49% of the daily limit
    for nutrient in LIMITS:
        share = item[nutrient] / LIMITS[nutrient]
        if share >= 0.50:
            red += 1
        elif share >= 0.33:
            amber += 1

    if red >= 1:                                               # RULE 1
        return "unhealthy", "RULE 1: a nutrient is 50% or more of its daily limit"
    elif amber >= 2:                                           # RULE 2
        return "unhealthy", "RULE 2: two or more nutrients are 33% or more of their limit"
    else:                                                      # RULE 3
        return "healthy", "RULE 3: no rule above matched"


# =====================================================================
# 5. BASELINE (the simplest possible rule)
# =====================================================================
def baseline(item):
    if item["calories"] >= 500:
        return "unhealthy"
    else:
        return "healthy"


# =====================================================================
# 6. METRICS (counted by hand; "unhealthy" is the positive class)
# =====================================================================
def scores(actual, predicted):
    tp = fp = tn = fn = 0
    for a, p in zip(actual, predicted):
        if p == "unhealthy" and a == "unhealthy":
            tp += 1       # correctly said unhealthy
        elif p == "unhealthy" and a == "healthy":
            fp += 1       # false alarm
        elif p == "healthy" and a == "healthy":
            tn += 1       # correctly said healthy
        else:
            fn += 1       # missed an unhealthy item

    accuracy = (tp + tn) / len(actual)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "balanced": (recall + specificity) / 2,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def show_mistakes(items, actual, predicted, name):
    false_alarms = [i for i, a, p in zip(items, actual, predicted) if p == "unhealthy" and a == "healthy"]
    misses = [i for i, a, p in zip(items, actual, predicted) if p == "healthy" and a == "unhealthy"]
    for title, group in [("false alarms (system: unhealthy, reference: healthy)", false_alarms),
                         ("misses (system: healthy, reference: unhealthy)", misses)]:
        print(f"\n  {name}: {len(group)} {title}")
        for i in group[:3]:
            print(f"    {i['company']} - {i['item']}: {i['calories']:g} kcal, fat {i['total_fat']:g} g, "
                  f"sat fat {i['saturated_fat']:g} g, sugars {i['sugars']:g} g, sodium {i['sodium']:g} mg")


# =====================================================================
# 7. RUN EVERYTHING
# =====================================================================
def find_csv():
    folders = [Path(__file__).resolve().parent, Path.cwd(), Path.home() / "Downloads"]
    for name in ("fastfoodnutritionmenuv3", "fastfoodnutritionmenuv2"):
        for folder in folders:
            for path in sorted(folder.glob("*.csv")):
                if name in path.name.lower().replace("_", "").replace("-", ""):
                    return path
    sys.exit("Could not find FastFoodNutritionMenuV3.csv. Put it in the same folder as this script.")


def main():
    path = find_csv()
    items = load_items(path)
    print(f"Using {path.name}: {len(items)} items")

    actual = [reference_label(i) for i in items]
    pred_a = [system_a(i)[0] for i in items]
    pred_b = [system_b(i)[0] for i in items]
    pred_base = [baseline(i) for i in items]

    n_bad = actual.count("unhealthy")
    print(f"Reference label: {n_bad} unhealthy ({n_bad / len(items):.1%}), "
          f"{len(items) - n_bad} healthy")
    print(f"(Guessing 'healthy' for everything would be {1 - n_bad / len(items):.1%} accurate.)")

    # ---- Results table ----
    print("\nRESULTS (compared with the reference label)")
    print(f"{'System':<28}{'Accuracy':>9}{'Precision':>10}{'Recall':>8}{'F1':>7}{'Balanced':>10}")
    results = {}
    for name, predicted in [("Baseline (calories >= 500)", pred_base),
                            ("A: points system", pred_a),
                            ("B: red-flag system", pred_b)]:
        s = scores(actual, predicted)
        results[name] = s
        print(f"{name:<28}{s['accuracy']:>9.3f}{s['precision']:>10.3f}{s['recall']:>8.3f}"
              f"{s['f1']:>7.3f}{s['balanced']:>10.3f}")

    print("\nCONFUSION COUNTS (TP = correctly unhealthy, FP = false alarm, "
          "TN = correctly healthy, FN = missed)")
    for name, s in results.items():
        print(f"  {name:<28} TP {s['tp']:>4}  FP {s['fp']:>4}  TN {s['tn']:>4}  FN {s['fn']:>4}")

    # ---- What if System A's cut-off changes? ----
    print("\nSENSITIVITY: System A with a different cut-off (points needed to be unhealthy)")
    points_list = [system_a(i)[1] for i in items]
    for cutoff in (2, 3, 4, 5):
        predicted = []
        for p in points_list:
            if p >= cutoff:
                predicted.append("unhealthy")
            else:
                predicted.append("healthy")
        s = scores(actual, predicted)
        print(f"  cut-off {cutoff}: precision {s['precision']:.3f}  recall {s['recall']:.3f}  F1 {s['f1']:.3f}")

    # ---- Where do the systems go wrong? ----
    print("\nMISTAKES (first 3 of each kind)")
    show_mistakes(items, actual, pred_a, "System A")
    show_mistakes(items, actual, pred_b, "System B")
    disagree = sum(1 for a, b in zip(pred_a, pred_b) if a != b)
    print(f"\n  System A and System B disagree on {disagree} items ({disagree / len(items):.1%}).")

    # ---- Look at one item in detail ----
    if len(sys.argv) > 1:
        search = sys.argv[1].lower()
        print(f"\nITEMS CONTAINING '{sys.argv[1]}'")
        shown = 0
        for i in items:
            if search in i["item"].lower() and shown < 3:
                shown += 1
                answer_a, points, reasons = system_a(i)
                answer_b, why_b = system_b(i)
                print(f"\n  {i['company']} - {i['item']}")
                print(f"  values: {i['calories']:g} kcal, fat {i['total_fat']:g} g, sat fat {i['saturated_fat']:g} g, "
                      f"trans fat {i['trans_fat']:g} g, cholesterol {i['cholesterol']:g} mg, "
                      f"sodium {i['sodium']:g} mg, sugars {i['sugars']:g} g, fibre {i['fiber']:g} g, "
                      f"protein {i['protein']:g} g")
                print(f"  System A: {points} points ({'; '.join(reasons) or 'nothing of concern'}) -> {answer_a}")
                print(f"  System B: {why_b} -> {answer_b}")
                print(f"  Reference: {reference_label(i)}")

    # ---- Save every decision to a file ----
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(items)
    table["reference"], table["system_a"], table["system_b"] = actual, pred_a, pred_b
    table["a_points"] = points_list
    table.to_csv(out / "simple_predictions.csv", index=False)
    print(f"\nEvery item and decision saved to {out / 'simple_predictions.csv'}")


if __name__ == "__main__":
    main()
