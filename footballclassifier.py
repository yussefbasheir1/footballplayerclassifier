# ============================================================
# Football Player Performance Classifier
# Fully ML-Driven — the model makes ALL decisions
# Concepts: Feature Engineering, Logistic Regression,
#           Binary Classification, Model Evaluation,
#           predict_proba for confidence scores
# ============================================================

import pandas as pd                                    # data manipulation library
from sklearn.model_selection import train_test_split   # split data into train/test
from sklearn.linear_model import LogisticRegression    # our classification model
from sklearn.metrics import accuracy_score, classification_report  # evaluation tools

# ── Load Dataset ──────────────────────────────────────────────────────────────
df = pd.read_csv("Data.csv")                          # load CSV file into DataFrame

# ── Feature Engineering ───────────────────────────────────────────────────────
# Create new columns derived from raw stats
# These normalize performance to per-90-minute basis — standard in football analytics

df["xG_per90"] = df["xG"] / (df["Mins"] / 90)
# xG per 90 = total xG divided by number of 90-min games played
# allows fair comparison between players with different minutes

df["Goals_per90"] = df["Goals"] / (df["Mins"] / 90)
# Goals per 90 = total goals divided by number of 90-min games played
# industry standard metric used by every professional scouting platform

df["Efficiency"] = df["Goals"] / df["xG"]
# Efficiency = actual goals divided by expected goals
# > 1.0 = scores more than statistically expected (clinical finisher)
# < 1.0 = scores less than expected (wasteful finisher)

# ── Target Variable Definition ────────────────────────────────────────────────
# Define what "Overperformer" means using domain knowledge
# This creates the labels the model will learn from
# A player must satisfy ALL 3 conditions to be labeled 1 (Overperformer)

df["Overperformer"] = (
    (df["Goals_per90"] > 0.4) &    # scores at least 0.4 goals per 90
    (df["Efficiency"] > 1.0) &     # scores more than xG predicts
    (df["xG_per90"] > 0.3)         # generates at least 0.3 xG per 90
).astype(int)                      # convert True/False to 1/0

# ── Features & Target ─────────────────────────────────────────────────────────
X = df[["Mins", "Shots", "OnTarget", "xG", "Matches_Played", "Goals"]]
# X = input features — the raw stats the model learns from
# these are deliberately raw stats, not the engineered ones
# the model will discover its own patterns from these

y = df["Overperformer"]
# y = target label — what we want the model to predict
# 1 = Overperformer, 0 = Underperformer

# ── Train/Test Split ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% held out for testing, 80% used for training
    random_state=42      # fixed seed — same split every run for reproducibility
)
# why split? model trains on one set, evaluated on data it has never seen
# this tests real learning vs memorization

# ── Train Model ───────────────────────────────────────────────────────────────
model = LogisticRegression(
    max_iter=1000,           # max iterations for the optimizer to converge
    class_weight="balanced"  # compensates for imbalanced classes
                             # prevents model from always predicting the majority class
)
model.fit(X_train, y_train)  # training — model learns relationship between X and y

# ── Evaluate Model ────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)   # run model on unseen test data

print("=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print("Accuracy:", accuracy_score(y_test, y_pred))
# accuracy = correct predictions / total predictions

print(classification_report(y_test, y_pred))
# precision = of all predicted overperformers how many actually were?
# recall    = of all actual overperformers how many did we catch?
# f1-score  = balance between precision and recall
# support   = number of samples of each class in test set

# ── Fully ML-Driven Scouting Function ─────────────────────────────────────────
def scout_player():
    """
    Takes raw player stats as input.
    The TRAINED MODEL makes ALL classification decisions.
    No manual rules — pure ML verdict with confidence score.
    """

    print("\n" + "=" * 50)
    print("PLAYER SCOUTING TOOL")
    print("=" * 50)

    # ── Collect raw stats from user ───────────────────────────────────────────
    mins      = int(input("Enter minutes played: "))          # total minutes on pitch
    shots     = int(input("Enter total shots: "))             # total shot attempts
    on_target = int(input("Enter shots on target: "))         # shots that forced saves
    xg        = float(input("Enter expected goals (xG): "))   # statistical goal expectation
    matches   = int(input("Enter matches played: "))          # number of appearances
    goals     = int(input("Enter goals scored: "))            # actual goals scored

    # ── Calculate display metrics ─────────────────────────────────────────────
    # these are for display only — the MODEL does not use these to decide
    # the model uses the raw stats above

    xg_per90    = xg / (mins / 90)               # normalize xG to per-90 basis
    goals_per90 = goals / (mins / 90)            # normalize goals to per-90 basis
    efficiency  = goals / xg if xg > 0 else 0   # avoid division by zero if xG = 0

    print("\n--- Player Metrics ---")
    print(f"xG per 90:              {xg_per90:.2f}")    # :.2f = 2 decimal places
    print(f"Goals per 90:           {goals_per90:.2f}")
    print(f"Efficiency (G/xG):      {efficiency:.2f}")

    # ── Prepare input for the model ───────────────────────────────────────────
    player_data = pd.DataFrame(
        [[mins, shots, on_target, xg, matches, goals]],  # user input as a single row
        columns=["Mins", "Shots", "OnTarget",             # must match training columns exactly
                 "xG", "Matches_Played", "Goals"]
    )
    # DataFrame wrapper needed because model.predict() expects a DataFrame
    # not a plain list

    # ── Model makes the decision ──────────────────────────────────────────────
    prediction = model.predict(player_data)[0]
    # model.predict() returns array — [0] gets the single value
    # returns 1 (Overperformer) or 0 (Underperformer)

    probability = model.predict_proba(player_data)[0]
    # predict_proba returns confidence scores for each class
    # probability[0] = confidence the player is Underperformer
    # probability[1] = confidence the player is Overperformer
    # example: [0.15, 0.85] means 85% confident it's an Overperformer

    # ── Display model verdict ─────────────────────────────────────────────────
    print("\n--- Model Verdict ---")
    if prediction == 1:                                          # model says Overperformer
        print(f"   Overperformer")
        print(f"   Confidence: {probability[1] * 100:.1f}%")   # show how sure the model is
        print(f"   This player scores above their statistical expectation.")
    else:                                                        # model says Underperformer
        print(f"   Underperformer")
        print(f"   Confidence: {probability[0] * 100:.1f}%")   # show how sure the model is
        print(f"   This player scores below their statistical expectation.")

    # ── Confidence interpretation ─────────────────────────────────────────────
    confidence = max(probability) * 100                         # highest confidence value
    if confidence >= 80:                                         # strong verdict
        print(f"   Certainty: HIGH ({confidence:.1f}%)")
    elif confidence >= 60:                                       # moderate verdict
        print(f"   Certainty: MODERATE ({confidence:.1f}%)")
    else:                                                        # borderline case
        print(f"   Certainty: LOW ({confidence:.1f}%) — borderline player")

# ── Run ───────────────────────────────────────────────────────────────────────
scout_player()   # start the interactive scouting session
