# Hybrid Movie Recommendation Engine (FP-Growth + Content-Based Filtering)

A modular hybrid movie recommendation system combining **FP-Growth association rule mining** (`mlxtend`) over user rating baskets with a content-based filtering (CBF) component built from movie metadata. The project preserves strict data quality auditing, behavioral anomaly filtering, leak-free FP-Growth evaluation, historical rule persistence, and master-catalog coverage for cold-start recommendations.

## 1. Define the Problem and Goals

- **Objective:** Build a mathematically sound, bias-controlled hybrid recommendation system using FP-Growth and content-based filtering while keeping production datasets clean and preserving full auditability.
- **Core Challenges Addressed:**
  - Filtering out cold-start items and sparse/low-activity interactions that distort rule mining.
  - Separating genuine high-engagement users ("power users" and batch survey sign-ups) from automated bots or low-variance review-bombing accounts.
  - Standardizing messy user-submitted geographic fields (`Zip-code`) without losing valid user rating interactions.
  - Balancing recommendation precision, recall, hit rate, catalog diversity, and user coverage across support and confidence thresholds.

## 2. Collect and Prepare Data

### Initial Baseline & Modular File Architecture
- **Historical Initial Dataset Baseline:** `1,000,158` ratings, `3,884` movies, and `6,039` users. The movie count is superseded by the source-verified current count of `3,883` records, documented below.
- **Production & Supporting Artifacts:**
  - `cleaned_movies.csv`: Restored master movie catalog (`MovieID`, `Title`, `Year`, `Genres`, and one-hot encoded genre columns), including both long-tail and zero-interaction titles. It is not pruned for FP-Growth training.
  - `cleaned_ratings.csv`: Bot-purged master ratings (full 1-to-5 scale); activity filtering is performed only in a private model view.
  - `cleaned_users.csv`: All 6,039 non-bot user profiles, including users outside the FP-Growth activity view. Newly restored profiles without prior ZIP enrichment use `Unknown` for City/State.
  - `src/`: Shared I/O, iterative filtering, FP-Growth training, and content-based feature helpers. `src/content_based.py` provides genre OHE, metadata TF-IDF, cosine item similarity, and preserves item ID alignment.
  - `user_audit_metadata.csv`: Separate audit table linked by `UserID` storing velocity/variance diagnostics (`ratings_per_minute`, `total_ratings`, `std_rating`) and audit flags (`Dropped_Spam_Bot`, `Flagged_Batch_Survey`, `Statistical_Activity_Outlier`, `Standard_User`) to avoid polluting production schemas.
  - `07_association_rule_mining.ipynb`: Notebook executing frequent itemset mining, rule generation, artifact export, and title decoding.
  - `08_evaluation_and_testing` (notebook/workflow): Leak-free evaluation and grid search (`min_support` × `min_confidence`) over `train_likes` and `test_likes`.
  - `trained_association_rules.csv`: Persisted association rule set generated from the final full-dataset training run.

### Movie Catalog Cleaning & Feature Engineering
- **Master Catalog:** `cleaned_movies.csv` retains all `3,883` rows from `movies.dat`, including `178` zero-interaction titles and the `662` long-tail titles previously excluded from the FP-Growth basket. The historical figure of `3,884` movies differs from the `3,883` rows in the available `.dat` source. The historical zero-interaction calculation (`3,705` interacted movies) remains valid. CBF can represent zero-interaction items through metadata; FP-Growth naturally omits items without eligible positive baskets.
- **Duplicate Title Preservation:** Flagged `80` duplicate movie title occurrences; cross-referencing `Year` and `MovieID` confirmed these were distinct releases, remakes, or adaptations (for example, the `1961` vs. `1996` editions of *101 Dalmatians*). All `80` were retained under their unique `MovieID` keys.
- **Multi-Genre One-Hot Encoding:** Converted pipe-separated multi-genre strings into one-hot encoded (OHE) columns in `cleaned_movies.csv`. While association rule mining treats items as discrete behavioral units, OHE features remain available for EDA and content-based filtering.

### User Geographic Normalization (`Zip-code`)
- **Anomalies Identified:** Unvalidated entries including fake/dummy codes (e.g., `12345`, `34567`, `98765`), non-standard lengths/formats (e.g., `2020010`, `5849574`), and unassigned/non-US codes (e.g., `21559`, `45904`).
- **Resolution Pipeline:**
  - Extracted/trimmed 5-digit prefixes (`Zip_Code.str[:5]`) and mapped valid US zip codes to `City`, `State`, and broader US `Region` (by first digit) without dropping user rating histories.
  - The historical ZIP-enrichment run imputed `City`, `State`, and `Region` as `'Unknown'` for `90` users with invalid, dummy, or unmapped codes. The current 6,039-user master has `108` profiles with `Unknown` City/State because `18` restored profiles had no saved location enrichment; those profiles remain in the master user table.

### User Behavioral Outliers & Velocity Auditing
- **Activity Volume Distribution:** Mean rating count was `165.60` vs. a median of `96.00` (right-skewed). Using the IQR upper fence ($\text{Q3} + 1.5 \times \text{IQR} = 208 + 1.5 \times 164 = 454.00$), `475` users (`7.86%`) exceeded `454` ratings, including `40` extreme power users above `1,000` ratings (peaking with `User 4169` at `2,314` ratings).
- **Power Users Retained:** The `40` extreme outliers had low rating velocity (average `< 0.01` ratings/min) and normal rating spread ($\sigma \approx 0.61 - 1.17$), indicating genuine high-engagement users rather than bots.
- **Velocity Audit (`> 10 ratings/min`):** Flagged `9` high-velocity accounts:
  - **Purged (`User 4486`):** Recorded `51` ratings in under 3 minutes (`17.28` ratings/min) with near-constant 1-star ratings ($\mu = 1.058$, $\sigma = 0.310$). Flagged as automated review-bombing/bot behavior; all `51` ratings and the user record were removed from `cleaned_ratings.csv` and `cleaned_users.csv`. User 4486 was also removed from `user_audit_metadata.csv` by design, so no audit row or `Dropped_Spam_Bot` flag remains for this user.
  - **Retained (`8` users):** Exhibited healthy rating variance ($\sigma \approx 0.91 - 1.60$) and preference means ($\mu \approx 2.08 - 3.63$), consistent with batch onboarding/survey submissions rather than noise.

### Iterative Quality Filtering & Binarization
- **Historical Iterative Convergence Result (superseded as master data):** The former 20/20 user/movie convergence filtering purged `5,040` ratings, pruned `662` long-tail movies, and removed `18` users. These figures and the resulting training scale remain reproducible; the filtering now runs inside the FP-Growth pipeline and never rewrites the master CSVs.
- **Current Master Dataset Scale:** `1,000,158` ratings, `6,039` users, and `3,883` catalog movies after the 51 ratings and profile for User 4486 are excluded. Those ratings cover `3,705` distinct movies; `178` catalog items have no interactions.
- **FP-Growth Training View:** Default 20/20 convergence produces `995,118` ratings across `6,021` users and `3,043` movies, matching the prior mined basket. Ratings `>= 4` become positive boolean basket entries; other ratings are absent/false.
- **CBF cold-start handling:** Metadata features can be built for all catalog entries, including the 178 without ratings. Such items have no collaborative interaction history; content similarity can still be computed when genre/title metadata is available. No CBF evaluation results are claimed.

## 3. FP-Growth Component: Model & Hyperparameter Rationale

Shared implementations are in `src/`; notebooks are orchestration and analysis entry points. `src.filtering.converge_min_activity` creates a copy for model-specific activity thresholds, while `src.fpgrowth.train_rules` builds boolean baskets and applies configured support, confidence, length, and lift settings. The rule export refuses to overwrite an existing artifact unless explicitly enabled. Fixed input data and explicit evaluation seed (`42`) support reproducibility.

### Algorithm & Initial Baseline Configuration
- **Algorithm:** `mlxtend.frequent_patterns.fpgrowth` (`use_colnames=True`) followed by `association_rules(..., metric="confidence", min_threshold=0.60)`, sorted by `lift` descending.
- **Why FP-Growth:** Builds a compact frequent-pattern tree instead of generating candidate itemsets iteratively, scaling efficiently across `6,021 x 3,043` user baskets.
- **Initial Baseline (`min_support = 0.05`, `min_threshold = 0.60`):** Selected as a conservative starting point requiring itemsets to appear in at least `5%` of baskets (~`301` of `6,021` users) with `>= 60%` conditional confidence before running split-based hyperparameter tuning.

### Core Evaluation Metrics
- **Support:** Proportion of baskets containing both `antecedents` and `consequents`.
- **Confidence:** Conditional probability that a user likes `consequents` given they like `antecedents`.
- **Lift:** Ratio of observed co-occurrence to expected co-occurrence under independence (`> 1.0` indicates positive association; `lift` can also be used as a filter to avoid generic blockbuster bias).
- **User Coverage:** Share of evaluated users receiving at least one rule-based recommendation from `train_likes`.
- **Precision@K, Recall@K, Hit Rate@K, & Unique Movies:** Ranking relevance, hit likelihood, and catalog diversity across Top-5 and Top-10 recommendations against `test_likes`.

### Initial Baseline Run (`min_support = 0.05`, `min_threshold = 0.60`)
- **Frequent Itemsets Discovered:** `236,541`
- **Association Rules Generated:** `1,337,122`

Top rules (sorted by `lift`):

| Rule Index | Antecedents | Consequents | Support | Confidence | Lift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1055505` | `frozenset({1223})` | `frozenset({745, 1148})` | `0.050158` | `0.733010` | `8.569809` |
| `1055504` | `frozenset({1148, 1223})` | `frozenset({745})` | `0.050158` | `0.836565` | `8.230324` |
| `1055502` | `frozenset({1223})` | `frozenset({745})` | `0.053812` | `0.786408` | `7.736865` |
| `739676` | `frozenset({2951})` | `frozenset({1201})` | `0.054642` | `0.818408` | `7.534609` |
| `1190847` | `frozenset({1200, 1196, 260, 1221})` | `frozenset({1210, 858, 1214})` | `0.050822` | `0.644211` | `7.290962` |

*(Note: `mlxtend` stores itemsets as `frozenset` objects—immutable, hashable sets—so rules can be cleanly indexed, compared, and serialized.)*

## 4. FP-Growth Component Evaluation

Association rule hyperparameters (`min_support` and `min_confidence`) were evaluated using FP-Growth on a leak-free train/test split (`train_likes` / `test_likes` across `6,016` evaluated users). Basket matrices were constructed with boolean indicators (`pd.crosstab(...) > 0`) to prevent warnings, and rule lookups were indexed by antecedent items for fast evaluation.

### 1. Support Comparison (`min_confidence = 0.60`)

Evaluated across `5%`, `3%`, and `2%` support on `6,016` users:

| Metric | 5% Support | 3% Support | 2% Support |
| :--- | :---: | :---: | :---: |
| **Frequent Itemsets** | 5,618 | 47,848 | 292,689 |
| **Association Rules** | 1,349 | 24,830 | 242,017 |
| **Mining Runtime** | 32.69s | 92.02s | 306.68s |
| **Indexed Antecedent Items** | 118 | 320 | 543 |
| **User Rule Coverage** | 91.77% (5,521) | 97.86% (5,887) | 99.35% (5,977) |
| **Unique Movies (Top-10)** | 29 | 51 | 93 |
| **Precision@5** | 0.1868 | **0.1871** | 0.1727 |
| **Recall@5** | 0.0565 | **0.0634** | 0.0595 |
| **Hit Rate@5** | 0.5251 | **0.5580** | 0.5412 |
| **Precision@10** | 0.1126 | **0.1619** | 0.1571 |
| **Recall@10** | 0.0643 | 0.1001 | **0.1024** |
| **Hit Rate@10** | 0.5472 | 0.6676 | **0.6905** |

- **5% support** runs fast (`32.69s`) with high early precision, but leaves more users uncovered (`91.77%`) and recommends only `29` unique movies across Top-10.
- **3% support** provides the strongest overall balance: `97.86%` user coverage, `51` unique Top-10 movies, best precision at Top-5 and Top-10, and `0.6676` Top-10 hit rate in `92.02s`.
- **2% support** maximizes coverage (`99.35%`), catalog variety (`93` unique movies), `Recall@10` (`0.1024`), and `Hit Rate@10` (`0.6905`), but expands the rule set to `242,017` rules (`306.68s` mining time) and lowers precision (`0.1727` at Top-5, `0.1571` at Top-10).

### 2. Confidence Sweep at `3%` Support (`47,848` Itemsets)

Holding `min_support = 0.03` fixed across `6,016` users:

| Metric | Confidence = 0.55 | Confidence = 0.60 | Confidence = 0.65 |
| :--- | :---: | :---: | :---: |
| **Association Rules** | 42,220 | 24,830 | 12,151 |
| **Indexed Antecedent Items** | 397 | 320 | 250 |
| **User Rule Coverage** | **99.53%** (5,988) | 97.86% (5,887) | 91.61% (5,511) |
| **Unique Movies (Top-10)** | **69** | 51 | 37 |
| **Precision@5** | 0.1760 | 0.1871 | **0.1923** |
| **Recall@5** | 0.0587 | **0.0634** | 0.0583 |
| **Hit Rate@5** | 0.5379 | **0.5580** | 0.5422 |
| **Precision@10** | 0.1580 | **0.1619** | 0.1349 |
| **Recall@10** | **0.1023** | 0.1001 | 0.0739 |
| **Hit Rate@10** | **0.6893** | 0.6676 | 0.5811 |

- **Confidence = 0.60** delivers the best overall trade-off: highest `Precision@10` (`0.1619`), `Recall@5` (`0.0634`), and `Hit Rate@5` (`0.5580`), with `97.86%` coverage and `51` unique Top-10 movies.
- **Confidence = 0.65** edges up `Precision@5` (`0.1923`), but prunes half the rules (`12,151`) and drops Top-10 performance (`0.1349` precision, `0.5811` hit rate) as users run out of matching rules before 10 items.
- **Confidence = 0.55** pushes coverage (`99.53%`), catalog breadth (`69` unique movies), and `Hit Rate@10` (`0.6893`) slightly higher at the cost of lower precision (`0.1760` at Top-5).

### Final Production Selection

Selected **`min_support = 0.03`** and **`min_confidence = 0.60`** for full-dataset retraining based on balanced precision, recall, hit rate, user coverage, catalog diversity, and runtime.

## 5. FP-Growth Retraining, Persistence & Decoded Rules

### Final Production Training Run (`min_support = 0.03`, `min_confidence = 0.60`)
- **Dataset & Basket Matrix:** Trained on positive interactions (`rating >= 4`) from `cleaned_ratings.csv`, producing a boolean basket matrix of shape `(6020, 3040)` in `5.13s`.
- **Memory Guardrails in the Refactored Training Helper:** `src/fpgrowth.py` caps itemset length (`max_len=3`), frees baskets, itemsets, and temporary tables between stages (`del` + `gc.collect()`), filters to positive-lift rules (`lift > 1.0`), keeps essential rule columns, and downcasts metric floats to `float32` before title decoding and sorting. These safeguards apply to future runs; the historical run below was not repeated after the helper refactor.
- **Historical Training Metrics & Runtime (recorded):**
  - **Frequent Itemsets Mined:** `390,826` (`1,063.92s`)
  - **Rules Generated (`lift > 1.0`):** `376,219` (`12.53s`)
  - **Artifact Export (`trained_association_rules.csv`):** Saved in `8.84s` (**Total runtime: `1,090.42s`**)
- **Persistence & Decoding:** Saved rules with clean comma-separated ID strings (`antecedents_ids` / `consequents_ids`) alongside metrics and decoded `MovieID` sets into human-readable movie titles via `cleaned_movies.csv`.

### Top Decoded Production Rules (`3%` Support, `60%` Confidence)
- **Franchise & Classic Pairing Strength:** Top rules at `3%` support capture high-lift series and classic pairings (`lift > 9.3`), spanning the *Dollars* westerns, classic Disney animation, *Star Trek: The Next Generation* films, and early *James Bond* releases.
- **Rule 0:** If a user likes `['For a Few Dollars More']`, they are likely to like `['A Fistful of Dollars']` (`support: 0.0311`, `confidence: 0.7664`, `lift: 11.4768`).
- **Rule 1:** If a user likes `['Sleeping Beauty']`, they are likely to like `['Cinderella']` (`support: 0.0355`, `confidence: 0.6837`, `lift: 11.2150`).
- **Rule 2:** If a user likes `['Star Trek: Generations', 'Star Trek: First Contact']`, they are likely to like `['Star Trek: Insurrection']` (`support: 0.0370`, `confidence: 0.6194`, `lift: 9.8652`).
- **Rule 3:** If a user likes `['Star Trek: First Contact', 'Star Trek: Insurrection']`, they are likely to like `['Star Trek: Generations']` (`support: 0.0370`, `confidence: 0.7194`, `lift: 9.4347`).
- **Rule 4:** If a user likes `['Goldfinger', 'From Russia with Love']`, they are likely to like `['Dr. No']` (`support: 0.0394`, `confidence: 0.7226`, `lift: 9.3544`).

### Earlier Baseline Reference (`min_support = 0.05`, `min_threshold = 0.60`)
- Prior to split evaluation and `3%` support retraining, the initial `5%` support / `60%` confidence run discovered `236,541` frequent itemsets and `1,337,122` rules, surfacing strong *Wallace & Gromit* affinity rules (`1223` = *A Grand Day Out*, `1148` = *The Wrong Trousers*, `745` = *A Close Shave*).

## 6. Content-Based Filtering Preparation

The master catalog retains all 3,883 MovieLens movie records, including 178 movies with no rating interactions and 662 titles excluded from the historical FP-Growth basket. `cleaned_movies.csv` contains normalized title, year, genre text, and genre one-hot columns. `src/content_based.py` offers reusable `genre_features`, `tfidf_metadata`, and cosine `item_similarity` interfaces. Feature builders preserve MovieID alignment so a recommender can return metadata-only cold-start titles. These are preparation interfaces only: no CBF model, ranking evaluation, or fabricated performance result is included.

Raw inputs available in this workspace are `movies.dat`, `ratings.dat`, and `users.dat`; the full catalog and bot-purged ratings were restored from these sources. `user_audit_metadata.csv` was retained unchanged. Per the project owner, User 4486 was deliberately removed from this audit file, so the current file has no corresponding row or quality flag. The detailed behavior and purge rationale remain documented above; no replacement audit record was synthesized. The TMDB CSVs remain supplemental metadata sources and are not silently joined to MovieLens IDs.


## 7. Content-Based Filtering Evaluation Results

**Status: Pending.** The metadata feature builders and item-similarity interface are preparation scaffolding. CBF evaluation metrics will be recorded here after a defined evaluation protocol and model run; no CBF performance results are available yet.

## 8. Hybrid Evaluation Results

**Status: Pending.** Hybrid recommendation results will be recorded here after FP-Growth and CBF candidate generation and ranking are combined under a documented evaluation protocol. No hybrid performance results are available yet.
