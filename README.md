# Movie Recommendation Engine (FP-Growth)

A modular movie recommendation pipeline built in Python using **FP-Growth association rule mining** (`mlxtend`) over user rating baskets, backed by strict data quality auditing, behavioral anomaly filtering, and rule persistence.

## 1. Define the Problem and Goals

- **Objective:** Build a mathematically sound, bias-controlled movie recommendation system using association rule mining (FP-Growth) while keeping production datasets clean and preserving full auditability for downstream tasks and future model iterations (such as content-based filtering, collaborative filtering, or demographic segmentation).
- **Core Challenges Addressed:**
  - Filtering out cold-start items and sparse/low-activity interactions that distort rule mining.
  - Separating genuine high-engagement users ("power users" and batch survey sign-ups) from automated bots or low-variance review-bombing accounts.
  - Standardizing messy user-submitted geographic fields (`Zip-code`) without losing valid user rating interactions.
  - Balancing recommendation precision against rule coverage across confidence thresholds.

## 2. Collect and Prepare Data

### Initial Baseline & Modular File Architecture
- **Initial Dataset Baseline:** `1,000,158` ratings, `3,884` movies, and `6,039` users.
- **Production & Supporting Artifacts:**
  - `cleaned_ratings.csv`: Master rating dataset retaining the full 1-to-5 star scale for structural integrity, EDA, and potential collaborative filtering (with `User 4486` purged).
  - `cleaned_movies.csv`: Movie catalog metadata (`MovieID`, `Title`, `Year`, and one-hot encoded genre columns) used for item filtering and ID-to-title decoding.
  - `cleaned_users.csv`: User profiles with normalized zip/location attributes (with `User 4486` removed).
  - `user_audit_metadata.csv`: Separate audit table linked by `UserID` storing velocity/variance diagnostics (`ratings_per_minute`, `total_ratings`, `std_rating`) and audit flags (`Dropped_Spam_Bot`, `Flagged_Batch_Survey`, `Statistical_Activity_Outlier`, `Standard_User`) to avoid polluting production schemas.
  - `07_association_rule_mining.ipynb`: Notebook executing frequent itemset mining, rule generation, artifact export, and title decoding.
  - `trained_association_rules.csv`: Persisted association rule set generated from the final training run.

### Movie Catalog Cleaning & Feature Engineering
- **Cold-Start Movie Removal:** Removed `178` movies (`4.58%` of the initial `3,884` catalog) with zero ratings (`0` interactions), bringing the catalog to `3,705` movies and preventing empty antecedent/consequent mappings.
- **Duplicate Title Preservation:** Flagged `80` duplicate movie title occurrences; cross-referencing `Year` and `MovieID` confirmed these were distinct releases, remakes, or adaptations (for example, the `1961` vs. `1996` editions of *101 Dalmatians*). All `80` were retained under their unique `MovieID` keys.
- **Multi-Genre One-Hot Encoding:** Converted pipe-separated multi-genre strings into one-hot encoded (OHE) columns in `cleaned_movies.csv`. While association rule mining treats items as discrete behavioral units, OHE features remain available for EDA and content-based filtering.

### User Geographic Normalization (`Zip-code`)
- **Anomalies Identified:** Unvalidated entries including fake/dummy codes (e.g., `12345`, `34567`, `98765`), non-standard lengths/formats (e.g., `2020010`, `5849574`), and unassigned/non-US codes (e.g., `21559`, `45904`).
- **Resolution Pipeline:**
  - Extracted/trimmed 5-digit prefixes (`Zip_Code.str[:5]`) and mapped valid US zip codes to `City`, `State`, and broader US `Region` (by first digit) without dropping user rating histories.
  - Imputed `City`, `State`, and `Region` as `'Unknown'` for `90` users with invalid, dummy, or unmapped codes.

### User Behavioral Outliers & Velocity Auditing
- **Activity Volume Distribution:** Mean rating count was `165.60` vs. a median of `96.00` (right-skewed). Using the IQR upper fence ($\text{Q3} + 1.5 \times \text{IQR} = 208 + 1.5 \times 164 = 454.00$), `475` users (`7.86%`) exceeded `454` ratings, including `40` extreme power users above `1,000` ratings (peaking with `User 4169` at `2,314` ratings).
- **Power Users Retained:** The `40` extreme outliers had low rating velocity (average `< 0.01` ratings/min) and normal rating spread ($\sigma \approx 0.61 - 1.17$), indicating genuine high-engagement users rather than bots.
- **Velocity Audit (`> 10 ratings/min`):** Flagged `9` high-velocity accounts:
  - **Purged (`User 4486`):** Recorded `51` ratings in under 3 minutes (`17.28` ratings/min) with near-constant 1-star ratings ($\mu = 1.058$, $\sigma = 0.310$). Flagged as automated review-bombing/bot behavior; all `51` ratings and the user record were removed from `cleaned_ratings.csv` and `cleaned_users.csv` (and logged in `user_audit_metadata.csv`).
  - **Retained (`8` users):** Exhibited healthy rating variance ($\sigma \approx 0.91 - 1.60$) and preference means ($\mu \approx 2.08 - 3.63$), consistent with batch onboarding/survey submissions rather than noise.

### Iterative Quality Filtering & Binarization
- **Iterative Convergence Filtering:** Enforced a dual minimum of `>= 20` ratings per user and `>= 20` ratings per movie until convergence:
  - Purged `5,040` ratings.
  - Pruned `662` obscure long-tail movies.
  - Removed `18` inactive users who fell below the threshold after movie pruning.
- **Stabilized Dataset Scale:** `995,118` ratings across `6,021` users and `3,043` movies.
- **Transaction Binarization:** Mapped ratings `>= 4` to `1` (liked) and ratings `< 4` or unrated to `0`, cast to `bool` (`basket_matrix.astype(bool)`) to satisfy `mlxtend` boolean matrix performance requirements.


## 3. Choose and Train the Model

### Algorithm & Hyperparameters
- **Algorithm:** `mlxtend.frequent_patterns.fpgrowth` (`use_colnames=True`) followed by `association_rules(..., metric="confidence", min_threshold=0.60)`, sorted by `lift` descending.
- **Why FP-Growth:** Builds a compact frequent-pattern tree instead of generating candidate itemsets iteratively, scaling efficiently across `6,021 x 3,043` user baskets.
- **Why `min_support = 0.05` (5%):** Requires itemsets to appear in at least `5%` of user baskets (~`301` of `6,021` users), filtering out ultra-niche noise and keeping computation manageable.
- **Why `min_threshold = 0.60` (60% Confidence):** Balances rule reliability and catalog coverage—avoiding the noisy rule explosion at `50%` (`2,058,388` rules) and the stricter coverage/empty-state trade-offs at `70%` (`764,177` rules) or `80%` (`336,411` rules, where rules can become overly blockbuster-heavy or sparse for niche items).

### Core Evaluation Metrics
- **Support:** Proportion of all user baskets containing both `antecedents` and `consequents` (global bundle frequency).
- **Confidence:** Conditional probability that a user likes `consequents` given they like `antecedents` ($\ge 0.60$ in the final model).
- **Lift:** Ratio of observed co-occurrence to expected co-occurrence under independence (`> 1.0` indicates positive association; values around `7–8.6` indicate strong affinity).

### Final Training Results (`min_support = 0.05`, `min_threshold = 0.60`)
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


## 4. Persist and Decode Rules

Save the mined rules to `trained_association_rules.csv` and decode `MovieID` sets into human-readable movie titles using `cleaned_movies.csv`.

### Sample Decoded Findings
- **Strong Franchise Affinity:** Top rules cluster tightly around the *Wallace & Gromit* series (`1223` = *A Grand Day Out*, `1148` = *The Wrong Trousers*, `745` = *A Close Shave*), showing strong co-liking behavior across related releases.
- **Rule 1055505:** If a user likes `['A Grand Day Out']`, they are likely to like `['A Close Shave', 'The Wrong Trousers']` (`support: 0.0502`, `confidence: 0.7330`, `lift: 8.5698`).
- **Rule 1055504:** If a user likes `['The Wrong Trousers', 'A Grand Day Out']`, they are likely to like `['A Close Shave']` (`support: 0.0502`, `confidence: 0.8366`, `lift: 8.2303`).
- **Rule 1055502:** If a user likes `['A Grand Day Out']`, they are likely to like `['A Close Shave']` (`support: 0.0538`, `confidence: 0.7864`, `lift: 7.7369`).