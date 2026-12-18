"""FP-Growth training helpers."""
import gc

from .filtering import converge_min_activity, positive_baskets


def train_rules(ratings, movies, *, min_user_ratings=20, min_movie_ratings=20,
                positive_threshold=4, min_support=0.03, min_confidence=0.60,
                max_len=3, min_lift=1.0):
    """Filter a private training view, mine rules, and decode item IDs."""
    from mlxtend.frequent_patterns import association_rules, fpgrowth

    filtered = converge_min_activity(ratings, min_user_ratings, min_movie_ratings)
    baskets = positive_baskets(filtered, positive_threshold)
    del filtered
    gc.collect()

    itemsets = fpgrowth(baskets, min_support=min_support, use_colnames=True,
                        max_len=max_len)
    del baskets
    gc.collect()

    rules = association_rules(itemsets, metric="confidence",
                              min_threshold=min_confidence)
    del itemsets
    gc.collect()

    keep = ["antecedents", "consequents", "support", "confidence", "lift"]
    rules = rules.loc[rules.lift > min_lift, keep].copy()
    for metric in ("support", "confidence", "lift"):
        rules[metric] = rules[metric].astype("float32")
    gc.collect()

    title_map = dict(zip(movies.MovieID.astype(int), movies.Title.astype(str)))
    rules["antecedents_ids"] = rules.antecedents.map(lambda xs: ",".join(map(str, sorted(xs))))
    rules["consequents_ids"] = rules.consequents.map(lambda xs: ",".join(map(str, sorted(xs))))
    rules["antecedents_str"] = rules["antecedents_ids"]
    rules["consequents_str"] = rules["consequents_ids"]
    rules["antecedent_titles"] = rules.antecedents.map(lambda xs: " | ".join(title_map.get(int(x), f"Unknown (ID: {x})") for x in sorted(xs)))
    rules["consequent_titles"] = rules.consequents.map(lambda xs: " | ".join(title_map.get(int(x), f"Unknown (ID: {x})") for x in sorted(xs)))
    del title_map
    gc.collect()
    return rules.sort_values(
        ["lift", "confidence", "support"],
        ascending=False,
    ).reset_index(drop=True)
