import pandas as pd
import random
import itertools

def load_and_prepare_pairs(paths):
    # Firt dataset
    df1 = pd.read_csv(paths["dataset1"]).dropna(subset=["conversation", "issue_category_sub_category"])
    grouped = df1.groupby("issue_category_sub_category")

    positive_pairs = [
        (t1, t2, 1.0)
        for _, group in grouped
        for t1, t2 in itertools.combinations(group["conversation"].tolist(), 2)
    ]

    group_names = list(grouped.groups.keys())
    negative_pairs = [
        (
            grouped.get_group(g1)["conversation"].sample(1).iloc[0],
            grouped.get_group(g2)["conversation"].sample(1).iloc[0],
            0.0
        )
        for g1, g2 in (random.sample(group_names, 2) for _ in range(len(positive_pairs)))
    ]

    # Dataset 2
    df2 = pd.read_csv(paths["dataset2"])
    positive_pairs2 = [(q, r, 1.0) for q, r in zip(df2["query"], df2["response"])]

    responses = df2["response"].tolist()
    negative_pairs2 = []
    for q in df2["query"]:
        wrong_r = random.choice(responses)
        while df2.loc[df2["response"] == wrong_r, "query"].iloc[0] == q:
            wrong_r = random.choice(responses)
        negative_pairs2.append((q, wrong_r, 0.0))

    # Dataset 3
    df3 = pd.read_csv(paths["dataset3"])
    def add_product_context(query, product):
        return f"Product: {product} | Query: {query}"

    positive_pairs3 = [
        (add_product_context(q, p), a, 1.0)
        for p, q, a in zip(df3["Product"], df3["Query"], df3["Answer"])
    ]

    answers = df3["Answer"].tolist()
    negative_pairs3 = []
    for p, q in zip(df3["Product"], df3["Query"]):
        wrong_a = random.choice(answers)
        while df3.loc[df3["Answer"] == wrong_a, "Query"].iloc[0] == q:
            wrong_a = random.choice(answers)
        negative_pairs3.append((add_product_context(q, p), wrong_a, 0.0))

    # Combine and then shuffle data
    all_pairs = positive_pairs + negative_pairs + positive_pairs2 + negative_pairs2 + positive_pairs3 + negative_pairs3
    random.shuffle(all_pairs)
    return all_pairs
