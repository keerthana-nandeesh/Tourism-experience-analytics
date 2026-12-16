"""
recsys.py - the Tourism recommender (used by the notebook 04_recommender.ipynb and by the Streamlit app).

Four signals are combined into one hybrid score:
  1. popularity          - how many visitors went to the attraction
  2. item-based CF       - "visitors who went to X also went to Y" (collaborative filtering)
  3. content similarity  - same attraction type / same area as what the visitor liked
  4. segment popularity  - what visitors from the same continent visit most
Each signal is turned into a rank score between 0 and 1 before they are added with weights, so no signal
dominates just because its numbers are bigger.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

# The 1,668 extra catalogue attractions use five generic types; map them to the types used by the rated attractions.
TYPE_MAP = {"Museum": "History Museums", "Temple": "Religious Sites", "Market": "Flea & Street Markets",
            "Beach": "Beaches", "Park": "National Parks"}
DEFAULT_WEIGHTS = {"popularity": 3.0, "item_cf": 3.0, "content": 2.0, "segment": 0.5}


# ----------------------------------------------------------------------------- data preparation
def prepare_interactions(master):
    """One row per (user, attraction): the same visitor rating the same place twice is merged (average rating)."""
    items = sorted(master.AttractionId.unique())
    item_index = {a: i for i, a in enumerate(items)}
    users = master.UserId.unique()
    user_index = {u: k for k, u in enumerate(users)}
    d = master.assign(u=master.UserId.map(user_index), i=master.AttractionId.map(item_index))
    inter = d.groupby(["u", "i"]).agg(r=("Rating", "mean")).reset_index()
    meta = (master.drop_duplicates("AttractionId").assign(i=lambda x: x.AttractionId.map(item_index)).set_index("i")
            [["AttractionId", "Attraction", "AttractionType", "AttractionArea"]].sort_index())
    segment = d.drop_duplicates("u").set_index("u").UserContinent.reindex(range(len(users))).values
    return inter, meta, segment, items, users


def leave_one_out_split(inter, seed=42):
    """For every user with 2+ attractions, hide one attraction they liked (rating >= 4). Returns train, held-out."""
    n = inter.groupby("u").size()
    eligible = inter[inter.u.isin(n[n >= 2].index) & (inter.r >= 4)]
    held = eligible.groupby("u").sample(1, random_state=seed).reset_index(drop=True)
    held_pairs = set(zip(held.u, held.i))
    keep = np.array([(u, i) not in held_pairs for u, i in zip(inter.u, inter.i)])
    return inter[keep].reset_index(drop=True), held


# ----------------------------------------------------------------------------- fitting
def fit(inter, meta, segment, n_users):
    """Learn everything the recommender needs from the interactions. Returns a plain dict (easy to save with joblib)."""
    n_items = len(meta)
    B = sparse.csr_matrix((np.ones(len(inter)), (inter.u.values, inter.i.values)), shape=(n_users, n_items))
    R = sparse.csr_matrix((inter.r.values, (inter.u.values, inter.i.values)), shape=(n_users, n_items))
    visits = np.asarray(B.sum(0)).ravel()
    avg_rating = np.asarray(R.sum(0)).ravel() / np.maximum(visits, 1)

    co = (B.T @ B).toarray()                              # how many visitors went to both i and j
    norm = np.sqrt(np.diag(co))
    item_sim = co / np.outer(norm, norm); np.fill_diagonal(item_sim, 0)

    feat = pd.get_dummies(meta[["AttractionType", "AttractionArea"]]).values.astype(float)
    fnorm = np.linalg.norm(feat, axis=1)
    content_sim = feat @ feat.T / np.outer(fnorm, fnorm); np.fill_diagonal(content_sim, 0)

    seg_pop = {}
    seg = pd.Series(segment[inter.u.values], index=inter.index)
    for c, g in inter.groupby(seg):
        seg_pop[c] = np.bincount(g.i.values, minlength=n_items).astype(float)

    return {"meta": meta.reset_index(drop=True), "popularity": visits, "avg_rating": avg_rating,
            "item_sim": item_sim, "content_sim": content_sim, "segment_popularity": seg_pop,
            "n_items": n_items}


# ----------------------------------------------------------------------------- scoring
def rank_score(S):
    """Turn raw scores into 0..1 rank scores row by row (ties share the average rank)."""
    S = np.atleast_2d(S)
    r = rankdata(S, axis=1, method="average")
    return (r - 1) / (S.shape[1] - 1)


def component_scores(model, visited, liked, segments, preferred=None):
    """visited/liked: (n_users x n_items) 0/1 matrices, segments: list of continent names (or None)."""
    n = visited.shape[0]
    pop = np.tile(model["popularity"], (n, 1)).astype(float)
    seg = np.array([model["segment_popularity"].get(s, model["popularity"]) if s is not None else model["popularity"]
                    for s in segments], dtype=float)
    cf = visited @ model["item_sim"]
    content = liked @ model["content_sim"]
    if preferred is not None:
        content = content + preferred
    return {"popularity": pop, "item_cf": cf, "content": content, "segment": seg}


def hybrid_score(components, weights=None):
    w = weights or DEFAULT_WEIGHTS
    return sum(w[k] * rank_score(components[k]) for k in w if w[k] != 0)


# ----------------------------------------------------------------------------- evaluation helpers
def evaluate(S, held_items, seen_mask, ks=(3, 5, 10)):
    """S = score matrix for the evaluation users. Seen attractions are never recommended."""
    S = S.copy(); S[seen_mask > 0] = -1e9
    order = np.argsort(-S, axis=1, kind="stable")
    pos = np.array([np.where(order[k] == held_items[k])[0][0] for k in range(len(held_items))])
    out = {f"Hit@{k}": float((pos < k).mean()) for k in ks}
    out["NDCG@5"] = float(np.mean(np.where(pos < 5, 1 / np.log2(pos + 2), 0)))
    out["Coverage@5"] = float(len(np.unique(order[:, :5])) / S.shape[1])
    out["Mean rank"] = float(pos.mean() + 1)
    return out


# ----------------------------------------------------------------------------- recommending for one visitor
def recommend(model, visited_ids=(), liked_ids=(), continent=None, preferred_types=(), preferred_areas=(),
              top_k=5, weights=None):
    """visited_ids / liked_ids are attraction names. Returns a table of recommendations with a plain-English reason."""
    meta = model["meta"]; n = model["n_items"]
    name_to_i = {a: i for i, a in enumerate(meta.Attraction)}
    visited = np.zeros((1, n)); liked = np.zeros((1, n))
    for a in visited_ids: visited[0, name_to_i[a]] = 1
    for a in liked_ids:
        liked[0, name_to_i[a]] = 1; visited[0, name_to_i[a]] = 1
    pref = np.zeros((1, n))
    if len(preferred_types) or len(preferred_areas):
        pref[0] = (meta.AttractionType.isin(preferred_types).values.astype(float)
                   + meta.AttractionArea.isin(preferred_areas).values.astype(float))
    comps = component_scores(model, visited, liked, [continent], pref if pref.any() else None)
    S = hybrid_score(comps, weights)[0]
    S[visited[0] > 0] = -1e9
    chosen = np.argsort(-S, kind="stable")[:top_k]

    rows = []
    for j in chosen:
        reason = None
        if visited.any():
            sims = visited[0] * model["item_sim"][:, j]
            if sims.max() > 0.04:
                reason = f"Visitors who went to {meta.Attraction[int(sims.argmax())]} often go here too"
        if reason is None and pref.any() and pref[0, j] > 0:
            reason = f"Matches your interest ({meta.AttractionType[j]}, {meta.AttractionArea[j]})"
        if reason is None and continent in model["segment_popularity"]:
            sp = model["segment_popularity"][continent]
            if sp[j] >= np.sort(sp)[-5]:
                reason = f"Among the most visited by travellers from {continent}"
        if reason is None:
            reason = "One of the most popular attractions overall"
        rows.append({"Attraction": meta.Attraction[j], "Type": meta.AttractionType[j], "Area": meta.AttractionArea[j],
                     "Avg rating": round(float(model["avg_rating"][j]), 2), "Visits": int(model["popularity"][j]),
                     "Why": reason})
    return pd.DataFrame(rows)


def recommend_catalogue(catalogue, interested_types=(), continent=None, top_k=5):
    """Unrated 'new places to explore' from the extra catalogue, matched on type (and optionally continent)."""
    c = catalogue[~catalogue.HasRatings].copy()
    c["MappedType"] = c.AttractionType.map(TYPE_MAP)
    c = c[(c.ContinentName != "-") & (c.Country != "-")]
    if len(interested_types):
        c = c[c.MappedType.isin(interested_types)]
    if continent:
        c = c[c.ContinentName == continent]
    c = c.sort_values(["Country", "Attraction"]).drop_duplicates(["Country", "AttractionType"])
    return (c[["Attraction", "MappedType", "Country", "ContinentName"]]
            .rename(columns={"MappedType": "Type", "ContinentName": "Continent"}).head(top_k).reset_index(drop=True))
