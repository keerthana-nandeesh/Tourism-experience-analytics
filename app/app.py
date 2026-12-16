"""
Tourism Experience Analytics - Streamlit app
Run from the project folder:   streamlit run app/app.py

Tab 1  Plan my trip      - predicts trip type and rating, and recommends attractions
Tab 2  Insights          - interactive dashboard of the tourism data
Tab 3  About the models  - how good the models are, and their limits
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(HERE))
import recsys  # the recommender logic (app/recsys.py)

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🌴", layout="wide")

MODE_COLORS = {"Couples": "#E4572E", "Family": "#2E86AB", "Friends": "#F6AE2D", "Solo": "#7B6D8D", "Business": "#4C956C"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
BLUE, ORANGE = "#2E86AB", "#E4572E"

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetric"] {background: #f4f7fb; border: 1px solid #e3e9f2; padding: 12px 16px; border-radius: 10px;}
.big-answer {font-size: 1.15rem; padding: 12px 16px; border-left: 6px solid #E4572E; background: #fff4ee; border-radius: 6px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    needed = [ROOT / "models" / f for f in ("rating_model.joblib", "visit_mode_model.joblib", "recommender.joblib", "app_metadata.json")]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        return None, missing
    meta = json.load(open(ROOT / "models" / "app_metadata.json"))
    rec_meta_path = ROOT / "models" / "recommender_meta.json"
    meta["recommender"] = json.load(open(rec_meta_path)) if rec_meta_path.exists() else {}
    return {"reg": joblib.load(needed[0]), "clf": joblib.load(needed[1]), "rec": joblib.load(needed[2]), "meta": meta}, []


@st.cache_data(show_spinner="Loading data...")
def load_data():
    master = pd.read_csv(ROOT / "output" / "master_clean.csv")
    catalogue = pd.read_csv(ROOT / "output" / "attraction_catalogue.csv")
    return master, catalogue


bundle, missing = load_models()
if bundle is None:
    st.error("Some model files are missing. Run the notebooks 01-04 first, then start the app again.")
    st.code("\n".join(missing))
    st.stop()
if not (ROOT / "output" / "master_clean.csv").exists():
    st.error("output/master_clean.csv not found. Run 01_data_cleaning.py first.")
    st.stop()

reg, clf, rec, meta = bundle["reg"], bundle["clf"], bundle["rec"], bundle["meta"]
master, catalogue = load_data()
geo = pd.DataFrame(meta["countries"])
geo = geo[(geo.UserContinent != "Unknown") & (geo.UserRegion != "Unknown") & (geo.UserCountry != "Unknown")]
attr = pd.DataFrame(meta["attractions"])
CLF_F, REG_F = meta["clf_features"], meta["reg_features"]

st.title("🌴 Tourism Experience Analytics")
st.caption("Predict the kind of trip and the rating, get attraction recommendations, and explore the patterns behind them. "
           f"Based on {len(master):,} rated visits to {master.AttractionId.nunique()} attractions in Indonesia ({master.VisitYear.min()}-{master.VisitYear.max()}).")

tab_plan, tab_insights, tab_about = st.tabs(["🎯 Plan my trip", "📊 Insights dashboard", "ℹ️ About the models"])


# ------------------------------------------------------------------ helper functions
def build_rows(profile, attractions, trip_type=None):
    """One row per attraction for this visitor, in the format the models were trained on."""
    month = profile["month"]
    rows = attractions.assign(
        UserContinent=profile["continent"], UserRegion=profile["region"], UserCountry=profile["country"],
        Season="Dry (Apr-Oct)" if 4 <= month <= 10 else "Wet (Nov-Mar)",
        VisitYear=profile["year"], VisitMonth=month, IsDomestic=int(profile["country"] == "Indonesia"))
    if trip_type is not None:
        rows["VisitModeName"] = trip_type
    return rows


def mode_probabilities(profile, attraction_name):
    """Probability of each trip type. If no attraction is chosen, average over all attractions (weighted by popularity)."""
    if attraction_name is None:
        rows = build_rows(profile, attr)
        p = clf.predict_proba(rows[CLF_F])
        weights = rec["popularity"][pd.Index(rec["meta"].Attraction).get_indexer(rows.Attraction)]
        p = (p * weights[:, None]).sum(0) / weights.sum()
    else:
        rows = build_rows(profile, attr[attr.Attraction == attraction_name])
        p = clf.predict_proba(rows[CLF_F])[0]
    return pd.Series(p, index=clf.classes_).sort_values(ascending=False)


def predicted_ratings(profile, trip_type):
    rows = build_rows(profile, attr, trip_type)
    out = rows[["Attraction", "AttractionType", "AttractionArea"]].copy()
    out["Predicted rating"] = np.clip(reg.predict(rows[REG_F]), 1, 5)
    return out.sort_values("Predicted rating", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ TAB 1: plan my trip
with tab_plan:
    st.subheader("Tell us about the trip")
    c1, c2, c3 = st.columns(3)
    continent = c1.selectbox("Where do you come from? (continent)", sorted(geo.UserContinent.unique()),
                             index=sorted(geo.UserContinent.unique()).index("Australia & Oceania") if "Australia & Oceania" in set(geo.UserContinent) else 0)
    regions = sorted(geo[geo.UserContinent == continent].UserRegion.unique())
    region = c2.selectbox("Region", regions)
    countries = sorted(geo[(geo.UserContinent == continent) & (geo.UserRegion == region)].UserCountry.unique())
    country = c3.selectbox("Country", countries)

    c4, c5, c6 = st.columns(3)
    month_name = c4.selectbox("Month of travel", MONTHS, index=7)
    years = meta["years"]
    year = c5.selectbox("Year (the data covers " + f"{years[0]}-{years[-1]})", years, index=years.index(2019) if 2019 in years else len(years) - 1)
    attraction_choice = c6.selectbox("Attraction you are considering",
                                     ["Not decided yet"] + sorted(attr.Attraction.tolist()))
    chosen = None if attraction_choice == "Not decided yet" else attraction_choice

    c7, c8 = st.columns(2)
    liked = c7.multiselect("Attractions you have already visited and enjoyed (optional)", sorted(attr.Attraction.tolist()))
    interests = c8.multiselect("What kinds of places do you like? (optional)", sorted(attr.AttractionType.unique()))

    profile = {"continent": continent, "region": region, "country": country, "month": MONTHS.index(month_name) + 1, "year": year}
    probs = mode_probabilities(profile, chosen)
    top_mode = probs.index[0]

    st.divider()
    left, right = st.columns([1.1, 1])

    # ---- trip type
    with left:
        st.subheader("1. What kind of trip is this likely to be?")
        what = f"at **{chosen}**" if chosen else "across the popular attractions"
        st.markdown(f"<div class='big-answer'>Most likely a <b>{top_mode}</b> trip ({probs.iloc[0]:.0%}) {what}.</div>".replace("**", ""),
                    unsafe_allow_html=True)
        fig = px.bar(probs.rename("Probability").reset_index().rename(columns={"index": "Trip type"}), x="Probability", y="Trip type",
                     orientation="h", color="Trip type", color_discrete_map=MODE_COLORS, text=probs.map(lambda v: f"{v:.0%}").values)
        fig.update_layout(showlegend=False, height=290, margin=dict(l=0, r=10, t=10, b=0), yaxis=dict(categoryorder="total ascending"),
                          xaxis=dict(tickformat=".0%", title=None), yaxis_title=None)
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Trip type is hard to predict from these details alone (model macro F1 = {meta['metrics']['mode_macro_f1']:.2f}). "
                   "Read the bars as likelihoods, not certainties.")

    # ---- rating
    with right:
        st.subheader("2. How well will you rate it?")
        trip_for_rating = st.selectbox("Assume this trip type", ["Most likely: " + top_mode] + [m for m in probs.index if m != top_mode],
                                       help="The rating model also uses the trip type.")
        trip_type = top_mode if trip_for_rating.startswith("Most likely") else trip_for_rating
        ratings = predicted_ratings(profile, trip_type)
        actual = master.groupby("Attraction").Rating.mean()
        if chosen:
            row = ratings[ratings.Attraction == chosen].iloc[0]
            m1, m2 = st.columns(2)
            m1.metric("Predicted rating", f"{row['Predicted rating']:.2f} / 5")
            m2.metric("Average rating of all visitors", f"{actual[chosen]:.2f} / 5")
        top3 = ratings.head(3)
        st.markdown("**Top-rated attractions for this profile**")
        st.dataframe(top3.assign(**{"Predicted rating": top3["Predicted rating"].round(2)}).rename(columns={"AttractionType": "Type", "AttractionArea": "Area"}),
                     hide_index=True, width="stretch")
        st.caption(f"Typical error of the rating model: about {meta['metrics']['rating_rmse']:.2f} stars. Ratings depend mostly on which attraction it is.")

    # ---- recommendations
    st.divider()
    st.subheader("3. Recommended attractions")
    top_k = st.slider("How many recommendations?", 3, 10, 5)
    recs = recsys.recommend(rec, liked_ids=liked, continent=continent, preferred_types=interests, top_k=top_k)
    cards = st.columns(min(top_k, 5))
    for i, r in recs.iterrows():
        with cards[i % len(cards)]:
            st.markdown(f"**{i + 1}. {r.Attraction}**")
            st.caption(f"{r.Type} · {r.Area}")
            st.write(f"⭐ {r['Avg rating']:.2f} · {r.Visits:,} visits")
            st.caption(r.Why)

    st.markdown("**New places to explore (not yet rated by visitors)**")
    new_types = interests or list(attr[attr.Attraction.isin(liked)].AttractionType.unique()) or ["Beaches", "National Parks"]
    dest = st.selectbox("Destination continent for new places", ["Any"] + sorted(catalogue[catalogue.ContinentName != "-"].ContinentName.unique()))
    explore = recsys.recommend_catalogue(catalogue, new_types, None if dest == "Any" else dest, top_k=6)
    if len(explore):
        st.dataframe(explore, hide_index=True, width="stretch")
        st.caption("These come from the extra catalogue and have no visitor ratings yet, so they are matched on attraction type only.")
    else:
        st.info("No unrated places match these choices.")


# ------------------------------------------------------------------ TAB 2: insights
with tab_insights:
    st.subheader("Explore the tourism data")
    f1, f2, f3 = st.columns(3)
    sel_cont = f1.multiselect("Visitor continent", sorted(master.UserContinent.unique()))
    sel_area = f2.multiselect("Attraction area", sorted(master.AttractionArea.unique()))
    y0, y1 = int(master.VisitYear.min()), int(master.VisitYear.max())
    sel_years = f3.slider("Years", y0, y1, (y0, y1))
    d = master[master.VisitYear.between(*sel_years)]
    if sel_cont: d = d[d.UserContinent.isin(sel_cont)]
    if sel_area: d = d[d.AttractionArea.isin(sel_area)]

    if d.empty:
        st.warning("No visits match these filters.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Visits", f"{len(d):,}")
        k2.metric("Visitors", f"{d.UserId.nunique():,}")
        k3.metric("Average rating", f"{d.Rating.mean():.2f}")
        k4.metric("Most common trip type", d.VisitModeName.value_counts().index[0])

        a, b = st.columns(2)
        pop = d.groupby("Attraction").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).sort_values("Visits", ascending=False).head(10).reset_index()
        fig = px.bar(pop.iloc[::-1], x="Visits", y="Attraction", orientation="h", color="Rating", color_continuous_scale="RdYlGn",
                     range_color=(3.3, 4.7), title="Most visited attractions (colour = average rating)")
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=None)
        a.plotly_chart(fig, width="stretch")

        bt = d.groupby("AttractionType").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
        bt = bt[bt.Visits >= max(30, len(d) // 500)].sort_values("Rating")
        fig = px.bar(bt, x="Rating", y="AttractionType", orientation="h", title="Average rating by attraction type", text=bt.Rating.round(2))
        fig.update_traces(marker_color=BLUE, textposition="outside")
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=None, xaxis=dict(range=[3, 5]))
        b.plotly_chart(fig, width="stretch")

        c, e = st.columns(2)
        mo = d.groupby("VisitMonth").size().reindex(range(1, 13), fill_value=0).reset_index(name="Visits")
        mo["Month"] = [m[:3] for m in MONTHS]
        fig = px.line(mo, x="Month", y="Visits", markers=True, title="When do people visit?")
        fig.update_traces(line_color=ORANGE)
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=40, b=0))
        c.plotly_chart(fig, width="stretch")

        yr = d.groupby("VisitYear").size().reset_index(name="Visits")
        fig = px.bar(yr, x="VisitYear", y="Visits", title="Visits per year")
        fig.update_traces(marker_color=BLUE)
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=40, b=0), xaxis=dict(dtick=1))
        e.plotly_chart(fig, width="stretch")

        g, h = st.columns(2)
        big = d.UserContinent.value_counts()
        big = big[big >= 100].index
        mix = pd.crosstab(d[d.UserContinent.isin(big)].UserContinent, d[d.UserContinent.isin(big)].VisitModeName, normalize="index") * 100
        mix = mix.reset_index().melt(id_vars="UserContinent", var_name="Trip type", value_name="Share (%)")
        fig = px.bar(mix, x="Share (%)", y="UserContinent", color="Trip type", orientation="h", color_discrete_map=MODE_COLORS,
                     title="Trip type by visitor continent")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=None, legend=dict(orientation="h", y=-0.2))
        g.plotly_chart(fig, width="stretch")

        src = d.UserCountry.value_counts().head(10).iloc[::-1].reset_index()
        src.columns = ["Country", "Visits"]
        fig = px.bar(src, x="Visits", y="Country", orientation="h", title="Top visitor home countries")
        fig.update_traces(marker_color=ORANGE)
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=None)
        h.plotly_chart(fig, width="stretch")

        st.markdown("#### Attraction profile")
        pick = st.selectbox("Choose an attraction", sorted(d.Attraction.unique()))
        one = d[d.Attraction == pick]
        p1, p2, p3 = st.columns(3)
        p1.metric("Visits", f"{len(one):,}")
        p2.metric("Average rating", f"{one.Rating.mean():.2f}")
        p3.metric("Type · Area", f"{one.AttractionType.iloc[0]} · {one.AttractionArea.iloc[0]}")
        q1, q2 = st.columns(2)
        fig = px.pie(one.VisitModeName.value_counts().reset_index(), names="VisitModeName", values="count", hole=0.5, color="VisitModeName",
                     color_discrete_map=MODE_COLORS, title="Who visits it (trip type)")
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0))
        q1.plotly_chart(fig, width="stretch")
        rt = one.Rating.value_counts().sort_index().reset_index()
        fig = px.bar(rt, x="Rating", y="count", title="How visitors rated it")
        fig.update_traces(marker_color=BLUE)
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0), yaxis_title="Visits")
        q2.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------ TAB 3: about
with tab_about:
    st.subheader("How the app works")
    m = meta["metrics"]
    x1, x2, x3 = st.columns(3)
    x1.metric("Rating model", meta["regression_model"], f"typical error {m['rating_rmse']:.2f} stars")
    x2.metric("Trip-type model", meta["classification_model"], f"macro F1 {m['mode_macro_f1']:.2f}")
    x3.metric("Recommender", "Hybrid", f"Hit@5 {meta['recommender'].get('hit_at_5_heldout', float('nan')):.2f}")
    st.markdown("""
**What each part does**
- **Rating prediction (regression):** estimates the rating (1-5) a visitor with this profile would give an attraction.
- **Trip-type prediction (classification):** estimates the probability of Couples, Family, Friends, Solo or Business trips. Classes are unbalanced (Business is only 1.2% of visits), so the model is trained with class weights and judged by macro F1.
- **Recommender (hybrid):** combines popularity, "visitors who went to X also went to Y", attraction-type similarity and continent popularity. It works even for a new visitor with no history.

**Please keep in mind**
- Only 30 attractions in Indonesia (Bali, Malang, Yogyakarta) have ratings, so predictions apply to those.
- Ratings depend mostly on the attraction itself; visitor details add little (the rating model explains about 12% of the variation).
- Trip type is predicted from origin, timing and attraction only, so treat the percentages as likelihoods.
- The extra catalogue places have no ratings and are shown only as suggestions to explore.
""")
    if (ROOT / "output" / "classification_results.csv").exists():
        st.markdown("**Model comparison (test set)**")
        r1, r2 = st.columns(2)
        r1.dataframe(pd.read_csv(ROOT / "output" / "regression_results.csv").round(3), hide_index=True, width="stretch")
        r2.dataframe(pd.read_csv(ROOT / "output" / "classification_results.csv").round(3), hide_index=True, width="stretch")
