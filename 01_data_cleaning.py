"""
Tourism Experience Analytics - Step 1: merge and clean the data.
Run from the folder that contains a 'data' folder with the Excel files:
    python 01_data_cleaning.py
Outputs: output/master_clean.csv, output/attraction_catalogue.csv, output/cleaning_log.txt
"""
import os
import pandas as pd

DATA = "data"
OUT = "output"
os.makedirs(OUT, exist_ok=True)
log = []
def note(msg):
    print(msg); log.append(msg)

# ---------- 1. Load ----------
tx    = pd.read_excel(f"{DATA}/Transaction.xlsx")
user  = pd.read_excel(f"{DATA}/User.xlsx")
mode  = pd.read_excel(f"{DATA}/Mode.xlsx")
typ   = pd.read_excel(f"{DATA}/Type.xlsx")
city  = pd.read_excel(f"{DATA}/City.xlsx")
cty   = pd.read_excel(f"{DATA}/Country.xlsx")
reg   = pd.read_excel(f"{DATA}/Region.xlsx")
con   = pd.read_excel(f"{DATA}/Continent.xlsx")
item  = pd.read_excel(f"{DATA}/Item.xlsx")             # the 30 attractions that have ratings
upd   = pd.read_excel(f"{DATA}/Updated_Item.xlsx")     # 1,698 attractions (30 real + 1,668 extra)
note(f"Loaded: transactions={len(tx):,}, users={len(user):,}, attractions(rated)={len(item)}, attractions(updated)={len(upd):,}")

# ---------- 2. Transactions ----------
note(f"Duplicate transaction rows: {tx.duplicated().sum()}; duplicate TransactionId: {tx.TransactionId.duplicated().sum()}")
tx = tx.drop_duplicates()
assert tx.Rating.between(1, 5).all(), "ratings must be 1-5"
tx["VisitMode"] = tx["VisitMode"].astype(int)
mode_map = mode.set_index("VisitModeId")["VisitMode"].to_dict()
tx["VisitModeName"] = tx["VisitMode"].map(mode_map)
note(f"Visit modes present: {tx.VisitModeName.value_counts().to_dict()}")

# ---------- 3. Users: rebuild geography from Country -> Region -> Continent ----------
country_chain = (cty.rename(columns={"Country": "UserCountry"})
                    .merge(reg.rename(columns={"Region": "UserRegion"}), on="RegionId", how="left")
                    .merge(con.rename(columns={"Continent": "UserContinent"}), on="ContinentId", how="left"))
country_chain = country_chain[["CountryId", "UserCountry", "UserRegion", "UserContinent"]]
before = user.merge(cty[["CountryId", "RegionId"]], on="CountryId", suffixes=("", "_c"))
note(f"Users whose stored region disagrees with their country's region: {(before.RegionId != before.RegionId_c).sum()}")
user = user[["UserId", "CountryId"]].merge(country_chain, on="CountryId", how="left")
for c in ["UserCountry", "UserRegion", "UserContinent"]:
    user[c] = user[c].replace("-", "Unknown").fillna("Unknown")
note("User city dropped: 6,048 user cities do not belong to the user's own country (unreliable); country/region/continent are used instead.")

# ---------- 4. Attractions ----------
type_map = typ.set_index("AttractionTypeId")["AttractionType"].to_dict()
item["AttractionType"] = item["AttractionTypeId"].map(type_map)

def area_from_id(a):            # derived from the real addresses (Bali / Malang-East Java / Yogyakarta)
    if a <= 841:  return "Bali"
    if a <= 975:  return "Malang (East Java)"
    return "Yogyakarta"
item["AttractionArea"] = item["AttractionId"].apply(area_from_id)
item["AttractionCountry"] = "Indonesia"
note("The 30 rated attractions are all in Indonesia (Bali, Malang, Yogyakarta), but City.xlsx points them to Douala/N'Djamena. "
     "Location was therefore taken from the attraction addresses (AttractionArea).")

# Catalogue of all 1,698 attractions (extras have no ratings; used by the recommender only)
cat = upd.copy()
cat["HasRatings"] = cat.AttractionId.isin(tx.AttractionId)
cat = cat.merge(city.rename(columns={"CityName": "CatalogueCity"})[["CityId", "CatalogueCity", "CountryId"]],
                left_on="AttractionCityId", right_on="CityId", how="left") \
         .merge(cty[["CountryId", "Country", "RegionId"]], on="CountryId", how="left") \
         .merge(reg.rename(columns={"Region": "RegionName"})[["RegionId", "RegionName", "ContinentId"]], on="RegionId", how="left") \
         .merge(con.rename(columns={"Continent": "ContinentName"}), on="ContinentId", how="left")
cat["AttractionType"] = [type_map.get(t) if str(t).isdigit() else t for t in cat.AttractionTypeId]
cat.loc[cat.HasRatings, "Country"] = "Indonesia"
cat.loc[cat.HasRatings, "CatalogueCity"] = cat.loc[cat.HasRatings, "AttractionId"].apply(area_from_id)
cat = cat.drop(columns=["CityId", "CountryId", "RegionId", "ContinentId"], errors="ignore")
cat.to_csv(f"{OUT}/attraction_catalogue.csv", index=False)
note(f"Catalogue saved: {len(cat):,} attractions ({cat.HasRatings.sum()} with ratings, {(~cat.HasRatings).sum():,} catalogue-only).")

# ---------- 5. Master table (one row per visit with a rating) ----------
m = (tx.merge(user, on="UserId", how="left")
       .merge(item[["AttractionId", "Attraction", "AttractionType", "AttractionArea", "AttractionCountry"]], on="AttractionId", how="left"))
assert len(m) == len(tx) and m.isna().sum().sum() == 0, "merge produced gaps"
m["VisitDate"] = pd.to_datetime(dict(year=m.VisitYear, month=m.VisitMonth, day=1))
# All 30 attractions are in Indonesia, so use its two seasons instead of Northern-hemisphere seasons
m["Season"] = m.VisitMonth.map(lambda x: "Dry (Apr-Oct)" if 4 <= x <= 10 else "Wet (Nov-Mar)")
m["Quarter"] = ((m.VisitMonth - 1) // 3 + 1)
m["IsDomestic"] = (m.UserCountry == "Indonesia").astype(int)
m.to_csv(f"{OUT}/master_clean.csv", index=False)
note(f"Master table saved: {m.shape[0]:,} rows x {m.shape[1]} columns, no missing values.")
open(f"{OUT}/cleaning_log.txt", "w").write("\n".join(log))
