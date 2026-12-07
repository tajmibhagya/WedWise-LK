"""raw -> cleaned. Never edits raw files, never converts tax bases, never takes range midpoints."""
import pathlib
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROVINCE = {
 "Western":["Colombo","Gampaha","Kalutara"], "Central":["Kandy","Matale","Nuwara Eliya"],
 "Southern":["Galle","Matara","Hambantota"], "Northern":["Jaffna","Kilinochchi","Mannar","Vavuniya","Mullaitivu"],
 "Eastern":["Batticaloa","Ampara","Trincomalee"], "North Western":["Kurunegala","Puttalam"],
 "North Central":["Anuradhapura","Polonnaruwa"], "Uva":["Badulla","Monaragala"], "Sabaragamuwa":["Ratnapura","Kegalle"]}
D2P = {d:p for p,ds in PROVINCE.items() for d in ds}
assert len(D2P) == 25

h = pd.read_csv(ROOT/"raw/hotel_packages_raw.csv")
h.insert(4, "province", h.district.map(D2P))
h["valid_until"] = pd.to_datetime(h["valid_until"])
h["expired_at_collection"] = h.valid_until < pd.to_datetime(h.collection_date)
per = h[h.pricing_unit=="per_person"]
exact = per[per.price_lkr.notna()].drop(columns=["guest_count_tier","price_min_lkr","price_max_lkr"])
ranges = per[per.price_lkr.isna()].drop(columns=["guest_count_tier","price_lkr"])
whole = h[h.pricing_unit=="whole_event"].copy()
whole["derived_price_per_guest_lkr"] = (whole.price_lkr/whole.guest_count_tier).round(2)
exact.to_csv(ROOT/"cleaned/hotel_per_person_clean.csv", index=False)
ranges.to_csv(ROOT/"cleaned/hotel_price_ranges_clean.csv", index=False)
whole.to_csv(ROOT/"cleaned/hotel_whole_event_clean.csv", index=False)

p = pd.read_csv(ROOT/"raw/photography_raw.csv", dtype={"coverage_hours":str})
p.insert(4, "province", p.district.map(D2P))
p["hours_min"] = pd.to_numeric(p.coverage_hours.str.split("-").str[0], errors="coerce")
p.to_csv(ROOT/"cleaned/photography_clean.csv", index=False)

cov = []
NOT_SEARCHED = {"Mannar","Mullaitivu"}
for d,prov in D2P.items():
    hd, pd_ = h[h.district==d], p[p.district==d]
    n = len(hd)+len(pd_)
    status = "has rows" if n else ("not searched specifically" if d in NOT_SEARCHED else "no usable price found")
    cov.append(dict(district=d, province=prov, hotel_rows=len(hd), hotel_venues=hd.provider_name.nunique(),
                    photography_rows=len(pd_), status=status))
cov = pd.DataFrame(cov); cov.to_csv(ROOT/"cleaned/district_coverage.csv", index=False)

# collection template: district pre-filled, everything else deliberately blank
cols = ["district","provider_name","package_name","pricing_unit","price_lkr","price_basis","min_guests","valid_from",
        "valid_until","dishes_total","inclusions","exclusions","source_url_or_quote_file","collected_on","verified_by"]
need = cov[cov.hotel_venues < 3].district
pd.DataFrame([{**{c:"" for c in cols},"district":d} for d in need for _ in range(3)], columns=cols)\
  .to_csv(ROOT/"templates/quote_collection_template.csv", index=False)

assert h.record_id.is_unique and p.record_id.is_unique
assert not h.duplicated(["provider_name","package_name","menu_year","guest_count_tier"]).any()
assert ((h.price_lkr>0) | ((h.price_min_lkr>0) & (h.price_max_lkr>=h.price_min_lkr))).all()
assert (p.price_lkr>0).all()
print("exact per-person:", len(exact), "venues:", exact.provider_name.nunique())
print(exact.price_basis.value_counts().to_dict(), "expired:", int(exact.expired_at_collection.sum()))
print("ranges:", len(ranges), "whole-event:", len(whole), "photography:", len(p), "total:", len(h)+len(p))
print("districts with rows:", int((cov.status=="has rows").sum()), list(cov[cov.status=="has rows"].district))
