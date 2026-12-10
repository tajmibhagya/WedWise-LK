"""Transcribes published prices into raw CSVs. Values were read on 2026-12-05
through an automated page reader; verify each row against the original page."""
import csv, pathlib
RAW = pathlib.Path(__file__).resolve().parents[1] / "raw"
D = "2026-12-05"

SOURCES = [
 # id, provider, district, type, url
 ("S01","Galle Face Hotel","Colombo","official web page","https://gallefacehotel.com/weddings/wedding-packages"),
 ("S02","Radisson Blu Hotel Galadari Colombo","Colombo","official web page","https://www.radissonhotels.com/en-us/hotels/radisson-blu-galadari-colombo/weddings"),
 ("S03","Sentido Heritance Negombo","Gampaha","official PDF brochure 2025","https://www.heritancehotels.com/sentido-heritance/wp-content/uploads/sites/9/2025/05/Sentido-Heritance-Negombo-Wedding-Menu-2025.pdf"),
 ("S04","Sentido Heritance Negombo","Gampaha","PDF brochure 2026 (non-primary host domain: confirm with hotel)","https://heritancehotels.eme-devops.com/sites/9/2025/05/Sentido-Heritance-Negombo-Wedding-Menu-2026-.pdf"),
 ("S05","Earl's Regency Kandy","Kandy","PDF brochure 2026-2027 (CDN host)","https://d3a2q5al71qg9.cloudfront.net/sites/2/2026/08/Earls-Wedding-Package-Menu-2026-2027.pdf"),
 ("S06","The Barnhouse","Kalutara","official PDF brochure 2026","https://barnhouse.lk/wp-content/uploads/2026/01/2026-The-Barnhouse-Mini-Barn-Wedding-Homecoming-Engagement-Packages-Menus-by-The-Barn.pdf"),
 ("S07","Soba Lanka Holiday Resort","Kurunegala","official web page","https://sobalanka.com/packages/wedding"),
 ("S08","AJ Creation","","official web page","https://ajcreationlk.com/pricing"),
 ("S09","Sai Photography","Jaffna","official web page","https://saiphotography.lk/services"),
 ("S10","Galadari Hotel","Colombo","official web page","https://galadarihotel.lk/weddings-events/weddings/wedding-packages-and-menu"),
 ("S11","Grandeeza","","official web page (historical 2021 menus)","https://www.grandeeza.com/wedding-menus-2021/"),
 ("S12","Mount Lavinia Hotel","Colombo","official PDF (undated)","https://www.mountlaviniahotel.com/wp-content/uploads/2024/08/MLH-Wedding-Menu-1.pdf"),
 ("S13","The Grand Hotel Nuwara Eliya","Nuwara Eliya","official voucher page","https://vouchers.thegrandhotelnuwaraeliya.com/product/wedding-packages/"),
 ("S14","Hibiscus Beach Hotel","Kalutara","official web page + PDF","https://www.hibiscusbeachhotel.com/wedding.php"),
 ("S15","Studio N&K","","official web page","https://studio-nk.lk/packages/wedding-package/"),
 ("S16","Studio N&K","","official web page (video)","https://studio-nk.lk/videography/wedding-video/"),
 ("S17","Y Creations Photography","Kandy","official web page","https://www.ycreationsphotography.com/weddings"),
 ("S18","Udarata.LK","Kandy","official web page (older page)","https://udarata.lk/wedding-photography/"),
 ("S19","Hilton Colombo","Colombo","press article, Yamu, 9 May 2024 (campaign prices)","https://www.yamu.lk/trending/introducing-forever-starts-here-the-wedding-campaign-brought-to-you-by-hilton-hotels-in-sri-lanka/"),
 ("S20","Hilton Colombo","Colombo","press article, Daily Mirror, 25 Jan 2025 (campaign prices)","https://www.dailymirror.lk/print/business-news/Celebrating-love-with-Hiltons-exclusive-wedding-campaign/273-300894"),
]
SRC = {s[0]: s for s in SOURCES}

HF = ["record_id","source_id","provider_name","district","venue_type","package_name","menu_year",
      "pricing_unit","price_lkr","price_basis","tax_wording","guest_count_tier","min_guests",
      "valid_from","valid_until","appetizers","salads","soups","rice_pasta_noodles","meat_dishes",
      "fish_seafood","vegetables","desserts","incl_couple_room","incl_poruwa","incl_decor",
      "incl_music","incl_traditional_group","notes","collection_date","source_url","manually_verified",
      "price_min_lkr","price_max_lkr","incl_photography","extraction"]
hotel = []
def add(sid, name, price, **kw):
    s = SRC[sid]
    row = {k: "" for k in HF}
    row.update(record_id=f"HTL{len(hotel)+1:04d}", source_id=sid, provider_name=s[1], district=s[2],
               venue_type="hotel", package_name=name, pricing_unit="per_person", price_lkr=price,
               collection_date=D, source_url=s[4], manually_verified="no", extraction="page_reader")
    row.update(kw); hotel.append(row)

# Galle Face Hotel
for name, p25, p26 in [("Heritage Experience",12160,13900),("Imperial Experience",14160,15900),("Empress Package",18160,19900)]:
    for yr, p, start in [(2025,p25,""),(2026,p26,"2026-01-01")]:
        add("S01", name, p, menu_year=yr, price_basis="net", tax_wording="Net pp", valid_from=start,
            valid_until=f"{yr}-12-31", incl_couple_room="yes", incl_traditional_group="no",
            notes="Traditional group is a paid add-on")
# Radisson Blu
for name, p in [("Amethyst",9800),("Emerald",11800),("Diamond",14300)]:
    add("S02", name, p, price_basis="plus_charges", tax_wording="plus 10% service charge and government taxes",
        valid_until="2027-12-30", incl_couple_room="yes", notes="Couple room is a complimentary upgrade; confirm")
# Sentido Heritance
dish = [dict(appetizers=2,salads=3,soups=1,rice_pasta_noodles=3,meat_dishes=2,fish_seafood=1,vegetables=4,desserts=4),
        dict(appetizers=3,salads=4,soups=1,rice_pasta_noodles=3,meat_dishes=2,fish_seafood=1,vegetables=5,desserts=5),
        dict(appetizers=4,salads=5,soups=2,rice_pasta_noodles=3,meat_dishes=2,fish_seafood=1,vegetables=6,desserts=6),
        dict(appetizers=5,salads=6,soups=2,rice_pasta_noodles=3,meat_dishes=3,fish_seafood=2,vegetables=6,desserts=7)]
extra = ["", "", "Also 1 mutton and 1 prawn dish", "Also 1 mutton and 1 prawn dish"]
for sid, yr, prices, start in [("S03",2025,[7200,9000,10800,11700],""),("S04",2026,[7700,9500,11300,12200],"2026-01-01")]:
    for i, p in enumerate(prices):
        add(sid, f"Menu {i+1} (unnamed)", p, menu_year=yr, price_basis="plus_charges", tax_wording="++",
            min_guests=100, valid_from=start, valid_until=f"{yr}-12-31", incl_couple_room="yes",
            notes=extra[i], **dish[i])
# Earl's Regency: (name, net, plusplus, min, until, app, sal, soup, rice, meat, fish, veg, des, note)
for name,net,pp,mn,until,a,sa,so,r,m,f,v,de,note in [
 ("Promotion Jasmine",9500,7850,50,"2027-03-31",1,3,1,3,2,1,3,5,""),
 ("Promotion Carnation",11500,9502,100,"2026-11-30",1,4,1,3,2,1,3,5,"Expired at collection date"),
 ("Gold Promo",13750,11360,300,"2027-03-31",1,4,1,4,2,1,3,5,"Also 1 mutton and 1 action counter; validity from general notice"),
 ("Amethyst",13000,10742,100,"2027-03-31",1,4,1,3,2,1,4,6,"Validity from general notice; numerals and words conflict in dish counts"),
 ("Sapphire",14500,11980,100,"2027-03-31",3,5,1,4,2,2,4,8,"Validity from general notice"),
 ("Ruby",16000,13220,100,"2027-03-31",4,6,2,4,2,2,5,10,"Also 1 action counter")]:
    add("S05", name, net, menu_year="2026-2027", price_basis="net", tax_wording=f"net (also shown as {pp} ++)",
        min_guests=mn, valid_until=until, appetizers=a,salads=sa,soups=so,rice_pasta_noodles=r,meat_dishes=m,
        fish_seafood=f,vegetables=v,desserts=de, incl_couple_room="yes" if name=="Ruby" else "", notes=note)
# Barnhouse
for name,p,a,sa,so,r,m,f,v,de in [("Bronze Menu",8320,1,4,1,2,2,1,2,4),("Silver Menu",9150,2,5,2,3,2,2,3,5)]:
    add("S06", name, p, menu_year=2026, price_basis="ambiguous", tax_wording="+++ but also described as inclusive",
        min_guests=50, valid_from="2026-01-01", valid_until="2026-12-31", venue_type="private_venue",
        appetizers=a,salads=sa,soups=so,rice_pasta_noodles=r,meat_dishes=m,fish_seafood=f,vegetables=v,desserts=de,
        notes="District derived from Panadura address; confirm tax basis")
# Soba Lanka: whole-event price per guest tier, Grand Ballroom
soba = {"Duke's":{50:210000,100:380000,150:470000,200:570000,300:810000,400:1020000},
        "Prince's":{50:235000,100:410000,150:520000,200:610000,300:850000,400:1075000},
        "Royal":{50:265000,100:450000,150:550000,200:645000,300:920000,400:1150000},
        "Queen's":{100:530000,150:660000,200:790000,300:1020000,400:1300000},
        "Crown":{100:600000,150:790000,200:980000,300:1270000,400:1650000}}
for menu, tiers in soba.items():
    for g, p in tiers.items():
        add("S07", f"{menu} - Grand Ballroom", p, menu_year=2026, pricing_unit="whole_event", price_basis="unknown",
            tax_wording="not stated", guest_count_tier=g, min_guests=min(tiers), incl_couple_room="yes",
            incl_poruwa="yes", incl_decor="yes", incl_music="yes", incl_traditional_group="yes",
            notes="Page says updated November 2026; Sapphire Ballroom is Rs 30,000 less (not duplicated here)")

# --- v0.2 additions ---
for name,p in [("Bronze",3200),("Silver",3750),("Gold 1",4500),("Gold 2",4950),("Platinum 1",5900),("Platinum 2",6500),("Platinum 3",7800),("Platinum 4",8600)]:
    add("S11", f"{name} Menu", p, menu_year=2021, price_basis="net", tax_wording="Nett per person", min_guests=150,
        valid_until="2021-11-30", incl_couple_room="yes", notes="Historical; town not stated on page so district is blank")
for i,p in enumerate([8310,8560,8950,9340,9470,9990],1):
    add("S12", f"Wedding menu price point {i}", p, price_basis="net", tax_wording="NETT", soups=1, rice_pasta_noodles=3,
        meat_dishes=2, fish_seafood=1, vegetables=3,
        notes="PDF layout does not tie price to menu/venue; undated; also 1 mutton and 1 prawn/cuttlefish dish")
add("S13","Lily Wedding Menu",12600, price_basis="unknown", tax_wording="not stated", appetizers=2, soups=1, salads=4,
    fish_seafood=1, meat_dishes=3, vegetables=4, rice_pasta_noodles=3, desserts=5,
    notes="Page headline price Rs 13,500 differs from stated per-person rate")
for name,lo,hi,music in [("Bronze",4750,5250,""),("Silver",5650,5650,"yes"),("Gold",6000,6500,"yes"),("Platinum",6600,7100,"yes")]:
    add("S14", name, "", price_min_lkr=lo, price_max_lkr=hi, price_basis="net",
        tax_wording="inclusive of service charge and government taxes (PDF)", incl_decor="yes", incl_photography="yes",
        incl_music=music, notes="Published per-guest range; tier mapping in PDF unreadable; Silver page value may not cover all tiers")

def write(name, fields, rows):
    with open(RAW/name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(name, len(rows))

# --- v0.3 additions, read on 2026-12-10 from press articles about Hilton campaigns (2024 and 2025).
# These are campaign prices, so they are expired; the year is the campaign year.
D3 = "2026-12-10"
RES = "Hilton Colombo Residences"
DT = "DoubleTree by Hilton Weerawila Rajawarna Resort"
add("S19","Grand Marquee, lunch",10000, menu_year=2024, price_basis="net", tax_wording="nett per person",
    valid_until="2024-05-31", collection_date=D3, notes="Campaign price; booking window May 2024; minimum guests not stated")
add("S19","Grand Marquee, dinner",12000, menu_year=2024, price_basis="net", tax_wording="nett per person",
    valid_until="2024-05-31", collection_date=D3, notes="Campaign price; booking window May 2024; minimum guests not stated")
add("S19","Residences wedding package",7700, provider_name=RES, menu_year=2024, price_basis="plus_charges",
    tax_wording="excluding taxes and service charge", min_guests=150, valid_until="2024-11-30",
    collection_date=D3, notes="Campaign price; venue within the Residences not named; events until 30 Nov 2024")
add("S19","Grand Rajawarna Ballroom",7700, provider_name=DT, district="Hambantota", menu_year=2024,
    price_basis="plus_charges", tax_wording="excluding taxes and service charge", min_guests=150,
    valid_from="2024-09-01", valid_until="2024-11-30", collection_date=D3,
    notes="Campaign price; Weerawila is in Hambantota district")
add("S20","Grand Marquee, lunch (from)",12000, menu_year=2025, price_basis="net", tax_wording="nett per person",
    valid_until="2025-01-31", collection_date=D3, notes="'Starting from'; campaign ran January 2025; up to 300 guests")
add("S20","Grand Marquee, dinner",13000, menu_year=2025, price_basis="net", tax_wording="nett per person",
    valid_until="2025-01-31", collection_date=D3, notes="Campaign ran January 2025")
add("S20","Residences wedding package (from)",8200, provider_name=RES, menu_year=2025, price_basis="net",
    tax_wording="nett per person", min_guests=150, valid_until="2025-01-31", collection_date=D3,
    notes="'Starting at'; campaign ran January 2025")

write("hotel_packages_raw.csv", HF, hotel)

PF = ["record_id","source_id","provider_name","district","package_name","price_lkr","coverage_hours",
      "photographers","videographers","drone","video","print_album","notes","collection_date","source_url","manually_verified"]
photo=[]
for sid,name,price,h,ph,vi,dr,video,alb,note in [
 ("S08","Basic Wedding",45000,6,1,"","","","","300+ edited photos"),
 ("S08","Premium Wedding",85000,10,2,"","yes","","","600+ edited photos"),
 ("S08","Luxury Wedding",140000,"",2,"","yes","yes","yes","Full day; 1000+ photos; engagement shoot"),
 ("S09","Standard",200000,"8-9",2,2,"","yes","yes","Hall only"),
 ("S09","Advanced",260000,10,2,3,"","yes","yes",""),
 ("S09","Advanced Plus",320000,10,2,3,"","yes","yes",""),
 ("S09","Premium",400000,12,3,3,"yes","yes","yes","Includes 1 candid photographer"),
 ("S09","Premium Elite",650000,"",3,4,"yes","yes","yes","Full day; includes candid crew")]:
    s=SRC[sid]
    photo.append(dict(zip(PF,[f"PHO{len(photo)+1:04d}",sid,s[1],s[2],name,price,h,ph,vi,dr,video,alb,note,D,s[4],"no"])))
for sid,name,price,h,ph,vi,dr,video,alb,note,ptype in [
 ("S15","Essential (photo + video)",180000,"3-4",1,1,"","yes","","100+ edited photos","listed"),
 ("S15","Classic (photo + video)",275000,"5-6",1,1,"","yes","","200+ edited photos","listed"),
 ("S15","Premium (photo + video)",420000,"6-8",1,1,"","yes","","300+ edited photos","listed"),
 ("S16","Basic wedding film",49000,"3","","","","yes","","Offer price; normal 55,000; up to 3 hours","offer"),
 ("S16","Classic wedding film",95000,"6","","","","yes","","Offer price; normal 109,000; up to 6 hours","offer"),
 ("S17","Collection 1 (name not shown)",125000,"","","","","","yes","Pre-shoot 2h; full wedding day; 8x20 album","starting"),
 ("S17","Collection 2 (name not shown)",195000,"","","","","","yes","Pre-shoot 4h; full wedding day; 10x24 album","starting"),
 ("S17","Collection 3 (name not shown)",355000,"","","","","","yes","Up to three days of coverage","starting"),
 ("S18","Wedding day package",120000,"","","","","","yes","Older page; current validity unknown","listed"),
 ("S18","Homecoming package",30000,"","","","","","","Homecoming day only","listed")]:
    s=SRC[sid]
    row=dict(zip(PF[:16],[f"PHO{len(photo)+1:04d}",sid,s[1],s[2],name,price,h,ph,vi,dr,video,alb,note,D,s[4],"no"]))
    row.update(price_type=ptype, extraction="search_excerpt"); photo.append(row)
for r in photo:
    r.setdefault("price_type","listed"); r.setdefault("extraction","page_reader")
PF = PF + ["price_type","extraction"]
write("photography_raw.csv", PF, photo)

AF=["source_id","provider_name","charge","price_lkr","unit","basis","collection_date","source_url"]
addons=[dict(zip(AF,[sid,SRC[sid][1],c,p,u,b,D,SRC[sid][4]])) for sid,c,p,u,b in [
 ("S01","Traditional group (ashtaka, dancers, drummers, poruwa essentials)",80000,"per_event","nett"),
 ("S10","Additional hour beyond 5 hours",50000,"per_hour","not stated"),
 ("S03","Venue charge, bookings below 100 guests",100000,"per_event","not stated"),
 ("S04","Venue charge, bookings below 100 guests",100000,"per_event","not stated"),
 ("S05","Congress Hall venue charge below 100 guests",75000,"per_event","net"),
 ("S05","Regent Ballroom venue charge below 200 guests",150000,"per_event","net"),
 ("S11","Extra hour beyond 5 hours (2021)",50000,"per_hour","nett"),
 ("S14","Extra hour (Gold tier)",6000,"per_hour","not stated"),
 ("S14","Multimedia (Platinum extras)",17500,"per_event","not stated"),
 ("S14","Chair cover (Platinum extras)",100,"per_item","not stated")]]
write("addon_charges_raw.csv", AF, addons)

LF=["lead","price_seen","why_not_in_dataset","url"]
leads=[dict(zip(LF,r)) for r in [
 ("Jetwing Blue wedding packages 2025","6,000 / 7,000 / 8,000 / 9,500 per person","search snippet only; PDF fetch failed","https://www.jetwinghotels.com/wp-content/uploads/2025/02/Jetwing-Blue-Wedding-Packages-2025.pdf"),
 ("Jetwing Lake Dambulla 2025","7,000 / 8,500 / 9,500 per person plus charges","search snippet only; package names unclear","https://www.jetwinghotels.com/wp-content/uploads/2025/02/Jetwing-Lake-Wedding-Packages-2025.pdf"),
 ("Heritance Kandalama 2025-2026","9,500 and 10,000 ++, min 100","search snippet only; PDF fetch failed","https://heritancehotels.imgix.net/sites/3/2025/09/Heritance-Kandalama-Wedding-Menu-2025-2026.pdf"),
 ("Cinnamon Grand Atrium 2024-2025","up to 10,500 plus charges, min 150","third-party upload, partial text","https://www.scribd.com/document/868441433/Atrium-Lobby-Wedding-Package-2024-2025-Cinnamon-Grand-Colombo"),
 ("Hilton properties","starting-from prices","starting prices in news item, not package prices","https://www.dailymirror.lk/print/business-news/Hilton-Hotels-launch-Forever-Starts-Here-wedding-campaign/273-310928"),
 ("The Kingsbury Colombo","from 6,000+++ per person","starting price only","https://www.thekingsburyhotel.com/weddings/wedding-packages-and-menus"),
 ("Sumithra Reception Hall, Kadawatha","menus from 2,200","third-party starting price","https://velvetknot.in/sumithra-reception-hall-kadawatha/"),
 ("Anantara Tangalle (2018)","USD 4,500 nett per couple","couple-only destination package in USD","https://www.anantara.com/uploads/minor/anantara/documents/anantara-peace-haven-tangalle-resort/wedding/anantara-tangalle_weddings_apr_18.pdf"),
 ("Bridengroom listings (Kandy, Gampaha)","photo and decor price ranges","price-to-listing match unclear","https://bridengroom.lk/"),
 ("WedMeGood venue pages","per-plate figures","currency and basis unclear","https://www.wedmegood.com/vendors/sri-lanka/wedding-venues/"),
 ("EventPartner catering guide","wedding catering 2,500-6,000 per person","market guide, not a vendor record","https://eventpartner.lk/caterers-in-colombo/")]]
write("unverified_leads.csv", LF, leads)

write("dataset_sources.csv", ["source_id","provider_name","district","source_type","source_url","accessed_at"],
      [dict(source_id=a,provider_name=b,district=c,source_type=d,source_url=e,accessed_at=D) for a,b,c,d,e in SOURCES])
