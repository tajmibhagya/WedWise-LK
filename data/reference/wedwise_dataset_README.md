# WedWise LK wedding venue dataset

Collection date: 2026-12-06 (Asia/Colombo). Currency: LKR.

## Methodology
Web search and page reads (about 20 requests). This is a limited desk search, not a census. Venues are listed only where a source names them. Each row has a Verification_Status: only Official_Page_Read and Official_Search_Excerpt come from the venue's own material. Directory, social, secondary and weak entries should be confirmed with the venue.

No official tourism (SLTDA) classification was checked, so Stars is Unknown throughout. Unofficial reports are kept in Reported_Stars_Unofficial.

Excluded: WedMeGood per-plate figures (currency and basis unclear), USD couple packages, and an older listing whose venue could not be identified.

## Package level rule (my standardisation, not hotel terminology)
Normal: under 10,000 LKR per person. Premium: 10,000 to 14,999. Luxury: 15,000 or more. Ranges use the midpoint and total prices use total/guests, for classification only. Net and plus-charges prices are not tax-harmonised.

## Reference rates
Median of ML-eligible per-person rates not known to be expired. Includes the Hibiscus Silver rate, whose validity and tax status are unstated.
| Level | National LKR per person |
|---|---|
| Normal (Budget) | 7,575 |
| Premium | 13,825 |
| Luxury | 16,000 |

District rates are used where that district has a qualifying observation at that level; otherwise national. Record IDs behind each rate are in Reference_Record_IDs. These samples are very small.

## Formulas
- Hotel: Package_Cost = Price_Per_Person x Guests
- Home: Budget reference x 0.90 x Guests
- Garden and Beach: Luxury reference x 1.10 x Guests
- Final_Estimated_Budget = Package_Cost + Other_Costs + Event_Extras

Because Home is defined from the Budget reference and Garden/Beach from the Luxury reference, the selected Package does not change their price (Package_Affects_Price = No).

## Synthetic data
All 1,000 scenario rows are Synthetic_Estimate, including those that multiply an observed hotel rate by a guest count. 40 rows per district, spread over eligible wedding types; fixed random seed 3720. Reference-priced rows name no hotel. Food in those rows is randomly selected and does not affect price. Guest caps for reference rows: Home 300, Beach 300, Garden 500, Hotel 1000 (assumptions). Where a priced venue has unknown capacity, guests are capped at 300. Event_Extras values are sample inputs. Hall charges are applied for Earl's Regency using the smallest suitable hall; beverage service fees and optional items are not included. Rates expiring 2026-12-31 should be refreshed.

## Event Extras in the application
The app screen, dashboard graphs and export are not built here. Logic to implement:
```python
def final_budget(price_per_person, guests, other_costs=0, event_extras=0):
    if event_extras < 0: raise ValueError("Event Extras cannot be negative")
    package = price_per_person * guests
    return {"Package_Cost": package, "Other_Costs": other_costs,
            "Event_Extras": event_extras, "Final_Estimated_Budget": package + other_costs + event_extras}
```
Recalculate on every input change, and show Event_Extras as its own line, chart segment and export column.

## Machine learning integrity
- Train and evaluate only on real_hotel_wedding_packages.csv rows with ML_Eligible = Yes: 14 rows from 4 hotels in 3 districts.
- That is far too few for a reliable CatBoost or LightGBM model. Collect more quotations first.
- Use leave-one-venue-out grouped by Hotel_ID. Several rows are the same package in different years or sibling tiers.
- Consider Current_On_Collection_Date and add a price-year feature; expired rates are included.
- Package is derived from the target price. Do NOT use it as a model feature (target leakage).
- Never train on the scenario file.

## Beach eligibility
Based on whether the district has a sea coast; it does not confirm that a venue or permit exists.
Eligible: Colombo, Gampaha, Kalutara, Galle, Matara, Hambantota, Jaffna, Kilinochchi, Mannar, Mullaitivu, Batticaloa, Ampara, Trincomalee, Puttalam.
Not eligible: Kandy, Matale, Nuwara Eliya, Vavuniya, Kurunegala, Anuradhapura, Polonnaruwa, Badulla, Monaragala, Ratnapura, Kegalle.

## District coverage
| District | Province | Venues | Price rows | ML rows | Beach | Status |
|---|---|---|---|---|---|---|
| Colombo | Western | 5 | 7 | 6 | Yes | ML-eligible per-person prices |
| Gampaha | Western | 2 | 0 | 0 | Yes | Venues only, no price |
| Kalutara | Western | 5 | 19 | 1 | Yes | ML-eligible per-person prices |
| Kandy | Central | 4 | 9 | 7 | No | ML-eligible per-person prices |
| Matale | Central | 1 | 4 | 0 | No | Limited prices, none ML-eligible |
| Nuwara Eliya | Central | 1 | 1 | 0 | No | Limited prices, none ML-eligible |
| Galle | Southern | 2 | 0 | 0 | Yes | Venues only, no price |
| Matara | Southern | 6 | 0 | 0 | Yes | Venues only, no price |
| Hambantota | Southern | 2 | 0 | 0 | Yes | Venues only, no price |
| Jaffna | Northern | 5 | 0 | 0 | Yes | Venues only, no price |
| Kilinochchi | Northern | 0 | 0 | 0 | Yes | No venue verified |
| Mannar | Northern | 0 | 0 | 0 | Yes | No venue verified |
| Mullaitivu | Northern | 0 | 0 | 0 | Yes | No venue verified |
| Vavuniya | Northern | 0 | 0 | 0 | No | No venue verified |
| Batticaloa | Eastern | 3 | 0 | 0 | Yes | Venues only, no price |
| Ampara | Eastern | 1 | 0 | 0 | Yes | Venues only, no price |
| Trincomalee | Eastern | 3 | 0 | 0 | Yes | Venues only, no price |
| Kurunegala | North Western | 4 | 1 | 0 | No | Limited prices, none ML-eligible |
| Puttalam | North Western | 0 | 0 | 0 | Yes | No venue verified |
| Anuradhapura | North Central | 2 | 0 | 0 | No | Venues only, no price |
| Polonnaruwa | North Central | 1 | 0 | 0 | No | Venues only, no price |
| Badulla | Uva | 2 | 0 | 0 | No | Venues only, no price |
| Monaragala | Uva | 3 | 0 | 0 | No | Venues only, no price |
| Ratnapura | Sabaragamuwa | 3 | 0 | 0 | No | Venues only, no price |
| Kegalle | Sabaragamuwa | 0 | 0 | 0 | No | No venue verified |

## Limitations
No venue verified for several districts. Prices cover few districts. Some sources are search excerpts or third-party quotations. Minimum pax, capacity, taxes and inclusions are often unpublished.

## Sources
- https://catchceylon.com/en/blog/sri-lanka-destination-wedding-guide-2026-beaches-villas-costs/
- https://d3a2q5al71qg9.cloudfront.net/sites/2/2026/08/Earls-Wedding-Package-Menu-2026-2027.pdf
- https://dayouting.lk/Sabaragamuwa/province/Ratnapura/district/Banquet-Hall
- https://dayouting.lk/Uva/province/Monaragala/district/Banquet-Hall
- https://en.wikipedia.org/wiki/Mahaweli_Reach_Hotel
- https://gallefacehotel.com/weddings/wedding-packages/
- https://peaklanka.com/topics/how-much-does-a-wedding-cost-in-sri-lanka/
- https://pk.trip.com/hotels/romantic/city/lk/batticaloa.html
- https://queenshotel.lk/weddings-and-events/wedding-packages/
- https://rajaratahotel.lk/offers
- https://savourygarden.lk/
- https://sobalanka.com/rates
- https://traveltriangle.com/blog/wedding-venues-in-sri-lanka/
- https://velvetknot.in/sri-lankan-tamil-wedding/
- https://vijeaypalace.com/
- https://vouchers.thegrandhotelnuwaraeliya.com/product/wedding-packages/
- https://wasalanatureresort.com/
- https://www.araliyaresorts.com/hotel-sudu-araliya/weddings/
- https://www.asliyahotels.com/
- https://www.duminduhotel.com/
- https://www.epitomehotel.com/
- https://www.facebook.com/jadebanquethall/
- https://www.facebook.com/kethumathee/
- https://www.grplaza.com/banquet-hall
- https://www.halcyonbanquet.com/
- https://www.hibiscusbeachhotel.com/wedding.php
- https://www.hotelonixbadulla.com/
- https://www.jetwinghotels.com/jetwinglighthouse/wedding-hotels-galle/
- https://www.jetwinghotels.com/wp-content/uploads/2025/02/Jetwing-Lake-Wedding-Packages-2025.pdf
- https://www.lankaholidays.com/holiday-homes/accommodation_details-40165.html
- https://www.lankaservices.lk/ad/banquet-halls-in-batticoloa-anjana-grand-place
- https://www.myeventz.co.in/venues/Anantara-Kalutara-Resort
- https://www.thekingsburyhotel.com/weddings/wedding-packages-and-menus
- https://www.tripadvisor.com/Hotel_Review-g1815618-d1815619-Reviews-Monty_Hotel-Ampara_Eastern_Province.html
- https://www.tripadvisor.com/HotelsList-Negombo-Wedding-Resorts-zfp32057017.html
- https://www.tripadvisor.com/HotelsList-Trincomalee-Hotels-With-Banquet-Hall-zfp18432795.html
- https://www.tripadvisor.com/ShowUserReviews-g1950222-d4185726-r374223434-The_Heritage_Grand-Badulla_Uva_Province.html
- https://www.wedmegood.com/vendors/colombo/wedding-venues/
- https://www.wedmegood.com/vendors/sri-lanka/wedding-venues/
- https://www.wedmegood.com/vendors/sri-lanka/wedding-venues/all/wedding-hotels/
- https://www.wedmegood.com/wedding-venues/Heritage-Anuradhapura-1333748
- https://www.wickramasinghereceptionhall.lk/index.html
