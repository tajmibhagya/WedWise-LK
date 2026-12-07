# Data card: WedWise LK Sri Lankan Wedding Price Data (v0.2)

**Status: collected but not yet verified by a person. Small. Use for coursework and further collection, not for real pricing decisions.**

## Summary

| Item | Value |
|---|---|
| Collection date | 5 December 2026 |
| Currency | Sri Lankan rupees (LKR) |
| Price records | 90 (72 hotel or venue, 18 photography and video) |
| Rows used for model training | 40 exact per-person prices from 8 venues |
| Extra-charge records | 10 |
| Districts with price records | 7 of 25: Colombo, Gampaha, Kalutara, Kandy, Kurunegala, Nuwara Eliya, Jaffna (photography only) |

## Source

Public wedding pages and PDF brochures of Sri Lankan hotels, venues and photography businesses. Each source has an ID (S01 to S18) in `raw/dataset_sources.csv`, and every price row carries its `source_url`.

## Collection method

Pages and PDFs were read with an AI assistant's page reader, or from search-result excerpts, and the values were typed into `scripts/build_raw.py`. The `extraction` column records which method was used. No copy of any source page was saved, and no row has been checked by a person yet (`manually_verified` is `no` everywhere).

To verify a row: open its `source_url`, compare the figures, save a copy of the page, set `manually_verified` to `yes` in `scripts/build_raw.py`, rebuild and retrain. Check `search_excerpt` rows first.

## Files and record counts

| File | Records | Contents |
|---|---|---|
| raw/hotel_packages_raw.csv | 72 | All hotel and venue price rows |
| raw/photography_raw.csv | 18 | Photography and video rows |
| raw/addon_charges_raw.csv | 10 | Extra charges |
| raw/dataset_sources.csv | 18 | Source register |
| raw/unverified_leads.csv | 11 | Prices seen but deliberately left out |
| cleaned/hotel_per_person_clean.csv | 40 | Exact per-person prices (model training) |
| cleaned/hotel_price_ranges_clean.csv | 4 | Per-person price ranges (Hibiscus) |
| cleaned/hotel_whole_event_clean.csv | 28 | Whole-event package prices (Soba Lanka) |
| cleaned/photography_clean.csv | 18 | Photography and video packages |
| cleaned/district_coverage.csv | 25 | Record counts for every district |
| templates/ | - | Blank collection sheet and vendor request message |

## Gold price history (separate from the wedding price data)

| Item | Value |
|---|---|
| File | `raw/gold_xau_lkr_raw.csv` |
| Records | 1,673 daily rows, 1 January 2020 to 4 December 2026 |
| Columns | `Currency` (XAU, one troy ounce of gold), `Date`, `Exchange Rate` (LKR per troy ounce) |
| Source | Supplied by the project author as a CSV. **Original publisher and download link still to be recorded.** |
| Use | `src/gold.py` converts to 24K LKR per 8 g pawn and forecasts the wedding-date price from the long-run trend |
| Limitations | Pure-gold reference rate, which can differ from jewellers' retail rates; days without a published rate are missing |

## Reference files (`reference/`, added 6 December 2026)

See `reference/wedwise_dataset_README.md` and `reference/wedwise_dataset_data_dictionary.csv`.

| File | Records | Use in the app |
|---|---|---|
| hotel_master_25_districts.csv | 55 venues | Venue list and capacity warnings |
| real_hotel_wedding_packages.csv | 41 | Prices seen, shown by district. Overlaps the training data; not used for training |
| district_coverage_report.csv | 25 | Availability status by district |
| photography_price_grid.csv.gz | 518,400 | Photography rate-table lookup. A complete grid of option combinations, so it appears to be generated, not observed. **Source still to be recorded.** |
| wedwise_hotel_scenarios_1000.csv | 1,000 synthetic | Not used. Never train on it |

| bridal_costume_prices.csv | 6,600 synthetic | Bridal outfit estimate (lookup, not ML). **Source and generation method still to be recorded.** |
| bridal_makeup_prices.csv | 900 synthetic | Bridal make-up estimate (lookup, not ML). **Source and generation method still to be recorded.** |
| bridal_published_prices.csv | 11 | Public bridal prices shown for comparison, not checked |

The Home, Garden and Beach multipliers in the reference README are assumptions and are not applied.

## Preprocessing

Rebuild with `python data/scripts/build_raw.py` then `python data/scripts/clean.py`.

- Raw files are never edited by the cleaning step.
- Province is added from the district.
- Hotel rows are split into exact per-person, price range and whole-event tables, because these units cannot be mixed.
- Ranges are not turned into midpoints, and tax bases are not converted into one another.
- A flag marks prices that had already expired on the collection date.
- Checks: unique record IDs, no duplicate package rows, all prices positive.

## Column descriptions

### Hotel tables

| Column | Meaning |
|---|---|
| record_id | Unique row ID |
| source_id | Link to `dataset_sources.csv` |
| provider_name | Hotel or venue |
| district | Sri Lankan district; blank if the source does not say |
| province | Province of the district (cleaned files) |
| venue_type | Hotel or private venue |
| package_name | Package or menu name |
| menu_year | Year the menu is for; may be a span such as 2026-2027; blank if undated |
| pricing_unit | `per_person` or `whole_event` |
| price_lkr | Published price in LKR for that unit |
| price_basis | `net` (all charges included), `plus_charges`, `ambiguous` or `unknown` |
| tax_wording | Tax or service charge wording on the source |
| guest_count_tier | Guest number a whole-event price is quoted for |
| min_guests | Minimum guests the package requires |
| valid_from, valid_until | Validity dates; blank if not stated |
| appetizers, salads, soups, rice_pasta_noodles, meat_dishes, fish_seafood, vegetables, desserts | Number of dishes of each type; blank if not recorded |
| incl_couple_room, incl_poruwa, incl_decor, incl_music, incl_traditional_group, incl_photography | `yes` or `no` where stated; blank means unknown |
| notes | Remarks about the row |
| collection_date | Date the value was collected |
| source_url | Page or PDF the value came from |
| manually_verified | `yes` once a person has checked the row |
| extraction | `page_reader` or `search_excerpt` |
| price_min_lkr, price_max_lkr | Lower and upper price (range rows only) |
| expired_at_collection | True if `valid_until` is before the collection date |
| derived_price_per_guest_lkr | Whole-event price divided by the guest tier (calculated here, not published) |

### Photography table

| Column | Meaning |
|---|---|
| record_id, source_id, provider_name, district, province, package_name | As above |
| price_lkr | Package price in LKR |
| price_type | `listed`, `offer` or `starting` |
| coverage_hours | Hours of coverage as written (may be a range) |
| hours_min | Lower number of coverage hours |
| photographers, videographers | Number of people, where stated |
| drone, video, print_album | `yes` where the package includes it |
| notes, collection_date, source_url, manually_verified, extraction | As above |

### Other files

| File | Columns |
|---|---|
| addon_charges_raw.csv | source_id, provider_name, charge (what it is for), price_lkr, unit (per_event, per_hour, per_item), basis (tax wording), collection_date, source_url |
| dataset_sources.csv | source_id, provider_name, district, source_type, source_url, accessed_at |
| district_coverage.csv | district, province, hotel_rows, hotel_venues, photography_rows, status |
| unverified_leads.csv | lead, price_seen, why_not_in_dataset, url |

## Known limitations

- Only 8 venues give exact per-person prices, and rows from one venue are not independent.
- 16 of the 40 training rows had expired at collection, including 8 Grandeeza menus from 2021.
- Grandeeza's district is blank because the page does not name the town.
- Mount Lavinia: the PDF is undated and its layout does not show which menu or hall each price belongs to.
- The Grand Hotel Nuwara Eliya does not state its tax basis, and its headline price differs from the per-person rate.
- Hibiscus publishes ranges only. The Barnhouse's tax wording is contradictory.
- The Sentido 2026 brochure is hosted outside the hotel's main domain.
- A Radisson search excerpt showed different packages from the fetched page.
- Dish counts exist for only some venues.
- No observed price data yet for home-wedding rentals, standalone catering, bridal wear, makeup (the bridal tables are synthetic), decoration, cake, invitations, transport or jewellers' retail gold rates.
- "No price found" for a district reflects a limited search. Mannar and Mullaitivu were not searched specifically.

## Licensing and usage

No open licence has been assigned. The rows are factual prices transcribed from public pages for academic coursework. The vendors keep all rights to their own content. Check each site's terms, or ask the vendor, before reusing or redistributing the data. Do not present these figures as current quotes.
