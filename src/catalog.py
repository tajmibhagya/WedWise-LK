"""Wedding service branches and the cost items inside them. Holds no prices."""
from dataclasses import dataclass

from costs import CATEGORIES

VENUE, ATTIRE, CEREMONY, PHOTO, GUESTS, FOOD, AFTER, EXTRAS = CATEGORIES

HOTEL, HOME = "Hotel Wedding", "Home Wedding"
ARRANGEMENTS = [HOTEL, HOME]
LEVELS = ["Budget", "Normal", "Premium", "Luxury"]


@dataclass(frozen=True)
class Item:
    key: str
    branch: str
    label: str
    category: str
    unit: str = "event"      # event | guest | card
    inclusion: str = ""      # hotel package inclusion that covers this item
    costume: bool = False    # asks Rental / Purchase / Custom-made


@dataclass(frozen=True)
class Branch:
    key: str
    name: str
    summary: str
    details: tuple


BRANCHES = [
    Branch("photo", "Wedding Photography & Videography",
           "Stills and film of the preparations, poruwa ceremony and reception.",
           ("Agree coverage hours and the number of photographers",
            "Ask whether a pre-shoot, album and drone are included",
            "Confirm when edited photos and video will be delivered")),
    Branch("dress", "Bridal & Groom Dressing",
           "Osariya or saree, groom's attire, bridal party outfits, hair and make-up.",
           ("Decide on rental, purchase or custom-made for each outfit",
            "Book fittings early, especially for custom-made pieces",
            "Arrange a make-up and hair trial before the day")),
    Branch("jewellery", "Jewellery",
           "Gold, rental or imitation sets for the bride, and the wedding rings.",
           ("Check the gold rate with your jeweller on the day you buy",
            "Ask for making charges and stone charges separately",
            "For rentals, ask about the deposit and return date")),
    Branch("decor", "Wedding Decorations & Designs",
           "Hall or garden decoration, table settings, flowers and bouquets.",
           ("Share a colour theme and reference pictures with the decorator",
            "Check what your hotel package already covers",
            "Confirm set-up and removal times with the venue")),
    Branch("poruwa", "Poruwa Decorations",
           "The decorated ceremonial platform for a Sinhala Buddhist wedding.",
           ("Choose traditional, floral or contemporary styling",
            "Many hotel packages include a poruwa; do not pay for it twice",
            "Confirm the items needed for the rituals")),
    Branch("catering", "Catering",
           "The wedding meal, welcome drinks and sweets.",
           ("Hotel packages price the meal per guest",
            "Home weddings need a caterer and often crockery and waiters",
            "Confirm service charge and tax with every quote")),
    Branch("cake", "Wedding Cakes",
           "The cake structure and the cake pieces or boxes given to guests.",
           ("Order a tasting before choosing flavours",
            "Count cake boxes against the final guest list",
            "Agree delivery and set-up with the venue")),
    Branch("venue", "Wedding Venues",
           "Hotel ballrooms, reception halls, or your family home and garden.",
           ("Check the minimum guest number and hall capacity",
            "Ask whether the price is net or has service charge and taxes added",
            "Ask what happens after the included hours end")),
    Branch("invitation", "Invitations",
           "Printed or digital invitation cards and guest souvenirs.",
           ("One card per household usually covers two or more guests",
            "Allow time for proofreading in every language you print",
            "Send invitations well ahead of the date")),
    Branch("transport", "Wedding Transport",
           "The couple's car, guest transport and guest accommodation.",
           ("Confirm the hours and distance included",
            "Plan the route around the auspicious time",
            "Reserve rooms early for guests travelling far")),
    Branch("honeymoon", "Honeymoon Planning",
           "The honeymoon, homecoming and other after-wedding events.",
           ("Set a separate limit for after-wedding spending",
            "Book travel and stays before the busy season",
            "Check what the homecoming venue charges per guest")),
    Branch("ceremony", "Ceremony & Entertainment",
           "Drummers and dancers, music, the registrar and the astrologer.",
           ("Book the traditional group for the auspicious time",
            "Ask the venue about sound limits and power",
            "Arrange the registrar well before the day")),
]
BRANCH = {b.key: b for b in BRANCHES}

ITEMS = [
    Item("photography", "photo", "Photography", PHOTO, inclusion="photography"),
    Item("videography", "photo", "Videography", PHOTO),
    Item("bridal_outfit", "dress", "Bridal outfit", ATTIRE, costume=True),
    Item("groom_outfit", "dress", "Groom outfit", ATTIRE, costume=True),
    Item("party_outfits", "dress", "Bridal party outfits", ATTIRE, costume=True),
    Item("makeup", "dress", "Make-up, hair and dressing", ATTIRE),
    Item("shoes", "dress", "Shoes and accessories", ATTIRE),
    Item("rings", "jewellery", "Wedding rings", ATTIRE),
    Item("decor", "decor", "Hall or garden decorations", CEREMONY, inclusion="decor"),
    Item("flowers", "decor", "Flowers and bouquets", CEREMONY),
    Item("poruwa", "poruwa", "Poruwa and its decoration", CEREMONY, inclusion="poruwa"),
    Item("beverages", "catering", "Welcome drinks and beverages", FOOD),
    Item("extra_food", "catering", "Extra food and sweets", FOOD),
    Item("cake", "cake", "Wedding cake structure", FOOD, inclusion="cake"),
    Item("cake_box", "cake", "Cake piece or box", FOOD, unit="guest"),
    Item("cards", "invitation", "Invitation cards", GUESTS, unit="card"),
    Item("favour", "invitation", "Guest souvenir", GUESTS, unit="guest"),
    Item("bridal_car", "transport", "Wedding car for the couple", ATTIRE),
    Item("guest_transport", "transport", "Guest transport", GUESTS),
    Item("accommodation", "transport", "Guest accommodation", GUESTS),
    Item("honeymoon", "honeymoon", "Honeymoon", AFTER),
    Item("homecoming", "honeymoon", "Homecoming", AFTER),
    Item("thank_you", "honeymoon", "Thank-you gifts", AFTER),
    Item("other_after", "honeymoon", "Other after-wedding costs", AFTER),
    Item("traditional_group", "ceremony", "Traditional drummers and dancers", CEREMONY,
         inclusion="traditional_group"),
    Item("music", "ceremony", "Music, DJ or band", PHOTO, inclusion="music"),
    Item("entertainment", "ceremony", "Other entertainment", PHOTO),
    Item("registrar", "ceremony", "Registrar and religious ceremony", CEREMONY),
    Item("astrologer", "ceremony", "Astrologer and auspicious time", CEREMONY),
]
ITEM = {i.key: i for i in ITEMS}

# key -> label, for home-wedding set-up costs (Venue and Reception)
HOME_SETUP = {
    "tents": "Tents or marquee",
    "tables": "Tables",
    "chairs": "Chairs",
    "crockery": "Crockery and kitchen equipment",
    "transport": "Transport for rented items",
    "labour": "Labour and waiters",
    "power": "Generator, lighting and toilets",
    "prepare": "Preparing the house and garden",
    "other": "Other home costs",
}

INCLUSIONS = {"poruwa": "Poruwa", "decor": "Decorations", "music": "Music or DJ",
              "photography": "Photography", "traditional_group": "Traditional group",
              "cake": "Wedding cake"}

COSTUME_TYPES = ["Rental", "Purchase", "Custom-made"]
JEWELLERY = ["Not needed", "Gold (calculate)", "Rental or imitation"]
GOLD_SOURCES = {"forecast": "Forecast for my wedding date", "latest": "Latest rate in our data",
                "own": "My jeweller's rate"}
