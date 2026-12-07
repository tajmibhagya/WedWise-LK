"""Build the report (.docx) and slides (.pdf).

Fill in docs/links.json, then run:  python docs/build_docs.py
"""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Cm, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
LINKS = json.loads((DOCS / "links.json").read_text())
INFO = json.loads((ROOT / "models" / "model_info.json").read_text())
ACCENT = "#8a1c4a"
TITLE = "WedWise LK: Wedding Budget Prediction for Sri Lanka"
MODULE = "CM3720 Machine Learning, Continuous Assessment"


def link(key):
    return LINKS.get(key) or "[to be added]"


def result_rows():
    rows = [["Model", "Type", "MAE (LKR)", "RMSE (LKR)", "R²"]]
    advanced = {"CatBoost", "LightGBM", "Voting ensemble"}
    for name, m in sorted(INFO["results"].items(), key=lambda kv: kv[1]["MAE"]):
        rows.append([name, "Advanced" if name in advanced else "Baseline",
                     f"{m['MAE']:,.0f}", f"{m['RMSE']:,.0f}", f"{m['R2']:.2f}"])
    return rows


# ------------------------------------------------------------------ report
def build_report():
    doc = Document()
    page = doc.sections[0]
    page.page_height, page.page_width = Cm(29.7), Cm(21.0)
    page.left_margin = page.right_margin = page.top_margin = page.bottom_margin = Cm(2.2)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    for name, size in [("Title", 18), ("Heading 1", 13)]:
        style = doc.styles[name]
        style.font.name, style.font.size = "Calibri", Pt(size)
        style.font.color.rgb = RGBColor.from_string(ACCENT[1:].upper())

    h = lambda text: doc.add_heading(text, level=1)
    p = doc.add_paragraph
    bullet = lambda text: doc.add_paragraph(text, style="List Bullet")

    doc.add_heading(TITLE, level=0)
    p(f"{MODULE}\n{LINKS['author_name']}  |  {LINKS['index_number']}")
    p(f"Source code: {link('github_url')}\nDataset: {link('dataset_url')}\n"
      f"Deployed application: {link('app_url')}")

    h("1. Problem statement")
    p("Couples in Sri Lanka often set a wedding budget before they know what things cost. "
      "Hotel prices are spread over web pages and brochures, quoted on different tax bases, and "
      "change from year to year. Home weddings are harder still, because the money goes to many "
      "separate suppliers. WedWise LK helps a couple estimate the total, see where it goes, "
      "compare a hotel reception with a home wedding and check the result against their budget. "
      "The machine learning task is narrow: predict the price per guest of a hotel wedding "
      "package from its district, year and menu make-up. Other costs are calculated.")

    h("2. Dataset description")
    p("The data was gathered on 5 December 2026 from public wedding pages and brochures of Sri "
      "Lankan hotels, venues and photographers. It holds 90 price records (72 for hotels and "
      "venues, 18 for photography and video) and 10 extra charges, covering 7 of the 25 "
      f"districts. The model uses the {INFO['rows']} records that give an exact price per "
      f"person, which come from {INFO['venues']} venues. The target is the price in LKR. The "
      "inputs are district, price basis, menu year, minimum guests, the number of dishes in "
      "eight groups and whether a room for the couple is included. Each record keeps its source "
      "address. The data card in data/README.md describes every column. The records have not "
      "yet been confirmed by a person or by the vendors.")

    h("3. Preprocessing")
    bullet("Raw and cleaned files are kept apart, and a script rebuilds the cleaned tables.")
    bullet("Per-person prices, price ranges and whole-event prices are separated. Only exact "
           "per-person prices train the model, and ranges are never replaced by midpoints.")
    bullet("Tax bases are not converted. The basis is passed to the model as a category.")
    bullet("A menu year such as 2026-2027 is read as 2026. A missing district or category "
           "becomes its own value.")
    bullet("For Linear Regression and Random Forest, missing numbers get the median plus a "
           "missing flag and categories are one-hot encoded. Both steps are fitted on training "
           "data only. CatBoost and LightGBM handle these directly.")
    bullet("The venue name is not a feature. It is used only to split the data, which stops the "
           "model memorising a hotel.")

    h("4. Model selection and tuning")
    p("The data is tabular, small and mixes categories with numbers that are often missing. "
      "CatBoost suits this: it accepts categories without manual encoding, turning them into "
      "ordered target statistics that limit target leakage, its symmetric trees are a mild form "
      "of regularisation, and it gives SHAP values for explaining a prediction [1, 4]. LightGBM [2] and an equal-weight voting ensemble of CatBoost, "
      "LightGBM and Random Forest were also tested. The baselines were a median guess, Linear "
      "Regression and Random Forest [3].")
    p("Validation was nested. In the outer loop one venue was held out at a time. In the inner "
      "loop, grouped 4-fold cross-validation on the other venues chose the settings with the "
      "lowest mean absolute error (MAE). The grids were: Random Forest, depth 3, 5 or unlimited "
      "and leaf size 1 or 3; CatBoost, depth 2 or 4, learning rate 0.03 or 0.1, 200 or 500 "
      "iterations and L2 penalty 1 or 5; LightGBM, 3 or 7 leaves, learning rate 0.03 or 0.1, "
      "100 or 300 trees and at least 2 or 5 samples per leaf. CatBoost and LightGBM were "
      "trained with an MAE loss, which is less affected by unusual prices.")
    c = INFO["final_params"]["CatBoost"]
    p(f"The deployed model is {INFO['chosen_model']}, the advanced model with the lowest MAE. "
      f"Retuned on all rows, it uses depth {c['depth']}, learning rate {c['learning_rate']}, "
      f"{c['iterations']} iterations and L2 penalty {c['l2_leaf_reg']}.")

    h("5. Evaluation results")
    rows = result_rows()
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style, table.alignment = "Light Grid Accent 1", WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            table.cell(i, j).text = value
    chosen = INFO["results"][INFO["chosen_model"]]
    median = INFO["results"]["Median"]
    random = INFO["random_kfold_chosen"]
    p("")
    p(f"The result is negative. {INFO['chosen_model']} was roughly level with Linear Regression "
      f"and ahead of Random Forest, but its MAE of LKR {chosen['MAE']:,.0f} is worse than the median "
      f"guess at LKR {median['MAE']:,.0f}, and every R² is below zero. The model cannot yet "
      "price a hotel it has not seen.")
    p(f"With random 5-fold splits the same model reaches MAE {random['MAE']:,.0f} and R² "
      f"{random['R2']:.2f}. That figure is optimistic, because packages from one hotel then "
      "appear in both training and testing. The gap suggests that the price level depends "
      "mostly on the particular hotel, which the features do not describe. With only eight "
      "venues, hiding one often removes the only example of its district or year.")
    errors = INFO["mae_by_venue"]
    best, worst = min(errors, key=errors.get), max(errors, key=errors.get)
    top = list(INFO["mean_abs_shap"])[:3]
    p(f"Error by held-out venue ranged from LKR {errors[best]:,.0f} ({best}) to LKR "
      f"{errors[worst]:,.0f} ({worst}). By mean SHAP value, the most influential inputs were "
      f"{', '.join(t.replace('_', ' ') for t in top)}. These describe the model's behaviour and "
      f"are not causes of price. The app shows a range of plus or minus LKR "
      f"{INFO['error_p80']:,.0f}, the 80th percentile of the held-out errors. It is a guide, "
      "not a calibrated confidence interval.")

    h("6. Application and deployment details")
    p("The application is written in Streamlit [5]. The user enters the wedding type, district, "
      "date, guest count and budget. A hotel price per guest can come from the model, from a "
      "published package or from the user's own quote. Home wedding items and shared items are "
      "entered across seven cost categories. Gold jewellery is calculated from the entered rate "
      "per 8 g pawn, weight, purity and charges. Items marked as part of a hotel package are not "
      "counted again. The results page gives the total, the budget difference, a category "
      "breakdown that labels the source of every figure, a hotel and home comparison, the main "
      "model factors and a CSV download. Warnings appear for expired prices, missing taxes, "
      "unseen districts and years outside the data. Cost rules and the app are covered by "
      "automated tests.")
    if LINKS.get("app_url"):
        p(f"The application is deployed on Streamlit Community Cloud at {LINKS['app_url']}.")
    else:
        p("The project is prepared for Streamlit Community Cloud (main file "
          "app/streamlit_app.py, pinned requirements). It has not been deployed yet; the public "
          "address will be given here once it is.")

    h("7. Limitations and future improvements")
    p("Limitations: very few venues; unverified records; expired and undated prices; no data "
      "for home wedding items, clothing, cake or gold; and a model that does not beat the "
      "simplest baseline. The totals depend heavily on what the user enters.")
    p("Improvements: verify every record; request written quotes until there are at least 25 "
      "venues and 100 distinct packages; record hotel class, hall capacity and location; "
      "collect home wedding supplier prices; then repeat the same venue-held-out test and "
      "replace the error band with a properly calibrated interval.")

    h("References")
    for ref in [
        "[1] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush and A. Gulin, \"CatBoost: "
        "unbiased boosting with categorical features,\" NeurIPS, 2018.",
        "[2] G. Ke et al., \"LightGBM: A highly efficient gradient boosting decision tree,\" "
        "NeurIPS, 2017.",
        "[3] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of "
        "Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "[4] S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model "
        "predictions,\" NeurIPS, 2017.",
        "[5] Streamlit documentation, https://docs.streamlit.io",
        "Price sources: listed in data/raw/dataset_sources.csv (S01 to S18).",
        "AI assistance: Claude (Anthropic) was used to collect public price data, write code "
        "and draft this report.",
    ]:
        p(ref).paragraph_format.space_after = Pt(2)

    doc.save(DOCS / "WedWise LK Report.docx")


# ------------------------------------------------------------------ slides
W, H = 960, 540
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=19, leading=27,
                      textColor=colors.HexColor("#2b1b22"), spaceAfter=10)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=14, leading=20)


def frame(c, title, number):
    c.setFillColor(colors.HexColor("#fffdfb"))
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(colors.HexColor(ACCENT))
    c.rect(0, H - 12, W, 12, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 30)
    c.drawString(56, H - 74, title)
    c.setFont("Helvetica", 11)
    c.drawRightString(W - 40, 24, str(number))


def text(c, items, x=56, y=H - 110, width=W - 112, style=BODY, mark="•"):
    for item in items:
        para = Paragraph(item, style, bulletText=None)
        if mark:
            para = Paragraph(item, ParagraphStyle("b", parent=style, leftIndent=18,
                                                  bulletIndent=0), bulletText=mark)
        _, height = para.wrap(width, H)
        y -= height
        para.drawOn(c, x, y)
        y -= style.spaceAfter
    return y


def build_slides():
    c = canvas.Canvas(str(DOCS / "WedWise LK Slides.pdf"), pagesize=(W, H))
    c.setTitle(TITLE)
    chosen, median = INFO["results"][INFO["chosen_model"]], INFO["results"]["Median"]

    frame(c, "WedWise LK", 1)
    text(c, ["Wedding budget prediction and planning for Sri Lanka", MODULE,
             f"{LINKS['author_name']}  |  {LINKS['index_number']}"], y=H - 170, mark=None)
    c.showPage()

    frame(c, "The problem and why it matters here", 2)
    text(c, ["Couples set budgets without a clear view of local prices",
             "Hotel prices are scattered and use different tax bases (net or plus charges)",
             "Home weddings involve many separate suppliers",
             "Goal: one plan with the total, the breakdown, a hotel and home comparison and a "
             "budget check",
             "Machine learning is used for one thing: hotel price per guest"])
    c.showPage()

    frame(c, "Local dataset", 3)
    text(c, ["Public pages and brochures of Sri Lankan vendors, collected 5 December 2026",
             "90 price records and 10 extra charges, 7 of 25 districts",
             f"Training: {INFO['rows']} exact per-person prices from {INFO['venues']} venues",
             "Features: district, year, price basis, minimum guests, dish counts, couple's room",
             "Source address on every record; data card published with the data",
             "Honest status: not yet verified with vendors"])
    c.showPage()

    frame(c, "Model and results", 4)
    text(c, [f"CatBoost, LightGBM and a voting ensemble against three baselines; nested "
             "cross-validation, leaving one venue out"], style=SMALL)
    # the built-in PDF font renders the superscript unreliably
    rows = result_rows()
    rows[0][-1] = "R-squared"
    table = Table(rows, colWidths=[210, 120, 130, 130, 100], rowHeights=30)
    table.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 13), ("FONT", (0, 1), (-1, -1), "Helvetica", 13),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f7eef1")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9c3cb")),
        ("ALIGN", (2, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    _, th = table.wrap(W, H)
    table.drawOn(c, 56, H - 150 - th)
    text(c, [f"{INFO['chosen_model']} is the best advanced model but does <b>not</b> beat the "
             f"median guess (MAE {chosen['MAE']:,.0f} against {median['MAE']:,.0f})",
             f"Random splits would look far better (R<super>2</super> {INFO['random_kfold_chosen']['R2']:.2f}) "
             "only because the same hotel leaks into testing"],
         y=H - 165 - th, style=SMALL)
    c.showPage()

    frame(c, "The application (live demonstration)", 5)
    shot = DOCS / "app_screenshot.png"
    if shot.exists():
        image = ImageReader(str(shot))
        iw, ih = image.getSize()
        width = 560
        c.drawImage(image, 56, H - 100 - width * ih / iw, width, width * ih / iw)
    text(c, ["Inputs: type, district, date, guests, budget",
             "Price from model, published package or own quote",
             "Seven cost categories, every figure labelled",
             "No double counting of package inclusions",
             "Hotel and home comparison, SHAP factors, CSV",
             f"App: {link('app_url')}"], x=636, width=284, style=SMALL)
    c.showPage()

    frame(c, "Limitations and next steps", 6)
    text(c, ["Too few venues for reliable prediction; records unverified",
             "No home wedding, clothing, cake or gold price data yet",
             "Next: verify, collect vendor quotes (25+ venues, 100+ packages), add hotel class "
             "and capacity, re-test",
             f"Code: {link('github_url')}", f"Data: {link('dataset_url')}"])
    c.showPage()
    c.save()


if __name__ == "__main__":
    build_report()
    build_slides()
    print("Built the report and slides in", DOCS)
