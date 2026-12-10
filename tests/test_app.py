import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
PAGES = ["home", "plan", "budget", "dashboard", "about"]


def start(page="home"):
    app = AppTest.from_file(APP, default_timeout=60).run()
    return go(app, page) if page != "home" else check(app)


def go(app, page):
    app.switch_page(f"views/{page}.py")
    return check(app.run())


def check(app):
    assert not app.exception, app.exception
    return app


def metric(app, prefix):
    value = next(m.value for m in app.metric if m.label.startswith(prefix))
    return int(value.replace("LKR", "").replace(",", "").strip())


def submit(app):
    next(b for b in app.button if b.label == "Submit and Estimate").click().run()
    return check(app)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens(page):
    start(page)


@pytest.mark.parametrize("page", ["budget", "dashboard"])
def test_empty_state_before_submitting(page):
    app = start(page)
    assert not any("cost" in m.label.lower() for m in app.metric)
    assert "not submitted" in app.info[0].value


def test_submit_updates_budget_and_dashboard():
    app = start("plan")
    submit(app)
    assert app.session_state["submitted"]
    go(app, "budget")
    info_path = Path(__file__).resolve().parents[1] / "models" / "model_info.json"
    model_name = json.loads(info_path.read_text())["chosen_model"]
    per_guest = metric(app, f"{model_name} estimate per guest")
    assert abs(metric(app, "Estimated total cost") - per_guest * 200) <= 200

    go(app, "plan")
    app.radio(key="w_price_source").set_value("quote").run()
    app.number_input(key="w_own_quote").set_value(10000).run()
    app.number_input(key="w_guests").set_value(100).run()
    submit(app)
    go(app, "dashboard")
    assert metric(app, "Total estimated cost") == 1_000_000


def test_invalid_form_is_not_submitted():
    app = start("plan")
    app.radio(key="w_arrangement").set_value("Home Wedding").run()
    submit(app)
    assert not app.session_state["submitted"]
    assert any("catering" in e.value for e in app.error)


def test_home_wedding_total():
    app = start("plan")
    app.radio(key="w_arrangement").set_value("Home Wedding").run()
    app.number_input(key="w_home_catering").set_value(3000).run()
    app.number_input(key="w_home_tents").set_value(100000).run()
    submit(app)
    go(app, "budget")
    assert metric(app, "Estimated total cost") == 700_000


def test_service_added_later_changes_the_total():
    app = start("plan")
    app.radio(key="w_price_source").set_value("quote").run()
    app.number_input(key="w_own_quote").set_value(10000).run()
    submit(app)
    go(app, "plan")
    app.checkbox(key="w_need_video").check().run()
    app.radio(key="w_source_videography").set_value("quote").run()
    app.number_input(key="w_price_videography").set_value(75000).run()
    submit(app)
    go(app, "dashboard")
    assert metric(app, "Total estimated cost") == 2_075_000


def test_published_package_gold_and_photography():
    app = start("plan")
    app.radio(key="w_price_source").set_value("published").run()
    app.radio(key="w_jewellery").set_value("Gold (calculate)").run()
    app.radio(key="w_gold_source").set_value("own").run()
    app.number_input(key="w_gold_rate").set_value(200000).run()
    app.checkbox(key="w_need_photo").check().run()
    submit(app)
    assert app.session_state["submitted"]
    go(app, "dashboard")


def test_gold_forecast_is_added_to_the_budget():
    app = start("plan")
    app.radio(key="w_price_source").set_value("quote").run()
    app.number_input(key="w_own_quote").set_value(10000).run()
    app.radio(key="w_jewellery").set_value("Gold (calculate)").run()
    submit(app)
    go(app, "budget")
    assert metric(app, "Estimated total cost") > 2_000_000


def test_event_extras_and_rate_table_photography():
    app = start("plan")
    app.radio(key="w_price_source").set_value("quote").run()
    app.number_input(key="w_own_quote").set_value(10000).run()
    app.number_input(key="w_event_extras").set_value(120000).run()
    app.checkbox(key="w_need_photo").check().run()
    price = metric(app, "Estimated photography price")
    submit(app)
    go(app, "budget")
    assert metric(app, "Estimated total cost") == 2_000_000 + 120_000 + price


def test_switch_between_model_and_typical_price():
    app = start("plan")
    submit(app)
    go(app, "budget")
    typical = metric(app, "Typical recent price")
    app.button(key="switch_source").click().run()
    check(app)
    assert abs(metric(app, "Estimated total cost") - typical * 200) <= 200


@pytest.mark.parametrize("district", ["Colombo", "Matara", "Kegalle"])
def test_estimate_for_districts(district):
    app = start("plan")
    app.selectbox(key="w_district").set_value(district).run()
    submit(app)
    go(app, "budget")
    assert metric(app, "Estimated total cost") > 0


def test_every_published_package_opens():
    app = start("plan")
    app.radio(key="w_price_source").set_value("published").run()
    app.checkbox(key="w_show_expired").check().run()
    for index in range(len(app.selectbox(key="w_package").options)):
        app.selectbox(key="w_package").select_index(index).run()
        check(app)


def test_choose_a_hotel_in_the_data():
    app = start("plan")
    app.radio(key="w_price_source").set_value("known").run()
    app.selectbox(key="w_hotel").select("Galle Face Hotel").run()
    submit(app)
    assert app.session_state["submitted"]
    go(app, "budget")
    info_path = Path(__file__).resolve().parents[1] / "models" / "known_venue_info.json"
    model_name = json.loads(info_path.read_text())["chosen_model"]
    per_guest = metric(app, f"{model_name} estimate per guest")
    assert abs(metric(app, "Estimated total cost") - per_guest * 200) <= 200
    go(app, "dashboard")


def test_bridal_estimates_follow_the_inputs():
    app = start("plan")
    app.radio(key="w_price_source").set_value("quote").run()
    app.number_input(key="w_own_quote").set_value(10000).run()
    app.checkbox(key="w_on_bridal_outfit").check().run()
    app.selectbox(key="w_outfit_style").set_value("Western").run()
    assert app.selectbox(key="w_outfit_type").value == "Gown"
    app.checkbox(key="w_on_makeup").check().run()
    face = metric(app, "Estimated make-up price")
    dress = metric(app, "Rental (your choice)")
    submit(app)
    go(app, "budget")
    assert metric(app, "Estimated total cost") == 2_000_000 + face + dress


def test_dark_mode_stays_on_across_pages():
    app = start()
    app.toggle(key="dark_mode").set_value(True).run()
    go(app, "plan")
    assert app.toggle(key="dark_mode").value


@pytest.mark.parametrize("task", ["Unseen hotels", "Hotels in the data",
                                  "Bridal outfit (evaluated)", "Make-up (evaluated)",
                                  "Gold price"])
def test_dashboard_model_charts(task):
    app = start("dashboard")
    app.session_state["w_chart_task"] = task
    check(app.run())


def test_videography_from_a_published_package():
    app = start("plan")
    app.radio(key="w_price_source").set_value("quote").run()
    app.number_input(key="w_own_quote").set_value(10000).run()
    app.checkbox(key="w_need_video").check().run()
    assert app.radio(key="w_source_videography").value == "studio"
    submit(app)
    go(app, "budget")
    assert metric(app, "Estimated total cost") > 2_000_000


def test_removed_planning_fields_are_gone():
    app = start("plan")
    labels = [w.label for kind in (app.text_input, app.checkbox) for w in kind]
    for gone in ["Menu notes (optional)", "A room for the couple is included", "Poruwa"]:
        assert gone not in labels
