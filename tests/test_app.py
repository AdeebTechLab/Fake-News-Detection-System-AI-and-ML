"""API and preprocessing tests. Run: python -m pytest -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from src.preprocessing import clean_text, combine_headline_and_body  # noqa: E402

REAL_STYLE = (
    "The finance minister told parliament on Monday that the budget deficit "
    "narrowed during the last quarter, according to official figures released "
    "by the statistics bureau. Economists said tax revenue rose while public "
    "spending remained broadly unchanged, and the government repeated its "
    "commitment to reduce public debt over the next three years."
)
FAKE_STYLE = (
    "SHOCKING secret exposed!!! The corrupt media is hiding the miracle cure "
    "they do not want you to know about. Wake up people, share this before "
    "they delete it, the government is terrified of the truth about this "
    "amazing hidden remedy that doctors refuse to tell you about!"
)


def client():
    app = create_app(evidence=False)  # unit tests never hit live search
    app.config["TESTING"] = True
    return app.test_client()


def test_clean_text_removes_noise_and_stems():
    cleaned = clean_text("Running quickly!! Visit https://example.com — the RUNNERS ran.")
    assert "http" not in cleaned
    assert "the" not in cleaned.split()
    assert "run" in cleaned.split()


def test_combine_headline_and_body_weights_headline():
    combined = combine_headline_and_body("Big headline", "Body text.")
    assert combined.count("Big headline") == 2
    assert combined.endswith("Body text.")


def test_home_page_loads():
    response = client().get("/")
    assert response.status_code == 200
    assert b"SignalLens" in response.data
    assert b"Check News" in response.data


def test_health_endpoint():
    response = client().get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["model_loaded"] is True


def test_predict_returns_verdict_and_probabilities():
    response = client().post("/api/predict", json={"text": REAL_STYLE})
    assert response.status_code == 200
    data = response.get_json()
    assert data["prediction"] in {"REAL", "FAKE"}
    assert 0 <= data["confidence"] <= 1
    total = data["probabilities"]["real"] + data["probabilities"]["fake"]
    assert abs(total - 1.0) < 0.01
    assert data["statistics"]["word_count"] > 30


def test_predict_fake_style_text():
    response = client().post(
        "/api/predict",
        json={"headline": "Secret miracle cure exposed", "text": FAKE_STYLE},
    )
    assert response.status_code == 200
    assert response.get_json()["prediction"] == "FAKE"


def test_predict_rejects_short_text():
    response = client().post("/api/predict", json={"text": "too short"})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_rejects_non_json():
    response = client().post("/api/predict", data="hello", content_type="text/plain")
    assert response.status_code == 400


URDU_SAMPLE = (
    "حکومت نے اعلان کیا ہے کہ نئے بجٹ میں تعلیم اور صحت کے لیے مزید رقم "
    "مختص کی جائے گی۔ وزیر خزانہ نے قومی اسمبلی میں خطاب کرتے ہوئے کہا کہ "
    "عوام کو ریلیف دینا حکومت کی اولین ترجیح ہے اور مہنگائی پر قابو پانے "
    "کے لیے اقدامات کیے جا رہے ہیں۔ حکام کے مطابق نئے منصوبوں پر کام "
    "اگلے ماہ سے شروع ہو جائے گا۔"
)
UNSUPPORTED_SAMPLE = "\u0938\u0930\u0915\u093e\u0930 \u0928\u0947 \u0918\u094b\u0937\u0923\u093e \u0915\u0940 \u0939\u0948 \u0915\u093f \u0928\u090f \u092c\u091c\u091f \u092e\u0947\u0902 \u0936\u093f\u0915\u094d\u0937\u093e \u0914\u0930 \u0938\u094d\u0935\u093e\u0938\u094d\u0925\u094d\u092f \u0915\u0947 \u0932\u093f\u090f \u0905\u0927\u093f\u0915 \u0927\u0928 \u0926\u093f\u092f\u093e \u091c\u093e\u090f\u0917\u093e \u0938\u0930\u0915\u093e\u0930 \u0928\u0947 \u0918\u094b\u0937\u0923\u093e \u0915\u0940 \u0939\u0948 \u0915\u093f \u0928\u090f \u092c\u091c\u091f \u092e\u0947\u0902 \u0936\u093f\u0915\u094d\u0937\u093e \u0914\u0930 \u0938\u094d\u0935\u093e\u0938\u094d\u0925\u094d\u092f \u0915\u0947 \u0932\u093f\u090f \u0905\u0927\u093f\u0915 \u0927\u0928 \u0926\u093f\u092f\u093e \u091c\u093e\u090f\u0917\u093e \u0938\u0930\u0915\u093e\u0930 \u0928\u0947 \u0918\u094b\u0937\u0923\u093e \u0915\u0940 \u0939\u0948 \u0915\u093f \u0928\u090f \u092c\u091c\u091f \u092e\u0947\u0902 \u0936\u093f\u0915\u094d\u0937\u093e \u0914\u0930 \u0938\u094d\u0935\u093e\u0938\u094d\u0925\u094d\u092f \u0915\u0947 \u0932\u093f\u090f \u0905\u0927\u093f\u0915 \u0927\u0928 \u0926\u093f\u092f\u093e \u091c\u093e\u090f\u0917\u093e"
PUNJABI_SAMPLE = (
    "\u0a38\u0a30\u0a15\u0a3e\u0a30 \u0a28\u0a47 \u0a10\u0a32\u0a3e\u0a28 \u0a15\u0a40\u0a24\u0a3e \u0a39\u0a48 \u0a15\u0a3f \u0a28\u0a35\u0a47\u0a02 \u0a2c\u0a1c\u0a1f \u0a35\u0a3f\u0a71\u0a1a \u0a38\u0a3f\u0a71\u0a16\u0a3f\u0a06 \u0a05\u0a24\u0a47 \u0a38\u0a3f\u0a39\u0a24 \u0a32\u0a08 \u0a35\u0a71\u0a27 "
    "\u0a30\u0a15\u0a2e \u0a26\u0a3f\u0a71\u0a24\u0a40 \u0a1c\u0a3e\u0a35\u0a47\u0a17\u0a40। \u0a35\u0a3f\u0a71\u0a24 \u0a2e\u0a70\u0a24\u0a30\u0a40 \u0a28\u0a47 \u0a35\u0a3f\u0a27\u0a3e\u0a28 \u0a38\u0a2d\u0a3e \u0a35\u0a3f\u0a71\u0a1a \u0a15\u0a3f\u0a39\u0a3e \u0a15\u0a3f \u0a32\u0a4b\u0a15\u0a3e\u0a02 \u0a28\u0a42\u0a70 "
    "\u0a30\u0a3e\u0a39\u0a24 \u0a26\u0a47\u0a23\u0a3e \u0a38\u0a30\u0a15\u0a3e\u0a30 \u0a26\u0a40 \u0a2a\u0a39\u0a3f\u0a32\u0a40 \u0a24\u0a30\u0a1c\u0a40\u0a39 \u0a39\u0a48 \u0a05\u0a24\u0a47 \u0a2e\u0a39\u0a3f\u0a70\u0a17\u0a3e\u0a08 \u0a24\u0a47 \u0a15\u0a3e\u0a2c\u0a42 \u0a2a\u0a3e\u0a09\u0a23 \u0a32\u0a08 "
    "\u0a15\u0a26\u0a2e \u0a1a\u0a41\u0a71\u0a15\u0a47 \u0a1c\u0a3e \u0a30\u0a39\u0a47 \u0a39\u0a28। \u0a05\u0a27\u0a3f\u0a15\u0a3e\u0a30\u0a40\u0a06\u0a02 \u0a05\u0a28\u0a41\u0a38\u0a3e\u0a30 \u0a28\u0a35\u0a40\u0a06\u0a02 \u0a2f\u0a4b\u0a1c\u0a28\u0a3e\u0a35\u0a3e\u0a02 \u0a24\u0a47 \u0a15\u0a70\u0a2e \u0a05\u0a17\u0a32\u0a47 "
    "\u0a2e\u0a39\u0a40\u0a28\u0a47 \u0a24\u0a4b\u0a02 \u0a38\u0a3c\u0a41\u0a30\u0a42 \u0a39\u0a4b\u0a35\u0a47\u0a17\u0a3e।"
)


def test_language_detection_by_script():
    from src.preprocessing import detect_language
    assert detect_language(URDU_SAMPLE)["code"] == "ur"
    assert detect_language(UNSUPPORTED_SAMPLE)["code"] == "xx"
    assert detect_language(PUNJABI_SAMPLE)["code"] == "pa"
    assert detect_language(REAL_STYLE)["code"] == "en"


def test_predict_routes_each_language():
    api = client()
    for sample, code in [(URDU_SAMPLE, "ur"), (PUNJABI_SAMPLE, "pa")]:
        response = api.post("/api/predict", json={"text": sample})
        assert response.status_code == 200, response.get_json()
        data = response.get_json()
        assert data["language"]["code"] == code
        assert data["language"]["model_accuracy"] is not None
        assert data["statistics"]["word_count"] > 20
        if code == "pa":
            # Punjabi checking stays, but its words are not shown.
            assert data["top_signals"] == []
            assert data["signals_hidden"] is True
            assert data["language"]["name"] == "Punjabi"
            import re as _re
            assert not _re.search(r"[\u0a00-\u0a7f]", response.get_data(as_text=True))
        else:
            assert data["top_signals"], "original-script signals expected"


def test_uncertain_verdict_below_threshold():
    from src.predictor import verdict_for
    # The 56.8%-confidence speech case: no big Fake headline.
    verdict, status, leaning = verdict_for(0.568, 0)
    assert verdict == "Uncertain — verify"
    assert status == "uncertain"
    assert leaning == "FAKE"
    assert verdict_for(0.65, 1) == ("Real News", "confident", "REAL")
    assert verdict_for(0.9, 0)[0] == "Fake News"


def test_roman_urdu_refused_honestly():
    response = client().post("/api/predict", json={"text": (
        "ye khabar hai aur logon ko nahi pata ke kya hua tha, mein ne "
        "dekha ke woh bhi wahan tha aur us ne kaha ke ye theek nahi hai")})
    assert response.status_code == 400
    assert "Roman Urdu" in response.get_json()["error"]


def test_health_lists_all_languages():
    data = client().get("/api/health").get_json()
    assert data["languages"] == ["en", "ur", "pa"]


def test_unsupported_language_rejected_without_echo():
    import re as _re
    response = client().post("/api/predict", json={"text": UNSUPPORTED_SAMPLE})
    assert response.status_code == 400
    body = response.get_data(as_text=True)
    assert "not supported" in body
    assert not _re.search(r"[\u0900-\u097f]", body)


def test_home_and_model_have_no_removed_language():
    import re as _re
    api = client()
    home = api.get("/").get_data(as_text=True)
    model = api.get("/api/model").get_data(as_text=True)
    for body in (home, model):
        assert "Hin" + "di" not in body
        assert not _re.search(r"[\u0900-\u097f]", body)
        assert not _re.search(r"[\u0a00-\u0a7f]", body)
    assert "ENGLISH · URDU · PUNJABI" in home
    assert "Try an Urdu example" in home
    codes = [l["code"] for l in api.get("/api/model").get_json()["languages"]]
    assert codes == ["en", "ur", "pa"]


def test_source_trust_known_and_unknown():
    from src.source_trust import source_trust
    known = source_trust("https://www.geo.tv/latest/123-example")
    assert known["known_outlet"] == "Geo News"
    assert "context only" in known["note"]
    unknown = source_trust("https://random-blog.example/post")
    assert unknown["known_outlet"] is None
    assert "does not make it fake" in unknown["note"]


def test_english_metrics_report_current_holdout():
    data = client().get("/api/model").get_json()
    current = data["current_holdout"]
    baseline = data["current_holdout_legacy_only_baseline"]
    assert current["real_articles"] > 100
    assert current["fake_claims"] > 100
    # The update must actually fix current real news vs the old model.
    assert current["real_accuracy"] > baseline["real_accuracy"] + 0.4
    english = [l for l in data["languages"] if l["code"] == "en"][0]
    assert english["accuracy"] == current["balanced_accuracy"]
