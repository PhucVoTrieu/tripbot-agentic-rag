from datetime import UTC, datetime
from pathlib import Path

from tripbot.clean import clean_text, mask_pii
from tripbot.dedup import find_duplicates, jaccard, shingles
from tripbot.parse import canonical_url, parse_article, parse_mytour
from tripbot.resolve import Index, parse_price
from tripbot.schemas import Document, Place, PlaceCategory
from tripbot.textutil import guess_category, nfc, normalize_name

FX = Path(__file__).parent / "fixtures"
NOW = datetime.now(UTC)


def _doc(i: str, text: str, source: str = "pystravel") -> Document:
    import hashlib

    return Document(doc_id=i, source=source, url=f"https://x/{i}", title=i, markdown=text, text_len=len(text),
                    crawled_at=NOW, content_hash=hashlib.sha256(text.encode()).hexdigest())


# ---------------- textutil
def test_nfc_unifies_vietnamese_forms():
    decomposed = "\u0110a\u0300 La\u0323t"  # a + dấu huyền rời; a + dấu nặng rời
    composed = "Đà Lạt"
    assert decomposed != composed
    assert nfc(decomposed) == nfc(composed) == composed


def test_normalize_name_strips_accents_and_prefix():
    assert normalize_name("Quán Cà Phê Túi Mơ To") == normalize_name("Túi Mơ To")
    assert normalize_name("Thác Datanla") == "datanla"
    assert normalize_name("Khách sạn Ana Mandara Villas Đà Lạt") == "ana mandara villas"
    assert normalize_name("Truc Lam Zen Monastery") == normalize_name("Thiền viện Trúc Lâm")
    assert normalize_name("Linh Phuoc pagoda") == normalize_name("Chùa Linh Phước")
    assert normalize_name("Lang Biang") == normalize_name("LangBiang")


def test_guess_category():
    assert guess_category("Cafe de Dalat") == PlaceCategory.cafe
    assert guess_category("Khách sạn Sammy") == PlaceCategory.lodging
    assert guess_category("Thác Prenn") == PlaceCategory.nature


# ---------------- clean
def test_mask_pii():
    s = mask_pii("Liên hệ 0987 654 321 hoặc abc@mail.com xem https://x.vn/a")
    assert "[SĐT]" in s and "[EMAIL]" in s and "http" not in s


def test_clean_text_drops_boilerplate_and_learned_lines():
    md = "Nội dung hay\n\nXem thêm: bài khác\n\nDòng footer lặp\n\nĐoạn cuối"
    out = clean_text(md, {"Dòng footer lặp"})
    assert "Xem thêm" not in out and "footer" not in out and "Nội dung hay" in out


# ---------------- parse
def test_parse_mytour_fixture():
    doc, place = parse_mytour((FX / "mytour_vcafe.html").read_text(encoding="utf8"),
                              "https://mytour.vn/kham-pha/lam-ong/nha-hang-vcafe.html", NOW)
    assert doc and place
    assert place.name == "Nhà hàng Vcafe"
    assert "Đà Lạt" in place.address
    assert place.opening_hours.open_time == "08:00" and place.opening_hours.close_time == "22:00"
    assert place.category == "restaurant"


def test_parse_article_fixture_gives_markdown():
    doc = parse_article((FX / "dalat_travel_article.html").read_text(encoding="utf8"),
                        "https://dalat.travel/tour-ghep/", "dalat_travel", NOW)
    assert doc and doc.text_len > 500 and doc.doc_id


def test_canonical_url_strips_tracking_and_slash():
    assert canonical_url("https://A.com/x/?utm_source=fb#top") == "https://a.com/x"


# ---------------- dedup
def test_near_duplicate_detected_and_distinct_kept():
    base = " ".join(f"từ{i % 40} câu{i}" for i in range(300))
    near = base + " thêm một câu nhỏ ở cuối bài viết"
    other = " ".join(f"khác{i} nội{i * 3}" for i in range(300))
    docs = [_doc("a", base), _doc("b", near), _doc("c", other), _doc("d", base)]
    dup = find_duplicates(docs)
    assert set(dup) <= {"a", "b", "d"} and len(dup) == 2  # 2 bản trùng, 1 bản gốc còn lại
    assert "c" not in dup and "c" not in dup.values()
    assert jaccard(shingles(base), shingles(other)) < 0.1


# ---------------- resolve
def test_parse_price():
    assert parse_price("vé 50.000-80.000đ/người") == (50000, 80000)
    assert parse_price("khoảng 120k") == (120000, 120000)
    assert parse_price("miễn phí") == (None, None)


def test_index_exact_and_fuzzy_match():
    idx = Index()
    idx.add(Place(place_id="osm:1", name="Thác Datanla", name_normalized=normalize_name("Thác Datanla"),
                  category=PlaceCategory.nature))
    idx.add(Place(place_id="osm:2", name="Túi Mơ To Coffee", name_normalized=normalize_name("Túi Mơ To Coffee"),
                  category=PlaceCategory.cafe))
    assert idx.match(normalize_name("thác Datanla"), "nature")[0] == "osm:1"
    assert idx.match(normalize_name("Tui Mo To"), "cafe")[0] == "osm:2"
    assert idx.match(normalize_name("Quán Gió Lộng"), "cafe")[0] is None
