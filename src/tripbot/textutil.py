"""Tiện ích văn bản tiếng Việt: NFC, bỏ dấu, chuẩn hoá tên địa điểm, đoán loại địa điểm."""

from __future__ import annotations

import re
import unicodedata

from unidecode import unidecode

from tripbot.schemas import PlaceCategory

_WS = re.compile(r"[ \t\u00a0\u200b\ufeff]+")
_NL = re.compile(r"\n{3,}")


def nfc(text: str) -> str:
    """Unicode NFC: gộp dạng tổ hợp (a + ̀) thành ký tự dựng sẵn (à) để so khớp/tokenize nhất quán."""
    return unicodedata.normalize("NFC", text)


def tidy(text: str) -> str:
    text = nfc(text).replace("\r", "")
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _NL.sub("\n\n", text).strip()


# Tiền tố loại hình thường đứng trước tên riêng; bỏ đi để khớp "Quán Cà phê X" với "X".
_PREFIXES = [
    "quan ca phe", "ca phe", "cafe", "coffee", "quan an", "quan", "nha hang", "khach san", "hotel", "resort",
    "homestay", "villa", "biet thu", "thac", "ho", "chua", "thien vien", "nha tho", "vuon", "khu du lich",
    "khu", "diem du lich", "cong vien", "doi", "nui", "thung lung", "bao tang", "cho", "nha", "tiem", "tiem banh",
    "bar", "pub", "restaurant", "lounge", "bistro", "hostel", "guest house",
]
_PREFIXES.sort(key=len, reverse=True)
_PUNCT = re.compile(r"[^a-z0-9 ]+")
_SUFFIXES = [
    "zen monastery", "coffee", "cafe", "ca phe", "restaurant", "hotel", "resort", "homestay", "villa",
    "garden", "house", "bar", "pub", "lounge", "kitchen", "farm", "pagoda", "church", "monastery",
    "temple", "waterfall", "lake", "valley", "park", "hill", "market", "station", "palace", "museum",
]


def normalize_name(name: str) -> str:
    s = unidecode(nfc(name)).lower().replace("đ", "d")
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    changed = True
    while changed and s:
        changed = False
        for p in _PREFIXES:
            if s.startswith(p + " ") and len(s) > len(p) + 2:
                s = s[len(p) + 1 :]
                changed = True
                break
    s = re.sub(r"\b(da lat|dalat|tp|thanh pho)\b", " ", s)
    s = re.sub(r"\blang biang\b", "langbiang", s)
    s = _WS.sub(" ", s).strip()
    changed = True
    while changed:  # bỏ hậu tố loại hình: "Túi Mơ To Coffee" ~ "Túi Mơ To"
        changed = False
        for suf in _SUFFIXES:
            if s.endswith(" " + suf) and len(s) > len(suf) + 4:
                s = s[: -len(suf) - 1].strip()
                changed = True
    return s


_CAT_RULES: list[tuple[PlaceCategory, tuple[str, ...]]] = [
    (PlaceCategory.cafe, ("cafe", "ca phe", "coffee", "kafe", "tra sua", "tea house", "tiem tra")),
    (PlaceCategory.lodging, ("khach san", "hotel", "resort", "homestay", "villa", "biet thu", "hostel", "nha nghi",
                             "can ho", "bungalow", "guest house", "motel", "farmstay", "camp")),
    (PlaceCategory.bar, ("bar", "pub", "lounge", "club", "beer")),
    (PlaceCategory.restaurant, ("nha hang", "quan an", "quan ", "bun ", "pho ", "lau ", "nuong", "banh", "com ",
                                "bistro", "restaurant", "pizza", "bbq", "kitchen", "an vat", "kem ")),
    (PlaceCategory.nature, ("thac", "ho ", "nui", "doi ", "thung lung", "suoi", "rung", "deo", "vuon quoc gia",
                            "peak", "lake", "waterfall", "valley")),
    (PlaceCategory.religious, ("chua", "thien vien", "nha tho", "tu vien", "pagoda", "church", "cathedral", "thanh that")),
    (PlaceCategory.shopping, ("cho ", "sieu thi", "mall", "market", "shop", "cua hang", "tap hoa")),
    (PlaceCategory.entertainment, ("khu vui choi", "cong vien", "zoo", "thu cung", "rap chieu", "spa", "massage", "karaoke")),
    (PlaceCategory.attraction, ("vuon", "bao tang", "dinh", "cung", "ga ", "khu du lich", "diem du lich", "nha ", "lang ")),
]


def guess_category(name: str) -> PlaceCategory:
    s = " " + unidecode(nfc(name)).lower() + " "
    for cat, kws in _CAT_RULES:
        for kw in kws:
            if " " + kw.strip() + " " in s:
                return cat
    return PlaceCategory.other
