import unicodedata
from datetime import date, timedelta

import pytest

from planner.dates import pin_deadlines, resolve_deadline, resolve_tasks
from planner.schemas import Task

THURSDAY = date(2026, 12, 3)
MONDAY = date(2026, 12, 28)
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
RESOLVES = [
    ("bugün", date(2026, 12, 3)),
    ("yarın akşam", date(2026, 12, 4)),
    ("yarına kadar", date(2026, 12, 4)),
    ("yarından sonra", date(2026, 12, 5)),
    ("perşembe", date(2026, 12, 3)),
    ("PERŞEMBE", date(2026, 12, 3)),
    ("cuma", date(2026, 12, 4)),
    ("cumaya kadar", date(2026, 12, 4)),
    ("cumartesi", date(2026, 12, 5)),
    ("cumartesi'ye", date(2026, 12, 5)),
    ("pazar", date(2026, 12, 6)),
    ("pazartesiye", date(2026, 12, 7)),
    ("salı", date(2026, 12, 8)),
    ("çarşamba", date(2026, 12, 9)),
    ("haftaya pazartesi", date(2026, 12, 7)),
    ("haftaya salı", date(2026, 12, 8)),
    ("haftaya perşembe", date(2026, 12, 10)),
    ("haftaya pazar", date(2026, 12, 13)),
    ("3 gün sonra", date(2026, 12, 6)),
    ("iki gün içinde", date(2026, 12, 5)),
    ("10 gün sonra", date(2026, 12, 13)),
    ("15 Aralık", date(2026, 12, 15)),
    ("15 aralığa kadar", date(2026, 12, 15)),
    ("15.12", date(2026, 12, 15)),
    ("15/12", date(2026, 12, 15)),
    ("15.12.2026", date(2026, 12, 15)),
    ("1 aralık", date(2026, 12, 1)),
    ("5 Ocak", date(2027, 1, 5)),
    ("15 Haziran", date(2027, 6, 15)),
    ("3 Kasım", date(2026, 11, 3)),
    ("2 Kasım", date(2027, 11, 2)),
    ("Pazartesi vize var", date(2026, 12, 7)),
    ("Cumaya kadar staj başvurusunu bitirmeliyim", date(2026, 12, 4)),
    ("3 gün sonra proje teslimi var", date(2026, 12, 6)),
    ("Bugün mutlaka faturayı yatır.", date(2026, 12, 3)),
    ("öbür gün", date(2026, 12, 5)),
    ("gelecek hafta cuma", date(2026, 12, 11)),
    ("bu cuma akşam saat 5", date(2026, 12, 4)),
]


@pytest.mark.parametrize("text,expected", RESOLVES)
def test_resolves(text, expected):
    assert resolve_deadline(text, THURSDAY) == expected


@pytest.mark.parametrize("text,expected", RESOLVES)
def test_resolves_ascii_spelling(text, expected):
    assert resolve_deadline(text.translate(ASCII), THURSDAY) == expected


@pytest.mark.parametrize(
    "text",
    [
        "dün",
        "hafta sonu",
        "ay sonu",
        "",
        None,
        "bir ara",
        "pazarlama sunumu",
        "cumhuriyet bayramı",
        "31.02",
        "geçen cuma",
    ],
)
def test_unresolvable(text):
    assert resolve_deadline(text, THURSDAY) is None
    assert resolve_deadline(text and text.translate(ASCII), THURSDAY) is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("10 aralik ta", date(2026, 12, 10)),
        ("14 KASIM da", date(2026, 11, 14)),
        ("15 ARALIK", date(2026, 12, 15)),
        ("yarindan sonra", date(2026, 12, 5)),
        ("yarin ogleye kadar", date(2026, 12, 4)),
        ("onumuzdeki hafta carsamba", date(2026, 12, 9)),
    ],
)
def test_resolves_ascii_phrases(text, expected):
    assert resolve_deadline(text, THURSDAY) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("pazartesi", date(2026, 12, 28)),
        ("haftaya cuma", date(2027, 1, 8)),
        ("pazar", date(2027, 1, 3)),
    ],
)
def test_year_boundary(text, expected):
    assert resolve_deadline(text, MONDAY) == expected


FRIDAY = date(2026, 12, 4)


@pytest.mark.parametrize(
    "text,today,expected",
    [
        ("on beş gün sonra", FRIDAY, date(2026, 12, 19)),
        ("on iki gün içinde", FRIDAY, date(2026, 12, 16)),
        ("kırk beş gün sonra", FRIDAY, None),
        ("yarından sonraya kadar", FRIDAY, date(2026, 12, 6)),
        ("3 gün sonraya kadar", FRIDAY, date(2026, 12, 7)),
        ("saat 14.30, cuma", FRIDAY, date(2026, 12, 4)),
        ("saat 9.05'te cuma", FRIDAY, date(2026, 12, 4)),
        ("rapor v2.1 cuma", FRIDAY, date(2026, 12, 4)),
        ("1.5 gün içinde", FRIDAY, None),
        ("1.5 güne kadar", FRIDAY, None),
        ("18/12 gününe kadar", FRIDAY, date(2026, 12, 18)),
        ("18.12 günü", FRIDAY, date(2026, 12, 18)),
        ("18/12 gününden önce", FRIDAY, date(2026, 12, 18)),
        ("15 Aralık 2027", FRIDAY, date(2027, 12, 15)),
        ("15 aralık 2027'ye kadar", FRIDAY, date(2027, 12, 15)),
        ("kira 15.12.", FRIDAY, date(2026, 12, 15)),
        ("versiyon 1.2.3", FRIDAY, None),
        ("geçen haftaki cuma", FRIDAY, None),
        ("geçtiğimiz cuma", FRIDAY, None),
        ("3000000 gün sonra", FRIDAY, None),
        ("15 aralığına kadar", FRIDAY, date(2026, 12, 15)),
        ("salısı", FRIDAY, date(2026, 12, 8)),
        ("bugünkü", FRIDAY, date(2026, 12, 4)),
        ("haftaya bugün", FRIDAY, date(2026, 12, 11)),
        ("29 şubat", date(2027, 12, 1), date(2028, 2, 29)),
        ("20 aralık", date(2027, 1, 5), date(2026, 12, 20)),
        ("15.12.27", FRIDAY, date(2027, 12, 15)),
        ("15.12.28", FRIDAY, date(2028, 12, 15)),
        (unicodedata.normalize("NFD", "perşembe"), THURSDAY, THURSDAY),
    ],
)
def test_review_regressions(text, today, expected):
    assert resolve_deadline(text, today) == expected
    assert resolve_deadline(text.translate(ASCII), today) == expected


def make_task(task_id, deadline_text):
    return Task(
        id=task_id,
        title=f"t{task_id}",
        deadline_text=deadline_text,
        importance=2,
        effort="M",
        source_text="x",
    )


def test_resolve_tasks_none():
    result = resolve_tasks([make_task(1, None), make_task(2, "  ")], THURSDAY)
    assert [(r.deadline, r.deadline_status) for r in result] == [(None, "none")] * 2


def test_resolve_tasks_resolved():
    result = resolve_tasks([make_task(1, "yarın")], THURSDAY)
    assert result[0].deadline == date(2026, 12, 4)
    assert result[0].deadline_status == "resolved"
    assert result[0].title == "t1"


def test_resolve_tasks_unresolved():
    result = resolve_tasks([make_task(1, "bir ara")], THURSDAY)
    assert result[0].deadline is None
    assert result[0].deadline_status == "unresolved"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("hafta cuma", date(2026, 12, 11)),
        ("hafta perşembe", date(2026, 12, 10)),
        ("bu hafta cuma", date(2026, 12, 4)),
        ("her hafta cuma", date(2026, 12, 4)),
        ("geçen hafta cuma", None),
    ],
)
def test_week_without_ya_means_next_week(text, expected):
    assert resolve_deadline(text, THURSDAY) == expected
    assert resolve_deadline(text.translate(ASCII), THURSDAY) == expected


@pytest.mark.parametrize(
    "text",
    ["1.5 saat içinde", "1.5 saat önce", "2.5 saat", "2.5 saatlik", "3/4'ünü", "1/2'si", "2/3'ünde", "1.5 hafta", "2.5 milyon", "1.5 yıl", "4.5 km",
     "1.5-2 saat", "2.5-3 gün", "1.5 sayfa", "24/7", "3/4'ü", "1/10'u", "1.5 ya da 2 saat", "2.5 ya da 3 gün", "1.10 lira", "10.12 kg", "10.12 saat",
     "15.12 hafta sonra", "24/7 açık"],
)
def test_quantities_are_not_dates(text):
    assert resolve_deadline(text, THURSDAY) is None
    assert resolve_deadline(text.translate(ASCII), THURSDAY) is None


@pytest.mark.parametrize(
    "text",
    [
        "15.12 saat 14.00",
        "15.12 saat beşte",
        "15.12 saat on ikide",
        "15.12.2026 saat beşte",
        "15.12.2026 yılı",
        "15.12 hafta sonu",
        "15.12 yıl sonu",
        "15.12 yılbaşı",
        "15/12'de",
        "15.12'ye kadar",
        "15.12 haftasında",
        "15.12 ayın son işi",
        "15/12 katılım",
    ],
)
def test_dates_next_to_unit_like_words(text):
    assert resolve_deadline(text, THURSDAY) == date(2026, 12, 15)
    assert resolve_deadline(text.translate(ASCII), THURSDAY) == date(2026, 12, 15)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("bu akşam", date(2026, 12, 3)),
        ("bu gece", date(2026, 12, 3)),
        ("akşama kadar", date(2026, 12, 3)),
        ("akşama", date(2026, 12, 3)),
        ("en geç akşama kadar", date(2026, 12, 3)),
        ("yarın akşama kadar", date(2026, 12, 4)),
        ("cuma akşama kadar", date(2026, 12, 4)),
        ("hafta cuma akşama kadar", date(2026, 12, 11)),
        ("haftaya", date(2026, 12, 10)),
        ("haftaya kadar", date(2026, 12, 10)),
        ("haftaya sonu", None),
        ("2 hafta sonra", date(2026, 12, 17)),
        ("iki hafta içinde", date(2026, 12, 17)),
        ("bir haftaya kadar", date(2026, 12, 10)),
        ("1.5 hafta sonra", None),
    ],
)
def test_time_of_day_and_week_offsets(text, expected):
    assert resolve_deadline(text, THURSDAY) == expected
    assert resolve_deadline(text.translate(ASCII), THURSDAY) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("geçen 2 hafta içinde", None),
        ("geçen 3 gün içinde", None),
        ("geçen haftanın cuması", None),
        ("geçtiğimiz hafta cuma", None),
        ("öbür hafta cuma", None),
        ("gelecek haftanın cuması", date(2026, 12, 11)),
        ("önümüzdeki haftaki salı", date(2026, 12, 8)),
        ("1 hafta sonra cuma", date(2026, 12, 11)),
        ("2 hafta sonra cuma", date(2026, 12, 18)),
        ("iki hafta sonraki salı günü", date(2026, 12, 15)),
        ("2 hafta sonra", date(2026, 12, 17)),
    ],
)
def test_other_weeks(text, expected):
    assert resolve_deadline(text, THURSDAY) == expected
    assert resolve_deadline(text.translate(ASCII), THURSDAY) == expected


@pytest.mark.parametrize(
    "text",
    ["5.1", "5/1", "5.1.", "5.1'e kadar", "5.1 e kadar", "5/1'de", "5.1 günü", "5.1 akşamı", "5.1 saat 14.00", "5.1 saat beşte",
     "5.1 salı", "5.1.2027", "5.1.27 sabahı", "en geç 5.1", "5.1 itibarıyla", "5.1 öncesi", "5.1 son gün", "5.1 son teslim"],
)
def test_one_digit_month_is_a_date_in_date_context(text):
    assert resolve_deadline(text, THURSDAY) == date(2027, 1, 5)
    assert resolve_deadline(text.translate(ASCII), THURSDAY) == date(2027, 1, 5)


@pytest.mark.parametrize("text", ["24/7'ye kadar", "24/7 saat 14.00", "24.7", "24/7/2027"])
def test_24_7_is_a_date_when_context_says_so(text):
    assert resolve_deadline(text, THURSDAY) == date(2027, 7, 24)


def test_new_year_phrase_with_one_digit_month():
    assert resolve_deadline("1.1 yılbaşı", THURSDAY) == date(2027, 1, 1)


def test_pinned_deadline_is_the_same_date_on_any_later_day():
    task = Task(id=1, title="x", deadline_text="yarın", importance=2, effort="M", source_text="x")
    for n in range(800):
        day = date(2026, 1, 1) + timedelta(days=n)
        [pinned] = pin_deadlines([task], day)
        assert resolve_deadline(pinned.deadline_text, day + timedelta(days=400)) == day + timedelta(days=1)


@pytest.mark.parametrize("text", [None, "ayın 15'i", "en kısa zamanda"])
def test_deadline_that_cannot_be_resolved_is_kept_as_written(text):
    task = Task(id=1, title="x", deadline_text=text, importance=2, effort="M", source_text="x")
    assert pin_deadlines([task], date(2026, 12, 30)) == [task]
