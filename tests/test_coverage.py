import pytest

from planner.coverage import check_coverage, split_sentences
from planner.schemas import Task


def task(source, title="iş", i=1):
    return Task(id=i, title=title, deadline_text=None, importance=2, effort="M", source_text=source)


@pytest.mark.parametrize(
    "dump,expected",
    [
        ("Kirayı öde. Süt al!  Annemi ara?", ["Kirayı öde.", "Süt al!", "Annemi ara?"]),
        ("süt al\nkirayı öde\n\nannemi ara", ["süt al", "kirayı öde", "annemi ara"]),
        ("- süt al\n* kirayı öde\n• annemi ara", ["süt al", "kirayı öde", "annemi ara"]),
        ("1. Süt al\n2. Kirayı öde", ["Süt al", "Kirayı öde"]),
        ("15.12 ye kadar formu ver. 1.5 saat sürer.", ["15.12 ye kadar formu ver.", "1.5 saat sürer."]),
        ("Kitabın 5. bölümünü oku. Saat 5. Sonra çık.", ["Kitabın 5. bölümünü oku.", "Saat 5.", "Sonra çık."]),
        ("Dr. Ayşe'yi ara. Kalem, defter vb. al.", ["Dr. Ayşe'yi ara.", "Kalem, defter vb. al."]),
        ("Süt, ekmek vs. Annemi ara.", ["Süt, ekmek vs.", "Annemi ara."]),
        ("Formu ver (acil). Süt al.", ["Formu ver (acil).", "Süt al."]),
        ("süt al kirayı öde annemi ara", ["süt al kirayı öde annemi ara"]),
        ("  \n ... \n 12 \n", []),
    ],
)
def test_split_sentences(dump, expected):
    assert split_sentences(dump) == expected


def test_sentence_without_a_task_is_reported():
    dump = "Haftaya cuma diş randevum var. Bu akşam çamaşır yıka. 2 hafta sonra sunum var, 1.5 saat sürecek. 5 Ocak'ta kirayı öde."
    tasks = [task("Bu akşam çamaşır yıka."), task("2 hafta sonra sunum var, 1.5 saat sürecek."), task("5 Ocak'ta kirayı öde.")]
    assert check_coverage(dump, tasks) == (["Haftaya cuma diş randevum var."], [])


def test_shared_time_words_do_not_hide_a_lost_sentence():
    dump = "Haftaya cuma vergi borcunu yatır. Haftaya cuma kuzeni karşıla."
    assert check_coverage(dump, [task("Haftaya cuma vergi borcunu yatır.")]) == (["Haftaya cuma kuzeni karşıla."], [])


@pytest.mark.parametrize("source", ["Hafta cuma vergi borcunu yatır", "haftaya cuma vergi borcunu yatir.", "vergi borcunu yatırmak"])
def test_source_text_does_not_have_to_be_verbatim(source):
    dump = "Haftaya cuma vergi borcunu yatır. Bisikleti sat."
    assert check_coverage(dump, [task(source), task("Bisikleti sat.")]) == ([], [])


def test_one_source_text_can_cover_several_sentences():
    dump = "Kargo geldi. Şubeden teslim al. Bisikleti sat."
    assert check_coverage(dump, [task("Kargo geldi. Şubeden teslim al.")]) == (["Bisikleti sat."], [])


def test_blank_source_text_falls_back_to_title():
    assert check_coverage("Bisikleti sat. Süt al.", [task("", "Bisikleti sat")]) == (["Süt al."], [])


@pytest.mark.parametrize(
    "sentence",
    [
        "Salı günü jüri var, ondan önce posteri bastırmam lazım.",
        "Pasaport başvurusu yap ama önce fotoğraf çektir.",
        "Önce halıyı süpür sonra camları sil.",
        "Bileti almadan önce izin iste.",
    ],
)
def test_ordered_pair_with_one_task_is_reported(sentence):
    assert check_coverage(sentence, [task(sentence)]) == ([], [sentence])
    assert check_coverage(sentence, [task(sentence), task(sentence, i=2)]) == ([], [])


def test_sequence_word_alone_is_not_a_pair():
    dump = "Raporu yolla. Yolladıktan sonra faturayı kes. 3 gün sonra bisikleti sat."
    tasks = [task("Raporu yolla."), task("Yolladıktan sonra faturayı kes."), task("3 gün sonra bisikleti sat.")]
    assert check_coverage(dump, tasks) == ([], [])


@pytest.mark.parametrize("sentence", ["Cumadan önce raporu bitir.", "Cuma'dan önce raporu bitir.", "Pazartesiden önce raporu bitir."])
def test_before_a_weekday_is_a_deadline_not_a_pair(sentence):
    assert check_coverage(sentence, [task(sentence)]) == ([], [])


def test_no_tasks_reports_every_sentence():
    assert check_coverage("Selam. Nasılsın?", []) == (["Selam.", "Nasılsın?"], [])
    assert check_coverage("", []) == ([], [])
    assert check_coverage("", [task("Süt al")]) == ([], [])
