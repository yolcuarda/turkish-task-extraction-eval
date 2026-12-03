from planner.llm import call_structured, load_prompt
from planner.schemas import Extraction

PROMPT_VERSION = "extract_v1"


def extract_tasks(dump: str) -> Extraction:
    messages = [
        {"role": "system", "content": load_prompt(PROMPT_VERSION)},
        {"role": "user", "content": dump},
    ]
    return call_structured(messages, Extraction, purpose="extract", prompt_version=PROMPT_VERSION)


DUMPS = [
    "Pazartesi vize var, ağaçlar konusuna bakmam lazım. Cumaya kadar staj başvurusunu bitirmeliyim ama önce CV'yi güncellemem gerek. Bir ara da odayı toplarım.",
    "yarın akşam annemi aramam lazım, haftaya salı diş randevum var onu teyit etmeliyim. 15 aralığa kadar kira ödenecek",
    "3 gün sonra proje teslimi var, önce veri setini temizlemem sonra modeli eğitmem gerekiyor. ayrıca market alışverişi",
    "Bugün mutlaka faturayı yatır. Kassel'e mail at, cevap bekliyorlar. Erasmus belgelerini tara, mail'e eklemem gerekecek. Spor salonuna kayıt ol bir ara.",
    "perşembeye kadar makine öğrenmesi ödevi, ondan önce lineer cebir notlarına göz atmalıyım. hafta sonu arkadaşın doğum günü hediye al. kitabı kütüphaneye iade et ay sonu",
]


if __name__ == "__main__":
    for dump in DUMPS:
        print("=" * 60)
        print(dump)
        for t in extract_tasks(dump).tasks:
            print(f"  [{t.id}] {t.title} | deadline={t.deadline_text!r} | imp={t.importance} eff={t.effort} | dep={t.depends_on}")
