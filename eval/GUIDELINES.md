# Golden etiketleme kuralları (H1 onaylı, 2026-12-04)

Bu dosya M2 golden setinin nasıl etiketleneceğini tanımlar. Taslağı M2-W1 üretir, Arda düzeltir. Kurallar `prompts/extract_v1.md` ile tutarlıdır; bilinçli sapmalar bölüm 10'da.

## 0. Format

Her dump bir `eval/golden/dump_XX.json` dosyasıdır (`eval/schema.py` → `GoldenDump`):

- `id`: `dump_XX`
- `today`: ISO tarih, dump'a özel sabit. Haftanın farklı günleri ve yıl sonu (28–31 Aralık) kullanılır.
- `dump`: ham Türkçe metin.
- `tasks`: `Task` alanları + `deadline` (gold tarih, ISO veya `null`).
- `order`: golden sıra, eşitlik grupları listesi (`list[list[int]]`). Bkz. bölüm 8.

## 1. Kirlenme (contamination) kuralı

Golden dump'lar aşağıdaki işleri (aynı nesne, aynı eylem) içermez:

- `extract_v1.md` few-shot örnekleri: sunum/slayt, kargo teslim alma, pencere silme, rapor bitirme, dişçi, fizik sınavı/dinamik, kira, şablon/dosya yükleme, dolap düzenleme.
- M1 smoke test dump'ları (`planner/extract.py` `DUMPS`): vize/ağaçlar, staj başvurusu/CV, oda toplama, anneyi arama, diş randevusu, kira, proje teslimi/veri seti/model eğitimi, market alışverişi, fatura yatırma, Kassel/Erasmus maili ve belgeleri, spor salonu kaydı, makine öğrenmesi ödevi/lineer cebir, doğum günü hediyesi, kütüphane kitabı iadesi.
- M2 ablation için yazılacak yeni few-shot örnekleri golden'dan seçilmez.

Zaman ifadeleri ve kalıplar ("cumaya kadar", "ondan önce", "bir ara") serbesttir; yasak olan aynı işin tekrar kullanılması. Gerçek kişi, kurum, telefon, adres yok.

## 2. Ayrı iş mi, alt adım mı

Temel soru: **Bu madde, dump'taki başka bir işi bitirmek için mi yapılıyor?**

- Evet ve metinde sıralama kelimesi yok → alt adım. Ana işle **tek task** olur; `source_text` iki parçayı da kapsar. "X için gerekli/lazım" da bu gruptadır.
- `source_text` dump'tan birebir kopyadır. Parçalar bitişik değilse (alt adım veya tekrar başka cümlede) aralarına ` … ` (boşluk, U+2026, boşluk) konur; her parça dump'ta birebir geçer.
- Hayır, kendi başına bir sonucu var → **ayrı task**.
- İstisna (extract_v1 kural 2): metin iki işi açıkça `önce`, `ondan önce`, `sonra`, `-meden önce`, `-dikten sonra` ile sıralıyorsa **iki task + depends_on**. Bu istisna, ikinci madde aslında alt adım olsa bile geçerlidir. Kelime kuralı yargıyı ezer; etiketçiler arası tutarlılık için böyle.

| Dump parçası | Golden | Neden |
|---|---|---|
| "Kimya vizesi salı, asitler bazlar konusunu bitirmem lazım" | 1 task: "Kimya vizesine çalış" | konu, vizenin alt adımı |
| "Kimya vizesi için asitler bazlar notları gerekli" | 1 task | `için` → alt adım |
| "Kimya vizesine çalış, ama önce asitler bazlar notlarını arkadaştan al" | 2 task, vize → notlar | `önce` istisnası |
| "Noterden vekaletname al ve bisikleti tamirciye götür" | 2 task | aynı cümle, ilgisiz iki iş |
| "Eczane: vitamin, yara bandı, el kremi" | 1 task: "Eczaneden alışveriş yap" | tek çıkışta yapılan liste |
| "Bankaya gidip hesap özeti al. … Bankaya da uğramam lazım bu arada" | 1 task | aynı iş iki kez anılmış |
| "Pazartesi istatistik vizesi var" | 1 task: "İstatistik vizesine çalış" | olay, kullanıcıdan eylem gerektiriyor |
| "Perşembe ofiste toplantı var, sunacağım" | 1 task: "Toplantı sunumunu hazırla" | olay + eylem |
| "Kuzenim cumartesi geliyor" | task yok | eylem yok, bilgi |
| "Kuzenim cumartesi geliyor, misafir yatağını hazırla" | 1 task: "Misafir yatağını hazırla", deadline "cumartesi" | eylem var |
| "Bir ara bisikletin zincirini yağla" | 1 task | belirsiz/düşük öncelikli işler de iştir |
| "Çok yorgunum, hiçbir şey yetişmeyecek" | task yok | duygu, eylem yok |

`title`: kısa Türkçe eylem cümlesi, deadline içermez, ana isim korunur ("Çalış" değil "İstatistik vizesine çalış"). Eşleştirme e5 ile title üzerinden yapıldığı için ayırt edici isim şart.

## 3. deadline_text

Metindeki zaman ifadesinin **birebir kopyası** (harf, büyük/küçük harf, ek aynen). Metrik casefold + strip eşitliği olduğu için span kuralı deterministik olmalı:

**Span kuralı:** ilk zaman kelimesinden (gün adı, tarih, `bugün/yarın/haftaya/gelecek hafta/N gün`) başlar, bitişik zaman parçalarıyla biter: `günü`, gün bölümü (`sabah`, `akşam`, `öğlen`), saat (`saat 5'te`), `kadar`, `içinde`, `sonra` (sayı ifadesinde). Öndeki niteleyiciler (`en geç`, `mutlaka`, `ancak`) dahil edilmez.

| Metin | deadline_text |
|---|---|
| "Cuma günü teslim" | `Cuma günü` |
| "cumaya kadar bitir" | `cumaya kadar` |
| "yarın sabah ara" | `yarın sabah` |
| "yarın saat 5'te randevu" | `yarın saat 5'te` |
| "en geç perşembe gönder" | `perşembe` |
| "15 aralığa kadar servise bırak" | `15 aralığa kadar` |
| "3 gün içinde dönüş yap" | `3 gün içinde` |
| "haftaya çarşamba" | `haftaya çarşamba` |
| "hafta sonuna kadar" | `hafta sonuna kadar` |
| "Mutlaka yarın harcı yatır" | `yarın` |
| "ondan önce notları…" | `null` (sıralama, deadline değil) |
| "bir ara", "yakında", "en kısa sürede", "boş vaktimde" | `null` (zaman noktası değil) |

Özel durumlar:

- **Bir ifade iki işe ait:** "Yarın bankaya git ve noterden belgeyi al" → iki task da `Yarın` alır. Bu durumda ikinci task'ın `deadline_text`'i kendi `source_text`'inde geçmeyebilir; dump'ta geçmesi yeterli.
- **Bir işte iki ifade:** son kabul edilebilir tarih seçilir; `en geç` işaretli olan varsa o. "Ödevi yarın ya da en geç cuma gönder" → `cuma`.
- **Olaydan gelen deadline:** "Pazartesi vize var, çalışmam lazım" → çalışma task'ı `Pazartesi` alır.
- Kapsam dışı ifadeler (`hafta sonu`, `ay sonu`) de birebir kopyalanır; tarih hesabı bölüm 4'te.

## 4. Gold deadline (tarih)

Tarih **elle**, PLAN.md bölüm 0'daki kurallarla hesaplanır. `planner/dates.py` ile üretilmez ve onunla "düzeltilmez"; yoksa izole date metriği kodu kendisiyle test eder. Etiketleme bittikten sonra `dates.py` ile fark listesi çıkarılabilir; her fark elle tekrar kontrol edilir, otomatik üzerine yazılmaz.

| Durum | gold deadline | Örnek (today = 2026-12-09 Çarşamba) |
|---|---|---|
| Kapsam içi | gerçek tarih | `cumaya kadar` → 2026-12-11; `haftaya pazartesi` → 2026-12-14 |
| Bugünün gün adı | bugün | `çarşamba` → 2026-12-09 |
| Kapsam içi, bozuk yazım (ASCII, typo) | **gerçek tarih** | `persembe` → 2026-12-10; `cumaya kdr` → 2026-12-11 |
| Kapsam dışı (tasarım gereği) | `null` | `hafta sonu`, `ay sonu`, `dün`, `geçen hafta` |
| Mutlak, yılsız | today − 30 kuralı | today = 2026-12-03: `3 Kasım` → 2026-11-03 (gecikmiş), `2 Kasım` → 2027-11-02 |
| deadline_text null | `null` | |

Kapsam içi ama bozuk yazım bilerek gerçek tarih alır: sistemin bu vakayı kaçırması uçtan uca metrikte görünmeli (NOTES: ASCII sıklığı ölçülecek).

## 5. Önem (importance)

Önem, deadline yakınlığını **içermez**. Aciliyeti ranking hesaplar; önem ona ikinci kez eklenirse yakın deadline'lı işler iki kez sayılır.

- **3:** açık aciliyet kelimesi (`mutlaka`, `acil`, `kesin`, `şart`), sınav/vize/final/quiz, iş mülakatı/görüşmesi, resmi teslim veya başvuru, gecikmesi ceza veya hak kaybı doğuran ödeme/yenileme (harç, vergi, abonelik, sigorta poliçesi, kimlik kartı/pasaport gibi resmi kimlik belgeleri). Ceza veya hak kaybı olmayan belge/kart yenileme (öğrenci kimliği, ofis kartı) 2'dir. Resmi evrak teslimi veya alımı (yurt, burs evrakı, öğrenci belgesi) ve hayatı etkileyen başvurular (ehliyet sınavı, pasaport) 3'tür; ders içi imza/onay işleri (laboratuvar defteri imzalatma) 2'dir.
- **1:** açık düşüklük işareti (`bir ara`, `ayrıca`, `vakit olursa`, `boşta kalırsam`, `üşenmezsem`).
- **2:** diğer her şey (varsayılan).

Ön koşul task (depends_on hedefi) kendi önemini alır; ana işin önemini miras almaz. Miras ranking'in işi.

## 6. Efor (effort)

Tipik bir öğrencinin süresi. Kesin sınırlar:

- **S:** ≤ 1 saat (telefon, mail, ödeme, kısa alışveriş, bir yere bir şey bırakma).
- **M:** 1–6 saat (tek konu çalışma, ödev, doktor randevusu yol dahil, sunum hazırlığı, ev temizliği).
- **L:** > 6 saat (bütün ders sınavı, proje, taşınma, çok bölümlü rapor).

Metinde süre geçiyorsa o kullanılır ("2 saatlik iş" → M). Belirsizse M.

## 7. depends_on

- Yalnızca açık sıralama işaretiyle: `önce`, `ondan önce`, `sonra`, `-meden önce`, `-dikten sonra`. `için gerekli` işaret değildir (bölüm 2: alt adım, tek task).
- Yön: liste, **bu task'tan önce bitmesi gereken** id'leri tutar. "A yap, ondan önce B yap" → A.depends_on = [B]. "Önce B, sonra A" → A.depends_on = [B]. "A yapmalıyım ama önce B" → önce B, sonra A: A.depends_on = [B]. "A yapmadan önce B" → A.depends_on = [B].
- Alt alta/sırayla yazılmış olmak bağımlılık değildir.
- Mantıksal ama işaretsiz bağımlılık etiketlenmez ("Konser bileti al. Cumartesi konsere git." → bağımlılık yok).
- Yalnızca doğrudan bağımlılık; geçişli kenar eklenmez.

## 8. Golden sıra (order)

Golden sıra **insan yargısıdır**, `rank_tasks` çıktısı değildir. Ranking'i gold alanlarla çalıştırıp sıra üretmek Kendall tau'nun "golden alanlarla" varyantını otomatik 1.0 yapar ve metriği anlamsızlaştırır. M2-W1 taslak sırayı `rank_tasks` ile üretmez ve kontrol etmez; Arda düzeltirken de ranking çıktısına bakmaz.

Soru: **"`today` sabahı bu listeye bakıyorum; işleri hangi sırayla ele alırım?"**

- Format: eşitlik grupları listesi. `[[2], [3], [4, 5, 7], [6]]` → 2 önce, sonra 3, sonra 4/5/7 aralarında fark yok, sonra 6. Her id tam bir kez geçer.
- Eşitlik grubu yalnızca gerçekten ayırt edilemeyen işler için. Bir tercih varsa ayrı grup.
- Sert kısıt: gold `depends_on` asla ihlal edilmez. Bağımlı olunan iş, bağımlı işten **daha önceki** bir gruptadır (aynı grupta olamaz).
- Gecikmiş işler önce.
- Sonrası yargı: deadline'a kalan süre, eforun o süreye sığması, önem. Kapsam dışı ifadeler insan gibi okunur ("hafta sonu" bu hafta sonudur), çünkü sistemin bunu bilmemesinin maliyeti ölçülmek isteniyor.

## 9. Tam örnek

Kirlenme kuralına uygun, smoke test ve few-shot'larla çakışmaz.

```json
{
  "id": "dump_example",
  "today": "2026-12-09",
  "dump": "Cumaya kadar algoritma ödevini teslim etmem lazım, ondan önce hocaya mail atıp 3. soruyu sormam gerek. Mutlaka yarın öğrenim harcını yatır. Haftaya pazartesi göz doktoru randevum var. Laptopu 15 aralığa kadar servise bırak. Bir ara bisikletin lastiğini şişir. Eczane: vitamin, yara bandı, el kremi. Veritabanı vizesi persembe, normalizasyon konusunu tekrar etmem lazım. Hafta sonu balkonu temizle.",
  "tasks": [
    {"id": 1, "title": "Algoritma ödevini teslim et", "deadline_text": "Cumaya kadar", "deadline": "2026-12-11", "importance": 3, "effort": "M", "depends_on": [2], "source_text": "Cumaya kadar algoritma ödevini teslim etmem lazım,"},
    {"id": 2, "title": "Hocaya ödev sorusunu mail at", "deadline_text": null, "deadline": null, "importance": 2, "effort": "S", "depends_on": [], "source_text": "ondan önce hocaya mail atıp 3. soruyu sormam gerek."},
    {"id": 3, "title": "Öğrenim harcını yatır", "deadline_text": "yarın", "deadline": "2026-12-10", "importance": 3, "effort": "S", "depends_on": [], "source_text": "Mutlaka yarın öğrenim harcını yatır."},
    {"id": 4, "title": "Göz doktoru randevusuna git", "deadline_text": "Haftaya pazartesi", "deadline": "2026-12-14", "importance": 2, "effort": "M", "depends_on": [], "source_text": "Haftaya pazartesi göz doktoru randevum var."},
    {"id": 5, "title": "Laptopu servise bırak", "deadline_text": "15 aralığa kadar", "deadline": "2026-12-15", "importance": 2, "effort": "S", "depends_on": [], "source_text": "Laptopu 15 aralığa kadar servise bırak."},
    {"id": 6, "title": "Bisiklet lastiğini şişir", "deadline_text": null, "deadline": null, "importance": 1, "effort": "S", "depends_on": [], "source_text": "Bir ara bisikletin lastiğini şişir."},
    {"id": 7, "title": "Eczaneden alışveriş yap", "deadline_text": null, "deadline": null, "importance": 2, "effort": "S", "depends_on": [], "source_text": "Eczane: vitamin, yara bandı, el kremi."},
    {"id": 8, "title": "Veritabanı vizesine çalış", "deadline_text": "persembe", "deadline": "2026-12-10", "importance": 3, "effort": "M", "depends_on": [], "source_text": "Veritabanı vizesi persembe, normalizasyon konusunu tekrar etmem lazım."},
    {"id": 9, "title": "Balkonu temizle", "deadline_text": "Hafta sonu", "deadline": null, "importance": 2, "effort": "M", "depends_on": [], "source_text": "Hafta sonu balkonu temizle."}
  ],
  "order": [[2], [3], [8], [1], [9], [4, 5, 7], [6]]
}
```

Bu örnekte kullanılan kurallar:

- 1↔2: `ondan önce` istisnası → iki task, 1 → 2. Task 2'nin önemi 2 (miras yok); sırada 1'den önceki grupta.
- 3: `Mutlaka` span'e girmez, önem 3'ün kaynağıdır.
- 4: olay + eylem → task; doktor yol dahil 1–6 saat → M.
- 7: liste tek task.
- 8: normalizasyon alt adım → tek task; ASCII `persembe` gerçek tarih alır.
- 9: `Hafta sonu` kopyalanır, gold tarih `null`. Sırada insan gibi okunur (12–13 Aralık), bu yüzden 4'ten önce.
- 2 en başta: 5 dakikalık iş, cevabı beklemek gerekiyor, 1 ona bağlı. 4 / 5 / 7 eşitlik grubu.

## 10. H1 kararları ve bilinen sapmalar

1. `için gerekli` → alt adım, tek task. extract_v1 kural 8 bunu bağımlılık işareti sayıyor; çelişki `extract_v2`'de giderilir, v1 yerinde değiştirilmez.
2. Golden sıra eşitlik grupları ile (`list[list[int]]`); tau-b eşitlikleri doğrudan kullanır.
3. İşaretsiz mantıksal bağımlılık etiketlenmez (prompt ile tutarlı).
4. extract_v1 few-shot 1'de "Dişçiye telefon aç" işaretsiz olduğu hâlde önem 1; bu kurallarla 2. Few-shot düzeltmesi v2'ye.
5. Kendall tau kendi implementasyonu; scipy yalnızca testte oracle olarak kullanılır (sentence-transformers ile transitif kurulu).

## 11. Hafıza seti (M4)

- `eval/memory/records.jsonl`: 60 sentetik kayıt (`MemoryRecord`): tamamlanan iş, nasıl başlandığı, `helpful` (👍/👎). Kişisel veri yok.
- `eval/memory/queries.jsonl`: 60 yeni iş (`MemoryQuery`); 45'i golden işlerden, 15'i yeni yazıldı. `relevant`: doğru kayıtların id'leri.
- Doğru kayıt kuralı, ikisi birden: (1) eski iş yeni işle benzer türde, (2) eski işin başlangıcı yeni işte de ilk adım olarak kullanılabiliyor. Aynı kelimenin geçmesi yetmez; "15 dakikalık sayaç kur" gibi her işe uyan yöntemler yalnızca benzer türde işte sayılır.
- 👎 kayıtlar da doğru kayıt sayılır: neyin işe yaramadığını bilmek de yardımdır.
- Sınır örnekleri (Arda): deney raporunun başlıkları kitap özetine kalıp olmaz (hayır); gardıroptaki üç yığın yöntemi gereksiz dosyalara uyar (evet); kargo için kimliği çantaya koymak paltoyu almaya yardım etmez (hayır); mutfak dolabını temizlerken sayaç kurmak çekmece düzenlemeye uymaz (hayır); montu akşamdan kapının yanına asmak matkabı geri vermeye uyar, çünkü önemli olan asmak değil eşyayı çıkarken görülecek yere koymaktır (evet).
- 11 sorgunun doğru kaydı yok. Recall'a girmezler; aramanın ilgisiz kayıt getirmesini ölçerler.
- Bölme: 20 dev (16 cevaplı, 4 cevapsız), 40 test (33 cevaplı, 7 cevapsız). Aynı kaydı paylaşan sorgular aynı tarafta (22 grup, en büyüğü 12 sorgu). Doğru kayıtlarının başlığıyla ortak kelimesi olmayan sorgular iki tarafa orantılı dağıtıldı. Seed 0: bu koşulları sağlayan ilk seed. Bölmeden sonra 26 numaralı sorgudan bir kayıt çıkarıldı; bölme değişmedi.
- Aynı gruptaki sorgular bağımsız değildir; güven aralığı sorgular değil gruplar üzerinden hesaplanır.
- Etiketler ve bölme, hiçbir arama çalıştırılmadan yazıldı. Ayarlar dev'de seçilir, test bir kez ölçülür.
- Ayar seçimi (dev, 16 cevaplı sorgu, 12 grup): ana sayı recall@3. Kural ölçümden önce kondu: başlangıç ayarı `query:`/`passage:` ve yalnızca başlık; başka ayara ancak açık farkla öne geçerse geçilir. Hiçbiri öne geçmedi, başlangıç ayarı kaldı. Komut: `python -m eval.run_memory_eval`, sonuç: `eval/memory/dev_results.json`.
- Test'te yalnızca bu ayar, kelime örtüşmesiyle recall@3 üzerinden bir kez karşılaştırılır. Kelime örtüşmesinde eşit puanlı kayıtlar 1000 rastgele sırada denenir, ortalaması alınır.
- `guide_v2` örnekleri bu kayıtlardan ve sorgulardan seçilmez.
- Rehbere en benzer 3 kayıt verilir (`[memory] top_k`). Sayı, rehber çıktıları görülmeden sabitlendi. Dev'de ilk 3'e gelen 48 kayıttan 12'si doğru olduğu için `guide_v2` ilgisiz kaydı yok saymayı söyler. Benzerlik puanı modele verilmez. 👎 kayıtlar "bu başlangıç işe yaramadı" bilgisiyle verilir.
- `guide_v2` = `guide_v1` + hafıza kuralları; hafıza boşsa `guide_v1` aynen çalışır.
- `guide_v2` metni yalnızca 20 dev sorgusunda, `gemma3:4b` ile seçildi. İki sayı gözle, tek kişiyle, yalnızca ilk adıma bakılarak sayıldı. Sızıntı: ilgisiz kayıttan gelen ilk adım (20 sorguda). Kullanma: doğru kaydın yöntemini alan ilk adım (ilk 3'te doğru kaydı olan 11 sorguda).
- Denenen üç metnin sızıntı / kullanma sayısı: 4 / 6, 2 / 3, 3 / 4. Üçüncüde kayıtların üstündeki başlık satırı da değişti. Seçim kuralı ilk iki çıktı görüldükten sonra, üçüncüden önce kondu: en az sızıntı, eşitlikte daha çok kullanma. İkinci metin seçildi; farklar küçük.
- Seçilen metin, sızıntı / kullanma: `gemma3:4b` 2 / 3, `qwen2.5:7b` 4 / 6, `gpt-oss-120b` 1 / 10. Hafızasız `guide_v1` üç modelde de 0 / 0. Asıl karşılaştırma judge ile yapılacak.
- Bu sızıntı sayıları 60 kayıtlı hafıza içindir; gerçek hafıza tek kayıtla başlar. Tek kayıtla (`gemma3:4b`, seçilen metin; önceden seçilen 1, 21 ve 41 numaralı kayıtlar ayrı ayrı, doğru oldukları dev sorguları hariç) 58 ilk adımın 21'i ilgisiz kayıttan geldi: 10/18, 2/20, 9/20. Gözle sayıldı.
- İlgisiz kayıt süzgeci (dev). Adaylar: A = puan sınırı, B = `gemma3:4b`'ye her kayıt için "aynı tür iş mi ve bu şekilde başlanabilir mi" sorusu (iki metin), A+B. Kural ölçümden önce kondu: ilk 3'teki 12 doğru kaydın en az 9'unu tutmayan elenir; kalanlardan ilgisiz kaydı en az geçiren seçilir (48 ilk-3 + 58 tek kayıt = 106); 10'dan az fark küçük sayılır, basit olan kazanır.
- Tutulan doğru / geçen ilgisiz: süzgeçsiz 12 / 106, A 12 / 38, B 6 / 3 ve 5 / 11, A+B 6 / 3 ve 5 / 8. Yalnızca A kuralı geçti ve seçildi (`[memory] min_score`).
- Sınır = ilk 3'e giren doğru kayıtların en düşük puanı (0,8285), bu yüzden A'nın 12/12'si tanım gereğidir. Sorgu grupları sırayla dışarıda bırakılınca 11/12 kalıyor. Sınır 32 doğru çiftin 19'unu tutar. Komut: `python -m eval.run_memory_eval`; embedding modeli değişirse yeniden ölçülür.
- Sınırdan sonra (`gemma3:4b`, aynı sayım): tek kayıtla sızıntı 21/58'den 0/58'e indi; 60 kayıtla ölçülebilir fark yok (sızıntı 2/20, önce de 2/20). Sınır 20 işin 7'sinde modele giden kayıtları değiştirdi; girdisi aynı kalan 13 işin 5'inde de ilk adım değişti, yani küçük farklar koşudan koşuya oynamadır. Hafıza büyüdükçe sınır zayıflar: iş başına giden ilgisiz kayıt 1, 10, 20 ve 60 kayıtlı hafızada 0,09, 0,89, 1,36 ve 1,80 (sınırsız 0,97, 2,80, 2,66 ve 2,40). Tek kayıtlı durumlar süzgeç seçiminde de kullanıldığı için 0/58 iyimserdir.


## 12. M4 test protokolü (test setine bakılmadan yazıldı, 2026-12-29)

- **Arama.** `e5` (`query:`/`passage:`, yalnızca başlık, puan sınırı yok) ile eşit puanları ortalanmış kelime örtüşmesi, 33 cevaplı test sorgusunda bir kez karşılaştırılır. İddia yalnızca recall@3 üzerinden kurulur; recall@1/5 ve hit@k bilgi içindir. Puan sınırının test'te kaç doğru ve kaç ilgisiz kaydı elediği ayrıca yazılır; sınır test'ten yeniden hesaplanmaz.
- **Rehber.** 40 test işinin hepsi için iki rehber: hafızasız (`guide_v1`) ve uygulamadaki hafıza yolu (60 kayıt, `top_k`, `min_score`, kayıt geçerse `guide_v2`). İki kol aynı oturumda, iş iş art arda üretilir. Cevapsız 7 iş de dahildir, çünkü hafıza orada yalnızca zarar verebilir.
- Hiçbir kayıt sınırı geçmezse iki kola aynı istek gider; tek rehber üretilir ve iki kola da yazılır. Üretimi başarısız olan iş iki koldan da çıkarılır ve sayısı yazılır.
- **Modeller.** Ana sonuç `gemma3:4b` (uygulamanın modeli). `gpt-oss-120b` ikincildir: daha güçlü bir model hafızayı kullanabiliyor mu?
- **Puanlama.** `judge_v1`, değiştirilmeden, hangi kolun hafızalı olduğunu bilmeden. Ana sayı `relevance` farkı: ilgisiz kayıt sızarsa ilk bozulması beklenen not budur ve insanla uyumu 0,69'dur. İlk adım, tutarlılık ve uydurma ayrı ayrı, bilgi için yazılır. Üç notun ortalaması kullanılmaz, çünkü somut ama ilgisiz bir ilk adım kötü uyumu gizleyebilir.
- Uydurma bulunan öğelerin kaçının verilen kayıtlarla ortak kelime taşıdığı sayılır; aynı sayım hafızasız kolda da yapılır, çünkü eşleşme tesadüfen de olabilir.
- **İddia kuralı.** "Daha iyi" ya da "daha kötü" yalnızca %95 güven aralığı 0'ı dışarıda bırakırsa yazılır; yoksa "ölçülebilir fark yok" yazılır. Aralık sorgu grupları üzerinden bootstrap ile hesaplanır.
- **Baştan bilinen sınırlar.** Judge hafızayı görmez, kişisel yararı ölçemez. `relevance` notu çoğu rehberde zaten 3, bu yüzden bozulmayı görmek iyileşmeyi görmekten kolaydır. Test'te 10 cevaplı grup var ve en büyüğü 12 sorgu.
- **Dev provası** (`gemma3:4b`, 20 iş, 18'ine kayıt gitti): `relevance` 2,50'den 2,55'e, fark 0,05 (−0,10 ile 0,24 arası), ölçülebilir fark yok. Provadan sonra ana sayı, iddia kuralı, modeller, prompt'lar ve sınır değişmedi. Aşağıdaki gözle sayım ve kota kuralı provadan sonra, test'ten önce eklendi.
- **Provada görülen judge körlüğü.** Gözle sayımda sızıntı 2/20 (sorgu 37, 41), kullanma 4/11 (30, 36, 47, 48); hafızasız kolda ikisi de 0. Judge'ın `relevance` notu iki sızıntının ikisinde de düşmedi; sorgu 41'de fatura kaydından gelen "otomatik ödeme talimatı" ilk adım notunu 1'den 3'e çıkardı. Bu yüzden "ölçülebilir fark yok" sonucu "sızıntı yok" demek değildir.
- **Gözle sayım (iki model).** 11. bölümdeki tanımla, yalnızca ilk adım. Sızıntı: ilgisiz bir kayıttan gelen ilk adım; payda, iki rehberi de üretilmiş bütün işler. Kullanma: doğru kaydın yöntemini alan ilk adım; payda, doğru kaydı gerçekten almış işler. Hafızasız kol da aynı kayıtlara karşı sayılır, çünkü benzerlik tesadüf olabilir. Sayım judge notlarına bakılmadan önce yapılır ve sorgu numaraları yazılır. Tek kişi sayar ve hangi kolun hafızalı olduğunu bilir; bu yüzden yalnızca bilgi içindir, "daha iyi" ya da "daha kötü" iddiası kurulmaz.
- **Kota.** Groq kotası yarıda biterse koşu kayıtlı dosyadan devam eder; 40 iş tamamlanmadan `gpt-oss-120b` sonucu yazılmaz.

## 13. M4 test sonuçları (test setine tek bakış, 2026-12-29)

- **Arama (33 sorgu, 10 grup).** recall@3: `e5` 0,40, kelime örtüşmesi 0,28; fark +0,12, %95 aralık +0,03 ile +0,31 arası. Kurala göre `e5` daha iyi. Kanıt zayıf: 10 grupla bootstrap aralığı olduğundan dar çıkabilir ve en büyük grupta (12 sorgu) fark yok (0,35 ve 0,34). Sorguların %73'ünde ilk 3'te en az bir doğru kayıt var.
- **Puan sınırı.** İlk 3'teki 31 doğru kaydın 27'si, 89 ilgisiz kaydın 55'i sınırı geçti. 40 işin 34'üne kayıt gitti, 20'sine en az bir doğru kayıt.
- **Rehber, ana sayı (`relevance`).** `gemma3:4b` 2,58 ve 2,58, aralık −0,16 ile 0,12 arası; `gpt-oss-120b` 2,88 ve 2,88, aralık −0,12 ile 0,12 arası. İki modelde de ölçülebilir fark yok.
- **İkincil notlar.** `gpt-oss-120b`'de ilk adım somutluğu hafızayla 2,80'den 2,40'a indi (−0,51 ile −0,21 arası): kayıt gönderilen 34 işin 16'sında düştü, hiçbirinde çıkmadı. Doğru kaydı kullanan 19 işin 10'unda, sızan 6 işin 3'ünde, kaydı kullanmayan 9 işin 3'ünde düştü; neden bilinmiyor. Judge bu modelin rehberlerinde insanla karşılaştırılmadı. Bu, bakılan 6 ikincil farktan 0'ı dışarıda bırakan tek farktır. `gemma3:4b`'de uydurma bulunan rehber 1'den 4'e çıktı, aralık 0'a değiyor; 4 öğenin 3'ü verilen kayıtla ortak kelime taşıyor.
- **Gözle sayım (judge notlarından önce).** 11. ve 12. bölümdeki "tek kişi" asistandır; bu sayımlar insan etiketi değildir. Sızıntı: `gemma3:4b` 2/40 (17, 22; şüpheli 57), `gpt-oss-120b` 6/40 (12, 22, 27, 57, 58, 60; şüpheli 54). Kullanma: `gemma3:4b` 6/20 (10, 19, 29, 40, 44, 45), `gpt-oss-120b` 19/20 (3, 4, 10, 11, 14, 18, 19, 21, 23, 24, 26, 28, 29, 34, 40, 42, 43, 44, 45). Hafızasız kolda sızıntı 0, tesadüfi kullanma `gpt-oss-120b`'de 1 (28; şüpheli 60). `gemma3:4b` sorgu 11'de doğru kayıttan yöntem yerine kurum adı taşıdı ("nüfus müdürlüğü"); iki sayıya da girmedi.
- **Judge sızıntıyı görmüyor.** 8 sızıntının yalnızca birinde (`gemma3:4b`, 17) `relevance` düştü. Bu yüzden "ölçülebilir fark yok" sonucu hafızanın zararsız ya da yararsız olduğunu göstermez.
- **Koşu.** Rehberler bir kez üretildi. Judge aşaması 503 hatasıyla yarıda kaldı, kayıtlı rehberlerden devam etti; rehber dosyaları değişmedi. Rehberler ve verilen kayıtların id'leri: `eval/memory/test_guides_gemma.jsonl` ve `test_guides_groq.jsonl`.
