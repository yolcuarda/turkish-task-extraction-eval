# Model karşılaştırması

| model | koşu | coverage | coverage (düzeltilmiş) | oversplit | deadline_text (tüm gold) | date e2e (tüm gold-tarihli) | deadline_text (eşleşenler) | date e2e (gold tarihli, eşleşenler) | tau extract | judge fsc | judge coh | judge rel | uydurma | ihlal / kenar | soğuk ilk çağrı ms | extract p50 / p95 ms | guide p50 / p95 ms | tok/s extract | VRAM MiB (peak − baseline) | maliyet |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma3:4b | 3 | 89.6 ± 0.0 | 94.0 ± 0.0 | 11.6 ± 0.0 | 57.5 ± 0.0 | 63.8 ± 0.0 | 64.2 ± 0.0 | 71.4 ± 0.0 | 0.552 ± 0.000 | 2.16 ± 0.00 | 2.31 ± 0.00 | 2.59 ± 0.00 | 13.3 ± 0.0 | 6 / 15 | 9970 | 3334 / 4253 | 1143 / 1785 | 82.52 ± 5.20 | 3787 | $0 (yerel) |
| openai/gpt-oss-120b | 3 (perf 2) | 91.0 ± 1.5 | 93.5 ± 2.6 | 7.4 ± 1.3 | 85.8 ± 2.7 | 87.9 ± 0.6 | 94.2 ± 1.5 | 96.1 ± 0.7 | 0.828 ± 0.025 | 2.68 ± 0.06 | 2.84 ± 0.03 | 2.83 ± 0.02 | 13.3 ± 1.3 | 0 / 24 | 4780 | 4324 / 7378 | 1952 / 2953 | 354.57 ± 12.70 | n/a | $0 (free tier) |
| qwen2.5:7b | 3 | 89.6 ± 0.0 | 97.0 ± 0.0 | 10.1 ± 0.0 | 65.7 ± 0.0 | 76.6 ± 0.0 | 73.3 ± 0.0 | 90.0 ± 0.0 | 0.750 ± 0.000 | 2.19 ± 0.00 | 2.08 ± 0.00 | 2.48 ± 0.00 | 6.7 ± 0.0 | 3 / 15 | 11896 | 4962 / 8093 | 1562 / 2888 | 63.71 ± 2.69 | 4702 | $0 (yerel) |

Oranlar %; ± koşular arası örnek standart sapma. Latency yüzdelikleri tüm koşuların çağrıları birleştirilerek hesaplanır, retry dahil; her koşunun ilk çağrısı (model yükleme) hariç tutulur ve 'soğuk ilk çağrı' sütununda medyan olarak verilir. Uzak API'de rate-limit backoff beklemeleri latency'den çıkarılır; bu bilgi loglanmadan önceki uzak koşular perf sütunlarına katılmaz (koşu sütununda 'perf n'). VRAM, koşu başında Ollama modelleri boşaltıldıktan sonraki baseline'a göre en yüksek artış; tüm GPU belleği ölçülür.

'coverage' embedding eşiğine göre otomatik eşleşmedir. 'coverage (düzeltilmiş)' aynı greedy eşleştirmede elle etiketlenmiş çiftler için insan kararını, etiketsizler için eşiği kullanır.

'(tüm gold)' sütunlarında payda her model için aynıdır ve eşleşmeyen iş yanlış sayılır; '(eşleşenler)' sütunlarının paydası yalnızca eşleşen çiftlerdir ve modele göre değişir.

± 0.0 koşuların aynı çıktıyı verdiğini gösterir, örneklem belirsizliğini ölçmez; 134 golden işte 1 iş yaklaşık 0.75 puandır.

Kalite metrikleri kayıtlı extraction'lardan güncel kodla (tarih çözücü, sıralama, eşik) yeniden hesaplanır; judge, uydurma ve perf sütunları koşu anındaki değerlerdir.

tok/s modeller arasında kıyaslanamaz: gpt-oss reasoning modelidir ve completion_tokens gizli düşünme token'larını da içerir; iş başına latency kıyaslanır. Uzak API'de 'soğuk ilk çağrı' model yükleme değil bağlantı kurma süresidir.
