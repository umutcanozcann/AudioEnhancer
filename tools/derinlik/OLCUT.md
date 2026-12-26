# Derinlik tahmini: geçme ölçütü (2026-12-25, sonuçlardan ÖNCE yazıldı)

- Sıra: kuru kayıt -> her enstrümana ayrı, bilinen miktarda oda -> karışım -> ayrıştırma -> ölçüm.
- Gerçek değer: C50 (ilk 50 ms enerjisi / sonrası, dB, 300-6000 Hz). Büyük = yakın.
- Soru: aynı şarkıdaki iki FARKLI enstrümandan hangisi daha uzak? Yalnız gerçek farkı >= 6 dB olan çiftler.
- Şarkı da oda da eğitimde hiç görülmemiş olacak.
- GEÇER: emin olunan çiftlerde doğruluk >= %85, kapsam >= %60, şarkılar üzerinden
  yeniden örneklemede %95 aralığın alt ucu >= %80. Gerçek ayrıştırıcıdan geçmiş seslerde.
- Geçmezse sahneye EKLENMEZ, kullanıcıya öyle söylenir.
- Eklenirse: sesi ve düzeyi değiştirmez; yalnız önde / ortada / arkada, emin değilse boş.

## Sonuç (2026-12-25): GEÇMEDİ

Gerçek zincir (Demucs + FlashSR + Mega 53), 93 adet 60 sn'lik karışım, 31 şarkı, bas hariç, 1407 çift (oynat.py):
- önde/arkada denenler: doğruluk %87,1 [80-93], kapsam %33 (sınır %60)
- "ortada" da söylenince (86 karışım): doğruluk %80,5 [74-87], kapsam %76
- gerçek örnek sayısını artırmak artık yarar sağlamıyor (egri.py). Vokal hiç sınanmadı.

## Karar (2026-12-26): seçenek olarak eklendi

Ölçüt geçilmediği için sahnede varsayılan olarak GÖRÜNMEZ. Kullanıcı, kapalı başlayan ve
"tahmin" diye adlandırılan bir ayarla açabilir (`stage_guess`, Ayarlar > İşleme). Yalnız
önde / arkada denir, "ortada" denmez. Kapalıyken model programında hiç iş yapılmaz.
