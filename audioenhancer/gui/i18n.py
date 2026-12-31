"""Lightweight i18n for AudioEnhancer — English + Turkish, no external deps.

Usage:
    from .i18n import t, set_lang, get_lang
    set_lang("en")          # or "tr"
    t("btn.start")          # -> "Start" / "Başlat"
    t("status.failed", err=e)   # format placeholders

All user-facing strings live in _S as {key: {"tr": ..., "en": ...}}.
"""
from __future__ import annotations

_LANG = "tr"
_AVAILABLE = ("tr", "en")

_S = {
    # ---- window / header ----
    "win.title":        {"tr": "AudioEnhancer - Gerçek Zamanlı Onarım",
                         "en": "AudioEnhancer - Real-time Restore"},
    "app.subtitle":     {"tr": "Gerçek zamanlı restorasyon · 24-bit / 96 kHz · WASAPI exclusive / ASIO",
                         "en": "Real-time restoration · 24-bit / 96 kHz · WASAPI exclusive / ASIO"},
    "run.stopped":      {"tr": "●  DURDU", "en": "●  STOPPED"},
    "run.running":      {"tr": "●  ÇALIŞIYOR", "en": "●  RUNNING"},
    "run.bypass":       {"tr": "●  BYPASS", "en": "●  BYPASS"},
    "lang.label":       {"tr": "Dil", "en": "Language"},

    # ---- buttons ----
    "btn.start": {"tr": "Başlat", "en": "Start"},
    "btn.stop": {"tr": "Durdur", "en": "Stop"},
    "btn.refresh": {"tr": "Yenile", "en": "Refresh"},
    "btn.bypass.off": {"tr": "Orijinali dinle", "en": "Hear the original"},
    "btn.bypass.on": {"tr": "Orijinal çalıyor", "en": "Playing the original"},
    "tip.bypass":       {"tr": "İşlemeyi anında devre dışı bırakır. Kuru sinyal aynı gecikmeyle "
                         "hizalı tutulduğu için A/B zamanda kaymaz; spektrumdaki mavi alan "
                         "da anında kaybolur.",
                         "en": "Disables processing instantly. The dry signal stays aligned at the "
                         "same latency, so A/B never drifts in time; the blue area in the spectrum "
                         "disappears immediately."},

    # ---- card titles ----
    "card.routing": {"tr": "Ses yolu", "en": "Signal path"},
    "card.processing": {"tr": "İşleme", "en": "Processing"},
    "card.levels": {"tr": "Seviye", "en": "Level"},
    "card.spectrum":    {"tr": "TAYF", "en": "SPECTRUM"},
    "card.ai": {"tr": "Yapay zekâ", "en": "AI"},

    # ---- field labels ----
    "st.vcard":         {"tr": "Sanal kart: {khz:g} kHz · {state} · {exact} · saat DAC'a kilitli ({ppm:+.0f} ppm)",
                         "en": "Virtual card: {khz:g} kHz · {state} · {exact} · clock locked to the DAC ({ppm:+.0f} ppm)"},
    "f.vcard_rate":     {"tr": "Sanal kart hızı (paylaşımlı kip)", "en": "Virtual card rate (shared mode)"},
    "vr.auto":          {"tr": "Otomatik  ·  çalan uygulamaya göre", "en": "Automatic  ·  by the app that plays"},
    "vr.44":            {"tr": "44,1 kHz  ·  CD, Spotify", "en": "44.1 kHz  ·  CD, Spotify"},
    "vr.48":            {"tr": "48 kHz  ·  video, tarayıcı", "en": "48 kHz  ·  video, browser"},
    "vr.88":            {"tr": "88,2 kHz", "en": "88.2 kHz"},
    "vr.96":            {"tr": "96 kHz", "en": "96 kHz"},
    "tip.vcard_rate":   {"tr": "Kart, Windows ya da oynatıcı hangi hızda gönderirse onu değiştirmeden alır. "
                               "Exclusive kipte hızı oynatıcı seçer. Paylaşımlı kipte Windows bütün "
                               "uygulamaları tek hızda karıştırır ve farklı olanı dönüştürür; bit-perfect "
                               "için bu hız müziğin hızı olmalı. Otomatik: müzik oynatıcılar (Spotify vb.) "
                               "için 44,1 kHz, diğerleri için 48 kHz.",
                         "en": "The card takes whatever rate Windows or the player sends, unchanged. In "
                               "exclusive mode the player picks it. In shared mode Windows mixes all apps "
                               "at one rate and converts what differs; for bit-perfect playback that rate "
                               "must be the rate of the music. Automatic: 44.1 kHz for music players "
                               "(Spotify etc.), 48 kHz for everything else."},
    "st.vcard.shared":  {"tr": "bit-perfect (paylaşımlı kip)", "en": "bit-perfect (shared mode)"},
    "st.vcard.exclusive": {"tr": "bit-perfect (exclusive kip)", "en": "bit-perfect (exclusive mode)"},
    "st.vcard.settling": {"tr": "seviye ayarlanıyor", "en": "setting levels"},
    "st.vcard.limited": {"tr": "−0,2 dBFS'e kadar bit-perfect (pycaw yok)",
                         "en": "bit-perfect up to −0.2 dBFS (pycaw missing)"},
    "st.vcard.play":    {"tr": "ses geliyor", "en": "receiving audio"},
    "st.vcard.idle":    {"tr": "çalan yok", "en": "nothing playing"},
    "src.virtual":      {"tr": "yerleşik, VB-CABLE gerekmez", "en": "built in, no VB-CABLE needed"},
    "f.source":         {"tr": "Kaynak (capture)", "en": "Source (capture)"},
    "f.output":         {"tr": "Çıkış (DAC)", "en": "Output (DAC)"},
    "f.buffer":         {"tr": "Tampon", "en": "Buffer"},
    "f.out_rate":       {"tr": "Çıkış frekansı", "en": "Output rate"},
    "f.backend":        {"tr": "Backend", "en": "Backend"},
    "f.preset":         {"tr": "Ön ayar", "en": "Preset"},
    "f.ai_effect":      {"tr": "AI etkisi", "en": "AI effect"},
    "f.ai_quality":     {"tr": "AI kalite", "en": "AI quality"},
    "f.ai_mode":        {"tr": "AI modu", "en": "AI mode"},
    "f.ai_bright":      {"tr": "Parlaklık", "en": "Brightness"},
    "f.apollo_profile": {"tr": "Apollo profili", "en": "Apollo profile"},
    "f.apollo_model":   {"tr": "Apollo modeli", "en": "Apollo model"},

    # ---- checkboxes ----
    "chk.exclusive":    {"tr": "WASAPI exclusive  ·  bit-perfect, mikser yeniden örnekleme yok",
                         "en": "WASAPI exclusive  ·  bit-perfect, no mixer resampling"},
    "chk.polish":       {"tr": "AI üzerine DSP cilası  ·  hava + sıcaklık + genişlik",
                         "en": "DSP polish over AI  ·  air + warmth + width"},
    "card.stems": {"tr": "Enstrümanlar", "en": "Instruments"},
    "stem.vocals":      {"tr": "Vokal", "en": "Vocals"},
    "stem.drums":       {"tr": "Davul", "en": "Drums"},
    "stem.bass":        {"tr": "Bas", "en": "Bass"},
    "stem.other":       {"tr": "Diğer", "en": "Other"},
    "stem.off":         {"tr": "Kapalı", "en": "Off"},
    "stem.rest":        {"tr": "Kalan", "en": "Rest"},
    "btn.mixer":        {"tr": "Mikseri aç", "en": "Open mixer"},
    "chk.split":        {"tr": "Canlı mikser  ·  duyulan her enstrümanı ayır",
                         "en": "Live mixer  ·  split every instrument heard"},
    "chk.split.nomodel": {"tr": "Canlı mikser  ·  model kurulu değil",
                          "en": "Live mixer  ·  model not installed"},
    "tip.split":        {"tr": "Yalnız Orkestra: \"Diğer\" bölümü gitar, piyano, yaylılar gibi "
                               "enstrümanlara ayrılır ve mikserde canlı görünür. Kaydırıcılar "
                               "ortadayken ses değişmez. Ekran kartına biraz daha yük bindirir.",
                         "en": "Orchestra only: the \"Other\" part is split into instruments such as "
                               "guitar, piano and strings, shown live in the mixer. With the faders "
                               "centred the sound does not change. Uses a little more GPU."},
    "page.stage":       {"tr": "Sahne", "en": "Stage"},
    "page.settings":    {"tr": "Ayarlar", "en": "Settings"},
    "btn.back":         {"tr": "Sahneye dön", "en": "Back to the stage"},
    "f.language":       {"tr": "Dil", "en": "Language"},
    "card.status":      {"tr": "Durum", "en": "Status"},
    "decimal":          {"tr": ",", "en": "."},
    "btn.cancel":       {"tr": "Vazgeç", "en": "Cancel"},
    "st.loading":       {"tr": "Modeller yükleniyor...", "en": "Loading the models..."},
    "st.filling":       {"tr": "Tampon doluyor...", "en": "Filling the buffer..."},
    "load.probe":       {"tr": "DAC'ın gerçek hızı ölçülüyor", "en": "Measuring the real rate of the DAC"},
    "load.load":        {"tr": "Yapay zekâ hazırlanıyor", "en": "Preparing the AI"},
    "load.flashsr":     {"tr": "Onarım modeli yükleniyor", "en": "Loading the restoration model"},
    "load.apollo":      {"tr": "Orta ses modeli yükleniyor", "en": "Loading the midrange model"},
    "load.demucs":      {"tr": "Ayırma modeli yükleniyor", "en": "Loading the separation model"},
    "load.mixer":       {"tr": "Enstrüman bulucu yükleniyor", "en": "Loading the instrument finder"},
    "load.warm":        {"tr": "Ekran kartı ısınıyor", "en": "Warming up the graphics card"},
    "load.delimiter":   {"tr": "Dinamik modeli yükleniyor", "en": "Loading the dynamics model"},
    "load.fill":        {"tr": "İlk müzik işleniyor", "en": "Processing the first music"},
    "load.left":        {"tr": "yaklaşık {s} sn kaldı", "en": "about {s} s left"},
    "load.soon":        {"tr": "bitmek üzere", "en": "almost there"},
    "load.first":       {"tr": "süre bu ilk açılışta ölçülüyor", "en": "this first start is being timed"},
    "stage.card":       {"tr": "Sanal kart", "en": "Virtual card"},
    "stage.left":       {"tr": "Sol", "en": "Left"},
    "stage.right":      {"tr": "Sağ", "en": "Right"},
    "stage.muted":      {"tr": "susturuldu", "en": "muted"},
    "stage.sides":      {"tr": "Sol %{left}   Sağ %{right}", "en": "Left {left}%   Right {right}%"},
    "stage.rec.0":      {"tr": "Kayıtta arkada (tahmin)", "en": "Back in the recording (guess)"},
    "stage.rec.2":      {"tr": "Kayıtta önde (tahmin)", "en": "Front in the recording (guess)"},
    "stage.solo":       {"tr": "Yalnız bunu dinle", "en": "Solo"},
    "stage.mute":       {"tr": "Sustur", "en": "Mute"},
    "stage.height":     {"tr": "Yükseklik", "en": "Height"},
    "stage.h.high":     {"tr": "Yukarıda", "en": "Above"},
    "stage.h.bit_high": {"tr": "Biraz yukarıda", "en": "A little above"},
    "stage.h.ear":      {"tr": "Kulak hizasında (ses değişmez)", "en": "At ear level (sound unchanged)"},
    "stage.h.bit_low":  {"tr": "Biraz aşağıda", "en": "A little below"},
    "stage.h.low":      {"tr": "Aşağıda", "en": "Below"},
    "f.clarity":        {"tr": "Netlik", "en": "Clarity"},
    "clarity.off":      {"tr": "kapalı", "en": "off"},
    "tip.clarity":      {"tr": "Ayrılmış enstrümanlar üzerinde çalışır: birbirini örteni geri çeker, nota "
                               "kuyruklarını ve salon sesini kısar, vuruşları belirginleştirir. Çalarken "
                               "hemen duyulur. Yaklaşık %40 hafif, %70 orta, %100 güçlü. Yankılı kayıtlarda "
                               "yüksek değerler sesi kurutabilir.",
                         "en": "Works on the separated instruments: holds back what covers the others, "
                               "shortens the tails of notes and the sound of the hall, brings out the attack. "
                               "Heard at once while playing. About 40% is light, 70% medium, 100% strong. "
                               "High values can make recordings with much reverb sound dry."},
    "f.depth":          {"tr": "Sahne derinliği", "en": "Stage depth"},
    "depth.off":        {"tr": "Kapalı", "en": "Off"},
    "depth.light":      {"tr": "Hafif", "en": "Light"},
    "depth.strong":     {"tr": "Belirgin", "en": "Strong"},
    "tip.depth":        {"tr": "Geriye itilen enstrüman yalnız kısılmaz, uzaktaymış gibi duyulur: "
                               "tizi yumuşar, salonun yankısı artar. 0 dB çizgisinde ve önünde ses "
                               "değişmez.",
                         "en": "An instrument that is moved back does not only get quieter, it sounds "
                               "further away: softer treble, more of the hall. On the 0 dB line and in "
                               "front of it nothing changes."},
    "stage.stand.0":    {"tr": "ARKADA", "en": "BACK"},
    "stage.stand.2":    {"tr": "ÖNDE", "en": "FRONT"},
    "chk.guess":        {"tr": "Kayıttaki önde / arkada tahmini", "en": "Guess front / back in the recording"},
    "tip.guess":        {"tr": "Enstrümanın kayıtta önde mi arkada mı durduğunu yankısından tahmin eder ve "
                               "üstüne ÖNDE ya da ARKADA yazar; öndekini dinleyiciye yakın, arkadakini uzak çizer. Ses ve dB değişmez. Belirgin olmayanda, "
                               "vokalde ve basta işaret çıkmaz. Denemelerde önde-arkada dediklerinin "
                               "yaklaşık sekizde biri yanlıştı.",
                         "en": "Guesses from its reverb whether an instrument stands at the front or the "
                               "back of the recording, and writes FRONT or BACK on it; front is drawn nearer to you, back further away. The sound does "
                               "not change. No mark where it is unclear, and none for vocals and bass. In "
                               "trials about one in eight front/back calls was wrong."},
    "stage.back":       {"tr": "Eski yerine al", "en": "Put back"},
    "stage.back_all":   {"tr": "Hepsini eski yerine al", "en": "Put all back"},
    "stage.empty":      {"tr": "Müziği başlat; duyulan her enstrüman sahneye çıkar.",
                         "en": "Play some music; every instrument heard comes on stage."},
    "stage.stopped":    {"tr": "Başlamak için Başlat'a bas.", "en": "Press Start to begin."},
    "stage.no_stems":   {"tr": "Sahne yalnız Orkestra motoruyla kurulur. Ayarlar'dan "
                               "\"AI Orchestra\" motorunu seç.",
                         "en": "The stage needs the Orchestra engine. Choose "
                               "\"AI Orchestra\" in Settings."},
    "stage.tip":        {"tr": "Yaklaştır: sesi açılır. Sağa sola it: o hoparlöre kayar. "
                               "Tıkla: sustur. Çift tıkla: eski yeri. Sağ tık: fazlası.",
                         "en": "Closer: louder. Aside: towards that speaker. Click: mute. "
                               "Double click: put back. Right click: more."},
    "foot.line":        {"tr": "{src} {inp:g} kHz\n{out} {outr:g} kHz\nkesinti {drops}",
                         "en": "{src} {inp:g} kHz\n{out} {outr:g} kHz\ndropouts {drops}"},
    "spec.at":          {"tr": "{hz}   çıkış {out:.1f} dB   orijinal {org:.1f} dB",
                         "en": "{hz}   output {out:.1f} dB   original {org:.1f} dB"},
    "mix.title":        {"tr": "Canlı mikser", "en": "Live mixer"},
    "mix.notice": {
        "tr": "Canlı mikser, müzikteki enstrümanları bulmak için <b>MVSep Mega 53</b> modelini "
              "kullanır. Yaklaşık {mb} MB, geliştiricisinin GitHub sayfasından indirilir "
              "(<a href='{info}'>kaynak</a>).<br><br>"
              "<b>Lisans:</b> MIT (Roman Solovyev / ZFTurbo). Geliştiricisi, eğitimde kullanılan "
              "ses kayıtlarının tümünün telif hakkına sahip olmadığını ve bu konuda güvence "
              "vermediğini belirtiyor (<a href='{url}'>açıklaması</a>).",
        "en": "The live mixer uses the <b>MVSep Mega 53</b> model to find the instruments in the "
              "music. About {mb} MB are downloaded from its author's GitHub page "
              "(<a href='{info}'>source</a>).<br><br>"
              "<b>License:</b> MIT (Roman Solovyev / ZFTurbo). The author states that he does not "
              "hold the copyright to all of the audio it was trained on and gives no guarantee "
              "about it (<a href='{url}'>his statement</a>)."},
    "mix.accept":       {"tr": "İndir", "en": "Download"},
    "mix.later":        {"tr": "Şimdi değil", "en": "Not now"},
    "mix.downloading":  {"tr": "Canlı mikser modeli indiriliyor ve doğrulanıyor...",
                         "en": "Downloading and verifying the live mixer model..."},
    "mix.failed":       {"tr": "Canlı mikser modeli indirilemedi: {err}",
                         "en": "Live mixer model download failed: {err}"},
    "mix.hint":         {"tr": "Müzikte duyulan her enstrüman burada belirir; çalmadığında soluklaşır, 60 sn duyulmazsa kalkar. "
                               "Kaydırıcı anında duyulur. S: yalnız bunu dinle · M: sustur. "
                               "Ana penceredeki \"Diğer\" kaydırıcısı vokal, davul ve bas dışındaki "
                               "hepsini birlikte açar ya da kısar.",
                         "en": "Every instrument heard in the music appears here, dims while it is "
                               "not playing and leaves after 60 s without a sound. Faders are heard at once. S: solo · M: mute. The \"Other\" "
                               "fader of the main window moves everything except vocals, drums and "
                               "bass together."},
    "mix.solo":         {"tr": "Solo: yalnız işaretli enstrümanlar duyulur",
                         "en": "Solo: only the marked instruments are heard"},
    "mix.mute":         {"tr": "Sustur", "en": "Mute"},
    "ins.electric-guitar": {"tr": "Elektro gitar", "en": "Electric guitar"},
    "ins.acoustic-guitar": {"tr": "Akustik gitar", "en": "Acoustic guitar"},
    "ins.guitar": {"tr": "Gitar", "en": "Guitar"},
    "ins.piano": {"tr": "Piyano", "en": "Piano"},
    "ins.organ": {"tr": "Org", "en": "Organ"},
    "ins.synth": {"tr": "Synth", "en": "Synth"},
    "ins.harpsichord": {"tr": "Klavsen", "en": "Harpsichord"},
    "ins.accordion": {"tr": "Akordeon", "en": "Accordion"},
    "ins.violin": {"tr": "Keman", "en": "Violin"},
    "ins.viola": {"tr": "Viyola", "en": "Viola"},
    "ins.cello": {"tr": "Çello", "en": "Cello"},
    "ins.double-bass": {"tr": "Kontrbas", "en": "Double bass"},
    "ins.bowed_strings": {"tr": "Yaylılar", "en": "Strings"},
    "ins.trumpet": {"tr": "Trompet", "en": "Trumpet"},
    "ins.trombone": {"tr": "Trombon", "en": "Trombone"},
    "ins.french-horn": {"tr": "Korno", "en": "French horn"},
    "ins.tuba": {"tr": "Tuba", "en": "Tuba"},
    "ins.brass": {"tr": "Bakır üflemeli", "en": "Brass"},
    "ins.saxophone": {"tr": "Saksafon", "en": "Saxophone"},
    "ins.flute": {"tr": "Flüt", "en": "Flute"},
    "ins.clarinet": {"tr": "Klarnet", "en": "Clarinet"},
    "ins.oboe": {"tr": "Obua", "en": "Oboe"},
    "ins.bassoon": {"tr": "Fagot", "en": "Bassoon"},
    "ins.woodwind": {"tr": "Tahta üflemeli", "en": "Woodwind"},
    "ins.harmonica": {"tr": "Mızıka", "en": "Harmonica"},
    "ins.harp": {"tr": "Arp", "en": "Harp"},
    "ins.banjo": {"tr": "Banjo", "en": "Banjo"},
    "ins.mandolin": {"tr": "Mandolin", "en": "Mandolin"},
    "ins.ukulele": {"tr": "Ukulele", "en": "Ukulele"},
    "ins.dobro": {"tr": "Dobro", "en": "Dobro"},
    "ins.sitar": {"tr": "Sitar", "en": "Sitar"},
    "ins.congas": {"tr": "Konga", "en": "Congas"},
    "ins.tambourine": {"tr": "Tef", "en": "Tambourine"},
    "ins.triangle": {"tr": "Üçgen", "en": "Triangle"},
    "ins.timpani": {"tr": "Timpani", "en": "Timpani"},
    "ins.bells": {"tr": "Çanlar", "en": "Bells"},
    "ins.glockenspiel": {"tr": "Glockenspiel", "en": "Glockenspiel"},
    "ins.marimba": {"tr": "Marimba", "en": "Marimba"},
    "ins.wind-chimes": {"tr": "Rüzgâr çanı", "en": "Wind chimes"},
    "ins.percussion": {"tr": "Perküsyon", "en": "Percussion"},
    "stem.reset":       {"tr": "Sıfırla", "en": "Reset"},
    "tip.stems":        {"tr": "Çalarken hemen duyulur. Bir enstrümanı 0 dB'nin üstüne çıkarmak "
                               "bozulma olmasın diye diğerlerini kısar. En solda enstrüman "
                               "kapanır; ayırma kusursuz olmadığından hafif izi kalabilir. "
                               "Diğer: gitar, piyano, yaylılar ve geri kalan her şey.",
                         "en": "Heard at once while playing. Raising an instrument above 0 dB "
                               "lowers the others instead, so nothing distorts. Fully left turns "
                               "it off; a faint trace can remain, as the separation is not "
                               "perfect. Other: guitar, piano, strings and everything else."},
    "chk.forward":      {"tr": "Enstrümanlar önde  ·  orta bantta Apollo yapay zekâsı",
                         "en": "Instruments up front  ·  Apollo AI on the mids"},
    "tip.forward":      {"tr": "Yalnız Orkestra: önce Apollo bütün bandı, orta sesler dahil, işler; "
                               "sonra davul ve diğer enstrümanlar 2,5 dB öne alınır. Orijinalden "
                               "daha çok uzaklaşır, beğeni meselesidir. Ses yaklaşık aynı "
                               "yükseklikte kalır.",
                         "en": "Orchestra only: Apollo first reworks the whole band including the "
                               "mids, then drums and other instruments are lifted by 2.5 dB. It "
                               "moves further from the original, so it is a matter of taste. The "
                               "loudness stays about the same."},
    "chk.delim":        {"tr": "Dinamik geri kazanım (De-limiter)  ·  +1.1 s gecikme",
                         "en": "Dynamic recovery (De-limiter)  ·  +1.1 s latency"},
    "chk.delim.nomodel":{"tr": "Dinamik geri kazanım (De-limiter) — model yok (models/delimiter)",
                         "en": "Dynamic recovery (De-limiter) — model missing (models/delimiter)"},
    "tip.delim":        {"tr": "Mastering limitleyicisinin ezdiği vuruşları geri getirir (her arka "
                         "ucun önünde çalışır). Limitsiz kayıtlara dokunmaz. Geri gelen tepelere yer "
                         "açmak için çıkış daha sessizdir: amfiden sesi açın. BYPASS (B) orijinali "
                         "aynı ortalama seviyeye indirerek çalar, A/B adil kalır. En iyi sonuç "
                         "Apollo ya da 'Transparent' preset ile; Music Restore'un kompresörü "
                         "dinamiği yeniden sıkıştırır.",
                         "en": "Brings back the hits a mastering limiter crushed (runs ahead of every "
                         "backend). It leaves unlimited recordings alone. The output is quieter to make "
                         "room for the recovered peaks: turn up the amp. BYPASS (B) plays the original "
                         "at the same average level, so A/B stays fair. Best with Apollo or the "
                         "'Transparent' preset; Music Restore's compressor re-squashes the dynamics."},

    # ---- AI quality items ----
    "aiq.standard": {"tr": "Standart · gecikme 0.64 s · 2.3x", "en": "Standard · latency 0.64 s · 2.3x"},
    "aiq.high":     {"tr": "Yüksek · gecikme 0.64 s · 1.6x",   "en": "High · latency 0.64 s · 1.6x"},
    "aiq.max":      {"tr": "Maksimum · gecikme 1.28 s · 2.2x", "en": "Maximum · latency 1.28 s · 2.2x"},
    "aiq.native":   {"tr": "NATIVE · gecikme 5.1 s · 5.8x  (modelin eğitim penceresi)",
                     "en": "NATIVE · latency 5.1 s · 5.8x  (model's training window)"},
    "aiq.native4":  {"tr": "NATIVE + 4 adım · gecikme 5.1 s · 4.5x",
                     "en": "NATIVE + 4 steps · latency 5.1 s · 4.5x"},
    "aiq.native8":  {"tr": "NATIVE + 8 adım · gecikme 5.1 s · 3.0x  (en çok hesap)",
                     "en": "NATIVE + 8 steps · latency 5.1 s · 3.0x  (most compute)"},
    # ---- AI mode items ----
    "aim.top15": {"tr": "Üst bant · 15 kHz üstü (güvenli)", "en": "Top band · above 15 kHz (safe)"},
    "aim.top12": {"tr": "Geniş · 12 kHz üstü",              "en": "Wide · above 12 kHz"},
    "aim.top10": {"tr": "Güçlü · 10 kHz üstü",              "en": "Strong · above 10 kHz"},
    "aim.full":  {"tr": "TAM AI · modelin tamamı",          "en": "FULL AI · the whole model"},
    # ---- brightness items ----
    "aib.half":   {"tr": "Dengeli · tiz fazlası yarıya iner", "en": "Balanced · half the extra treble"},
    "aib.trim16": {"tr": "Parlak · yalnız 16 kHz üstü kısılır", "en": "Bright · trimmed above 16 kHz only"},
    "aib.full":   {"tr": "En parlak · FlashSR olduğu gibi",   "en": "Brightest · FlashSR as it is"},
    "tip.ai_bright": {"tr": "FlashSR tizleri kayıpsız kayıttan belirgin biçimde yüksek üretir. "
                      "Bu ayar fazlalığı kısar; yalnız TAM AI modunda geçerlidir ve "
                      "çalarken değiştirilebilir (tampon kadar gecikmeyle duyulur).",
                      "en": "FlashSR makes the treble clearly louder than the lossless recording. "
                      "This trims the excess. FULL AI mode only; can be changed while playing "
                      "(heard after the buffer delay)."},
    "tip.ai_mode": {"tr": "Modelin çıktısının ne kadarı kullanılsın. Aşağı indikçe AI daha "
                  "çok bandı yeniden üretir: etki artar, timbre değişme riski artar.",
                  "en": "How much of the model's output is used. Lower means the AI regenerates more "
                  "of the band: more effect, higher risk of timbre change."},
    "tip.ai_gain": {"tr": "Üst bant modunda: üretilen bandın kazancı. TAM AI modunda: "
                   "orijinal ile model arasındaki karışım (1.0 = tamamen model).",
                   "en": "Top-band mode: gain of the regenerated band. FULL AI mode: blend between "
                   "original and model (1.0 = fully model)."},
    # ---- Apollo items ----
    "apl.fast":     {"tr": "Hızlı · gecikme 1.25 s · 2.8x", "en": "Fast · latency 1.25 s · 2.8x"},
    "apl.balanced": {"tr": "Dengeli · gecikme 2.5 s · 4.0x", "en": "Balanced · latency 2.5 s · 4.0x"},
    "apl.best":     {"tr": "En iyi · gecikme 5.0 s · 4.3x",  "en": "Best · latency 5.0 s · 4.3x"},
    "tip.apollo":   {"tr": "Apollo parça boyu. Büyük parça = daha çok bağlam ve daha yüksek "
                   "verim, daha çok gecikme.",
                   "en": "Apollo chunk size. Bigger chunk = more context and higher fidelity, more "
                   "latency."},
    "apv.finetuned":{"tr": "İnce ayarlı · AudioEnhancer eğitimi (önerilen)",
                     "en": "Fine-tuned · AudioEnhancer training (recommended)"},
    "apv.original":{"tr": "Orijinal · JusperLee", "en": "Original · JusperLee"},
    "tip.apollo_model": {"tr": "İnce ayarlı: Opus/AAC/Vorbis/MP3 + DSD klasik ile yeniden eğitildi. "
                   "Görülmemiş kayıtlarda tayf hatası pop'ta %22, klasikte %27 daha düşük; "
                   "orijinalin dalga biçimini bozma sorunu (SI-SNR 12 dB) giderildi (20 dB). "
                   "Not: AAC 256 gibi çok yüksek kaliteli kaynaklarda bypass daha iyi.",
                   "en": "Fine-tuned: retrained on Opus/AAC/Vorbis/MP3 + DSD classical. On unseen "
                   "records the spectral error is 22% lower for pop, 27% for classical; the original's "
                   "waveform-distortion issue (SI-SNR 12 dB) is fixed (20 dB). Note: for very high "
                   "quality sources like AAC 256, bypass is better."},
    # ---- buffer items ----
    "rate.96":          {"tr": "96 kHz", "en": "96 kHz"},
    "rate.192":         {"tr": "192 kHz", "en": "192 kHz"},
    "buf.low":  {"tr": "Düşük gecikme", "en": "Low latency"},
    "buf.norm": {"tr": "Normal", "en": "Normal"},
    "buf.safe": {"tr": "Güvenli (atlama olursa)", "en": "Safe (if dropouts occur)"},

    # ---- status / dynamic messages ----
    "st.stopped":       {"tr": "Durdu.", "en": "Stopped."},
    "st.loading_delim": {"tr": "De-limiter yükleniyor...", "en": "Loading De-limiter..."},
    "st.loading_orchestra": {"tr": "Orkestra modelleri GPU'ya yükleniyor, 1 dakikayı bulabilir...",
                         "en": "Loading the Orchestra models onto the GPU, this can take a minute..."},
    "st.loading_apollo":{"tr": "Apollo modeli yükleniyor (~2 s)...", "en": "Loading Apollo model (~2 s)..."},
    "st.loading_ai":    {"tr": "AI modeli (FlashSR) GPU'ya yükleniyor, ilk açılışta ~15 s...",
                         "en": "Loading AI model (FlashSR) onto the GPU, ~15 s on first start..."},
    "st.probe":         {"tr": "DAC'ın gerçek saati ölçülüyor (~1 s)...",
                         "en": "Measuring the DAC's real clock (~1 s)..."},
    "st.clock_locked":  {"tr": "! DAC {req} Hz istendiğinde {got} Hz'te çalışıyor. Ses doğru hızda "
                         "çalsın diye çıkış {got} Hz'e ayarlandı. DAC'ı kapatıp açın.",
                         "en": "! The DAC runs at {got} Hz when asked for {req} Hz. Output was set to "
                         "{got} Hz so the speed stays right. Power-cycle the DAC."},
    "st.clock_moved":   {"tr": "! DAC saati değişti: {hz:.0f} Hz ölçüldü. Durdurup yeniden başlatın.",
                         "en": "! The DAC clock changed: measured {hz:.0f} Hz. Stop and start again."},
    "st.pick_device":   {"tr": "Bir kaynak ve bir çıkış cihazı seçin.",
                         "en": "Select a source and an output device."},
    "st.same_device":   {"tr": "Kaynak ve Çıkış aynı cihaz - bu besleme döngüsü yaratır. "
                         "Farklı bir yakalama kaynağı seçin (VB-CABLE ya da sessiz bir cihazın loopback'i).",
                         "en": "Source and Output are the same device - that would feed back. Pick a "
                         "different capture source (VB-CABLE, or loopback of a silent device)."},
    "st.failed":        {"tr": "Başlatılamadı: {err}", "en": "Failed to start: {err}"},
    "st.applying_ai":   {"tr": "AI ayarı uygulanıyor - model yeniden yükleniyor, ~15 s...",
                         "en": "Applying AI setting - reloading model, ~15 s..."},
    "st.applying_delim":{"tr": "De-limiter ayarı uygulanıyor - yeniden başlatılıyor...",
                         "en": "Applying De-limiter setting - restarting..."},
    "st.restart_buffer":{"tr": "Yeni tamponla yeniden başlatılıyor - AI modeli yeniden "
                         "yükleniyor, ~15 s...",
                         "en": "Restarting with new buffer - reloading the AI model, ~15 s..."},
    "st.running":       {"tr": "ÇALIŞIYOR - ", "en": "Running - "},
    "st.bypass_head":   {"tr": "BYPASS (orijinal) - ", "en": "BYPASS (original) - "},
    "st.dropouts":      {"tr": "düşmeler: under={under} over={over} · sürücü giriş={din} çıkış={dout} · geç={late} (en uzun {ms:.1f} ms)",
                         "en": "dropouts: under={under} over={over} · driver in={din} out={dout} · late={late} (longest {ms:.1f} ms)"},
    "st.delim_line":    {"tr": "De-limiter: {dev} {ms:.0f} ms/743 ms · kazanç ort {gain:.2f} · "
                         "A/B eşitleme {match:+.1f} dB",
                         "en": "De-limiter: {dev} {ms:.0f} ms/743 ms · mean gain {gain:.2f} · "
                         "A/B match {match:+.1f} dB"},
    "st.rate_req":      {"tr": "(istenen {req}!)", "en": "(requested {req}!)"},
    "upd.title":        {"tr": "Yeni sürüm var", "en": "Update available"},
    "upd.text":         {"tr": "AudioEnhancer {new} yayınlandı. Sizdeki sürüm: {cur}.",
                         "en": "AudioEnhancer {new} is available. You have {cur}."},
    "upd.news":         {"tr": "Yenilikler", "en": "What's new"},
    "upd.open":         {"tr": "İndirme sayfasını aç", "en": "Open download page"},
    "upd.later":        {"tr": "Sonra", "en": "Later"},
    "upd.skip":         {"tr": "Bu sürümü atla", "en": "Skip this version"},
    "mdl.title":        {"tr": "Yapay zeka modeli güncellendi", "en": "AI model updated"},
    "mdl.text":         {"tr": "Kaynağında yeni sürümü ya da yeni dosyası olan modeller:",
                         "en": "Models with a new version or a new file at their source:"},
    "mdl.note":         {"tr": "Hiçbir şey indirilmedi; uygulama denenmiş sürümlerle çalışmaya "
                               "devam ediyor. Model dosyalarını elle değiştirmeyin: yeni sürüm "
                               "bu uygulamayla denenmedi, lisansı da farklı olabilir.",
                         "en": "Nothing was downloaded; the app keeps using the versions it was "
                               "tested with. Do not swap the model files by hand: the new version "
                               "has not been tried with this app and its license may differ."},
    "mdl.skip":         {"tr": "Bunu bir daha gösterme", "en": "Don't show this again"},
    "notify.started":   {"tr": "İyileştirme başlatıldı.", "en": "Enhancement started."},
    "tray.running":     {"tr": "Sistem tepsisinde çalışmaya devam ediyor.",
                         "en": "Still running in the tray."},

    # ---- tray menu ----
    "tray.toggle": {"tr": "Başlat/Durdur", "en": "Start/Stop"},
    "tray.show":   {"tr": "Göster", "en": "Show"},
    "tray.quit":   {"tr": "Çıkış", "en": "Quit"},

    # ---- backend combo ----
    "be.model_missing": {"tr": "(model kurulu değil)", "en": "(model not installed)"},
    "be.on_first_start": {"tr": "(ilk başlatmada indirilir)", "en": "(downloads on first start)"},
    "orc.notice": {
        "tr": "Orkestra modu <b>Demucs</b> modelini kullanır. İlk seferde yaklaşık {mb} MB, "
              "Meta'nın sunucusundan ve PyPI'dan indirilir.<br><br>"
              "<b>Lisans:</b> Demucs'un kodu MIT lisanslıdır, model ağırlıkları değildir. "
              "Geliştiricisi ağırlıkların yalnız bilimsel amaçla sunulduğunu belirtiyor "
              "(<a href='{url}'>kaynak</a>); eğitim verisi MUSDB18-HQ da ticari kullanıma "
              "kapalıdır. Ticari amaçla kullanmayın.",
        "en": "Orchestra mode uses the <b>Demucs</b> model. The first time, about {mb} MB are "
              "downloaded from Meta's server and PyPI.<br><br>"
              "<b>License:</b> the Demucs code is MIT-licensed, the model weights are not. "
              "Their author says they are provided only for scientific purposes "
              "(<a href='{url}'>source</a>), and the training data, MUSDB18-HQ, is "
              "non-commercial. Do not use them commercially."},
    "orc.accept": {"tr": "Kabul ediyorum, indir", "en": "I accept, download"},
    "orc.cancel": {"tr": "Vazgeç", "en": "Cancel"},
    "orc.downloading": {"tr": "Orkestra dosyaları indiriliyor ve doğrulanıyor...",
                        "en": "Downloading and verifying the Orchestra files..."},
    "orc.declined": {"tr": "Orkestra dosyaları indirilmedi. Başka bir motor seçebilirsiniz.",
                     "en": "Orchestra was not downloaded. You can pick another engine."},
    "orc.failed": {"tr": "Orkestra indirilemedi: {err}", "en": "Orchestra download failed: {err}"},
    "orc.no_gpu": {"tr": "Orkestra modu için NVIDIA (CUDA) ekran kartı gerekir.",
                   "en": "Orchestra mode needs an NVIDIA (CUDA) graphics card."},
    "tip.be_ai": {"tr": "Başlatınca yüklenir (~15 s, ~4 GB VRAM). ~0.7 s gecikme ekler: "
                 "müzik için harika, video dudak senkronu için değil.",
                 "en": "Loads on Start (~15 s, ~4 GB VRAM). Adds ~0.7 s latency: great for music, "
                 "not for video lip-sync."},
    "tip.be_orchestra": {"tr": "Müziği davul, bas, vokal ve diğerleri diye ayırır, FlashSR'ı davul, "
                      "vokal ve diğerlerine ayrı ayrı, stereo olarak uygular. En çok GPU isteyen "
                      "mod: RTX 3090'da yaklaşık 1.5x gerçek zaman.",
                      "en": "Splits the music into drums, bass, vocals and the rest, then runs FlashSR "
                      "on drums, vocals and the rest separately, in stereo. The heaviest mode: "
                      "about 1.5x real time on an RTX 3090."},
    "tip.be_apollo": {"tr": "Müzik onarım modeli: kayıplı codec hasarını giderir. Native "
                      "stereo, 0.07 GB VRAM, ~2 s yükleme.",
                      "en": "Music-repair model: fixes lossy-codec damage. Native stereo, "
                      "0.07 GB VRAM, ~2 s load."},
    "tip.preset_dsp_only": {"tr": "Ön ayarlar yalnızca DSP backend'i etkiler",
                            "en": "Presets apply to the DSP backend only"},
    "tip.gain_apollo": {"tr": "Apollo ve Orkestra: kuru/ıslak karışım (1.0 = tamamen model)",
                        "en": "Apollo and Orchestra: dry/wet blend (1.0 = fully model)"},
    "tip.gain_topband": {"tr": "Üst bant: üretilen bandın kazancı; TAM AI: karışım",
                         "en": "Top band: gain of the regenerated band; FULL AI: blend"},

    # ---- spectrum ----
    "spec.empty":  {"tr": "başlatınca spektrum görünür", "en": "spectrum appears when started"},
    "spec.dry":    {"tr": "— giriş (kaynak)", "en": "— input (source)"},
    "spec.wet":    {"tr": "— çıkış (işlenmiş)", "en": "— output (processed)"},
}


def set_lang(code: str) -> None:
    global _LANG
    _LANG = code if code in _AVAILABLE else "tr"


def get_lang() -> str:
    return _LANG


def t(key: str, **fmt) -> str:
    entry = _S.get(key)
    if entry is None:
        return key
    s = entry.get(_LANG) or entry.get("tr") or key
    if fmt:
        try:
            s = s.format(**fmt)
        except (KeyError, IndexError):
            pass
    return s
