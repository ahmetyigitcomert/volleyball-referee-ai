# Voleybol IN/OUT Hakem Destek Sistemi

YZM209 Sayısal Görüntü İşleme dersi projesi. Sistem, TV yayınından alınan bir voleybol rallisinde topun yere değdiği anı bulur. Sonra o andaki temas noktasını saha çizgileriyle karşılaştırıp **IN / OUT / BELİRSİZ** kararı verir.

Adımlar:
1. **Saha (H3):** Her karede zemin rengi, morfoloji ve adaptif eşiklemeyle saha çokgeni bulunur.
2. **Top (H4):** Klasik yöntem (kare farkı, renk maskesi, bağlı bileşenler) ile ince ayarlı YOLO11s karşılaştırıldı. Sistemde CNN kullanılıyor.
3. **Yörünge ve temas anı (H5):** Top adayları kareden kareye bağlanır. Dikey hızın ani düşüşü (itki) yere ya da oyuncuya çarpmayı gösterir. İki mod var:
   - *Otomatik mod:* sekme testi, zaman penceresi ve ayak seviyesi testiyle çalışır; emin değilse "temas yok" der.
   - *İtiraz modu:* yere düştüğü bilinen rallide pencere içindeki en alçak top noktasını alır.
4. **Karar (H6):** Nokta–çokgen uzaklığına "çizgiye değen top IN" kuralı uygulanır (top yarıçapı eklenir). Çizgiye çok yakın vakalar BELİRSİZ sayılır.

## Klasör yapısı

```
main.py                 1. hafta kamera uygulaması (python main.py, --source video.mp4, --fps-test)
panel.py                hakem paneli: klip aç, sistem karar verir, hakem onaylar ya da değiştirir
camera/                 kamera/kayıt uygulaması, ön işleme, FPS testi (H1)
pipeline/               sistemin çekirdeği
  court.py              saha çokgeni ve nokta–çokgen uzaklığı (H3)
  ball_classic.py       klasik top tespiti (H4)
  trajectory.py         yörünge, itki, otomatik mod ve itiraz modu (H5)
  decision.py           karar modülü: tek klibin IN / OUT / BELİRSİZ kararı (H6)
tools/                  veri hazırlama, eğitim, değerlendirme ve demo betikleri
data/events.csv         IN/OUT referans tablosu: 296 klip, elle işaretli temas karesi ve karar
runs/ball5k_m1234c/weights/best.pt   eğitilmiş top modeli (YOLO11s)
```

`tools/` içindeki betikler aşamalara göre:

| Aşama | Betikler |
|---|---|
| Veri | `extract_frames.py`, `court_view_clips.py`, `make_split.py`, `make_match2_split.py`, `make_subset.py`, `prelabel.py`, `label_tool.py`, `event_tool.py`, `make_contact_frames.py`, `make_finetune_set.py` |
| Saha (H3) | `court_eval.py`, `court_demo.py`, `court_steps.py` |
| Top (H4) | `train_yolo.py`, `eval_ball.py`, `eval_classic.py`, `compare_models.py`, `res_experiment.py` |
| Temas (H5) | `h5_detect.py`, `h5_persons.py`, `eval_h5.py`, `h5_plots.py`, `h5_demo.py` |
| Karar (H6) | `inout_oracle.py`, `h6_band.py` |
| Tüm sistem | `referee.py`, `perf_test.py` (süre ölçümleri, `runs/perf/`) |

Her betiğin başındaki açıklamada kullanımı yazıyor.

## Hakem paneli

```
python panel.py
python panel.py video.mp4      (ya da bir klip klasörü)
```

- **Video aç:** 60 saniyeden kısa bir video ralli klibi sayılır ve hemen karara verilir. Daha uzun bir video maç videosu sayılır. Panel onu ana kamera bölümlerine kırpmayı önerir (`tools/court_view_clips.py`). Kırpma NVIDIA ekran kartında yapılır; uygun kart yoksa aynı adımlar işlemcide çalışır. Kırpılan klipler `data/clips/<video>/` klasörüne yazılır. Her klip, yayın yönetmeninin sayıdan sonra başka kameraya geçtiği anda biter; karar adımı da bu biçimi bekler.
- **Klasör aç:** daha önce kırpılmış kliplerin olduğu bir klasörü açar.
- Klipler listelenince saha rengi tahmin edilir. Klipten birkaç kare alınır ve sahanın bulunduğu renk seçilir. Saha hiçbir tanımlı renkte bulunamazsa panel uyarır.
- Listeden bir klip seçilince sistem karar verir. **Hepsine karar ver** bütün kliplere karar verir ve sonuçları `runs/panel/batch_<klasör>_<mod>.csv` dosyasına yazar.
- Panel temas karesini saha sınırı ve topun 3 kat büyütülmüş görüntüsüyle gösterir. **Yavaş tekrar** temastan önceki son saniyeyi 1/4 hızda, top izi ile oynatır.
- Hakem sistemi onaylar ya da IN / OUT verir. BELİRSİZ ve "karar yok" durumlarında kararı yalnızca hakem verebilir. Kararlar `runs/panel/decisions.csv` dosyasına yazılır.

Sınırlar:
- Sistem yalnızca turuncu ve bej sahaları tanır.
- İtiraz modu her klipte topun yere düştüğünü varsayar. Topun yere düşmediği bir klipte de IN/OUT der. Bu durumu otomatik mod yakalar.

## Bir klipte çalıştırma (komut satırı)

```
python tools/referee.py klip.mp4                                    itiraz modu, turuncu saha
python tools/referee.py klip.mp4 --mode auto --court-colour beige   otomatik mod, bej saha
```

Klip, topun son düşüşünden önce başlamalı ve sayıdan sonraki yayın kesmesiyle bitmeli. Temas, klibin sonundan 1,5–3,5 s önce aranır. Araç kararı, temas karesini ve çizgiye uzaklığı yazar. Temas karesinin işaretli resmini `runs/referee/` klasörüne kaydeder.

## Kurulum

Python 3.11 ve NVIDIA GPU (CUDA 12.8) ile denendi.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Oyuncu kutuları (`tools/h5_persons.py`) için hazır COCO modeli `yolo11s.pt` proje kök dizininde olmalı. Ultralytics sürümünden indirilebilir.

## Veri

Maç videoları, klipler ve etiketli kareler depoda **yok**: TV yayını oldukları için telif kapsamındalar ve toplam boyutları yaklaşık 17 GB. Betikler şu düzeni bekliyor:

```
data/videos/<maç>.mp4                          maç videoları
data/clips/<maç>/<maç>_clipNNNN_SS-DD-SS.mp4   sahayı gösteren ana kamera klipleri (court_view_clips.py)
data/frames_label/<küme>/{images,labels}       YOLO biçiminde etiketli kareler (label_tool.py)
data/dataset/                                  eğitim kümeleri (make_subset.py, make_finetune_set.py)
```

Kullanılan maçlar:
- maç 1 (Ankara)
- maç 2 (VNL, Hong Kong)
- maç 3 (EuroVolley 2026 finali, İstanbul)
- maç 4 (Kulüpler Dünya Şampiyonası, São Paulo)

Her maç klip bazında eğitim ve test yarılarına bölündü. Parametre ayarı yalnızca maç 2'de yapıldı; maç 3–4 test olarak kullanıldı. Genel top verisi olarak açık lisanslı (CC BY 4.0) bir Roboflow voleybol topu veri setinden 5.000 görüntü alındı.

## Sonuçlar (test maçları 3–4, 108 IN/OUT teması)

| | Kapsama | Karar verilenlerde doğruluk |
|---|---|---|
| İtiraz modu | %86 | %78 |
| Otomatik mod | %39 | %95 |
| Temas karesi elle verildiğinde (üst sınır) | %86 | %94 |

Kapsama, sistemin BELİRSİZ demeden karar verdiği vakaların oranıdır. Top tespiti (top-1 F1, 10 px isabet yarıçapı):

| | Maç 2 | Maç 3 | Maç 4 |
|---|---|---|---|
| CNN | 0,74 | 0,66 | 0,91 |

Aynı maç 2 test karelerinde (110 kare) klasik yöntem F1 0,07, CNN F1 0,70 verdi.
