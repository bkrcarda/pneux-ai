import io
import os
import base64
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# ---------------------------------------------------------
# MARKA VE İSİM AYARI
# ---------------------------------------------------------
MARKA_ADI = "PneuX AI"
ALT_ACIKLAMA = "Açıklanabilir Göğüs Röntgeni Zatürre Ön Tarama ve Karar Destek İstasyonu"
TIBBI_UYARI = "⚠️ Klinik karar destek ve eğitim amaçlı ön tarama sistemidir; kesin tıbbi tanı yerine geçmez."

# ---------------------------------------------------------
# 1. SAYFA YAPILANDIRMASI
# ---------------------------------------------------------
st.set_page_config(
    page_title=f"{MARKA_ADI} — Klinik Radyoloji Platformu",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

    /* Streamlit varsayılan kenar çubuğunu, üst menüyü ve alt yazıyı tamamen gizle */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    #MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {
        display: none !important;
    }

    /* Ana Sayfa Zemini - Sıcak Krem & Ferah Klinik Ton */
    .stApp {
        background-color: #FAF8F5;
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1A1F1C;
        overflow-x: hidden !important;
    }

    /* Üst boşluğu sıfırla ki banner ekranın en tepesine yapışsın */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-top: 0rem !important;
        margin-top: 0rem !important;
    }

    .block-container {
        padding-bottom: 2.5rem !important;
        max-width: 1380px !important;
    }

    .block-container > div:first-child {
        margin-top: -1rem !important;
    }

    /* HİÇ KIRPILMADAN VE EZİLMEDEN TAM GENİŞLİKLİ BANNER */
    .full-banner-gorsel {
        width: 100vw;
        position: relative;
        left: 50%;
        right: 50%;
        margin-left: -50vw;
        margin-right: -50vw;
        margin-bottom: 28px;
        border-bottom: 1px solid #0D3326;
        box-shadow: 0 8px 28px rgba(16, 61, 46, 0.14);
        background-color: #103D2E;
        overflow: hidden;
    }

    .full-banner-gorsel img {
        width: 100%;
        height: auto;
        display: block;
    }

    .full-banner {
        width: 100vw;
        position: relative;
        left: 50%;
        right: 50%;
        margin-left: -50vw;
        margin-right: -50vw;
        background: linear-gradient(120deg, #103D2E 0%, #185742 55%, #1F6E54 100%);
        padding: 34px 0 36px 0;
        margin-bottom: 28px;
        border-bottom: 1px solid #0D3326;
        box-shadow: 0 8px 28px rgba(16, 61, 46, 0.14);
        color: #FFFFFF;
    }

    .banner-ic {
        max-width: 1340px;
        margin: 0 auto;
        padding: 0 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 24px;
        flex-wrap: wrap;
    }

    .banner-sol {
        display: flex;
        align-items: center;
        gap: 20px;
    }

    .banner-ikon {
        width: 64px;
        height: 64px;
        min-width: 64px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.24);
        backdrop-filter: blur(8px);
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 30px;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.15);
    }

    .banner-ust-etiket {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11.5px;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: #9EE3C7;
        margin-bottom: 4px;
    }

    .banner-baslik {
        font-size: 30px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.6px;
        line-height: 1.15;
        margin: 0;
    }

    .banner-alt {
        font-size: 14.5px;
        color: #D6EAE1;
        margin-top: 5px;
    }

    .banner-uyari {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-top: 12px;
        font-size: 12.5px;
        font-weight: 600;
        color: #FFE8B3;
        background: rgba(0, 0, 0, 0.24);
        border: 1px solid rgba(255, 232, 179, 0.28);
        padding: 5px 13px;
        border-radius: 8px;
    }

    .banner-sag {
        display: flex;
        align-items: center;
        gap: 10px;
    }

    .banner-rozet {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12.5px;
        font-weight: 600;
        padding: 8px 14px;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.11);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Kart Konteynerleri */
    .panel-kart {
        background: #FFFFFF;
        border: 1px solid #E6E0D6;
        border-radius: 18px;
        padding: 22px 24px;
        box-shadow: 0 4px 18px rgba(26, 31, 28, 0.03);
        margin-bottom: 16px;
    }
    .panel-baslik {
        font-size: 13px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        color: #6A726D;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* Dosya Yükleyici Özelleştirme */
    section[data-testid="stFileUploader"] {
        background-color: #FCFBF9;
        border: 1.5px dashed #CFC7BA;
        border-radius: 14px;
        padding: 12px;
    }
    section[data-testid="stFileUploader"]:hover {
        border-color: #1E6B52;
        background-color: #F7FAF8;
    }

    /* Teşhis Sonuç Kartları */
    .teshis-pozitif {
        background: #FFF6F5;
        border: 1px solid #F3C6C2;
        border-left: 5px solid #C93B2B;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .teshis-negatif {
        background: #F3FAF6;
        border: 1px solid #C2E5D1;
        border-left: 5px solid #1E7E4E;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }

    /* Olasılık İlerleme Çubuğu */
    .bar-kapsayici {
        background: #EFECE6;
        height: 10px;
        border-radius: 999px;
        overflow: hidden;
        margin-top: 8px;
        margin-bottom: 4px;
    }

    /* Sekmeler */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #F2EFE9;
        padding: 5px;
        border-radius: 12px;
        border: 1px solid #E6E0D6;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 18px;
        font-weight: 600;
        font-size: 13.5px;
        color: #525A55;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #181C19 !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }

    /* İndirme Butonu */
    .stDownloadButton > button {
        background-color: #1E6B52 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
        width: 100%;
    }
    .stDownloadButton > button:hover {
        background-color: #16533F !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# 2. MODEL YÜKLEME VE GRAD-CAM MOTORU
# ---------------------------------------------------------
@st.cache_resource
def modeli_yukle():
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_yolu = os.path.join("models", "zaturre_densenet121.pth")
    kayitli_paket = torch.load(model_yolu, map_location=cihaz, weights_only=False)
    sinif_adlari = kayitli_paket["sinif_adlari"]
    resim_boyutu = kayitli_paket["resim_boyutu"]

    model = models.densenet121(weights=None)
    giris_ozellik_sayisi = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(giris_ozellik_sayisi, len(sinif_adlari))
    )

    model.load_state_dict(kayitli_paket["model_agirliklari"])
    model = model.to(cihaz)
    model.eval()
    return model, sinif_adlari, resim_boyutu, cihaz, kayitli_paket


def analiz_et(secili_model, orijinal_resim, resim_boyutu, cihaz, isi_seffafligi=0.45):
    on_isleme = transforms.Compose([
        transforms.Resize((resim_boyutu, resim_boyutu)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    girdi_tensoru = on_isleme(orijinal_resim).unsqueeze(0).to(cihaz)

    ozellik_haritalari = secili_model.features(girdi_tensoru)
    ozellik_haritalari.retain_grad()

    cikti = F.relu(ozellik_haritalari, inplace=False)
    cikti = F.adaptive_avg_pool2d(cikti, (1, 1))
    cikti = torch.flatten(cikti, 1)
    cikti = secili_model.classifier(cikti)

    zaturre_puani = cikti[0, 1]
    secili_model.zero_grad()
    zaturre_puani.backward()

    gradyanlar = ozellik_haritalari.grad
    agirliklar = torch.mean(gradyanlar, dim=(2, 3), keepdim=True)
    isi_haritasi = torch.sum(agirliklar * ozellik_haritalari.detach(), dim=1).squeeze()

    isi_haritasi = torch.relu(isi_haritasi).cpu().numpy()
    if np.max(isi_haritasi) > 0:
        isi_haritasi = isi_haritasi / np.max(isi_haritasi)

    olasiliklar = torch.softmax(cikti, dim=1)[0].detach().cpu().numpy()

    gosterim_boyutu = 460
    orijinal_dizi = np.array(orijinal_resim.resize((gosterim_boyutu, gosterim_boyutu)))

    renkli_harita = cv2.resize(isi_haritasi, (gosterim_boyutu, gosterim_boyutu))
    renkli_harita = np.uint8(255 * renkli_harita)
    renkli_harita = cv2.applyColorMap(renkli_harita, cv2.COLORMAP_JET)
    renkli_harita = cv2.cvtColor(renkli_harita, cv2.COLOR_BGR2RGB)

    birlestirilmis_goruntu = cv2.addWeighted(
        orijinal_dizi, 1.0 - isi_seffafligi, renkli_harita, isi_seffafligi, 0
    )
    return olasiliklar, orijinal_dizi, renkli_harita, birlestirilmis_goruntu


def dizi_to_base64(goruntu_dizisi):
    pil_resim = Image.fromarray(goruntu_dizisi)
    tampon = io.BytesIO()
    pil_resim.save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode("utf-8")


@st.cache_data
def banner_panoramik_base64_getir():
    banner_yolu = os.path.join("assets", "banner.jpeg")
    if not os.path.exists(banner_yolu):
        return None
    img = Image.open(banner_yolu).convert("RGB")
    w, h = img.size
    # Çarpan 4.35 yerine 3.45 yapılarak banner yüksekliği ve yazı boyutları hafif büyütüldü
    hedef_w = max(w, int(h * 3.45))
    if hedef_w > w:
        yan_genislik = (hedef_w - w) // 2
        sol_serit = img.crop((0, 0, min(40, w), h)).resize((yan_genislik, h), Image.Resampling.LANCZOS)
        sag_serit = img.crop((max(0, w - 40), 0, w, h)).resize((hedef_w - w - yan_genislik, h), Image.Resampling.LANCZOS)
        tuval = Image.new("RGB", (hedef_w, h))
        tuval.paste(sol_serit, (0, 0))
        tuval.paste(img, (yan_genislik, 0))
        tuval.paste(sag_serit, (yan_genislik + w, 0))
    else:
        tuval = img

    tampon = io.BytesIO()
    tuval.save(tampon, format="JPEG", quality=95)
    return base64.b64encode(tampon.getvalue()).decode("utf-8")


# ---------------------------------------------------------
# 3. ETKİLEŞİMLİ SÜRGÜLÜ KARŞILAŞTIRMA BİLEŞENİ
# ---------------------------------------------------------
def etkilesimli_surgu_goster(orijinal_dizi, gradcam_dizi):
    img1_b64 = dizi_to_base64(orijinal_dizi)
    img2_b64 = dizi_to_base64(gradcam_dizi)

    html_kodu = f"""
    <div style="display:flex; justify-content:center; padding:6px 0; font-family:'Plus Jakarta Sans',sans-serif;">
      <div id="kapsayici" style="position:relative; width:460px; height:460px; border-radius:16px; overflow:hidden; box-shadow:0 10px 28px rgba(0,0,0,0.12); border:1px solid #DCD5C9; user-select:none; cursor:ew-resize;">
        <img src="data:image/png;base64,{img2_b64}" style="width:460px; height:460px; display:block; pointer-events:none;" />
        <span style="position:absolute; top:14px; right:14px; background:rgba(24,28,25,0.82); color:#fff; font-size:11px; font-weight:700; padding:5px 11px; border-radius:8px;">Grad-CAM Odak</span>

        <div id="ust_katman" style="position:absolute; top:0; left:0; width:50%; height:460px; overflow:hidden;">
          <img src="data:image/png;base64,{img1_b64}" style="width:460px; height:460px; max-width:none; display:block; pointer-events:none;" />
          <span style="position:absolute; top:14px; left:14px; background:rgba(255,255,255,0.92); color:#181C19; font-size:11px; font-weight:700; padding:5px 11px; border-radius:8px;">Orijinal Röntgen</span>
        </div>

        <div id="cizgi" style="position:absolute; top:0; left:50%; width:2.5px; height:460px; background:#FFFFFF; box-shadow:0 0 10px rgba(0,0,0,0.45); transform:translateX(-50%); pointer-events:none;">
          <div style="position:absolute; top:50%; left:50%; transform:translate(-50%,-50%); width:36px; height:36px; border-radius:50%; background:#FFFFFF; color:#181C19; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:14px; box-shadow:0 4px 12px rgba(0,0,0,0.28);">
            ⇄
          </div>
        </div>
      </div>
    </div>

    <script>
      const kapsayici = document.getElementById('kapsayici');
      const ust = document.getElementById('ust_katman');
      const cizgi = document.getElementById('cizgi');
      let surukleniyor = false;

      function guncelle(clientX) {{
        const rect = kapsayici.getBoundingClientRect();
        let x = clientX - rect.left;
        if (x < 0) x = 0;
        if (x > rect.width) x = rect.width;
        const yuzde = (x / rect.width) * 100;
        ust.style.width = yuzde + '%';
        cizgi.style.left = yuzde + '%';
      }}

      kapsayici.addEventListener('mousedown', () => surukleniyor = true);
      window.addEventListener('mouseup', () => surukleniyor = false);
      window.addEventListener('mousemove', (e) => {{ if (surukleniyor) guncelle(e.clientX); }});
      kapsayici.addEventListener('click', (e) => guncelle(e.clientX));
      kapsayici.addEventListener('touchmove', (e) => guncelle(e.touches[0].clientX));
    </script>
    """
    components.html(html_kodu, height=480)


# ---------------------------------------------------------
# 4. MODELİ YÜKLE VE TAM GENİŞLİKLİ ÜST BANNER GÖSTER
# ---------------------------------------------------------
model, sinif_adlari, resim_boyutu, cihaz, paket_bilgisi = modeli_yukle()
KARAR_ESIGI = 50

banner_b64 = banner_panoramik_base64_getir()
if banner_b64:
    st.markdown(f"""
    <div class="full-banner-gorsel">
      <img src="data:image/jpeg;base64,{banner_b64}" alt="{MARKA_ADI} Banner" />
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="full-banner">
      <div class="banner-ic">
        <div class="banner-sol">
          <div class="banner-ikon">🫁</div>
          <div>
            <div class="banner-ust-etiket">EXPLAINABLE THORACIC IMAGING AI</div>
            <h1 class="banner-baslik">{MARKA_ADI}</h1>
            <div class="banner-alt">{ALT_ACIKLAMA}</div>
            <div class="banner-uyari">{TIBBI_UYARI}</div>
          </div>
        </div>
        <div class="banner-sag">
          <span class="banner-rozet">Mimari: DenseNet-121</span>
          <span class="banner-rozet">Test ROC-AUC: {paket_bilgisi['test_auc']:.4f}</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# 5. ANA ÇALIŞMA ALANI: 2 SÜTUNLU KLİNİK İSTASYON
# ---------------------------------------------------------
sol_kolon, sag_kolon = st.columns([1.05, 1.95], gap="large")

with sol_kolon:
    st.markdown('<div class="panel-kart"><div class="panel-baslik"><span>01 • Röntgen Görüntüsü Yükleme</span></div>', unsafe_allow_html=True)
    yuklenen_dosya = st.file_uploader(
        "PA Akciğer Röntgeni Seçin (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )
    if yuklenen_dosya is not None:
        boyut_kb = len(yuklenen_dosya.getvalue()) / 1024
        st.caption(f"📄 **{yuklenen_dosya.name}** ({boyut_kb:.1f} KB)")
    else:
        st.caption("Desteklenen formatlar: JPG, JPEG, PNG • Otomatik 224×224 ön işleme")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel-kart"><div class="panel-baslik"><span>02 • Görselleştirme Ayarı</span></div>', unsafe_allow_html=True)
    isi_yogunlugu = st.slider(
        "Grad-CAM Isı Haritası Opaklığı",
        min_value=0.20,
        max_value=0.80,
        value=0.45,
        step=0.05
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="panel-kart" style="background:#F6F3ED;">
      <div class="panel-baslik"><span>03 • Model Doğrulama Özeti</span></div>
      <div style="display:flex; justify-content:space-between; font-size:13.5px; margin-bottom:8px;">
        <span style="color:#5E6661;">Bağımsız Test ROC-AUC</span>
        <strong style="font-family:'JetBrains Mono',monospace;">{paket_bilgisi['test_auc']:.4f}</strong>
      </div>
      <div style="display:flex; justify-content:space-between; font-size:13.5px; margin-bottom:8px;">
        <span style="color:#5E6661;">Doğrulama ROC-AUC</span>
        <strong style="font-family:'JetBrains Mono',monospace;">{paket_bilgisi['dogrulama_auc']:.4f}</strong>
      </div>
      <div style="display:flex; justify-content:space-between; font-size:13.5px;">
        <span style="color:#5E6661;">Zatürre Yakalama (Recall)</span>
        <strong style="font-family:'JetBrains Mono',monospace;">%99.74</strong>
      </div>
    </div>
    """, unsafe_allow_html=True)


with sag_kolon:
    if yuklenen_dosya is None:
        st.markdown("""
        <div class="panel-kart" style="min-height:480px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; padding:48px;">
          <div style="width:64px; height:64px; border-radius:16px; background:#F3EFE8; display:flex; align-items:center; justify-content:center; font-size:28px; margin-bottom:16px;">🫁</div>
          <h3 style="margin:0 0 8px 0; font-size:21px; font-weight:700; color:#1E2420;">Radyolojik Analiz İçin Röntgen Bekleniyor</h3>
          <p style="color:#6B736E; max-width:460px; font-size:14.5px; line-height:1.6; margin:0;">
            Sol panelden bir göğüs röntgeni yüklediğinizde DenseNet-121 modeli milisaniyeler içinde sınıf olasılıklarını hesaplar ve <b>Grad-CAM anatomik odak haritasını</b> oluşturur.
          </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        secilen_resim = Image.open(yuklenen_dosya).convert("RGB")
        olasiliklar, orijinal_dizi, sadece_harita, birlesik_goruntu = analiz_et(
            model, secilen_resim, resim_boyutu, cihaz, isi_seffafligi=isi_yogunlugu
        )

        normal_yuzde = olasiliklar[0] * 100
        zaturre_yuzde = olasiliklar[1] * 100
        zaturre_tespit = zaturre_yuzde >= KARAR_ESIGI

        # Teşhis Kartı
        if zaturre_tespit:
            st.markdown(f"""
            <div class="teshis-pozitif">
              <div style="font-size:12px; font-weight:800; color:#B52B1D; letter-spacing:0.6px;">POZİTİF RADYOLOJİK BULGU</div>
              <div style="font-size:21px; font-weight:800; color:#181C19; margin-top:4px;">
                Zatürre (Pneumonia) Bulgusu Saptandı — %{zaturre_yuzde:.2f}
              </div>
              <div style="font-size:13.5px; color:#5A3834; margin-top:4px;">
                Akciğer parankiminde infiltrasyon/opaklık örüntüsü tespit edildi. Isı haritasındaki kırmızı odak bölgelerini inceleyin.
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="teshis-negatif">
              <div style="font-size:12px; font-weight:800; color:#166B41; letter-spacing:0.6px;">NEGATİF RADYOLOJİK BULGU</div>
              <div style="font-size:21px; font-weight:800; color:#181C19; margin-top:4px;">
                Normal Akciğer Görünümü — %{normal_yuzde:.2f}
              </div>
              <div style="font-size:13.5px; color:#355644; margin-top:4px;">
                Akciğer parankim alanları normal radyolojik sınırlarda değerlendirildi.
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Olasılık Dağılım Kartları
        o1, o2 = st.columns(2)
        with o1:
            st.markdown(f"""
            <div class="panel-kart" style="padding:16px 20px;">
              <div style="display:flex; justify-content:space-between; align-items:baseline;">
                <span style="font-size:13px; font-weight:600; color:#5E6661;">Zatürre (Pneumonia) Olasılığı</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:22px; font-weight:700; color:#C93B2B;">%{zaturre_yuzde:.2f}</span>
              </div>
              <div class="bar-kapsayici">
                <div style="width:{zaturre_yuzde:.1f}%; height:100%; background:#C93B2B; border-radius:999px;"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        with o2:
            st.markdown(f"""
            <div class="panel-kart" style="padding:16px 20px;">
              <div style="display:flex; justify-content:space-between; align-items:baseline;">
                <span style="font-size:13px; font-weight:600; color:#5E6661;">Normal (Sağlıklı) Olasılığı</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:22px; font-weight:700; color:#1E7E4E;">%{normal_yuzde:.2f}</span>
              </div>
              <div class="bar-kapsayici">
                <div style="width:{normal_yuzde:.1f}%; height:100%; background:#1E7E4E; border-radius:999px;"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Sekmeli Görsel İnceleme İstasyonu
        st.markdown('<div class="panel-kart">', unsafe_allow_html=True)
        sekme1, sekme2, sekme3 = st.tabs([
            "⇄ Etkileşimli Sürgü İnceleme",
            "🔬 3 Katmanlı Radyoloji Görünümü",
            "📄 Rapor & Dışa Aktar"
        ])

        with sekme1:
            st.caption("Ortadaki beyaz tutamacı sağa-sola kaydırarak orijinal röntgen ile Grad-CAM ısı haritasını üst üste karşılaştırın.")
            etkilesimli_surgu_goster(orijinal_dizi, birlesik_goruntu)

        with sekme2:
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown("**1. Orijinal Röntgen**")
                st.image(orijinal_dizi, use_container_width=True)
            with g2:
                st.markdown("**2. Grad-CAM Aktivasyon**")
                st.image(sadece_harita, use_container_width=True)
            with g3:
                st.markdown("**3. Birleştirilmiş Odak**")
                st.image(birlesik_goruntu, use_container_width=True)

        with sekme3:
            st.markdown("#### Klinik Karar Destek Özeti")
            st.write(f"- **Dosya Adı:** `{yuklenen_dosya.name}`")
            st.write(f"- **Mimari & Doğrulama:** `DenseNet-121 | Test ROC-AUC: {paket_bilgisi['test_auc']:.4f}`")
            st.write(f"- **Zatürre Skoru:** `%{zaturre_yuzde:.2f}` | **Normal Skoru:** `%{normal_yuzde:.2f}`")
            st.write(f"- **Klinik Karar:** `{'Zatürre Bulgusu Saptandı' if zaturre_tespit else 'Normal Görünüm'}`")

            cikti_pil = Image.fromarray(birlesik_goruntu)
            indir_tampon = io.BytesIO()
            cikti_pil.save(indir_tampon, format="PNG")

            st.download_button(
                label="⬇️ Grad-CAM Radyoloji Çıktısını İndir (PNG)",
                data=indir_tampon.getvalue(),
                file_name=f"pneux_gradcam_{os.path.splitext(yuklenen_dosya.name)[0]}.png",
                mime="image/png"
            )
        st.markdown('</div>', unsafe_allow_html=True)