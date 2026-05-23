import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import PIL.Image
import pandas as pd

# Sayfa Ayarları
st.set_page_config(page_title="Pirinç Türü Sınıflandırıcı", page_icon="🌾")

# Model yükleme (Önbelleğe alarak hızlandırıyoruz)
@st.cache_resource
def load_my_model():
    # Kendi model dosyanızın adını buraya yazın
    model = tf.keras.models.load_model('rice.keras')
    return model

# Tahmin Fonksiyonu
def predict_rice(img, model, class_names):
    # Görüntüyü modelin beklediği boyuta getiriyoruz (Örn: 224x224 veya 180x180)
    # Modelinizi eğitirken kullandığınız boyutu buraya yazın
    img = img.resize((240, 240)) 
    img_array = image.img_to_array(img)
    
    # Normalizasyon (Eğer eğitimde yaptıysanız)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0]) # Olasılık değerlerine dönüştürür
    
    return class_names[np.argmax(score)], 100 * np.max(score), predictions[0]

# Uygulama Başlığı
st.title("🌾 Pirinç Türü Tanıma Sistemi")
st.write("Bir pirinç tanesi görüntüsü yükleyin, yapay zeka türünü tahmin etsin.")

# Sınıf İsimleri (Eğitimdeki sırayla aynı olmalıdır)
class_names = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']

# Modeli Yükle
try:
    model = load_my_model()
    st.sidebar.success("Model başarıyla yüklendi!")
except:
    st.sidebar.error("Model dosyası bulunamadı! Lütfen 'pirinc_modeli.keras' dosyasını kontrol edin.")

# Dosya Yükleme Alanı
uploaded_file = st.file_uploader("Pirinç Görüntüsü Seçin...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Görüntüyü Göster
    img = PIL.Image.open(uploaded_file)
    st.image(img, caption='Yüklenen Görüntü', use_column_width=True)
    
    if st.button('Analiz Et'):
        with st.spinner('Yapay zeka görüntüyü inceliyor...'):
            label, confidence, all_scores = predict_rice(img, model, class_names)
            
            # Sonuç Ekranı
            st.success(f"Tahmin: **{label}**")
            st.info(f"Güven Oranı: **%{confidence:.2f}**")
            
            # Olasılık Grafiği
            st.subheader("Tür Olasılık Dağılımı")
            chart_data = pd.DataFrame(all_scores, index=class_names, columns=['Olasılık'])
            st.bar_chart(chart_data)

st.markdown("---")
st.caption("Rice Image Classification - Deep Learning Project")
