# ÖNEMLİ NOTLAR;
# 1- Yazım denetimi fonksiyonu başarılı bir şekilde çalıştığı için yaklaşık 5 dk kadar bekleme süresi gerçekleşiyor,
# denetim işlemi bittiğinde kodlar başarılı bir şekilde çalışmaya devam ediyor.
# 2- ngram_range=(1,3), max_features=10000, min_df=3, max_df=0.85, test_size=0.3, random_state=147, random.seed(147),np.random.seed(147),
# torch.manual_seed(147), hidden_dim=250, nn.Dropout(0.2), max_epochs = 500, lr = 0.0001, batch_size = 64, optimizer__weight_decay = 0.01 değerleri
# modeli yüksek başarıda ve hatasız şekilde çalışması için deneme-yanılma yöntemi sonucu belirlenmiştir.

# VERİ ÖN İŞLEME & METİN MADENCİLİĞİ (2.- 3. ve 4. İŞ PAKETLERİ)
# Gerekli Kütüphanelerin Tanımlanması (1. Adım)

# Hem veri ön işleme hem de metin madenciliği adımlarında kullanılanlar;
import mysql.connector # MySQL'deki kullanılacak verilerin bulunduğu veritabanına bağlanmak için eklendi
import pandas as pd # veri bilimi/analizi/ön işleme alanındaki temel kütüphane olduğu için ekklendi (ayrıca DataFrame işlemlerinde de kullanıldı)
import nltk # doğal dil işleme süreçlerinde kullanılan kütüphane olup metin madenciliği ve veri ön işleme adımları için eklendi

# Sadece veri ön işleme adımlarında kullanılanlar;
from nltk.tokenize import word_tokenize # tweetlerin yani text formatındaki verilerin kelimelere ayrılması için eklendi
from nltk.corpus import stopwords # nltk kütüphanesi içinde var olan 'durak kelimelerin' çekilip ilgili kod bloğu/fonksiyonda kullanılması için eklendi
from datetime import datetime # çekilen gönderilerdeki tarih-paylaşım saati - paylaşım tarihi değişkenlerini ve verilerini düzenlemek için eklendi
import re # çekilen gönderilerde var olabilecek format - karakter dizini gibi hatalarını bulabilmek için eklendi
from spellchecker import SpellChecker # json uzantılı ve yazım denetim fonksiyonuna eklenmiş sözlüğe göre her bir kelimenin yazılışını kontrol etmeyi sağlamak için eklendi

# Sadece metin madenciliği (metin sınıflandırma ve duygu analizi) adımlarında kullanılanlar;
import numpy as np # matematiksel ve analiz adımları için eklendi
import matplotlib.pyplot as plt # tanımlanan grafiklerin oluşturulması ve görselleştirilmesi için eklendi
from sklearn.feature_extraction.text import TfidfVectorizer # çekilen gönderilere uygun etiket atamak amacıyla belirlenen etiket değişkenleri sayısal formata dönüştürmek için eklendi
from sklearn.model_selection import train_test_split # dataframe'de aktarılmış verilerin hatasız şekilde test-eğitim olarak ayrılması için eklendi
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, classification_report, roc_curve, precision_recall_curve, auc, roc_auc_score
# üstteki kod sırasıyla; doğruluk oranı, hata matrisi, (pozitif örneklerin ne kadarınının gerçek pozitif olduğunu gösteren) hassasiyet skoru,
# duyarlılık skoru, f1 skoru, yapılan sınıflandırmanının raporu, roc eğrisi ve hassasiyet-geri çağırma eğrisini oluşturmak için eklendi
from sklearn.feature_selection import chi2 # modelle ilgili daha da açıklayıcı grafiklerinden birinde kullanılan ki-kare testi yapmak için eklendi

# Sadece metin sınıflandırma adımlarında kullanılanlar;
import matplotlib.colors as mcolors # matplotlib kütüphanesi içinde tanımlı olan renkleri grafiklerde kullanabilmek için eklendi
from matplotlib.lines import Line2D # grafiklerde 2d çizgiler ve özelliklerini kullanabilmek için eklendi
import seaborn as sns # matplotlib dışındaki özellikleri kullanarak verilerin görselleştirilmesi için eklendi
from sklearn.utils.class_weight import compute_class_weight # verilere atanmış etiketlerin dengesiz olması durumunda ağırlıklarını hesaplayıp perfromansı optimize etmek için eklendi
from skorch import NeuralNetClassifier # kullanılan pytorch modelini scikit-learn yapısıyla birleştirmek ve eğitim - performans değerlendirme işlemlerini optimize etmek için eklendi
from sklearn.preprocessing import label_binarize # gerekli olan çoklu sınıflandırma için çok sınıflı kategorik etiketleri ikili hale çevirmek için eklendi
from sklearn.decomposition import PCA # modelle ilgili daha da açıklayıcı grafiklerinden birinde kullanılan temel bileşen analizi için eklendi
from sklearn.manifold import TSNE # modelle ilgili daha da açıklayıcı grafiklerinden birinde kullanılan t-dağıtılmış stokastik komşu yerleştirme için eklendi
import torch # pytorch modelini kullanmak için eklendi (bu sayede derin öğrenme yöntemine daha yakın bir çalışmayı sağlar)
import torch.nn as nn # pytorch modelinin sinir ağ yapısını kullanabilmek için eklendi
import random # model tahmin yaparken her çalışmada rastgele değer seçmesini sağlar ancak her seferinde aynı değerleri seçmesi için atanan sabiti değeri için eklendi
from typing import List, Dict # liste ve sözlük veri tiplerini parametrelerde kullanabilmek için eklendi
from wordcloud import WordCloud # kelime bulutu grafiğini oluşturmak için eklendi

# Sadece duygu analizi adımlarında kullanılanlar;
from sklearn.linear_model import LogisticRegression # duygu analizi modelini kurarken logistic regresyon kullanabilmek için eklendi
from gensim.models import Word2Vec # model eğitiminde word2vec yöntemini kullanabilmek için eklendi
import squarify # ağaç haritası oluşturmak için eklendi

# metin madenciliğine uygun ön işlemede kullanılan nltk kütüphanesi için gereken yüklemeler için eklendi
nltk.download('punkt') # metin madenciliğinde de gerekli / noktalama işaretleri için
nltk.download('stopwords') # durak kelimeler için
durak_k = set(stopwords.words('turkish')) # nltk kütüphanesindeki Türkçe tanımlanmış olan durak kelimeleri değişkene atanması için eklendi

# --------------
# MySQL'deki Veri Tabanından Veri Ön İşleme ve Metin Madenciliği (metin sınıflandırma & duygu analizi) Uygulanacak Verilerin Çekilmesi (2. Adım)

# MySQL bağlantısı için gerekli olan bilgiler tanımlandı
db_host = "localhost" # verilerin kaydedileceği mysql server adı tanımlandı
db_user = "root" # verilerin kaydedileceği mysql server kullanıcısının adı tanımlandı
db_password = "..." # verilerin kaydedileceği mysql server şifresi tanımlandı 
# Gizlilik nedeniyle şifre gizlenmiştir.
db_name = "twitter_verileri" # verilerin kaydedileceği veri tabanı adı tanımlandı
# table_name = "tweets" # verilerin kaydedileceği tablo adı tanımlandı
# table_name'in aşağıda select sorgusunda kullanılacağı için ayrıca tanımlanmasına gerek yok

# tanımlanan fonksiyon parametreleri (mysql bilgileri), bir değişkene atanması için eklendi
connection = mysql.connector.connect(host=db_host, user=db_user, password=db_password, database=db_name)

sorgu = "SELECT * FROM tweets" # veri tabanındaki tablodan istenen verilerin çekilmesi için sql mantığında seçim cümlesi yazılıp bir değişkene atandı
# üstteki kod mantığı -> sql üzerinden istenilen verilerin python'a aktarılmasını sağlamak için eklendi
# sql sorgusu mantığı ile veri çekebilmek için eklendiler;
cursor = connection.cursor()
cursor.execute(sorgu)
sonuc = cursor.fetchall()
sutunlar = cursor.column_names # sütun isimlerinin alınması için eklendi

# --------------
# Veri Tabanı Üzerinden Çekilen Verileri Python'daki Tablo Mantığına Uygun Hale Getirme (DataFrame Oluşturma) (3. Adım)
x_df = pd.DataFrame(sonuc, columns=sutunlar) # sütun adlarını ve sql sorgu 'sonuc'larını x_df adlı dataframe'e aktarır

x_df = x_df.sort_values(by='id') # verileri id'ye göre kontrol etmek ve tekrar eden tweet'lerin daha düşük id'li değerini almak için eklendi
# kısaca üstteki kod; 1'den fazla kez çekilip sql'e aktarılmış verilerin tek bir kere çekilmesini sağlar
x_df = x_df.drop_duplicates(subset='Tweet', keep='first') # üstteki kodun devamı mantığında olup tweetlere göre tekrar edenler arasında ilkinin çekilmesi için eklendi

print(x_df) # dataframe hakkında bilgi vermek için eklendi
print(x_df.head()) # ilk 5 satırı yazdırmak için eklendi
print(x_df.info()) # dataframe hakkında detaylı bilgi vermek için eklendi
print(x_df.Tweet) # Tweet sütununu yazdırmak için eklendi
print(x_df.Hashtagler) # Hashtagler sütununu yazdırmak için eklendi
print(x_df.isnull().sum()) # boş değerlerin toplamlarını yazdırmak için eklendi

# --------------
# VERİ ÖN İŞLEME (4. Adım)
# Veri Ön İşleme Adımları için Gerekli Olan Fonksiyonların Tanımı (4.1 Adım)

# tarih formatında hata varsa diye tekrardan sql'e uygun format düzenlenmesini sağlamak için tanımlandı
def tarih_formati(date_str):
    try:
        return datetime.strptime(str(date_str), "%Y-%m-%d %H:%M:%S") # python'a uygun datetime yazım stili tanımlandı
    except ValueError:
        return None

# temizlenecek emojilere uygun pythona uygun kodları tanımlandı (python'da önceden tanımlanmış olan değerleri eklenenler)
def emoji_temizleme(text):
    emojiler = re.compile(
        "["
        u"\U0001F600-\U0001F64F"  # yüz ifadelerine karşılık geliyor 
        u"\U0001F300-\U0001F5FF"  # sembol ve piktogramlara karşılık geliyor 
        u"\U0001F680-\U0001F6FF"  # ulaşım ve simgelere karşılık geliyor 
        u"\U0001F1E0-\U0001F1FF"  # bayraklara karşılık geliyor 
        u"\U00002702-\U000027B0"  # çeşitli simgelere karşılık geliyor 
        u"\U000024C2-\U0001F251"  # çeşitlerr karşılık geliyor 
        "]+", # ve diğer emojilere karşılık geliyor
        flags=re.UNICODE
    )
    return emojiler.sub(r"",text) # "" olarak eklenmesinin nedeni -> değerin silinmesi için eklendi

# re.sub = ilgili metinde tanımlanan  'pattern' değerini bulup repl' olarak tanımlanan değere çevirmek için kullanılır
# repl: "" olarak eklenmesinin nedeni -> değerin silinmesi için eklendi
# pattern olarak tanımlanan her değer python diline uygun şekilde tanımlandı
# metinde/tweette istenmeyenleri temizlemek için tanımlandı
def metin_temizleme(text):
    if not isinstance(text,str):
        return ""
    text = text.lower() # metnin tamamının küçük harfle yazılması için eklendi
    text = re.sub(r"[^\w\s]+", "", text)  # metindeki noktalama işaretlerinin temizlenmesi için eklendi
    text = re.sub(r"_", "", text)   # metinde bulunan alt çizgilerin temizlenmesi için eklendi
    text = re.sub(r"\d+", "", text)  # metindeki sayısal ifadelerin temizlenmesi için eklendi
    text = re.sub(r"http\S+|www\S+", "", text) # metindeki linklerin temizlenmesi için eklendi
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)  # metindeki mentionların(etiketlerin) temizlenmesi için eklendi
    text = emoji_temizleme(text) # tanımlanan emoji kodlarının fonksiyonları çağrılıp emojilerin temizlenmesi için eklendi
    text = re.sub(r"(.)\1{2,}", r"\1\1",text)  # metinde fazla harfle tekrar edilmiş kelimelerdeki fazla harflerin temizlenmesi için eklendi
    text = re.sub(r"#", "", text)  # metin içindeki hashtaglerin temizlenmesi için eklendi
    text = re.sub(r"\s+", " ", text).strip() # metin içindeki gereksiz boşlukların temizlenmesi için eklendi
    word_tokens = word_tokenize(text)
    word_tokens = [word for word in word_tokens if any(c.isalpha() for c in word)] # metni kelimelere ayırıp yeni bir kelime listesi oluşturmak için eklendi
    return " ".join(word_tokens)

# metinde/tweette bulunan durak kelimeleri temizlemek için tanımlandı
def durak_k_temizleme(text, durak_k):
    kelimeler = word_tokenize(text)
    filtrele = [word for word in kelimeler if word not in durak_k] # metin içindeki durak kelimeleri çıkartıp yeni listeye eklemek için eklendi
    return " ".join(filtrele)

# metin içinde gerekli olan anahtar kelimelerin çekmek ve ayrı bir sütuna eklemek için eklendi
def anahtar_k_cekme(text):
    anahtar_k = ["kadına şiddet", "kadın cinayetleri", "kadına yönelik şiddete hayır"]
    bul = [kw for kw in anahtar_k if kw in text] #  metin içindeki anahtar kelimeleri çıkartıp yeni listeye eklemek için eklendi
    return ",".join(bul) if bul else None

# Türkçe dilini destekleyip desteklemediğinin kontrolü için eklendi
try:
    spell = SpellChecker(local_dictionary="/Users/gulinmert/PyCharmMiscProject/xwords.json") # json formatındaki sozluğun koda bağlanması için eklendi
except ValueError:
    print("Hata: Türkçe sözlük bulunamadı. Yazım denetimi devre dışı bırakılıyor.")
    spell = None
def yazim_denetimi(text):
    if spell is None:
        return text
    kelimeler = text.split()
    d_kelimeler = []
    for kelime in kelimeler:
        if kelime not in spell:
            try:
                duzeltme = spell.correction(kelime)
                d_kelimeler.append(duzeltme if duzeltme is not None else kelime) # düzeltilmesi gereken kelimelerin düzenlenmiş hali ve hatasız kelimeleri bir listede birleşitrmek için eklendi
            except Exception:
                d_kelimeler.append(kelime)
        else:
            d_kelimeler.append(kelime)
    return " ".join(d_kelimeler)

# ---
# Tanımlanan Fonksiyonlar Kullanılarak Veri Ön İşlemenin Uygulanması (4.2. Adım)
print(x_df.columns) # sütun adlarını yazdırmak için eklendi
x_df = x_df.copy() # dataframe'in kopyasını oluşturmak için eklendi

x_df.drop_duplicates(subset=["Tweet", "Tarih"], inplace=True) # Tweet ve Tarih değerlerine göre tekrar eden verilerin temizlenmesi için eklendi

# tarih sütunu içindeki değerlerin formatın düzenlenmesi için eklendi
x_df["Tarih"] = x_df["Tarih"].apply(tarih_formati)
x_df.dropna(subset=["Tarih"], inplace=True)

# tarih sütunu içindeki değerleri tarih ve saat olarak ayrı ayrı sütunlarda saklamak için eklendi
x_df["paylasim_tarihsaat"] = x_df["Tarih"]
x_df["paylasim_tarihi"] = x_df["paylasim_tarihsaat"].dt.date # tarih için
x_df["paylasim_saati"] = x_df["paylasim_tarihsaat"].dt.time # saat için
print(x_df.paylasim_tarihi) # paylasim_tarihi sütunundaki değerleri yazdırmak ve kontrol etmek için eklendi
print(x_df.paylasim_saati) # paylasim_saati sütunundaki değerleri yazdırmak ve kontrol etmek için eklendi

x_df = x_df[~x_df["Tweet"].str.startswith("Rt")] # Retweet olan verilerin temizlenmesi için eklendi (büyük harfle yazan Rt ifadesi için bu şekilde eklendi)
x_df = x_df[~x_df["Tweet"].str.startswith("rt")] # Retweet olan verilerin temizlenmesi için eklendi (küçük harfle yazan rt ifadesi için bu şekilde eklendi)

# tanımlanan veri ön işleme fonksiyonlarnı kullanarak tweet'leri temizlemek ve analize hazırlamak için eklendi
x_df["kullanilan_hashtag"] = x_df["Hashtagler"] # Hashtagler değişkenindeki verileri kullanilan_hashtag değişkenine aktarmak için eklendi
x_df["tweet"] = x_df["Tweet"] # "Tweet" değişkenindeki verileri tweet değişkenine aktarmak için eklendi
x_df["tweet"] = x_df["Tweet"].apply(metin_temizleme) # metin temizleme fonksiyonunun çağrılması için eklendi
x_df["tweet"] = x_df["tweet"].apply(yazim_denetimi) # yazım denetimi fonksiyonunun çağrılması için eklendi
x_df["tweet"] = x_df["tweet"].apply(lambda text: durak_k_temizleme(text, durak_k)) # durak kelime temizleme fonksiyonunun çağrılması için eklendi
x_df["kullanilan_anahtark"] = x_df["tweet"].apply(anahtar_k_cekme) # anahtar kelime temizleme fonksiyonunun çağrılması için eklendi
x_df["tweet_tokenlari"] = x_df["tweet"].apply(word_tokenize) # kelimeleri token formatında ayırmak için eklendi
print(x_df.tweet) # "tweet" sütunundaki değerleri yazdırmak ve kontrol etmek için eklendi
print(x_df.kullanilan_anahtark) # "kullanilan_anahtark" sütunundaki değerleri yazdırmak ve kontrol etmek için eklendi
print(x_df.tweet_tokenlari) # "tweet_tokenlari" sütunundaki değerleri yazdırmak ve kontrol etmek için eklendi

# temizlenmiş verilerin, belirlenmiş şekilde tablolanması amacıyla dataframe'in düzenlenmesi için eklendi
x_df.rename(columns={"id": "tweet_id"}, inplace=True) # sql'deki id değerinin adını dataframe'de değiştirmek için eklendi
x_df_son = x_df [[ # yeni dataframe'in sütun adlarını tanımlamak için eklendi
    "tweet_id",
    "paylasim_tarihi",
    "paylasim_saati",
    "tweet",
    "kullanilan_hashtag",
    "kullanilan_anahtark",
    "tweet_tokenlari"
]]

print(x_df_son) # dataframe hakkında bilgi vermek için eklendi
print(x_df_son.head()) # ilk 5 satırı yazdırmak için eklendi
print(x_df_son.info()) # dataframe hakkında detaylı bilgi vermek için eklendi

# ---
# Temizlenmiş Verilerin Veri Tiplerini Düzenleme (4.3. Adım)
x_df_son = x_df_son.copy() # hatasız çalışmak ve veri kaybını önlemek amacıyla dataframe'in kopyasını oluşturmak için eklendi
# kategorik değere sahip olan sütunların veri tipini category olarak düzenlemek için eklendi
kategorik_c = ["kullanilan_hashtag", "kullanilan_anahtark", "tweet_tokenlari"]
for col in kategorik_c:
     x_df_son[ col] = x_df_son[col].astype(str).str.strip().str.lower().astype("category")

x_df_son["tweet"] = x_df_son["tweet"].astype(str).str.strip().str.lower()

# sayısal değere sahip olan sütunun veri tipini sayısal olarak düzenlemek için eklendi
x_df_son["tweet_id"] = x_df_son["tweet_id"].apply(pd.to_numeric, errors="coerce")

# tarih değere sahip olan sütunun veri tipini tarih olarak düzenlemek için eklendi
x_df_son["paylasim_tarihi"] = pd.to_datetime(x_df_son["paylasim_tarihi"].astype(str), errors="coerce")
# saat değere sahip olan sütunun veri tipini saat olarak düzenlemek için eklendi
x_df_son["paylasim_saati"] = pd.to_timedelta(x_df_son["paylasim_saati"].astype(str), errors="coerce")

print(x_df_son.dtypes) # veri tipi değişikliklerini kontrol etmek için eklendi

# ---
# Temizlenen verilerin CSV'ye Kaydedilmesi / Veriyi Yedeklemek için Eklendi (4.4. Adım)
x_df_son.to_csv("temizlenmis_tweets.csv", index=False, encoding="utf-8")
print("veriler tanımlanan dosyaya kaydedildi")

# --------------
# METİN MADENCİLİĞİ (5. Adım)
# a) Metin Sınflandırma (5.1 Adım)
# tweet'lerin bireysel veya toplumsal nitelikte olup olmadığına göre sınıflandırılması için kullanılan yöntemdir
# bireysel ve toplumsal niteliklerin tanımlandığı 'etiket' sütunu hazırlanır ve uygun öznitelik seçilir
# eğitim - test verileri belirlenir (ki burada kullanılan etiket sütunu olmuş olur), pytorch modeli tanımlanır ve model eğitilip test edilir
# sonucunda ise; tweetlerin içeriğine göre hangi satıra hangi etkiet değerinin geleceğini de bu yöntem(metin s.) ile atamış oluruz

# ilk önce bireysel ve toplumsal niteliklerin tanımlandığı 'etiket' sütunu eklenmesi gerekir;
# Bulunmayan Etiket Sütununun Eklenmesi (5.1.1 Adım)
# daha gerçek bir sonuç alabilmek için belirlenen birkaç kelime etiket olarak tanımlandı;
bireysel_etiket_kelimeleri = [ 'üzgünüm', 'endişeliyim', 'korkuyorum', 'inanıyorum', 'bence',
                               'istiyorum', 'canım', 'ben', 'içim', 'hayatım',
                               'kendi', 'öfkem', 'kırgınım', 'düşünüyorum', 'güvenliğim',
                               'benim', 'kendim', 'hissediyorum', 'yaşadım', 'gördüm',
                               'düşüncem', 'yaşantım', 'deneyimim', 'tecrübem', 'duygu',
                               'hislerim', 'kalbim', 'ruhum', 'benliğim', 'kişisel' ] # 30 kelime tanımlandı
toplumsal_etiket_kelimeleri = ['adalet', 'eşitlik', 'özgürlük', 'demokrasi', 'hak',
                               'ayrımcılık', 'taciz', 'tecavüz', 'şiddet', 'sözleşme',
                               'devlet', 'toplum', 'hukuk', 'mücadele', 'yönetim',
                               'yasalar', 'haklar', 'sistem', 'politika', 'toplumsal',
                               'kadınlar', 'kadına', 'cinsiyet', 'eşitsizlik', 'feminist',
                               'aktivizm', 'dayanışma', 'örgütlenme', 'direniş', 'mücadele'] # 30 kelime tanımlandı

# belirlenen etiketlerin, uygun şekilde (konumu ve kelimelerin tekrarlarına göre) atanmasını sağlayan fonksiyon tanımlandı
# daha kontrollü ve detaylı bir etiket ataması yapmak için aşağıdaki kapsamlı fonksiyon tanımlandı
def belirlenen_etiketle(tweet):
    if not isinstance(tweet, str) or len(tweet.strip()) == 0: # verilerin doğruluğunu kntrol eder eğer doğru yapıda değilse None döndürür ve bu da verilere hatalı etiket atanmasının önüne geçer
        return None

    tweet = tweet.lower() # tweet metinlerini küçük harfe dönüştürmek için eklendi (bir hata alınmaması için veri ön işleme adımı dışında da eklendi)
    kelimeler = tweet.split() # tweet metinlerindeki kelimeleri boşluklarında ayırarak kelime listesi hazırlamak için eklendi (bu sayede etiket atama fonksiyonu daha iyi çalışabilmesi sağlanması hedeflenmiştir)
    # hesaplanacak 2 etiket olan bireysel ve toplumsal etiketlerin başlangıç puanları tanımlandı
    bireysel_puanlari = 0
    toplumsal_puanlari = 0

    # bireysel etikete sahip olabilecek kelimelerin kontrolü için eklendi
    for kelime in bireysel_etiket_kelimeleri:
        if kelime in tweet:
            pozisyon = tweet.find(kelime) # kelimenin pozisyonuna/konumuna göre puan sistemi oluşturur ve ona göre ağırlıklarını puanlar
            if pozisyon < len(tweet) / 3:  # ilk üçte yani başta geçiyorsa +2 puan ekler
                bireysel_puanlari += 2.0
            elif pozisyon < len(tweet) * 2 / 3:  # ortada geçiyorsa +1.5 puan ekler
                bireysel_puanlari += 1.5
            else:
                bireysel_puanlari += 1.0 # sonda geçiyorsa +1 puan ekler
            tekrar = tweet.count(kelime) # kelimenin toplam kaç kere geçtiğini hesaplar
            if tekrar > 1:
                bireysel_puanlari += 0.5 * (tekrar - 1) # her tekrarda kelimenin tekrar sayısından 1 eksiltip +0.5 puan ekler

    # toplumsal etikete sahip olabilecek kelimelerin kontrolü için eklendi
    for kelime in toplumsal_etiket_kelimeleri:
        if kelime in tweet:
            pozisyon = tweet.find(kelime)  # kelimenin pozisyonuna/konumuna göre puan sistemi oluşturur ve ona göre ağırlıklarını puanlar
            if pozisyon < len(tweet) / 3: # ilk üçte yani başta geçiyorsa +1.75 puan ekler
                toplumsal_puanlari += 1.75
            elif pozisyon < len(tweet) * 2 / 3: # ortada geçiyorsa +1.25 puan ekler
                toplumsal_puanlari += 1.25
            else:
                toplumsal_puanlari += 1.0 # sonda geçiyorsa +1 puan ekler
            tekrar = tweet.count(kelime) # kelimenin toplam kaç kere geçtiğini hesaplar
            if tekrar > 1:
                toplumsal_puanlari += 0.25 * (tekrar - 1) # her tekrarda kelimenin tekrar sayısından 1 eksiltip +0.25 puan ekler

# bireysel etikete sahip kelime sayısı daha az olduğu ön görüldüğünden puan değerleri daha yüksek tutulmuştur toplumsala göre

    # tweet 10 kelimeden daha az olursa daha düşük puanlama uygulanır ve bu puan değeri +1 'dir
    min_puan = 1.0 if len(kelimeler) < 10 else 1.25
    # bireysel ve toplumsal etikette eşiğin altında kalırsa belirsiz etiket olarak atama yapar
    if bireysel_puanlari < min_puan and toplumsal_puanlari < min_puan:
        return 'belirsiz'
    # bireysel ve toplumsal etikette belirgin bir fark varsa da daha yüksek kategori olana atama yapar
    fark = abs(bireysel_puanlari - toplumsal_puanlari)
    if fark > 1.0:
        return 'bireysel' if bireysel_puanlari > toplumsal_puanlari else 'toplumsal'
    # bireysel ve toplumsal etiketin puanları %10'dan daha yakınsa puanı daha yüksek/baskın olana göre etiket ataması yapar
    if bireysel_puanlari >= toplumsal_puanlari * 0.9:
        return 'bireysel'
    elif toplumsal_puanlari >= bireysel_puanlari * 0.9:
        return 'toplumsal'
    # tanımlanan hiçbir koşula uymazsa belirsiz olarak atama yapar
    return 'belirsiz'

x_df_son['etiket'] = x_df_son['tweet'].apply(belirlenen_etiketle) # tanımlanan fonksiyona uygun atamaların yapılması için eklendi
print("Etiket", x_df_son['etiket'])

# kategorik değişkenleri sayısal hale getirme (One-Hot Encoding vs Label Encoding)
# kategorik olan veriye atama yapıp sayısala çevirmek için eklendi
etiket_mapping = {'bireysel':0, 'toplumsal':1, 'belirsiz':2}
x_df_son['etiket_s'] = x_df_son['etiket'].map(etiket_mapping)

print(x_df_son.etiket.value_counts()) # her bir değişkende/etikette kaç tane değer olduğunu görüntülemek/çıktıda yazdırmak için eklendi

# ---
# Uygun Öznitelik Seçimi / TF-IDF ve N-Gram Oluşturma (5.1.2 Adım)
# tf-ıdf kelimelerin sayısal vektörlere dönüştürülmesi için eklendi
# bu sayede -> tweet'lerdeki her bir kelimeyi frekanslarına uygun şekilde sayısal vektörlere çevirmek ve modelin anlayabileceği hale getirir
# kelimlerden öğrenme yapılabilecek hale gelmiş olur ve etiketlere uygun sınıflandırmalar yapılabilir hale gelir
# ngram_range=(1,3) -> unigram, bigram ve trigram olmak üzere tek - 2'li 3'lü kelime gruplarına ayırmayı sağlar
# max_features=10000 -> en fazla 10 bin tane bilgilendirici (max olanlarını) kelime özelliği seçmeyi sağlar
# min_df=3 -> en az 3 gönderide/tweette geçen kelimelerin modele dahil edilmesini sağlar
# max_df=0.85 -> gönderilerde/tweetlerde yaklaşık %85 ve üstünde geçen kelimeleri (daha başarılı öznitelik seçimi için) çıkarmayı sağlar
# stop_words=list(durak_k) -> listelenmiş durak kelimelerin filtrelenmesini sağlar
vektor = TfidfVectorizer(tokenizer=word_tokenize,token_pattern=None, ngram_range=(1,3), max_features=10000, min_df=3, max_df=0.85, stop_words=list(durak_k))
x_df_son_tfidf = vektor.fit_transform(x_df_son['tweet']) # tanımlanan tf-ıdf vektörlemeye uygun şekilde tweet değişkeninden uygun öznitelik seçimi yapılması için eklendi
print(f"TF-IDF matrisi boyutu: {x_df_son_tfidf.shape}") # tf-ıdf dönüşümünden sonra kaç satır tweet, kaç sütun n-gram(yani öznitelikleri) olduğunu kontrol etmek için eklendi

# ---
# Eğitim - Test Verilerinin Seçilmesi (5.1.3 Adım)
# %70 test - %30 eğitim olarak böldüm verisetini
y = x_df_son['etiket_s'].values # hedef değişken -> etiket_s
# tanımlanıp int değere dönüştüren etiket değerlerinin y değişkenine atanması için eklendi
X_train_tfidf, X_test_tfidf, y_train, y_test = train_test_split(x_df_son_tfidf, y, test_size=0.3, random_state=147)

# veri tipi/format farklılığı olduğundan skorch'a uygun format dönüşümü yapılması gerekiyor;
X_train = X_train_tfidf.toarray().astype(np.float32) # float64'te hata aldığım için daha küçük bayta sahip olan ve küsüratlı sayı değeri saklayabilen float32 eklendi
X_test = X_test_tfidf.toarray().astype(np.float32)

# her seferinde tanımlanan etiketlere uygun olup rastgele atamaları önlemek için eklendiler;
random.seed(147) # python rastgeleliğini sabitler
np.random.seed(147) # numpy rastgeleliğini sabitler
torch.manual_seed(147) # pytorch rastgeleliğini sabitler
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# (x_df_son_tfidf, y, test_size=0.3, random_state=147) -> modelin rastgeleliğini sabitler

# eğitim veri setini inceleme
print("Eğitim veri seti boyutu:", X_train.shape[0]) # eğitim veri setindeki toplam değer sayısını göstermek için eklendi
print(np.isnan(X_train).sum()) # eksik değerlerin kontrolü ve varsa toplam kaç tane olduğunu göstermek için eklendi

# test veri setini inceleme
print("Test veri seti boyutu:", X_test.shape[0]) #  test veri setindeki toplam değer sayısını göstermek için eklendi
print(np.isnan(X_test).sum()) # eksik değerlerin kontrolü ve varsa toplam kaç tane olduğunu göstermek için eklendi

# ---
# PyTorch Temelli Modelin Kurulması (5.1.4 Adım)
# PyTorch -> özellikle makine öğrenemsinde doğal dil işlemede daha sık kullanılan, açık kaynaklı kütüphanedir
# x gibi daha metinsel verilerde daha başarılı sonuç ve kolay kullanım sağladığı için tercih edilmiştir
# modelin genel yazılım stili aşağıdaki gibidir ancak input-hidden-output değerleri projelere göre dinamik şekilde değiştirilebilir
# aşağıda pytorch temelli - detaylı ve daha ileri seviyedeki tam bağlantılı yapay sinir ağ modeli olan metin sınıflandırma algoritmasının foknsiyonu/class yapısı tanımlanmıştır;
class MetinS(nn.Module):
    def __init__(self, input_dim, hidden_dim=250, output_dim=3): # modeldeki değişkenler/bileşenlerin tanımlanması için eklendi parantez içindeki değerler
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim) # fc1 -> ilk katman olduğunu göstermek için
        self.dropout1 = nn.Dropout(0.2) # aşırı öğrenmenin önüne geçmek için rastgele devre dışı bırakılacak nöron yüzdesini belirlemek için eklendi
        self.bn1 = nn.BatchNorm1d(hidden_dim) # gizli katmandaki giriş verilerini normalleştirerek hızlı ve sabit bir şekilde modelin öğrenmesini sağlayan batch normalization katmanı oluşturmak için eklendi

        self.fc2 = nn.Linear(hidden_dim, hidden_dim) # fc2 -> ikinci katman olduğunu göstermek için
        self.dropout2 = nn.Dropout(0.2) # aşırı öğrenmenin önüne geçmek için rastgele devre dışı bırakılacak nöron yüzdesini belirlemek için eklendi
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, output_dim) # fc3 -> üçüncü katman olduğunu göstermek için

# yukarıdaki çalışma mantığını; 1. katmanda girdi katmanından gizli katmana, 2. katmanda gizli katmandan gizli katmana
# ve 3. katmanda gizli katmanda çıktı katmanına doğru br akış vardır
# 2 gizli katmanının eklenmesinin nedeni; daa güçlü öğrenmenin elde edilmesidir

    def forward(self, x): # ileri sınıflandrma fonksiyonu tanımlandı (verinin girdiden çıktıya nasıl dönüştüğü tanımlanır burada)
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.nn.functional.gelu(x) # gelu -> aktivasyon fonksiyonudur
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = torch.nn.functional.gelu(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        return x
# 1. ve 2. katmanda dönüşüm -> normalizasyon -> aktivasyon -> dropout işlemleri gerçekleşerekyeni katmana hazır hale gelir/yeni katmana geçer
# ve 3. katmanda da çıkış katmanı işlemi uygulanır (kısaca verinin çıkıtısı elde edilir mantığı var)

# output_dim=3 -> bireysel, toplumsal ve belirsiz olmak üzere 3 tane etiket/çıktı istediği için bu şekilde eklendi
# input_dim -> oluşturulan özellik sayısına göre değişir
# hidden_dim=250 -> genel olarak seçilen değer olup daha büyük değer seçine aşırı öğrenme, daha az seçince ise yetersiz öğrenme durumu oluşabilir

# ---
# Kurulan Modelin Eğitilmesi (5.1.5 Adım)
# modelin eğitilmesi için gerekli değişkenlerin uygun değerleri ve tanımlanan modelin tanımlanması için eklendi

# eğtim verilerinde oluşabilecek sınıf etiketlerinin ağırlılarını/yoğnluklarını dengelemk için tanımlandırlar;
siniflar = np.unique(y_train) # y_train değşkeninin içinde sadece benzersiz olan etiketleri çekip yeni değişkene atamak için eklendi
agirliklar = compute_class_weight(class_weight='balanced', classes=siniflar, y=y_train) # her sınıfın veri içinde ne kadar görüldüğüne göre ağırlık hesaplamak için eklendi
sinif_agirliklar = torch.tensor(agirliklar, dtype=torch.float32) # üstte hesaplanan ağırlıkları pytorcha uygun tensörüne çevirmek ve kayıp fonksiyonuna uygun hale getirmek için eklendi
kayipf = nn.CrossEntropyLoss(weight=sinif_agirliklar) # sınıf ağırlıklarını dikkate alan kayıp (loss) fonksiyonunun tanımlanması için eklendi

# etiket_mapping = {'bireysel':0, 'toplumsal':1, 'belirsiz':2}
# x_df_son['etiket_s'] = x_df_son['etiket'].map(etiket_mapping)
# yukarıda, sınıf adlarının karışmaması için her bir sınıfın hangi etikete ait olduğunu hatırlatmak için eklendi

sinif_agirliklar_sozlugu = {sinif: agirlik for sinif, agirlik in zip(siniflar, agirliklar)}
# her sınıfın/etiketin model için en kadar önemsenmesi (önemli olduğu/ağırlığını) sayısal olarak göstermek için eklendi
print("Hesaplanan sınıf ağırlıkı ve dereceleri:")
for sinif, agirlik in sinif_agirliklar_sozlugu.items():
    print(f"Sınıf {sinif}: Ağırlık {agirlik}")

neuralnc = NeuralNetClassifier(
    module = MetinS, # kurulan pytorch modelinin kullanılması için eklendi
    module__input_dim = X_train.shape[1], # ilk / giriş verisinin boyutunun belirlenmesi için eklendi
    module__output_dim = 3, # 3 tane çıktı yani sınıf etiketi olduğu için 3 olarak eklendi
    max_epochs = 500, # veri setinin kaç kez tekrar edeceği değerin tanımlanması için eklendi
    lr = 0.0001, # öğrenme hızı tanımlanması için eklendi
    batch_size = 64, # modelin her eğitim aşaması sırasında 64 tane veriyi incelemesi için eklendi
    optimizer = torch.optim.AdamW, # doğal dil işleme ve metin madenciliği modellerinde daha stabil sonuçlar vermeyi sağlamak için optimizasyon fonksiyonu olarak AdamW eklendi
    optimizer__weight_decay = 0.01, # aşırı öğrenmenin önüne geçmek için ağırlıklara ceza uygulanması için bir oran eklendi
    # NeuralNetClassifier'de learning_rate -> lr olarak tanımlı olduğundan bu şekilde eklendi
    # #daha hassas ve kontrollü şekilde eğitim/öğrenme olması için küçük değer tanımlandı)
    iterator_train__shuffle = True, # her eğitim adımnda verilerin karşılaştırılıp daha kaliteli eğitim süreci sağlaması için eklendi
    verbose = 0, # eğitim süresi boyunca herhangi bir çıktı alınmaması için eklendi (verilen çıktı hataya/karışıklığa yol açabilir çünkü)
    device = 'cpu', # yapılan tüm hesaplamalrı cpu'da yapmak için eklendi
    criterion = kayipf, # yukarıda tanımlanmış kayıp fonksiyonunun modele tanımlanması için eklendi
    train_split = None # eğitim verilerini eğitim-validasyon olarak otomatik olarak bölünmemesi için eklendi
)

random.seed(147) # python rastgeleliğini korumak için tekrardan eklendi
np.random.seed(147) # numpy rastgeleliğini korumak için tekrardan eklendi
torch.manual_seed(147) # pytorch rastgeleliğini korumak için tekrardan eklendi

neuralnc.fit(X_train, y_train) # tanımlanan modelin değerlerine göre eğitim - test aşamasının yapılması için eklendi
# .fit() -> modelin eğitilmesini sağlar

# ---
# Modelin Değerlendirilmesi (5.1.6 Adım)
y_pred = neuralnc.predict(X_test) # test veri setinde tahminler yapılabilmesi için eklendi
# average='weighted' -> dengeli ortama vermesi için eklendi
metrikler = {
    "Doğruluk Oranı (Accuracy) ": accuracy_score(y_test, y_pred),
    "F-1 Skor": f1_score(y_test, y_pred, zero_division=0, average='weighted'),
    "Kesinlik (Precision) ": precision_score(y_test, y_pred, zero_division=0, average='weighted'),
    "Duyarlılık (Recall)": recall_score(y_test, y_pred, zero_division=0, average='weighted')
}

print("Doğruluk Oranı (Accuracy):", accuracy_score(y_test, y_pred)) # doğruluk oranını çıktıda yazdırmak için eklendi
print("Sınıflandırma Raporu (Classification Report):\n", classification_report(y_test, y_pred, zero_division=0)) # sınıflandırma raporunu çıktıda yazdırmak için eklendi
print("Hata Matrisi:\n",confusion_matrix(y_test, y_pred)) # hata matrisini çıktıda yazdırmak için eklendi

# Grafikler;
# aşağıda x_df_son dataframe'i içinde tanımlı olan etiket sütununa dayalı etiketleme yapan grafikleri için renkler ayrı tanımlandı
# bunun nedeni; x_df_son dataframe'indeki etiket sütununda veriler "bireysel", "toplumsal" ve "belirsiz" olarak string şekilde tanımlandığı için grafiklerde de buna uygun veri çekme adımı uygulanıyor
# aşağıdaki renk sözlüğüne göre hazırlanan grafklerin numaraları -> 1-, 2-, 6-1 ve 6-2 numaralı grafikler
etiket_renkleri = {"bireysel": "#2CA02C",
                  "toplumsal": "#D62728",
                  "belirsiz" : "#8C564B"} # grafiklerin daha iyi okunması için her etikete ayrı renkler tanımlandı

# 1- grafik üzerinden belirlenen etiketlerin gerçek dağılımlarını göstermek için eklendi / Sütun (Bar) Grafiği
etiket_sayilari = x_df_son['etiket'].value_counts() # x_df_son dataframe'i içinde her bir etiketin toplam kaç tane bulunduğunu etiket_sayilari değişkenine atamak için eklendi
renkler=[etiket_renkleri.get(etiket) for etiket in etiket_sayilari.index]
# etiket_sayilari.index] sayesinde her bir etiketle etiket_renkleri.get(etiket) for etiket sayesinde etiket_renkleri değişkeninden uygun rengi almasını sağlamak ve renkler değişkenine atamak için eklendi
aciklama_k=[plt.Rectangle((0,0),1,1, color=renk) for renk in renkler] # etiketlerin renkleriyle beraber uygun şekilde legend içinde görüntülemek için eklendi
etiket_sayilari.plot.bar(figsize=(13,7), color=renkler) # grafiğin türü, boyutu ve renklerini tanımlayıp grafiği oluşturmak için eklendi
plt.title('Kadına Yönelik Şiddetle İlgili X(Twitter) Gönderilerin \n Etiket/Nitelik Dağılımları') # grafiğin adını yazmak için eklendi
plt.xlabel('Etiket/Nitelik Türleri (Bireysel - Toplumsal - Belirsiz)') # x ekseninin adını yazmak için eklendi
plt.ylabel('Gönderi Sayısı') # y ekseninin adını yazmak için eklendi
for i in range(len(etiket_sayilari)): # etiket_sayilari değişkeninde tanımlı olan ve her bir etiketin toplam değeri, ilgili sütunun üstünde yazdırmak için eklendi
    plt.text(i, etiket_sayilari.iloc[i] + 0.5, str(etiket_sayilari.iloc[i]), ha='center', va='bottom', fontsize=7)
plt.xticks(rotation=360)  # x eksenindeki yazıların 360 derece döndürülmesi için eklendi (bu sayede yazılar düzgün şekilde okunabiliyor)
plt.grid(axis='y', linestyle='--') # axis='y', linestyle='--' -> y ekseninde çizgiler ekleyip okunabilirliği arttırmak için eklendi
plt.legend(handles=aciklama_k,
    labels = ["Toplumsal \n (Ülke, Kültür ve Toplum Odaklı Tepkiler)",
              "Belirsiz \n (Ne Bireysel Ne De Toplumsal Odaklı Olmayan Tepkiler)",
              "Bireysel \n (Kişisel Görüş ve Ben Merkez Odaklı Tepkiler)"
    ], loc='upper right') # sağ üst köşede, verilmiş her açıklamanın aciklama_k değişkenine atanmış değerlere eşleyerek her bir sütuna uygun açıklamanın legend'ta gösterilmesi için eklendi
plt.show() # grafiğin çıktı olarak gösterilmesi için eklendi

# 2- grafik üzerinden belirlenen etiketlerin gerçek dağılımlarının oranlarını göstermek için eklendi / Pasta Grafiği
plt.figure(figsize=(13,7))
etiket_sayilari.plot(kind='pie', autopct='%1.1f%%', figsize=(7,7), colors=renkler) # colors=renklerde tanımlı olan değişken, 1. grafikte tanımlandığı için direkt değişken adı eklendi
# autopct='%1.1f%%' -> pasta grafiğindeki her bir dilimin yüzdesinin nasıl gösterileceğini tanımlamak için eklendi
plt.title('Kadına Yönelik Şiddetle İlgili X(Twitter) Gönderileri \n Etiketlerinin/Niteliklerinin Yüzde Dağılımları')
plt.ylabel('Etiket Oranları')
plt.legend(handles=aciklama_k,
    labels = ["Toplumsal \n (Ülke, Kültür ve Toplum \n Odaklı Tepkiler)",
              "Belirsiz \n (Ne Bireysel Ne De Toplumsal Odaklı \n Olmayan Tepkiler)",
              "Bireysel \n (Kişisel Görüş ve Ben Merkez \n Odaklı Tepkiler)"
    ], loc='upper left', bbox_to_anchor=(0.85,1)) # bbox_to_anchor=(1,1) -> legend konumunu 1,1 ile sağ yukarı olduğunu tam olarak belirlemek için eklendi
plt.show()

# 3- grafik üzerinden metriklerin perfromansını göstermek için eklendi / Sütun Grafiği -> Metrik Performnasları için
plt.figure(figsize=(13,7))
plt.bar(metrikler.keys(), metrikler.values(), color ='purple') # satır ve sütundaki değerlerin neler olacağını tanımlamak için eklendi (listelenen değerlerin atandığı değişkenler eklendi bu kısma)
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Etiketlere/Niteliklere Yönelik \n Metin Sınıflandırma Algoritmasının Metrikleri Üzerinden Performansı')
plt.xlabel('Metrikler')
plt.ylabel('Metrik Performans Değerleri')
for i, (keys, value) in enumerate(metrikler.items()): # metrikler sözlüğündeki değerlerin yazım sırasına göre yazdırır (sözlük içindeki sıralama metrik sonuçlarına uygun olduğundan bu şekilde basit şekilde tanımlanmıştır döngü)
    plt.text(i, value + 0.02, f'{value:.3f}', ha='center', va='bottom', fontsize=10) # fontsize=10 -> yazı büyüklüğü 10 birim olarak tanımlandı
# metrikler değişkenindeki/sözlüğündeki her bir değerin i endeksine göre value değerlerini, uygun sütunun üzerinde ve noktadan sonra 3 basamağının görüneceği şekilde yazdırmak için eklendi
# value + 0.02 -> sütunun en üst değerinin 0.02 fazlası olan konuma değeri yazdırmak için tanımlandı
plt.ylim(0,1)  # y sütunundaki değerleri 0 ile 1 arasında göstermek için eklendi
plt.grid(axis='y', linestyle='--')
plt.show()

# 4- grafik üzerinden modelin ne kadar doğru ve yanlış tahmin yaptığını göstermek için eklendi / Hata Matrisi (Isı Haritası) Grafiği
plt.figure(figsize=(13,7))
etiket = ['Bireysel', 'Toplumsal', 'Belirsiz']
sns_heatmap = sns.heatmap(confusion_matrix(y_test,y_pred), annot=True, fmt='d', cmap='Reds', xticklabels=etiket, yticklabels=etiket)
# annot=True, fmt='d', cmap='Reds -> sırasıyla; her bir hücreye değerinin yazdırılmasını sağlar, her bir hücredeki değerin tam sayı gösterilmesini sağlar, renk tonlarının kırmızı rengi ve tonları olacağını tanımlar
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Etiketlere/Niteliklere Yönelik \n Metin Sınıflandırma Modelinin Hata Matrisi')
plt.xlabel('Tahmin Edilen Etiketlerin Sayısı')
plt.ylabel('Gerçek Etiketlerin Sayısı')
colorbar_name = sns_heatmap.collections[0].colorbar
colorbar_name.set_label('Hata Sayısı')
plt.show()

# 5- grafik üzerinden modelin eğitimdeki her bir epoch'ta yaşadığı kayıp değerlerini görselleştirmek için eklendi / Veri Noktaları Eklenmiş Çizgi Grafiği
# 5-1.
history: List[Dict[str, float]] = neuralnc.history_ # modelin eğitim adım boyunca kaydedilen verilerini history değişkenine(burada list olarak tanımlandığı için liste formatında bir değişken) atamak için eklendi
train_loss: List[float] = [d['train_loss'] for d in history] # liste formatındaki history değişkeninden verileri çekerek her bir epoch için eğitim kaybını değeri atayıp bunları train_loss değişkenine atamak için eklendi
epochs: List[int] = list(range(1, len(train_loss) + 1)) # eğitimde kullanılan veriler kadar sıralayıp epoch sayını oluşturmak ve epochs değişkenine atamak için eklendi
plt.figure(figsize=(13,7))
plt.plot(epochs, train_loss, label='Eğitim İşleminde Yaşanan Kayıp', marker='o')
# tanımlanan train_loss ve epochs değişkenlerini kullanarak eğiri açıklaması'Eğitim İşleminde Yaşanan Kayıp' olan ve her verinin yuvarlak şekilde işaretlediği grafiği oluşturmka için eklendi
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Etiketlere/Niteliklere Yönelik \n Metin Sınıflandırma Modelinin Öğrenme Sürecindeki Kayıp Eğrisi')
plt.xlabel('Epochlar')
plt.ylabel('Loss/Kayıp')
plt.legend() # grafik üzerinde küçük bir kutu oluşturup açıklamaların eklenmesi için eklendi (içinde tanımlanacak açıklama -> label='Eğitim İşleminde Yaşanan Kayıp')
plt.grid(True, linestyle='--', alpha=0.6) # True, linestyle='--', alpha=0.6 -> sırasıyla; ızgara çizgilerinin görünmesi için, kesikli şekilde ızgara çizgileri için ve opaklığının %60 olması için eklendi her biri
plt.tight_layout() # eksenler-başlıklar-etikelerin düzenli şekilde grafik üzerinde yerleşmesi için eklendi
plt.show()

# 5-2. grafik üzerinden modelin öğrenme sürecini takip edebilmek ve modelin yaşabileceği aşırı öğrenme durumuyla ilgili fikir elde edebilmek için eklendi / Veri Noktaları Eklenmiş Çizgi Grafiği
trainloss = [d['train_loss'] for d in neuralnc.history_] # neuralnc.history_ içindeki eğitim kaybı değerlerini alıp liste yapmak için eklendi
epochss = range(1, len(trainloss) + 1) # yukarıda tanımlanmış olan trainloss değişkeni içindeki her bir değere göre numaralandırma yapıp epochss değişkenine numaraları atamak için eklendi
plt.figure(figsize=(13, 7))
plt.plot(epochss, trainloss, label='Doğrulama Setinde Yaşanan Kayıp', marker='o')
# tanımlanan trainloss ve epochss değişkenlerini kullanarak eğiri açıklaması 'Eğitim Kayıp' olan ve her verinin yuvarlak şekilde işaretlediği grafiği oluşturmka için eklendi
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Etiketlere/Niteliklere Yönelik \n Metin Sınıflandırma Modelinin Doğrulama Sürecindeki (Validation) Kayıp Eğrisi')
plt.xlabel('Epochlar')
plt.ylabel('Loss/Kayıp')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# 6- grafik üzerinden görselleştirmek için eklendi
# roc ve recall-precision eğrileri için gerekli olan atamalar/tanımlamalar aşağıda tanımlandı
etiket_labels = [0,1,2] # her bir etiketin sayısal değerinin yeni bir değişkene atanıp grafiklerde kullanılması için eklendi
etiket_adlari = ["bireysel", "toplumsal", "belirsiz"] # her bir etiketin string değerinin yeni bir değişkene atanıp grafiklerde kullanılması için eklendi
y_score = neuralnc.predict_proba(X_test) # test verisinden her sınıf/etiket çeşidi için olasılık tahminlerini alıp y_score değişkenine atamak için eklendi
y_testbin = label_binarize(y_test, classes=etiket_labels) # y_test içindekileri (yani gerçek değerleri) çok sınıflı etiketleri ikili formata çevvirmek için eklendi

# 6-1. roc eğrisi (etiket sınıflarındaki ayırt edicilik için eklendi / duyarlılık - özlülük arasındaki dengeyi gösterir) / Çizgi Grafiği
bireysel_fpr, bireysel_tpr, _ = roc_curve(y_testbin[:, 0],y_score[:, 0]) # bireysel etiketinin/sınıfının roc eğrisini oluşturmak için eklendi
toplumsal_fpr, toplumsal_tpr, _ = roc_curve(y_testbin[:, 1],y_score[:, 1]) # toplumsal etiketinin/sınıfının roc eğrisini oluşturmak için eklendi
belirsiz_fpr, belirsiz_tpr, _ = roc_curve(y_testbin[:, 2],y_score[:, 2]) # belirsiz etiketinin/sınıfının roc eğrisini oluşturmak için eklendi
plt.figure(figsize=(13,7))
plt.plot(bireysel_fpr, bireysel_tpr, label='Bireysel \n (Kişisel Görüş ve Ben Merkez \n Odaklı Tepkiler)', color=etiket_renkleri['bireysel']) # bireysel etiketinin/sınıfının roc eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot(toplumsal_fpr, toplumsal_tpr, label='Toplumsal \n (Ülke, Kültür ve Toplum \n Odaklı Tepkiler)', color=etiket_renkleri['toplumsal']) # toplumsal etiketinin/sınıfının roc eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot(belirsiz_fpr, belirsiz_tpr, label='Belirsiz \n (Ne Bireysel Ne De Toplumsal \n Odaklı Olmayan Tepkiler)', color=etiket_renkleri['belirsiz']) # belirsiz etiketinin/sınıfının roc eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot([0, 1], [0, 1], 'k--', lw=1) # grafikte x ve y notkalarının aynı olduğu değerler boyunca (kısaca çapraz şekilde) siyah kesikli ve kalınlığı 1 birim olan diagonal türü çizgi çizilmesi için eklendi
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Etiketlere/Niteliklere Yönelik \n Metin Sınıflandırma Modeli Sonucu ROC Eğrisi')
plt.xlabel('Yanlış - Pozitif Oranı (False - Positive Rate)')
plt.ylabel('Doğru - Pozitif Oranı (True - Positive Rate/Duyarlılık - Recall Oranı )')
plt.legend()
plt.grid(True)
plt.show()

# 6-2. recall-precision eğrisi (etiket sınıfları arasındaki dengesizlik için eklendi) / Çizgi Grafiği
precision_bireysel, recall_bireysel, _ = precision_recall_curve(y_testbin[:, 0],y_score[:, 0]) # bireysel etiketinin/sınıfının recall-precision eğrisini oluşturmak için eklendi
precision_toplumsal, recall_toplumsal, _ = precision_recall_curve(y_testbin[:, 1],y_score[:, 1]) # toplumsal etiketinin/sınıfının recall-precision eğrisini oluşturmak için eklendi
precision_belirsiz, recall_belirsiz, _ = precision_recall_curve(y_testbin[:, 2],y_score[:, 2]) # belirsiz etiketinin/sınıfının recall-precision eğrisini oluşturmak için eklendi
plt.figure(figsize=(13,7))
plt.plot(precision_bireysel, recall_bireysel, label='Bireysel \n (Kişisel Görüş ve Ben Merkez \n Odaklı Tepkiler)', color=etiket_renkleri['bireysel']) # bireysel etiketinin/sınıfının recall-precision ğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot(precision_toplumsal, recall_toplumsal, label='Toplumsal \n (Ülke, Kültür ve Toplum \n Odaklı Tepkiler)', color=etiket_renkleri['toplumsal']) # toplumsal etiketinin/sınıfının recall-precision eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot(precision_belirsiz, recall_belirsiz, label='Belirsiz \n (Ne Bireysel Ne De Toplumsal \n Odaklı Olmayan Tepkiler)', color=etiket_renkleri['belirsiz']) # belirsiz etiketinin/sınıfının recall-precision eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot([0, 1], [0, 1], 'k--', lw=1) # grafikte x ve y notkalarının aynı olduğu değerler boyunca (kısaca çapraz şekilde) siyah kesikli ve kalınlığı 1 birim olan diagonal türü çizgi çizilmesi için eklendi
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Etiketlere/Niteliklere Yönelik \n Metin Sınıflandırma Modeli Sonucu Recall-Precision Eğrisi')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend()
plt.grid(True)
plt.show()

# aşağıda y_test içinde tanımlı olan değerlere dayalı etiketleme yapan grafikleri için renkler ayrı tanımlandı
# bunun nedeni; y_test içindeki veriler 0, 1 ve 2 olarak int şekilde tanımlandığı için grafiklerde de buna uygun veri çekme adımı uygulanıyor
# aşağıdaki renk sözlüğüne göre hazırlanan grafklerin numaraları -> 7 ve 8 numaralı grafikler
etiket_renkleri2 = {0 : "#2CA02C",
                    1 : "#D62728",
                    2 : "#8C564B"} # grafiklerin daha iyi okunması için her etikete ayrı renkler tanımlandı

# 7 ve 8. grafikte renk skalası mantığında olan colormap yapısı için gereken tanımlamaları için eklendiler;
colormap = mcolors.ListedColormap([etiket_renkleri2[0], etiket_renkleri2[1], etiket_renkleri2[2]]) # etiket_renkleri2 değişkeninde tanımlanmış renkleri kullanarak her bir etikete uygun colormap oluşturabilmek için eklendi
bounds = [0,1,2,3] # colormap'te her bir etiketin hangi aralıkta bulunacağını tanımlamak için eklendi
norm = mcolors.BoundaryNorm(bounds, colormap.N) # bounds içindeki belirlenen aralıklara göre etiketleri düzenleyip renk sayısına göre her etikete doğru aralığın atanmasını sağlamaka için eklendi

# 7- grafik üzerinden temel bileşen analizi (pca) ile etiket sınıflarının ayrışma eğrilerini, varyansı koruyarak gösterebilmek için eklendi / Dağılım Grafiği
plt.figure(figsize=(13, 7))
X_pca = PCA(n_components=2).fit_transform(X_test) # modelin en önemli 2 bileşeni seçerek temel bileşen analizini öğrenmesi için eklendi
sc = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_test, cmap=colormap, norm=norm, alpha=0.7)
# temel analiz bileşeni sonucunda elde edilen ilk ve ikincil bileşenleri kullanarak her bir veri noktasına ait gerçek etiketleri tanımlanan colormap'teki renklere göre ve
# her bir rengi etiketlerin tanımlandığı şekilde 'normalize' edilerek ve veri noktalarının %70 şeffaflıkta olduğu bir dağılım grafiği oluşturmak için eklendi
plt.title("Metin Sınıflandırma Modeli Sonucu olan PCA ile Kadına Yönelik Şiddet Gönderileriyle İlgili \n Etiketlere/Niteliklere Yönelik TF-IDF Özellikleri")
plt.xlabel("1. Bileşen")
plt.ylabel("2. Bileşen")
colorbar = plt.colorbar(sc, ticks=[0, 1, 2]) # grafiğin sağ kısmında bulunan renk skalası mantığında bir renk çubuğu oluşturmak için eklendi
colorbar.set_ticklabels(['Bireysel \n (0/Kişisel Görüş ve Ben Merkez \n Odaklı Tepkiler)','Toplumsal \n (1/Ülke, Kültür ve Toplum \n Odaklı Tepkiler)','Belirsiz \n (2/Ne Bireysel Ne De Toplumsal \n Odaklı Olmayan Tepkiler)']) # renk çubuğundaki her bir aralığı adlandırmak için eklendi (yani çubuktaki her bir rengin etiket karşılığını yazdırmak için eklendi)
colorbar.set_label("Etiketler/Nitelikler") # renk çubuğununun genel adını/başlığını yazdırmak için eklendi
legend_metin= [
    Line2D([0], [0], marker='o', color='w', label='Bireysel (0)', markerfacecolor=etiket_renkleri2[0], markersize=5),
    Line2D([0], [0], marker='o', color='w', label='Toplumsal (1)', markerfacecolor=etiket_renkleri2[1], markersize=5),
    Line2D([0], [0], marker='o', color='w', label='Belirsiz (2)', markerfacecolor=etiket_renkleri2[2], markersize=5)
] # grafikteki her bir etiketin veri noktası, renklerini ve adını küçük bir kutu içinde (legend) 10 birim boyutunda olacak şekilde yazmak (uygun kutuyu (legend'i) oluşturmak için eklendi
plt.legend(handles=legend_metin, title='Etiketler/Nitelikler', loc='best')  # legend_metin değişkeni içinde tanımlananların her birini,
# etiketler başlığı altında kutu içie yazmak ve grafiğe göre en iyi yere konumlandırmak için eklendi
plt.grid(True)
plt.show()

# 8- grafik üzerinden t-dağıtılmış stokastik komşu yerleştirme (t-sne) ile etiket sınıfları arasındaki ayrım ve benzerlikleri göstermek için eklendi / Dağılım Grafiği
plt.figure(figsize=(13, 7))
X_tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=147).fit_transform(X_test)
# modelin en önemli 2 bileşeni seçerek t-dağıtılmış stokastik komşu yerleştirmeyi öğrenmesi için eklendi
sc = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_test, cmap=colormap, norm=norm, alpha=0.7)
# t-dağıtılmış stokastik komşu yerleştirme sonucunda elde edilen ilk ve ikincil bileşenleri kullanarak her bir veri noktasına ait gerçek etiketleri tanımlanan colormap'teki renklere göre ve
# her bir rengi etiketlerin tanımlandığı şekilde 'normalize' edilerek ve veri noktalarının %70 şeffaflıkta olduğu bir dağılım grafiği oluşturmak için eklendi
plt.title("Metin Sınıflandırma Modeli Sonucu olan t-SNE ile Kadına Yönelik Şiddet Gönderileriyle İlgili \n Etiketlere/Niteliklere Yönelik TF-IDF Özellikleri")
plt.xlabel("1. Boyut")
plt.ylabel("2. Boyut")
colorbar = plt.colorbar(sc, ticks=[0, 1, 2])
colorbar.set_ticklabels(['Bireysel \n (0/Kişisel Görüş ve Ben Merkez \n Odaklı Tepkiler)','Toplumsal \n (1/Ülke, Kültür ve Toplum \n Odaklı Tepkiler)','Belirsiz \n (2/Ne Bireysel Ne De Toplumsal \n Odaklı Olmayan Tepkiler)'])
colorbar.set_label("Etiketler/Nitelikler")
legend_metin= [
    Line2D([0], [0], marker='o', color='w', label='Bireysel (0)', markerfacecolor=etiket_renkleri2[0], markersize=5),
    Line2D([0], [0], marker='o', color='w', label='Toplumsal (1)', markerfacecolor=etiket_renkleri2[1], markersize=5),
    Line2D([0], [0], marker='o', color='w', label='Belirsiz (2)', markerfacecolor=etiket_renkleri2[2], markersize=5)
]
plt.legend(handles=legend_metin, title='Etiketler/Nitelikler', loc='best')
plt.grid(True)
plt.show()

# 9- her bir etiketteki en çok kullanılan kelimleri, frekanslarını kullanarak görselleştirilmesi için eklendi / Kelime Bulutu Grafiği
# f"{etiket.capitalize()} -> her bir etiket için ayrı ayrı grafik kodları yazıldığı için döngü mantığında sırayla hepsini görselleştiriyor
for etiket in x_df_son['etiket'].unique(): # benzersiz olan her etiket için (bu durumda 3 farklı etiket için) ayrı bir döngü için eklendi
    tweetss = " ".join(x_df_son[x_df_son['etiket'] == etiket]["tweet"].dropna())
    # her bir etiket için kendi döngüsü esnasında ilgili tweet'leri çekip, boş değerleri silip ve yeni bir metin oluşturarak tweetss değişkenine atamak çin eklendi
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(tweetss)
    # tweetss değişkeni içindeki metinleri analiz ederek genişliği 800 - uzunluğu 400 ve arka planı beyaz olan bir kelime bulutu oluşturmak için eklendi
    plt.figure(figsize=(13, 7))
    plt.imshow(wordcloud, interpolation="bilinear") # her bir kelime bulutunu görselleştirmek için eklendi
    # interpolation="bilinear" -> grafiğin piksellerini düzenleyerek daha iyi görselleştirme elde etmek için eklendi
    plt.axis("off")
    plt.title(f"Kadına Yönelik Şiddet Gönderilerinde {etiket.capitalize()} Etiketi/Niteliği için \n En Çok Kullanılan Kelimelerin Kelime Bulutu")
    plt.show()

# 10- TF-IDF ile elde edilen kelimeler içinde etiket sınıflarını en keskin şekilde ayırt etmeyi sağlayan 20 kelimenin görselleştirilmesi için eklendi / Sütun Grafiği
ozellik_adlari = vektor.get_feature_names_out() # vektor nesnesi ile özellik adlarını çekerek özellik_adlari değişkenine aktarmak için eklendi
chi2_scores, p_vals = chi2(X_train_tfidf, y_train) # her bir özelliğin hedef değişken(y_train) ile bağımsız değişkenler(X_train_tfidf) arasındaki ilişkinin gücünü chi2 testi ile ölçmek için eklendi
chi2_df = pd.DataFrame({'feature': ozellik_adlari, 'score': chi2_scores}) # ozellik_adlari değişkenindeki her bir özelliğe, uygun ve hesaplanmış olan chi2 skorunu atayıp bir dataframe'e dönüştürmek için eklendi
chi2_df = chi2_df.sort_values(by="score", ascending=False).head(20) # oluşturulan dataframe'den skorlarına göre en yüksek skordaki (kısaca en baştaki) 20 değerin sıralanması için eklendi
plt.figure(figsize=(13, 7))
sns.barplot(x="score", y="feature", data=chi2_df, hue="feature", dodge=False, palette="viridis", legend=False) # çekilen 20 özelliği kullanarak dütun grafiği oluşturmak için eklendi
# hue="feature", dodge=False, palette="viridis", legend=False -> sırasıyla her bir özelliğe göre çubukları renklendirmek, çubukları alt alta sıralamak,
# çubukların renklerinin viridis renk tonuna göre oluşturmka için ve legend eklenmemesi için tanımlandılar
plt.title("Chi² Skoruyla Belirlenen Kadına Yönelik Şiddet Gönderilerindeki \n En Anlamlı Olan 20 Kelime/Özellik ")
plt.xlabel("Chi² Skoru")
plt.ylabel("Kelimeler/Özellikler")
plt.grid(axis="x", linestyle='--') # axis='x', linestyle='--' -> x ekseninde çizgiler ekleyip okunabilirliği arttırmak için eklendi
plt.show()

# --------------
# METİN MADENCİLİĞİ (5. Adım)
# b) Duygu Analizi (5.2 Adım)
# tweet'lerin olumlu - olumsuz - nötr duygu durumuna sahip olup olmadığına göre sınıflandırılması için kullanılan yöntemdir

# olumlu - olumsuz - nötr duygu durumlarına uygun temalar belirlenmesi için ilk önce belli kelimeler/temalar tanımlanır;
# Analize Uygun Duygu Durumlarının Temasının Belirlenmesi (5.2.1 Adım)
# olumlu duygu durumuna yönelik tema / bulunması gereken kelimeler listeye tanımlandı
olumlu_tema = ["adalet","barış", "yardım", "hak", "güven",
               "umut", "dayanışma", "birlik", "güç", "destek",
               "güzel", "huzurlu", "özgürlük", "mutlu","iyi",
               "empati", "duyarlı","annelik", "aydınlanma", "değerli",
               "gelecek", "gökyüzü", "masum", "onur","sevgi"] # 25

# olumsuzduygu durumuna yönelik tema / bulunması gereken kelimeler listeye tanımlandı
olumsuz_tema = ["acı", "cinayet", "haksızlık", "mağdur", "ayrımcılık",
                "adaletsizlik", "eşitsizlik", "aciz", "ahlaksız", "çaresiz",
                "kayıp", "nefret", "şiddet", "taciz", "intihar",
                "ölüm", "öfke", "zorluk", "değersiz", "duygusuz",
                "cezaevi", "darbe","katliam", "tutuklu", "yaptırım"] # 25

# duygu analizine yönelik temanın / gerçek atama mantığının taımlandığı def fonksiyonu
def duygu_analizi_temasi(text):
    if not isinstance(text, str):
        return None # verilen temadaki hiçbirini içermiyorsa
    duygu_tokenlari = text.lower().split()
    olumlu_sayisi = sum(1 for w in duygu_tokenlari if w in olumlu_tema) # belirlenen olumlu kelimelerden herhangi 1 tanesini içerip içermedği kontrol edildi
    olumsuz_sayisi = sum(1 for w in duygu_tokenlari if w in olumsuz_tema) # belirlenen olumsuz kelimelerden herhangi 1 tanesini içerip içermedği kontrol edildi
    if olumlu_sayisi > olumsuz_sayisi: # olumlu tema/kelime sayısı daha fazla ise
        return "olumlu/pozitif"
    elif olumsuz_sayisi > olumlu_sayisi: # olumsuz tema/kelime sayısı daha fazla ise
        return "olumsuz/negatif"
    else:
        return "nötr" # eşit sayısa içeriyorsa

# belirlenen temalardaki kelimelere ve tanımlanan temanın fonksiyonuna göre tweetlere/gönderilere gerçek bir duygu durumu ataması yapılması için tanımlanan def fonksiyonu
def dastemasini_uygulama(df, text_col='tweet', label_col='label', numeric_col='duygu'):
    df[label_col] = df[text_col].apply(duygu_analizi_temasi)
    da_mapping = {'olumsuz/negatif': 0, 'nötr': 1, 'olumlu/pozitif': 2}
    df[numeric_col] = df[label_col].map(da_mapping)
    return df

# tanımlanan tema uygulama def fonksiyonu çalıştırılıp son oluşturulan dataframe'deki gönderilere duygu durumu ataması yapıldı
x_df_son = dastemasini_uygulama(x_df_son, text_col='tweet', label_col='label', numeric_col='duygu')

# ---
# Uygun Öznitelik Seçimi / TF-IDF ve N-Gram Oluşturma (5.2.2 Adım)
# tf-ıdf kelimelerin sayısal vektörlere dönüştürülmesi için eklendi
# ngram_range=(1,3) -> unigram, bigram ve trigram olmak üzere tek - 2'li 3'lü kelime gruplarına ayırmayı sağlar
# max_features=10000 -> en fazla 10 bin tane bilgilendirici (max olanlarını) kelime özelliği seçmeyi sağlar
# min_df=3 -> en az 3 gönderide/tweette geçen kelimelerin modele dahil edilmesini sağlar
# max_df=0.85 -> gönderilerde/tweetlerde yaklaşık %85 ve üstünde geçen kelimeleri (daha başarılı öznitelik seçimi için) çıkarmayı sağlar
# stop_words=list(durak_k) -> listelenmiş durak kelimelerin filtrelenmesini sağlar
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 3), min_df=3, max_df=0.85, stop_words=list(durak_k))

# ---
# Eğitim - Test Verilerinin Seçilmesi (5.2.3 Adım)
# %70 test - %30 eğitim olarak böldüm verisetini
texts = x_df_son['tweet']
labels = x_df_son['duygu']
X_train_da, X_test_da, y_train_da, y_test_da = train_test_split(texts, labels, test_size=0.3, random_state=147, stratify=labels)

# eğitim veri setini inceleme
print("Eğitim veri seti boyutu:", X_train.shape[0]) # eğitim veri setindeki toplam değer sayısını göstermek için eklendi
print(np.isnan(X_train).sum()) # eksik değerlerin kontrolü ve varsa toplam kaç tane olduğunu göstermek için eklendi

# test veri setini inceleme
print("Test veri seti boyutu:", X_test.shape[0]) #  test veri setindeki toplam değer sayısını göstermek için eklendi
print(np.isnan(X_test).sum()) # eksik değerlerin kontrolü ve varsa toplam kaç tane olduğunu göstermek için eklendi

X_train_tfidf_da = vectorizer.fit_transform(X_train_da) # tf-idf yapısı eğitim verisine uygulanır
X_test_tfidf_da = vectorizer.transform(X_test_da) # tf-idf yapısı test verisine uygulanır

# ---
# Logistic (Lojistik) Regresyon Algoritmalı Modelin Kurulması (5.2.4 Adım)
# max_iter=1000 -> optimizasyonda maksimum 1000 yenileme işlemi yapılması için eklendi
# multi_class='multinomial' -> çoklu sınıf çözümlemesi için eklendi
# class_weight='balanced' -> sınıfların dengesizliğini otomatize etmek için eklendi
# Logistic regresyonun kullanılma nedeni; Kullanılan tf-idf yöntemi sonucu oluşan yüksek boyutulu ve seyrek verilerde
# hızlı - ölçeklenebilir - düzenlenebilir olmasıdır.
da_log = LogisticRegression(max_iter=1000,multi_class='multinomial', class_weight='balanced', random_state=147)
da_log.fit(X_train_tfidf_da, y_train_da) # X_train_tfidf_da, y_train_da değişkenlerine tanımlanmış eğitim verileri üzerinden lojistik regresyon modelini eğitmek için eklendi
y_pred_da = da_log.predict(X_test_tfidf_da) # eğitilmiş olan model ile X_test_tfidf_da değişkenine tanımlanmış test verileri üzerinden tahmin yapmak için eklendi
y_skor_da = da_log.predict_proba(X_test_tfidf_da)

# ---
# Word2Vec ile Kurulan Modelin Eğitilmesi (5.2.5 Adım)
# Word2Vec kullanılmasının nedeni;
# kelimeleri sayılara çevirirken aralarındaki anlamsak benzeliği yakaladığı ve
# bu sayede benzer duygu surumlarını taşıyan kelimeleri/verileri daha başarılı bir şekilde ayırt edebilmesidir.
def word2vecle_model_egitimi(corpus_sentences):
    # vector_size=100 -> vektör uzayında 100 tane veri olması için eklendi
    # window=5 -> gürültüyü kontrol altına almka için bağlam penceresi 5 olarak belirlenmesi için eklendi
    # workers=4 -> 4 tane paralele iş parçacığının aynı anda çalışabilmesi için eklendi
    da_word2vec = Word2Vec(vector_size=100,window=5,min_count=5,workers=4)
    da_word2vec.build_vocab(corpus_sentences) # eğitim kümesine yönelik sözlük oluşturması için eklendi
    da_word2vec.train(corpus_sentences, total_examples=da_word2vec.corpus_count, epochs=10) # kurulan yapının eğitilmesi için eklendi
    # total_examples=da_word2vec.corpus_count -> build_vocab ile belirlenen cümle sayısını alıp train() ile sayısını ayarlamak için eklendi
    return da_word2vec

# kaynağı 'tweet' değişkenindeki vriler olup sadece string veri tipindeki ücreleri işleme alan,
# uygun olan metinlerin boşluklarını kullanarak kelime dizisi oluşturmak için eklendi;
da_cumleleri = [t.split() for t in x_df_son['tweet'] if isinstance(t, str)]
# oluşturulan kelime dizelerini ve def fonksiyonunu kullanarak modelin eğitilmesi için eklendi;
w2v_model = word2vecle_model_egitimi(da_cumleleri)

# ---
# Modelin Değerlendirilmesi (5.2.6 Adım)
print("Sınıflandırma Raporu (Classification Report):\n", classification_report(y_test_da, y_pred_da, digits=4)) # sınıflandırma raporunu çıktıda yazdırmak için eklendi
print("Doğruluk Oranı (Accuracy):", accuracy_score(y_test_da, y_pred_da)) # doğruluk oranını çıktıda yazdırmak için eklendi
print("Hata Matrisi:\n",confusion_matrix(y_test_da, y_pred_da)) # hata matrisini çıktıda yazdırmak için eklendi

# average='weighted' -> dengeli ortama vermesi için eklendi
da_metrikleri = {
    "Doğruluk Oranı (Accuracy)": accuracy_score(y_test_da, y_pred_da),
    "F-1 Skor": f1_score(y_test_da, y_pred_da, zero_division=0, average='weighted'),
    "Kesinlik (Precision)": precision_score(y_test_da, y_pred_da, zero_division=0, average='weighted'),
    "Duyarlılık (Recall)": recall_score(y_test_da, y_pred_da, zero_division=0, average='weighted')
}

# tüm modelin genel açıdan temel istatistiklerini yazdırmak için eklendi
print("Metrik değerleri:\n")
for metrikadi, metrikdegeri in da_metrikleri.items(): # her bir metriği ve değerini döndürür
     print(f"{metrikadi}: {metrikdegeri}") # döndürülen bir değeri alt alta terminale yazdırır

# Grafikler;
# aşağıda x_df_son dataframe'i içinde tanımlı olan duygu sütununa dayalı etiketleme yapan grafikleri için renkler ayrı tanımlandı
# bunun nedeni; x_df_son dataframe'indeki duygu sütununda veriler "olumlu/pozitif", "olumsuz/negatif" ve "nötr" olarak string şekilde tanımlandığı için grafiklerde de buna uygun veri çekme adımı uygulanıyor
da_mapping_str = {0: 'olumsuz/negatif', 1: 'nötr', 2: 'olumlu/pozitif'}
x_df_son["duygu_str"] = x_df_son["duygu"].map(da_mapping_str)

duygud_renkleri = {"olumsuz/negatif": "#696969",
                   "nötr": "#F5F5DC",
                   "olumlu/pozitif": "#FFFF00"} # grafiklerin daha iyi okunması için her etikete ayrı renkler tanımlandı

# 1- grafik üzerinden belirlenen duygu durumlarının gerçek dağılımlarını göstermek için eklendi / Sütun (Bar) Grafiği
duygudurum_sayilari = x_df_son['duygu_str'].value_counts() # x_df_son dataframe'i içinde her bir etiketin toplam kaç tane bulunduğunu duygud_renkleri değişkenine atamak için eklendi
renkler_da=[duygud_renkleri.get(duygu) for duygu in duygudurum_sayilari.index]
# duygudurum_sayilari.index sayesinde her bir duygu durumla duygud_renkleri.get(duygu) for duygu sayesinde duygud_renkleri değişkeninden uygun rengi almasını sağlamak ve renkler değişkenine atamak için eklendi
aciklama_k_da=[plt.Rectangle((0,0),1,1, color=renk) for renk in renkler_da] # duygu durumlarının renkleriyle beraber uygun şekilde legend içinde görüntülemek için eklendi
duygudurum_sayilari.plot.bar(figsize=(13,7), color=renkler_da) # grafiğin türü, boyutu ve renklerini tanımlayıp grafiği oluşturmak için eklendi
plt.title('Kadına Yönelik Şiddetle İlgili X(Twitter) Gönderilerin \n Duygu Durumlarının Dağılımları') # grafiğin adını yazmak için eklendi
plt.xlabel('Duygu Durum Türleri (Olumlu/Pozitif - Olumsuz/Negatif - Nötr)') # x ekseninin adını yazmak için eklendi
plt.ylabel('Gönderi Sayısı') # y ekseninin adını yazmak için eklendi
for i in range(len(duygudurum_sayilari)): # duygudurum_sayilari değişkeninde tanımlı olan ve her bir etiketin toplam değeri, ilgili sütunun üstünde yazdırmak için eklendi
    plt.text(i, duygudurum_sayilari.iloc[i] + 0.7, str(duygudurum_sayilari.iloc[i]), ha='center', va='bottom', fontsize=7)
plt.xticks(rotation=360)  # x eksenindeki yazıların 360 derece döndürülmesi için eklendi (bu sayede yazılar düzgün şekilde okunabiliyor)
plt.grid(axis='y', linestyle='--') # axis='y', linestyle='--' -> y ekseninde çizgiler ekleyip okunabilirliği arttırmak için eklendi
plt.legend(handles=aciklama_k_da,
    labels = ["Nötr",
              "Olumsuz/Negatif",
              "Olumlu/Pozitif"
    ], loc='upper right') # sağ üst köşede, verilmiş her açıklamanın aciklama_k değişkenine atanmış değerlere eşleyerek her bir sütuna uygun açıklamanın legend'ta gösterilmesi için eklendi
plt.show() # grafiğin çıktı olarak gösterilmesi için eklendi

# 2- grafik üzerinden belirlenen duygu durumların gerçek dağılımlarının oranlarını göstermek için eklendi / Pasta Grafiği
plt.figure(figsize=(13,7))
duygudurum_sayilari.plot(kind='pie', autopct='%1.1f%%', figsize=(7,7), colors=renkler_da) # colors=renklerde tanımlı olan değişken, 1. grafikte tanımlandığı için direkt değişken adı eklendi
# autopct='%1.1f%%' -> pasta grafiğindeki her bir dilimin yüzdesinin nasıl gösterileceğini tanımlamak için eklendi
plt.title('Kadına Yönelik Şiddetle İlgili X(Twitter) Gönderileri \n Duygu Durumlarının Yüzde Dağılımları')
plt.ylabel('Etiket Oranları')
plt.legend(handles=aciklama_k_da,
    labels = ["Nötr", "Olumsuz/Negatif","Olumlu/Pozitif"], loc='upper left', bbox_to_anchor=(0.85,1))
# bbox_to_anchor=(1,1) -> legend konumunu 1,1 ile sağ yukarı olduğunu tam olarak belirlemek için eklendi
plt.show()

# 3- duygu durumlarını görsel ağırlıklarına göre daha hızlı karşılaştırabilmek için eklendi / Ağaç Haritası Grafiği
agac_boyutu = x_df_son['duygu_str'].value_counts() # duygu durumlarının sayısını yeni bir değişkene atamak için eklendi
agac_sutunlari = [f"{lbl}\n{cnt}" for lbl, cnt in zip(agac_boyutu.index, agac_boyutu.values)]
# duygu durumlarının sayısını saklamak için yeni bir değişken eklendi
plt.figure(figsize=(13,7))
squarify.plot(sizes=agac_boyutu.values, label=agac_sutunlari, color=[duygud_renkleri[lbl] for lbl in agac_boyutu.index], pad=True)
# [duygud_renkleri[lbl] for lbl in agac_boyutu.index] -> duygud_renkleri sözlüğündeki renkleri kullanmak için eklendi
# pad=True -> dikdörtgenler arasında boşluk bırakmak için eklendi
plt.title('Duygu Durumlarının Hacimselliğine Göre Dağılımları')
plt.axis('off')
plt.show()

# 4- Gerçek duygu sınıfına göre tahminlerin skor dağılımını incelemek için eklendi / Kutu (Boxplot) Grafiği
duygu_proba = da_log.predict_proba(X_test_tfidf_da) # modelin test kümesi üzerindeki sınıf olasılıklarını almak için eklendi
duygudetiketleri = list(da_log.classes_) # modelin eğitildiği duygu durumlarını listeye aktarmak için eklendi
pozitifolasilik = duygudetiketleri.index(2) # 2'ye denk gelen değerin indeksini belirlemek ve değerleri yeni değişkene eklemek için eklendi
negatifolasilik = duygudetiketleri.index(0) # 0'a denk gelen değerin indeksini belirlemek ve değerleri yeni değişkene eklemek için eklendi
duyguskoru = duygu_proba[:, pozitifolasilik ] - duygu_proba[:, negatifolasilik] # poztife ait olanları negatiften çıkararak skor hesaplamak için eklendi
# hesaplanan skorlar ve gerçek değerleri kullanarak yeni bir dataframe oluşturmak için eklendi
duygu_skor_df = pd.DataFrame({
    "skor": duyguskoru,
    "gercek": y_test_da})
duygu_skor_df["gercek_str"] = duygu_skor_df["gercek"].map(da_mapping_str)
plt.figure(figsize=(13,7))
dboxplot = sns.boxplot(x="gercek_str", y="skor", hue="gercek_str", data=duygu_skor_df, palette=[duygud_renkleri[k] for k in ['nötr','olumsuz/negatif','olumlu/pozitif']],
             dodge=False, notch=True, showcaps=True, boxprops={'linewidth':2}, medianprops={'color':'black','linewidth':2}, whiskerprops={'linestyle':'--','linewidth':1.5})
# boxplot grafiğinin yapısını/görüntüsünü tanımlamak için eklendiler
plt.title("Duygu Durumlarının Skor Dağılımı")
plt.xlabel("Gerçek Duygu Durumları")
plt.ylabel("Duygu Durum Skorları")
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# 5- Gerçek duygu sınıfına göre tahminlerin skor dağılımını incelemek için eklendi / Violin Grafiği
plt.figure(figsize=(13,7))
sns.violinplot(x="gercek_str", y="skor", hue="gercek_str", data=duygu_skor_df, order=['nötr','olumsuz/negatif','olumlu/pozitif'],
               palette=[duygud_renkleri[k] for k in ['nötr','olumsuz/negatif','olumlu/pozitif']], inner="quartile", dodge=False  )
# violin grafiğinin yapısını/görüntüsünü tanımlamak için eklendiler
# inner="quartile" -> dağılımın iç kısmına temel istatistikler olan medyan - çeyreklik değerlerinin çizilmesi için eklendi
plt.title("Duygu Durumlarının Skor Dağılımı")
plt.xlabel("Gerçek Duygu Durumları")
plt.ylabel("Duygu Durum Skorları")
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show()

# 6- duygu durumlarının dağılımını daha sezgisel göstermek için eklendi / Histogram Grafiği
duygu_proba = da_log.predict_proba(X_test_tfidf_da) # modelin test kümesi üzerindeki sınıf olasılıklarını almak için eklendi
duygudetiketleri = list(da_log.classes_) # modelin eğitildiği duygu durumlarını listeye aktarmak için eklendi
pozitifolasilik = duygudetiketleri.index(2) # 2'ye denk gelen değerin indeksini belirlemek ve değerleri yeni değişkene eklemek için eklendi
negatifolasilik = duygudetiketleri.index(0) # 0'a denk gelen değerin indeksini belirlemek ve değerleri yeni değişkene eklemek için eklendi
duyguskoru = duygu_proba[:, pozitifolasilik ] - duygu_proba[:, negatifolasilik] # poztife ait olanları negatiften çıkararak skor hesaplamak için eklendi
plt.figure(figsize=(13,7))
# duygu skorlarını kullanarak farklı aralıklardaki dağılımlarını görselleştirmek için eklendi
# n -> her bir bin (aralık) içindeki örnek sayısını tutan dizidir
# bins -> histogramda kullanılacak aralık sınırlarını belirlemek için eklendi
# patches ->her bin için çizilen dikdörtgen nesnelerinin referanslarını içerdiği için eklendi
n, bins, patches = plt.hist(duyguskoru, bins=[-1, -0.3, 0.3, 1], edgecolor='black')
# -0.3'ten düşük olanları olumsuz, -0.3 ile 0.3 arasındaki değerler için sarı,
# 0.3ten büyük olanlara ise sarı rengin atanmasını sağlayan fonksiyon tanımlandğı için eklendi
for i in range(len(patches)):
    bin_center = (bins[i] + bins[i+1]) / 2
    if bin_center < -0.3:
        patches[i].set_facecolor('#696969')  # koyu gri - olumsuz
    elif bin_center < 0.3:
        patches[i].set_facecolor('#F5F5DC')  # bej - nötr
    else:
        patches[i].set_facecolor('#FFFF00')  # sarı - olumlu
plt.title("Duygu Durum Skor Histogramı")
plt.xlabel("Duygu Durum Skoru (Pozitif - Negatif Olasılık)")
plt.ylabel("Frekanslar")
plt.grid(axis='y', linestyle='--')
plt.show()

# 7- grafik üzerinden metriklerin perfromansını göstermek için eklendi / Sütun Grafiği -> Metrik Performnasları için
plt.figure(figsize=(13,7))
plt.bar(da_metrikleri.keys(), da_metrikleri.values(), color ='blue') # satır ve sütundaki değerlerin neler olacağını tanımlamak için eklendi (listelenen değerlerin atandığı değişkenler eklendi bu kısma)
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Duygu Durumlarına Yönelik \n Duygu Analizi Algoritmasının Metrikleri Üzerinden Performansı')
plt.xlabel('Metrikler')
plt.ylabel('Metrik Performans Değerleri')
for i, (keys, value) in enumerate(da_metrikleri.items()): # metrikler sözlüğündeki değerlerin yazım sırasına göre yazdırır (sözlük içindeki sıralama metrik sonuçlarına uygun olduğundan bu şekilde basit şekilde tanımlanmıştır döngü)
    plt.text(i, value + 0.02, f'{value:.3f}', ha='center', va='bottom', fontsize=10) # fontsize=10 -> yazı büyüklüğü 10 birim olarak tanımlandı
# metrikler değişkenindeki/sözlüğündeki her bir değerin i endeksine göre value değerlerini, uygun sütunun üzerinde ve noktadan sonra 3 basamağının görüneceği şekilde yazdırmak için eklendi
# value + 0.02 -> sütunun en üst değerinin 0.02 fazlası olan konuma değeri yazdırmak için tanımlandı
plt.ylim(0,1)  # y sütunundaki değerleri 0 ile 1 arasında göstermek için eklendi
plt.grid(axis='y', linestyle='--')
plt.show()

# 8- grafik üzerinden modelin ne kadar doğru ve yanlış tahmin yaptığını göstermek için eklendi / Hata Matrisi (Isı Haritası) Grafiği
plt.figure(figsize=(13,7))
duygu_durumlari = ['Olumlu/Pozitif', 'Olumsuz/Negatif', 'Nötr']
sns_heatmap = sns.heatmap(confusion_matrix(y_test_da,y_pred_da), annot=True, fmt='d', cmap='Blues', xticklabels=duygu_durumlari, yticklabels=duygu_durumlari)
# annot=True, fmt='d', cmap='Blues' -> sırasıyla; her bir hücreye değerinin yazdırılmasını sağlar, her bir hücredeki değerin tam sayı gösterilmesini sağlar, blues tonlarının mavi rengi ve tonları olacağını tanımlar
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Duygu Durumlarına Yönelik \n Duygu Analizi Modelinin Hata Matrisi')
plt.xlabel('Tahmin Edilen Duygu Durumlarının Sayısı')
plt.ylabel('Gerçek Duygu Durumlarının Sayısı')
colorbar_name = sns_heatmap.collections[0].colorbar
colorbar_name.set_label('Hata Sayısı')
plt.show()

# 9- gerçek ve tahmin olan duygu durum değerlerini karşılaştırmak için eklendi / Yığılmış Çubuk Grafiği
# gerçek duygu durumlarına (X ekseni) göre, modelin tahmin ettiği duygu durumlarının dağılımını gösteriyor bu grafik
gercek_degerler = pd.Series(y_test_da).map(da_mapping_str)
# y_test_da dizisindeki sayısal sınıf etiketlerini önce pandas Series formatına çevirmek ardından da
# da_mapping_str sözlüğünü kullanarak her sayısal etiketi karşılığına denk gelen anlamlı string etikete dönüştürmek;
# böylece gerçek duygu durumlarını işlevsel bir formatta elde etmek için eklendi
tahmin_degerleri = pd.Series(y_pred_da).map(da_mapping_str)
# y_pred_da dizisindeki modelin tahmin ettiği sayısal sınıf etiketlerini önce pandas Series’e dönüştürmek ardından da
# da_mapping_str sözlüğünü kullanarak her sayısal etiketi karşılığına denk gelen string etikete map etmek;
# böylece modelin tahmin ettiği duygu etiketlerini anlaşılır hale getirmek için eklendi
pivott = pd.crosstab(index=gercek_degerler, columns=tahmin_degerleri) # oluşturulacak grafiğin verilerini kullanarak crossstable yapmak için eklendi
pivott.plot(kind='bar', stacked=True, figsize=(13,7), color=[duygud_renkleri[x] for x in pivott.columns])
# oluşturulacak grafiğin görüntüsünü oluşturmak için eklendi
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Duygu Durumlarının \n Gerçek ve Tahmini Dağılımı')
plt.xlabel('Gerçek Duygu Durumu Sınıfları')
plt.ylabel('Adet')
plt.legend(title='Tahmin', bbox_to_anchor=(1.02, 1), loc='upper left')
# bbox_to_anchor=(1.02, 1) -> grafiğin sağ kenarının 2% kadar sağında ve grafiğin üst kenarı hizasında yerleşmesini sağlamak için eklendi
plt.tight_layout()
plt.show()

# 10- roc eğrisi (duygu sınıflarındaki ayırt edicilik için eklendi / duyarlılık - özlülük arasındaki dengeyi gösterir) / Çizgi Grafiği
duygudetiketleri = list(da_log.classes_)
y_testbin_da = label_binarize(y_test_da, classes=duygudetiketleri)
olumsuz_fpr, olumsuz_tpr, _ = roc_curve(y_testbin_da[:, 0],y_skor_da[:, 0]) # olumsuz/negatif duygu durumunun roc eğrisini oluşturmak için eklendi
notr_fpr, notr_tpr, _ = roc_curve(y_testbin_da[:, 1],y_skor_da[:, 1]) # nötr duygu durumunun roc eğrisini oluşturmak için eklendi
olumlu_fpr, olumlu_tpr, _ = roc_curve(y_testbin_da[:, 2],y_skor_da[:, 2]) # olumlu/pozitif duygu durumunun roc eğrisini oluşturmak için eklendi
plt.figure(figsize=(13,7))
plt.plot(olumsuz_fpr, olumsuz_tpr, label="Olumsuz/Negatif", color=duygud_renkleri['olumsuz/negatif']) # olumsuz/negatif duygu durumunun roc eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot(notr_fpr, notr_tpr, label="Nötr", color=duygud_renkleri['nötr']) # nötr duygu durumunun roc eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot(olumlu_fpr, olumlu_tpr, label="Olumlu/Pozitif", color=duygud_renkleri['olumlu/pozitif']) # olumlu/pozitif duygu durumunun roc eğrisini, belirtilen renge ve ada göre çizmek için eklendi
plt.plot([0, 1], [0, 1], 'k--', lw=1) # grafikte x ve y notkalarının aynı olduğu değerler boyunca (kısaca çapraz şekilde) siyah kesikli ve kalınlığı 1 birim olan diagonal türü çizgi çizilmesi için eklendi
plt.title('Kadına Yönelik Şiddet Gönderileriyle İlgili Duygu Durumlarına Yönelik \n Duygu Analizi Model Sonucu ROC Eğrisi')
plt.xlabel('Yanlış - Pozitif Oranı (False - Positive Rate)')
plt.ylabel('Doğru - Pozitif Oranı (True - Positive Rate/Duyarlılık - Recall Oranı )')
plt.legend()
plt.grid(True)
plt.show()

# 11- her bir duygu durumunda en çok kullanılan kelimleri, frekanslarını kullanarak görselleştirilmesi için eklendi / Kelime Bulutu Grafiği
# f"{duygu.capitalize()} -> her bir duygu durumu için ayrı ayrı grafik kodları yazıldığı için döngü mantığında sırayla hepsini görselleştiriyor
for duygud in x_df_son['duygu_str'].unique(): # benzersiz olan her duygu durumu için (bu durumda 3 farklı duygu durumu için) ayrı bir döngü için eklendi
    tweetd = " ".join(x_df_son[x_df_son['duygu_str'] == duygud]["tweet"].dropna())
    # her bir etiket için kendi döngüsü esnasında ilgili tweet'leri çekip, boş değerleri silip ve yeni bir metin oluşturarak tweetd değişkenine atamak çin eklendi
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(tweetd)
    # tweetss değişkeni içindeki metinleri analiz ederek genişliği 800 - uzunluğu 400 ve arka planı beyaz olan bir kelime bulutu oluşturmak için eklendi
    plt.figure(figsize=(13, 7))
    plt.imshow(wordcloud, interpolation="bilinear") # her bir kelime bulutunu görselleştirmek için eklendi
    # interpolation="bilinear" -> grafiğin piksellerini düzenleyerek daha iyi görselleştirme elde etmek için eklendi
    plt.axis("off")
    plt.title(f"Kadına Yönelik Şiddet Gönderilerinde {duygud.capitalize()} Duygu Durumu için \n En Çok Kullanılan Kelimelerin Kelime Bulutu")
    plt.show()


# --------------
# Veri Tabanı Bağlantısının Kapatılması (7. Adım) / 6. adım -> zaman serisi ve o diğer dosyada
cursor.close()
connection.close()
