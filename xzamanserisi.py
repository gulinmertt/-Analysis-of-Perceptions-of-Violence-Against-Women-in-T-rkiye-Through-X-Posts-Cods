# Gerekli Kütüphanelerin Tanımlanması (1. Adım)
# Hem veri ön işleme hem de zaman serisi adımlarında kullanılanlar;
import mysql.connector # MySQL'deki kullanılacak verilerin bulunduğu veritabanına bağlanmak için eklendi
import pandas as pd # veri bilimi/analizi/ön işleme alanındaki temel kütüphane olduğu için ekklendi (ayrıca DataFrame işlemlerinde de kullanıldı)
from datetime import datetime # çekilen gönderilerdeki tarih-paylaşım saati - paylaşım tarihi değişkenlerini ve verilerini düzenlemek için eklendi

# Sadece veri ön işleme adımlarında kullanılanlar;
import nltk # doğal dil işleme süreçlerinde kullanılan kütüphane olup metin madenciliği ve veri ön işleme adımları için eklendi
from nltk.tokenize import word_tokenize # tweetlerin yani text formatındaki verilerin kelimelere ayrılması için eklendi
from nltk.corpus import stopwords # nltk kütüphanesi içinde var olan 'durak kelimelerin' çekilip ilgili kod bloğu/fonksiyonda kullanılması için eklendi
import re # çekilen gönderilerde var olabilecek format - karakter dizini gibi hatalarını bulabilmek için eklendi
from spellchecker import SpellChecker # json uzantılı ve yazım denetim fonksiyonuna eklenmiş sözlüğe göre her bir kelimenin yazılışını kontrol etmeyi sağlamak için eklendi

# Sadece zaman serisi adımlarında kullanılanlar;
import numpy as np # üst seviye matematiksel ve analiz işlemlerinde kullanılan kütüphane olduğu için eklendi
from scipy import stats # istatistik temelli işlemlerde kullanılan kütüphane olup aykırı değer temizliği için eklendi
import matplotlib.pyplot as plt # grafiklerin hazırlanması için kullanılan kütüphane olduğu için eklendi
import seaborn as sns # matplotlib dışındaki özellikleri kullanarak görsellerin hazırlanması için kullanılan kütüphane olduğu için eklendi
from statsmodels.tsa.seasonal import STL # trend - mevsimsellik - gürültü bileşenlerini ayırmak için eklendi
from statsmodels.tsa.stattools import adfuller # durağanlık testi için eklendi
from pmdarima import auto_arima # arıma modeline parametre seçmek için eklendi
from statsmodels.tsa.arima.model import ARIMA # arıma modelini kurmak için eklendi
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score # modeli değerlendirmek için eklendiler
from wordcloud import WordCloud # kelime bulutu grafiğini oluşturmak için eklendi

# zaman serisine uygun veri ön işlemede kullanılan nltk kütüphanesi için gereken yüklemeler için eklendi
nltk.download('punkt') # metin madenciliğinde de gerekli / noktalama işaretleri için
nltk.download('stopwords') # durak kelimeler için
durak_k = set(stopwords.words('turkish')) # nltk kütüphanesindeki Türkçe tanımlanmış olan durak kelimeleri değişkene atanması için eklendi

# --------------
# MySQL'deki Veri Tabanından Zaman Serisi Uygulanacak Verilerin Çekilmesi (2. Adım)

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
print(x_df.isnull().sum()) # boş değerlerin toplamlarını yazdırmak için eklendi

# --------------
# ZAMAN SERİSİ (6. Adım)
# Zaman Serisi için Veri Ön İşlemenin Uygulanması (6.1 Adım)
# Veri Ön İşleme Adımları için Gerekli Olan Fonksiyonların Tanımı (6.1.1 Adım)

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
# Tanımlanan Fonksiyonlar Kullanılarak Veri Ön İşlemenin Uygulanması (6.1.2. Adım)
print(x_df.columns) # sütun adlarını yazdırmak için eklendi
x_df = x_df.copy() # dataframe'in kopyasını oluşturmak için eklendi

# Tweet ve Tarih değerlerine göre tekrar eden verilerin temizlenmesi için eklendi
x_df.drop_duplicates(subset=["Tweet", "Tarih"], inplace=True)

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
# Bulunmayan Etiket Sütununun Eklenmesi (6.1.3 Adım)
# bireysel, belirsiz ve toplumsal niteliklerin tanımlandığı 'etiket' sütunu hazırlanır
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

# ---
# Analize Uygun Duygu Durumlarının Temasının Belirlenmesi (6.1.4 Adım)
# olumlu - olumsuz - nötr duygu durumlarına uygun temalar belirlenmesi için ilk önce belli kelimeler tanımlanır;
olumlu_tema = ["adalet","barış", "yardım", "hak", "güven",
               "umut", "dayanışma", "birlik", "güç", "destek",
               "güzel", "huzurlu", "özgürlük", "mutlu","iyi",
               "empati", "duyarlı","annelik", "aydınlanma", "değerli",
               "gelecek", "gökyüzü", "masum", "onur","sevgi"] # 25

# olumsuzduygu durumuna yönelik tema / bulunması gereken kelimeler listeye tanımlandı
olumsuz_tema = ["acı", "cinayet", "haksızlık", "mağdur", "ayrımcılık"
                "adaletsizlik", "eşitsizlik", "aciz", "ahlaksız", "çaresiz"
                "kayıp", "nefret","şiddet", "taciz", "intihar"
                "ölüm", "öfke","zorluk","değersiz", "duygusuz",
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
# Temizlenmiş Verilerin Veri Tiplerini Düzenleme (6.1.5. Adım)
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
# Kategorik Değişkenleri Label Encoding ile Sayısal Hale Getirme (6.1.6. Adım)
# kategorik olan veriye atama yapıp sayısala çevirmek için eklendi
etiket_mapping = {'bireysel':0, 'toplumsal':1, 'belirsiz':2}
x_df_son['etiket_s'] = x_df_son['etiket'].map(etiket_mapping).astype("int64")
print(x_df_son['etiket_s'])

# kategorik olan veriye atama yapıp sayısala çevirmek için eklendi
da_mapping_str = {0: 'olumsuz/negatif', 1: 'nötr', 2: 'olumlu/pozitif'}
x_df_son["duygu_str"] = x_df_son["duygu"].map(da_mapping_str).astype("category")
print(x_df_son["duygu_str"])

print(x_df_son) # dataframe hakkında bilgi vermek için eklendi
print(x_df_son.head()) # ilk 5 satırı yazdırmak için eklendi
print(x_df_son.info()) # dataframe hakkında detaylı bilgi vermek için eklendi
print(x_df_son.isnull().sum()) # boş değerlerin toplamlarını yazdırmak için eklendi

# ---
# Zaman Serisi için Verilerin Zaman Periyotlarının Belirlenmesi (6.1.7. Adım)

# paylasim_saati timedelta ise stringe çevirip datetime ile birleştir:
x_df_son['paylasim_saati_str'] = x_df_son['paylasim_saati'].astype(str).str.split().str[-1]  # timedelta içinden saat kısmı
x_df_son['paylasim_tarih_saati'] = pd.to_datetime(x_df_son['paylasim_tarihi'].dt.strftime('%Y-%m-%d') + ' ' + x_df_son['paylasim_saati_str'])
# uygulanacak arıma modeli için tarih ve saat değerleri birleştirildi


# Tarih - Gün Bakımından;
x_df_son.set_index("paylasim_tarih_saati", inplace=True) # veri setini, gönderilerin "paylasim_tarihine" göre indexlemek için eklendi
x_df_son = x_df_son.sort_index()
print(x_df_son.index.min(), x_df_son.index.max())

x_df_son = x_df_son["2025-03-16 00:00:00":"2025-03-25 23:59:59"] # belirlenen zaman aralığı - tarih saat olarak

# günlük zaman serilerini oluşturmak için eklendiler;
gunlukz_total = x_df_son.resample("D")["tweet_id"].count().rename("total").fillna(0)

# tepki niteliklerinin günlük değişimi için;
gunlukz_tepki = x_df_son.groupby([pd.Grouper(freq="D"), "etiket"])["tweet_id"].count().unstack(fill_value=0) # tepki niteliği için
print(gunlukz_tepki)

# duygu durumlarının günlük değişimi için;
gunlukz_duygu = x_df_son.groupby([pd.Grouper(freq="D"), "duygu_str"], observed=True)["tweet_id"].count().unstack(fill_value=0) # duygu durumu için
print(gunlukz_duygu)

gzs = pd.concat([gunlukz_tepki, gunlukz_duygu], axis=1).fillna(0)
print(gzs)

print("Belirlenen zaman aralığındaki eksik veri sayısı:", gunlukz_total.isna().sum())
ilk_deger = x_df_son.shape[0] # Aykırı değerler belirlenmeden önceki satır sayısı almak için eklendi
zs_z_skoru = np.abs(stats.zscore(gunlukz_total)) # Aykırı değeri bulunan sütunu bulup Z-score değerini hesaplamak için eklendi
aykirid = gunlukz_total[zs_z_skoru>3] # Z-score değeri 3'ten büyük olan satırları filtrelemek için eklendi
print("Aykırı değerler:", aykirid)
son_deger = x_df_son.shape[0] # Aykırı değerler belirlenip temizlendikten sonraki satır sayısını alma
print("Z-Score sonrası yaşanan veri kaybı sayısı:", ilk_deger - son_deger) # Aykırı değerler bulunduktan sonra kaç satır silindiğini hesaplama

# 1- Aykırı değerler temizlendikten sonraki görselleştirme (boxplot ile)
plt.figure(figsize=(13, 7))
sns.boxplot(data=x_df_son)
plt.title("Z-score İle Aykırı Değerlerin Temizlenmesinden Sonrası - Günlük Bakımından")
plt.xticks(rotation=25)
plt.show()


# Saat Bakımından;

# saatlik zaman serilerini oluşturmak için eklendiler;
saatlik_total = x_df_son.resample("h")["tweet_id"].count().rename("total").fillna(0)

# tepki niteliklerinin günlük değişimi için;
saatlikz_tepki = x_df_son.groupby([pd.Grouper(freq="h"), "etiket"])["tweet_id"].count().unstack(fill_value=0) # tepki niteliği için
print(saatlikz_tepki)

# duygu durumlarının günlük değişimi için;
saatlikz_duygu = x_df_son.groupby([pd.Grouper(freq="h"), "duygu_str"], observed=True)["tweet_id"].count().unstack(fill_value=0) # duygu durumu için
print(saatlikz_duygu)

szs = pd.concat([saatlikz_tepki, saatlikz_duygu], axis=1).fillna(0)
print(szs)

print("Belirlenen zaman aralığındaki eksik veri sayısı:", saatlik_total.isna().sum())
ilk_degers = x_df_son.shape[0] # Aykırı değerler belirlenmeden önceki satır sayısı almak için eklendi
zs_z_skoru = np.abs(stats.zscore(saatlik_total)) # Aykırı değeri bulunan sütunu bulup Z-score değerini hesaplamak için eklendi
aykirid = saatlik_total[zs_z_skoru>3] # Z-score değeri 3'ten büyük olan satırları filtrelemek için eklendi
print("Aykırı değerler:", aykirid)
son_degers = x_df_son.shape[0] # Aykırı değerler belirlenip temizlendikten sonraki satır sayısını alma
print("Z-Score sonrası yaşanan veri kaybı sayısı:", ilk_degers - son_degers) # Aykırı değerler bulunduktan sonra kaç satır silindiğini hesaplama

# 2- Aykırı değerler temizlendikten sonraki görselleştirme (boxplot ile)
plt.figure(figsize=(13, 7))
sns.boxplot(data=x_df_son)
plt.title("Z-score İle Aykırı Değerlerin Temizlenmesinden Sonrasıı - Saat Bakımından")
plt.xticks(rotation=25)
plt.show()

# -------
# Uygun Trend Kavramına Göre Yöntem Belirlenmesi (6.2. Adım)
# trend (uzun dönem eğilimi) ve mevsimsellik (zaman serisinde tekrar eden kısa vadeli döngüdür) için kullanılan yöntem; STL'dir.
# STL (Seasonal-Trend decomposition using Loess) yöntemi;
# zaman serisinde trend - mevsimseliik ve gürültü bileşenlerini ayırıp daha iyi analiz etmek için kullanılmıştır
# STL, esnek analizler ve daha kısa veriler/zamanlar için kullanılır.

# -------
# Seçilen Yönteme Göre (STL) Düzenlemelerin Yapılması  (6.3. Adım)
# yaşanan olaylar ve sosyal medya kampanyalarının etkisini gözlemlemek için eklendi
# period=7 -> haftalık mevsimsellik için eklendi
# period=24 -> saatlik mevsimsellik için eklendi

# Tarih - Gün Bakımından;
gun_mevsimlellik_trend_ay = STL(gunlukz_total, period=7, robust=True).fit() # robust -> dayanıklılık
gun_trend = gun_mevsimlellik_trend_ay.trend # trend değerlerini yeni bir değişkene eklemek için eklendi
gun_mevsimsellik = gun_mevsimlellik_trend_ay.seasonal # mevsimsellik değerlerini yeni bir değişkene eklemek için eklendi
gun_gurultu = gun_mevsimlellik_trend_ay.resid # gürültü değerlerini yeni bir değişkene eklemek için eklendi

# 3- mevsimsellik ve trend kontrol edilmek için görselleştirildi / çizgi grafik
fig, ax = plt.subplots(3,1, figsize=(13,7)) # 3,1 -> 3 farklı grafiği 1 çıktıda görmek için eklendi mantığı var
# sırayla oluşturulan grafikler tanımlandı;
gun_trend.plot(ax=ax[0], title="Günlük Trend")
gun_mevsimsellik.plot(ax=ax[1], title="Günlük Mevsimsellik")
gun_gurultu.plot(ax=ax[2], title="Günlük Gürültü")
# her bir grafiğin x eksenine aynı adı vermek için eklendi
for axis in ax:
    axis.set_xlabel("Paylaşım Tarihi")
plt.tight_layout()
plt.show()

# ÇIKTI OLARAK;
# trend -> sürekli düşüşte
# mevsimsellik -> günlere göre değişkenlik gösteriyor (kampanya buna göre planlanacak)
# gurultu -> sadece 1 gün aykırılık var

# Saat Bakımından;
saat_mevsimlellik_trend_ay = STL(saatlik_total, period=24, robust=True).fit() # robust -> dayanıklılık
saat_trend = saat_mevsimlellik_trend_ay.trend # saat değerlerinin trend değerlerini yeni bir değişkene eklemek için eklendi
saat_mevsimsellik = saat_mevsimlellik_trend_ay.seasonal # saat değerlerinin mevsimsellik değerlerini yeni bir değişkene eklemek için eklendi
saat_gurultu = saat_mevsimlellik_trend_ay.resid # saat değerlerinin gürültü değerlerini yeni bir değişkene eklemek için eklendi

# her birini grafiklerde daha açıklayıcı göstermek için dataframe içine almak için eklendi
df_stl = pd.DataFrame({'trend': saat_trend, 'seasonal': saat_mevsimsellik, 'resid': saat_gurultu}) # trend-mevsimsellik-gürültü değerleri ilr yeni bir dataframe oluşturmak için eklendi
df_stl['hour'] = df_stl.index.hour # dataframe değerlerini indexleyerek yeni değişkene atamak için eklendi
df_hourly = df_stl.groupby('hour').mean() # 'hour' sütununa göre gruplayarak ortalamasını alıp yeni değişkene atamak için eklendi

# 4- mevsimsellik ve trend kontrol edilmek için görselleştirildi / çizgi grafik
figs, axs = plt.subplots(3,1, figsize=(13,7)) # 3,1 -> 3 farklı grafiği 1 çıktıda görmek için eklendi mantığı var
# sırayla oluşturulan grafikler tanımlandı;
axs[0].plot(df_hourly.index, df_hourly['trend'], marker='o')
axs[0].set_title("Saatlik Trend")
axs[0].set_xlabel("Paylaşım Saati")
axs[0].set_xlim(0,24) # X eksenini 1-24 arası sınırlamak için eklendi
axs[0].set_xticks(range(0, 24))  # saatleri tek tek göstermek için eklendi

axs[1].plot(df_hourly.index, df_hourly['seasonal'], marker='o')
axs[1].set_title("Saatlik Mevsimsellik")
axs[1].set_xlabel("Paylaşım Saati")
axs[1].set_xlim(0,24)  # X eksenini 1-24 arası sınırlamak için eklendi
axs[1].set_xticks(range(0, 24))  # saatleri tek tek göstermek için eklendi

axs[2].plot(df_hourly.index, df_hourly['resid'], marker='o')
axs[2].set_title("Saatlik Gürültü")
axs[2].set_xlabel("Paylaşım Saati")
axs[2].set_xlim(0,24)  # X eksenini 1-24 arası sınırlamak için eklendi
axs[2].set_xticks(range(0, 24))  # saatleri tek tek göstermek için eklendi

plt.tight_layout()
plt.show()

# ÇIKTI OLARAK;
# trend -> sürekli yükselişte
# mevsimsellik -> değişkenliği daha fazla (kampanya buna göre planlanacak)
# gurultu -> değişkenliği yüksek

# -------
# Durağanlık (Augmented Dickey-Fuller) Testinin Uygulanması (6.4. Adım)
# Uygulanan zaman serisinde herhangi bir durağanlık durumu olup olmadığı için uygulanan testtir.
# Durağanlık; zaman serisinin ortalama ve varyansının zamanla değişmemesi anlamına gelir.

# Tarih - Gün Bakımından;
gunluk_duraganlikt = adfuller(gunlukz_total)[1]
if gunluk_duraganlikt > 0.05: # seride durağanlık olmadığını gösterir
    print(f"Günlük - ADF p: {gunluk_duraganlikt:.4f} → fark alma uygulanır.")
    gunluk_kullanim = gunlukz_total.diff().dropna() # diff() -> fark almak için eklendi
else: # seride durağanlık olduğunu gösterir
    print(f"Günlük - ADF p: {gunluk_duraganlikt:.4f} (durağan)")
    gunluk_kullanim = gunlukz_total


# Saat Bakımından;
saatlik_duraganlikt = adfuller(saatlik_total)[1]
if saatlik_duraganlikt > 0.05: # seride durağanlık olmadığını gösterir
    print(f"Saatlik - ADF p: {saatlik_duraganlikt:.4f} → fark alma uygulanır.")
    saatlik_kullanim = saatlik_total.diff().dropna() # diff() -> fark almak için eklendi
else: # seride durağanlık olduğunu gösterir
    print(f"Saatlik - ADF p: {saatlik_duraganlikt:.4f} (durağan)")
    saatlik_kullanim = saatlik_total

# -------
# Kullanılacak Modele Uygun Parametre Seçilmesi (6.5. Adım)

# Tarih - Gün Bakımından;
parametre_gunluk = auto_arima(gunluk_kullanim, seasonal=False, stepwise=True, trace=False).order
# Zaman serisine göre en uygun ARIMA modeli parametrelerini belirlemek için eklendi
print('Günlük ARIMA Parametreleri (p,d,q):', parametre_gunluk)

parametre_gzs = auto_arima(gunluk_kullanim, exogenous=gzs , seasonal=False, stepwise=True, trace=False).order
# hem zaman serisine hem de dışsal etkene göre en uygun ARIMAX parametrelerini belirlemek için eklendi
print('Günlük ARIMAX Parametreleri (p,d,q):', parametre_gzs )


# Saat Bakımından;
parametre_saatlik = auto_arima(saatlik_kullanim, seasonal=False, stepwise=True, trace=False).order
# Zaman serisine göre en uygun ARIMA modeli parametrelerini belirlemek için eklendi
print('Saatlik ARIMA Parametreleri (p,d,q):', parametre_saatlik)

parametre_szs = auto_arima(saatlik_kullanim, exogenous=gzs , seasonal=False, stepwise=True, trace=False).order
# hem zaman serisine hem de dışsal etkene göre en uygun ARIMAX parametrelerini belirlemek için eklendi
print('Saatlik ARIMAX Parametreleri (p,d,q):', parametre_szs)

# -------
# Test - Eğitim Verilerinin Belirlenmesi (6.6. Adım)
# aşaığdaki mantığa göre veriler; %70 eğitim - % 30 test olarak bölündü

# Tarih - Gün Bakımından;
esik = 3 # tahmin edilecek gün sayısını (gelecek 3 günü) tanımlamak için eklendi
y_train_gzs, y_test_gzs = gunlukz_total[:-esik], gunlukz_total[-esik:]
# hedef değişkeni içerdiği için -> gunlukz_total
X_train_gzs, X_test_gzs = gzs[:-esik], gzs[-esik:]
# etiket - duygu vb. bağımsız değişkenleri içerdiği için -> gzs
# [:-esik] -> eğitim verisi
# [-esik:] -> test verisi

# veri sayılarını birbirine hizalamak/eşitlemek için eklendi;
y_train_gzs, X_train_gzs = y_train_gzs.align(X_train_gzs, join="inner")
# eğitim veri setini inceleme
print("Günlük eğitim veri seti boyutu:", X_train_gzs.shape[0])  # eğitim veri setindeki toplam değer sayısını göstermek için eklendi
# test veri setini inceleme
print("Günlük test veri seti boyutu:", X_test_gzs.shape[0])  # test veri setindeki toplam değer sayısını göstermek için eklendi

# Saat Bakımından;
sinir = 24 # tahmin edilecek saat sayısını (gelecek 24 günü) tanımlamak için eklendi
y_train_szs, y_test_szs = saatlik_total[:-sinir], saatlik_total[-sinir:]
# hedef değişkeni içerdiği için -> saatlik_total
X_train_szs, X_test_szs = szs[:-sinir], szs[-sinir:]
# etiket - duygu vb. bağımsız değişkenleri içerdiği için -> szs
# [:-sinir] -> eğitim verisi
# [-sinir:] -> test verisi

# veri sayılarını birbirine hizalamak/eşitlemek için eklendi;
y_train_szs, X_train_szs = y_train_szs.align(X_train_szs, join="inner")
# eğitim veri setini inceleme
print("Saatlik eğitim veri seti boyutu:", X_train_szs.shape[0])  # eğitim veri setindeki toplam değer sayısını göstermek için eklendi
# test veri setini inceleme
print("Saatlik test veri seti boyutu:", X_test_szs.shape[0])  # test veri setindeki toplam değer sayısını göstermek için eklendi

# -------
# ARIMA Modelinin Kurulması / Düzenlemelere Göre Model Kurulması (6.7. Adım)
# ARIMA (Autoregressive Integrated Moving Average) Modeli;
# zaman serisi analizinde ve bir zaman serisinin olası gelecekteki değerlerinin tahmin edilmesinde kullanılan bir tekniktir
# zaman içindeki değişim incelenmek istendiğinden kullanılmıştır.

# Tarih - Gün Bakımından;
gzs_modeli = ARIMA(y_train_gzs, order=parametre_gzs, exog=X_train_gzs).fit()
# seçilen modeli, günlük bakımdan hesaplanan parametreleri kullanarak,
# günlük değerlere denk gelen eğitim verileri üzerinden eğitmek için eklendi
print(gzs_modeli.summary()) # model çıktılarını görmek için eklendi


# Saat Bakımından;
szs_modeli = ARIMA(y_train_szs, order=parametre_szs, exog=X_train_szs).fit()
# seçilen modeli, saatlik bakımdan hesaplanan parametreleri kullanarak,
# saatlik değerlere denk gelen eğitim verileri üzerinden eğitmek için eklendi
print(szs_modeli.summary())  # model çıktılarını görmek için eklendi


# Duygu ve Tepki/Etiket Bakımından;
# belirlenen order değerleri, deneme yanılma yöntemiyle belirlenmesi için eklendi;
# bu sayede her bir tepki niteliğine ve duygu durumuna ayrı parametreler tanımlandı
best_orders_etiket = { "bireysel": (2, 1, 2), "toplumsal": (1, 1, 1), "belirsiz": (0, 1, 1) }
best_orders_duygu = { "olumlu/pozitif": (1,1,1), "nötr": (0,1,1), "olumsuz/negatif": (1,1,0)}

# kısaca; etiket  ve duygu değişkenleri bakımından modeli eğitmek için eklendi
# her bir tepki ve duygu d. için ayrı ayrı ARIMA modelini çalıştırıp tahminleri
# tek bir DataFrame’de toplamayı sağladığı için eklendi def fonksiyonu;
def kategoribazli_arima (xdf_toplam, orders, steps=3):
    tahminler = {}
    for cat, order in orders.items():
        kategoriler = xdf_toplam[cat].asfreq("D").fillna(0)
        model = ARIMA(kategoriler, order=order)
        res = model.fit()
        gelecek_idx = pd.date_range(start=kategoriler.index[-1] + pd.Timedelta(1, "D"),periods=steps, freq="D")
        tahminler[cat] = pd.Series(res.predict(start=gelecek_idx[0],end=gelecek_idx[-1]).values,index=gelecek_idx, name=cat)
    return pd.DataFrame(tahminler)

gunluk_etiket_sayisi = (x_df_son.groupby([pd.Grouper(freq="D"), "etiket"],observed=True).size().unstack(fill_value=0))
# günlük etiket sayılarını hesaplayıp yeni bir değişkene atamak için eklendi
etiket_tahmindf = kategoribazli_arima(gunluk_etiket_sayisi, best_orders_etiket, steps=esik)
# oluşturulan fonksiyon ve hesaplanıp değişkene atanan günlük etiket sayılarını ile modeli eğitmek için eklendi

# eğitim sürecini kontrol etmek için;
print("Etiket tahminleri:\n", etiket_tahmindf.head()) # ilk 5 değeri göstermek için eklendi
print(etiket_tahmindf.isnull().sum()) # eksik veri kontrolü yapmak için eklendi

gunluk_duygu_sayisi = (x_df_son.groupby([pd.Grouper(freq="D"), "duygu_str"], observed=True).size().unstack(fill_value=0))
# günlük duygu_str sayılarını hesaplayıp yeni bir değişkene atamak için eklendi
duygu_tahmindf = kategoribazli_arima(gunluk_duygu_sayisi, best_orders_duygu, steps=esik)
# oluşturulan fonksiyon ve hesaplanıp değişkene atanan günlük duygu_str sayılarını ile modeli eğitmek için eklendi

# eğitim sürecini kontrol etmek için;
print("Duygu tahminleri:\n", duygu_tahmindf.head()) # ilk 5 değeri göstermek için eklendi
print(duygu_tahmindf.isnull().sum()) # eksik veri kontrolü yapmak için eklendi

# -------
# Modelin Uygulanması ve Değerlendirilmesi  (6.8. Adım)
# model uygulanır (6.8.1. Adım);

# Tarih - Gün Bakımından;
modeluygulanmasi_gzs = gzs_modeli.get_forecast(steps=esik, exog=X_test_gzs)
# eğitilen günlük bakımdan olan model test verileri üzerinde çalıştırılıp tahminler elde etmek için eklendi
y_pred_zs_gzs = modeluygulanmasi_gzs.predicted_mean
# tahmin değerlerini (medyan d.) yeni bir değişkene atamak için eklendi

# Saat Bakımından;
modeluygulanmasi_szs = szs_modeli.get_forecast(steps=sinir, exog=X_test_szs)
# eğitilen saatlik bakımdan olan model test verileri üzerinde çalıştırılıp tahminler elde etmek için eklendi
y_pred_zs_szs = modeluygulanmasi_szs.predicted_mean
# tahmin değerlerini (medyan d.) yeni bir değişkene atamak için eklendi

# zaman serisi analizi sonucu oluşan verileri saatlik bakımdan
# özetleyerek model performansını daha detaylı analiz etmeyi sağlayan
# fonksiyon tanımlamak için eklendi
def saatlik_seriler(series, hours=range(24)):
    series.index = pd.to_datetime(series.index)
    grouped = series.groupby(series.index.hour).mean()
    return grouped.reindex(hours, fill_value=np.nan)

# saatlik serileri oluşturmak için eklendi
hours = list(range(24))
hour_labels = [f"{h:02d}:00" for h in hours]
# hours değişkeninde olan 24 değerini (1 günde bulunan saat sayısını) döndürerek
# saatlerin yanına .00 değerini eklemek için eklendi

# eğitim ve test verileriyle saatlik serileri oluşturmak için eklendi
y_train_saatlik_seri = saatlik_seriler(y_train_szs, hours)
y_test_saatlik_seri = saatlik_seriler(y_test_szs, hours)
# tahmin verileriyle pandas Series formatına dönüştürmek için eklendi
y_pred_saatlik = pd.Series(data=y_pred_zs_szs.values, index=y_test_szs.index)
# tahmin verileriyle saatlik serileri oluşturmak için eklendi
y_pred_saatlik_seri = saatlik_seriler(y_pred_saatlik, hours)

# değerlendirilir (6.8.2. Adım);

# Tarih - Gün Bakımından;
# gözlemler arasındaki hata ölçütü olduğundan -> ortalama mutlak hata seçildi
ort_mutlak_hata_gzs = mean_absolute_error(y_test_gzs, y_pred_zs_gzs)
print(f"Ortalama Mutlak Hata - Günlük: {ort_mutlak_hata_gzs: .4f}") # ortalama mutlak hatanın 0'dan sonra 4 rakamının yazdırılması için eklendi
# karesel hata kaybının beklenen değerine karşılık gelen riski gösterdiğinden -> ortalama hata karesi seçildi
ort_hata_karesi_gzs = mean_squared_error(y_test_gzs, y_pred_zs_gzs)
print(f"Ortalama Hata Karesi - Günlük: {ort_hata_karesi_gzs: .4f}") # ortalama hata karesinin 0'dan sonra 4 rakamının yazdırılması için eklendi
# büyük hatalara karşı duyarlılığı fazla olduğundan -> ortalama karekök sapması seçildi
ort_karekok_sapma_gzs = np.sqrt(mean_squared_error(y_test_gzs, y_pred_zs_gzs))
print(f"Ortalama Karekök Sapması - Günlük: {ort_karekok_sapma_gzs: .4f}") # ortalama karekök sapmanın 0'dan sonra 4 rakamının yazdırılması için eklendi
# belirleme katsayısı -> R2
r2_gzs = r2_score(y_test_gzs, y_pred_zs_gzs)
print(f"R2 Değeri - Günlük: {r2_gzs: .4f}") # ortalama karekök sapmanın 0'dan sonra 4 rakamının yazdırılması için eklendi
gunluk_metrikler = {
    "Ortalama Mutlak Hata": ort_mutlak_hata_gzs,
    "Ortalama Hata Karesi": ort_hata_karesi_gzs,
    "Ortalama Karekök Sapması": ort_karekok_sapma_gzs,
    "R2 Değeri": r2_gzs }
# terminal üzerinden saatlik metriklerin perfromansını göstermek için eklendi
print("Metrik Performans Değerleri - Günlük;")
print(gunluk_metrikler)

# Saat Bakımından;
# gözlemler arasındaki hata ölçütü olduğundan -> ortalama mutlak hata seçildi
ort_mutlak_hata_szs = mean_absolute_error(y_test_szs, y_pred_zs_szs)
print(f"Ortalama Mutlak Hata - Saatlik: {ort_mutlak_hata_szs: .4f}") # ortalama mutlak hatanın 0'dan sonra 4 rakamının yazdırılması için eklendi
# karesel hata kaybının beklenen değerine karşılık gelen riski gösterdiğinden -> ortalama hata karesi seçildi
ort_hata_karesi_szs = mean_squared_error(y_test_szs, y_pred_zs_szs)
print(f"Ortalama Hata Karesi - Saatlik: {ort_hata_karesi_szs: .4f}") # ortalama hata karesinin 0'dan sonra 4 rakamının yazdırılması için eklendi
# büyük hatalara karşı duyarlılığı fazla olduğundan -> ortalama karekök sapması seçildi
ort_karekok_sapma_szs = np.sqrt(mean_squared_error(y_test_szs, y_pred_zs_szs))
print(f"Ortalama Karekök Sapması - Saatlik: {ort_karekok_sapma_szs: .4f}") # ortalama karekök sapmanın 0'dan sonra 4 rakamının yazdırılması için eklendi
# belirleme katsayısı -> R2
r2_szs = r2_score(y_test_szs, y_pred_zs_szs)
print(f"R2 Değeri - Saatlik: {r2_szs: .4f}") # ortalama karekök sapmanın 0'dan sonra 4 rakamının yazdırılması için eklendi
saatlik_metrikler = {
    "Ortalama Mutlak Hata": ort_mutlak_hata_szs,
    "Ortalama Hata Karesi": ort_hata_karesi_szs,
    "Ortalama Karekök Sapması": ort_karekok_sapma_szs,
    "R2 Değeri": r2_szs }
# terminal üzerinden saatlik metriklerin perfromansını göstermek için eklendi
print("Metrik Performans Değerleri - Saatlik;")
print(saatlik_metrikler)

# GRAFİKLER;
# 5- Günlük tahmin performansını daha iyi inceleyebilmek için eklendi / Çizgi grafiği
plt.figure(figsize=(13,7))
y_train_gzs.plot(label="Eğitim Verileri", color='royalblue', linewidth=2, marker='o')
# modeli eğitmek için kullanılan verilerin değişimini incelemek için eklendi
y_test_gzs.plot(label="Test Verileri", color='orange', linewidth=2, marker='o')
# test verilerinin değişimini incelemek için eklendi
y_pred_zs_gzs.plot(label="Tahmin", color='green', linewidth=2, linestyle='--', marker='x')
# tahmin verilerinin değişimini incelemek için eklendi
plt.title('ARIMAX Modeli Temelli Zaman Serisi Analizinin Tahmin Performansı - Günlük')
plt.grid(True, linestyle='--', alpha=0.5) # grafik arka planındaki kesikli çizgiler için eklendi
plt.legend(title='Veri Türleri', fontsize=10, title_fontsize=12, loc='best')
# eğitim-test-tahmin değerlerinin renklerini açıklama kutusunda göstermek için eklendi
plt.tight_layout()
plt.show()

# 6- Saatlik tahmin performansını daha iyi inceleyebilmek için eklendi / Çizgi grafiği
plt.figure(figsize=(13,7))
plt.plot(y_train_saatlik_seri.index, y_train_saatlik_seri.values, label="Eğitim Verileri", color='royalblue', linewidth=2, marker='o')
# modeli eğitmek için kullanılan verilerin değişimini incelemek için eklendi
plt.plot(y_test_saatlik_seri.index, y_test_saatlik_seri.values, label="Test Verileri", color='orange', linewidth=2, marker='o')
# test verilerinin değişimini incelemek için eklendi
plt.plot(y_pred_saatlik_seri.index, y_pred_saatlik_seri.values, label="Tahmin", color='green', linewidth=2, linestyle='--', marker='x')
# tahmin verilerinin değişimini incelemek için eklendi
plt.title('ARIMAX Modeli Temelli Zaman Serisi Analizinin Tahmin Performansı - Saatlik')
plt.xlabel("Saat")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title='Veri Türleri', fontsize=10, title_fontsize=12, loc='best')
# eğitim-test-tahmin değerlerinin renklerini açıklama kutusunda göstermek için eklendi
plt.xticks(hours, [f"{h:02d}:00" for h in hours], rotation=0)
# hours, [f"{h:02d}:00" for h in hours] -> x eksenindeki saat değerlerini .00 şeklinde yazmak için eklendi
plt.tight_layout()
plt.show()

# 7- Gerçek ve tahmin günlük tepki sayılarını inceleyebilmek için eklendi / Çizgi Grafik
# gerçek verilerin indekslerini yeni bir değişkene atamak için eklendi
real_idx = gunluk_duygu_sayisi.index
# tahminlerin indekslerini yeni bir değişkene atamak için eklendi
forecast_idx = duygu_tahmindf.index
# indeksin tüm tarihleri kapsayacak şekilde birleşmesi için eklendi
full_idx = real_idx.union(forecast_idx)
karsi_etiket_full = gunluk_etiket_sayisi.reindex(full_idx)
# index değerini kullanarak gerçek olan etiket değerlerini çekip yeni bir değişkene atamak için eklendi
karsi_tahmin_etiket = etiket_tahmindf.reindex(full_idx)
# index değerini kullanarak tahmin olan etiket değerlerini çekip yeni bir değişkene atamak için eklendi

# tepki niteliklerinin temsil ettiği renkler eklendi
etiket_renkleri = {"bireysel": "#2CA02C",
                  "toplumsal": "#D62728",
                  "belirsiz" : "#8C564B"}

# esik = 3 olarak tanımlanmış olup 3 günlük tahmin için eklendi
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
# bu grafik tepki niteliklerinin gerçek değerlerinin incelemek için eklendi;
karsi_etiket_full.plot(ax=axes[0], linewidth=2, color=[etiket_renkleri[col] for col in gunluk_etiket_sayisi.columns], marker="o")
# [etiket_renkleri[col] for col in gunluk_etiket_sayisi.columns] -> tepki niteliklerine uygun renkelrri döngü halinde çekmek için eklendi
axes[0].set_title("Günlük Tepki Nitelikleri Zaman Serisi (Gerçek Değerler)")
axes[0].set_ylabel('Tweet Sayısı')
axes[0].grid(alpha=0.4)
axes[0].legend(title="Tepki Nitelikleri")
# bu grafik tepki niteliklerinin Arıma modeli tahminlerini incelemek için eklendi;
karsi_tahmin_etiket.plot(ax=axes[1], linestyle="--", linewidth=2, color=[etiket_renkleri[c] for c in karsi_tahmin_etiket.columns], marker="o")
# [etiket_renkleri[col] for col in gunluk_etiket_sayisi.columns] -> tepki niteliklerine uygun renkelrri döngü halinde çekmek için eklendi
axes[1].set_title(f"{esik}-Günlük Tepki Nitelikleri Zaman Serisi (ARIMA Modeli Tahmin Değerleri)")
axes[1].set_ylabel('Tweet Sayısı')
axes[1].grid(alpha=0.4)
axes[1].legend(title="Tepki Nitelikleri")
plt.xlabel("Tarih")
plt.tight_layout()
plt.show()

# 8- Gerçek ve tahmin günlük duygu durumları inceleyebilmek için eklendi / Çizgi Grafik
# gerçek verilerin indekslerini yeni bir değişkene atamak için eklendi
real_idx = gunluk_duygu_sayisi.index
# tahminlerin indekslerini yeni bir değişkene atamak için eklendi
forecast_idx = duygu_tahmindf.index
# indeksin tüm tarihleri kapsayacak şekilde birleşmesi için eklendi
full_idx = real_idx.union(forecast_idx)
# index değerini kullanarak gerçek olan duygu değerlerini çekip yeni bir değişkene atamak için eklendi
karsi_duygu_full = gunluk_duygu_sayisi.reindex(full_idx)
# index değerini kullanarak tahmin olan duygu değerlerini çekip yeni bir değişkene atamak için eklendi
karsi_tahmin_duygu = duygu_tahmindf.reindex(full_idx)

# duygu durumlarının temsil ettiği renkler eklendi
duygud_renkleri = {"olumsuz/negatif": "#696969",
                   "nötr": "#F5F5DC",
                   "olumlu/pozitif": "#FFFF00"}

# esik = 3 olarak tanımlanmış olup 3 günlük tahmin için eklendi
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
# bu grafik duygu durumlarının gerçek değerlerinin incelemek için eklendi;
karsi_duygu_full.plot(ax=axes[0], linewidth=2, color=[duygud_renkleri[col] for col in gunluk_duygu_sayisi.columns], marker="o") # gerçek duygu trendlerini temsil ediyo
# [duygud_renkleri[col] for col in gunluk_duygu_sayisi.columns] -> duygu durumlarına uygun renkelrri döngü halinde çekmek için eklendi
axes[0].set_title("Günlük Duygu Durumları Zaman Serisi (Gerçek Değerleri)")
axes[0].set_ylabel('Tweet Sayısı')
axes[0].grid(alpha=0.4)
axes[0].legend(title="Duygu Durumları")
# bu grafik duygu durumlarının Arıma modeli tahminlerini incelemek için eklendi;
karsi_tahmin_duygu.plot(ax=axes[1], linestyle="--", linewidth=2, color=[duygud_renkleri[c] for c in karsi_tahmin_duygu.columns], marker="o")
# [duygud_renkleri[col] for col in gunluk_duygu_sayisi.columns] -> duygu durumlarına uygun renkelrri döngü halinde çekmek için eklendi
axes[1].set_title(f"{esik}-Günlük Duygu Durumları Zaman Serisi (ARIMA Modeli Tahmin Değerleri)")
axes[1].set_ylabel('Tweet Sayısı')
axes[1].grid(alpha=0.4)
axes[1].legend(title="Duygu Durumları")
plt.xlabel("Tarih")
plt.tight_layout()
plt.show()

# --------------
# SOSYAL MEDYA KAMPANYASI İÇİN GEREKLİ OLAN EK GRAFİKLER

# datetime'a uygun saat değişkeni tekrardan eklendi
# dt.components.hours -> saat değerlerinin int 0–23 aralığında olması için eklendi
x_df_son["paylasim_saati"] = x_df_son["paylasim_saati"].dt.components.hours
# saat değerinin yazılacağı grafik ekseni değeri tekrardan tanımlanması için eklendi
hours = list(range(24))
hour_labels = [f"{h:02d}:00" for h in hours] # .00 şeklinde yazar saati

# 1 - Saatlik tweet hacmini/sayısını göstermek için eklendi / Çizgi grafiği
saatlik_tweet = x_df_son.groupby("paylasim_saati").size().rename("tweet_sayisi")
# paylaşım saatlerine göre tweet sayılarını hesaplayıp yeni bir değişkene atamak için eklendi
plt.figure(figsize=(13, 7))
plt.plot(saatlik_tweet.index, saatlik_tweet.values, marker='o', linewidth=2)
# her bir saat değerine denk gelen değerlerin nokta ile belirtilmesi için eklendi
plt.title("Saatlik Tweet Hacmi/Toplam Sayısı")
plt.xlabel("Saat")
plt.ylabel("Tweet Sayısı")
plt.grid(alpha=0.3)
plt.xticks(hours, hour_labels, rotation=0)
# hours, hour_labels -> x eksenini tanımlanan saat değerine göre yazmak için bu değerler çağrıldı
plt.tight_layout()
plt.show()

# 2- Saatlik duygu durumunun hacmini/sayısını göstermek için eklendi / Sütun grafiği
saatlik_duygu_toplami = (x_df_son.groupby(["paylasim_saati", "duygu_str"], observed=True).size().unstack(fill_value=0))
# paylaşım saatlerine göre duygu durumlarının sayısını gruplandırma yöntemiyle hesaplamak için eklendi
saatlik_duygu_toplami_norm = saatlik_duygu_toplami.div(saatlik_duygu_toplami.sum(axis=1), axis=0)
# paylaşım saatlerine göre duygu durumlarının sayısını gruplandırma yöntemiyle hesaplanmış sayıları normalize etmek için eklendi
saatlik_duygu_toplami_norm.plot(kind='bar', stacked=True, figsize=(13, 7), color=[duygud_renkleri[c] for c in saatlik_duygu_toplami_norm.columns])
# [duygud_renkleri[col] for col in gunluk_duygu_sayisi.columns] -> duygu durumlarına uygun renkelrri döngü halinde çekmek için eklendi
plt.title("Saatlik Duygu Durumlarının Toplam Yüzdesi (%)")
plt.xlabel("Saat")
plt.ylabel("Yüzde")
plt.legend(title="Duygu Durumları", loc='upper right')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 3- Saatlik tepki niteliklerinin hacmini/sayısını göstermek için eklendi / Sütun grafiği
saatlik_etiket_toplami = (x_df_son.groupby(["paylasim_saati", "etiket"], observed=True).size().unstack(fill_value=0))
# paylaşım saatlerine göre tepki niteliklerinin sayısını gruplandırma yöntemiyle hesaplamak için eklendi
saatlik_etiket_toplami_norm = saatlik_etiket_toplami.div(saatlik_etiket_toplami.sum(axis=1), axis=0)
# paylaşım saatlerine göre tepki niteliklerinin sayısını gruplandırma yöntemiyle hesaplanmış sayıları normalize etmek için eklendi
saatlik_etiket_toplami_norm.plot(kind='bar', stacked=True, figsize=(13, 7), color=[etiket_renkleri[c] for c in saatlik_etiket_toplami_norm.columns])
# [etiket_renkleri[col] for col in gunluk_etiket_sayisi.columns] -> tepki niteliklerine uygun renkelrri döngü halinde çekmek için eklendi
plt.title("Saatlik Tepki Niteliklerinin Toplam Yüzdesi (%)")
plt.xlabel("Saat")
plt.ylabel("Yüzde")
plt.legend(title="Tepki Nitelikleri", loc='upper right')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 4- Duygu durumu ile tepki niteliği arasındaki ilişkiyi göstermek için eklendi / Isı haritası (heatmap) grafiği
duygud_tepkin = pd.crosstab(x_df_son["duygu_str"],x_df_son["etiket"], normalize='index')
# duygu durumları ve tepki niteliklerinin değerlerini çapraz tablo yapısıyla eşleyip yeni bir değişkene atamak için eklendi
plt.figure(figsize=(13, 7))
sns.heatmap(duygud_tepkin, annot=True, fmt='.2%', cmap='YlOrRd')
# oluşturulan değişken değerlerini kullanarak ısı haritası oluşturmak için eklendi
plt.title("Duygu Durumu - Tepki Niteliği İlişkisi ")
plt.xlabel("Tepki Nitelikleri")
plt.ylabel("Duygu Durumları")
plt.tight_layout()
plt.show()

# 5- En çok kullanılan hashtag'leri görmek için eklendi / Kelime bulutu (wordcloud) grafiği
x_df_son_temiz = x_df_son.dropna(subset=["kullanilan_hashtag"]) # kullanilan_hashtag değişkenindeki NaN değerleri temizlemek için eklendi
x_df_son_temiz = x_df_son_temiz[x_df_son_temiz["kullanilan_hashtag"].str.strip() != '']
# kullanilan_hashtag değişkenindeki başında/sonunda yalnızca boşluk karakteri bulunan değerleri temizlemek için eklendi
x_df_son_temiz = x_df_son_temiz[x_df_son_temiz["kullanilan_hashtag"].str.strip() != 'none']
# kullanilan_hashtag değişkenindeki none değerlerini temizlemek için eklendi
# bir satırda 1'den fazla hasthag değeri bulunmasından dolayı çoklu hashtag değeri içeren satırlar5ı ayırmak için eklendi
if any(x_df_son_temiz["kullanilan_hashtag"].str.contains(',')):
    hashtags_series = x_df_son_temiz["kullanilan_hashtag"].str.split(',').explode().str.strip()
else:
    hashtags_series = x_df_son_temiz["kullanilan_hashtag"].str.strip()
hashtag_frekans = hashtags_series.value_counts().to_dict()
# hashtag değerlerinin frekanslarını hesaplayıp yeni bir değişkene atamak için eklendi
wordcloud = WordCloud( width=800, height=400, background_color='white', max_words=100, contour_width=1, contour_color='steelblue', colormap='viridis',
    prefer_horizontal=0.9).generate_from_frequencies(hashtag_frekans)
# hashtaglerin frekanslarını kullanarak ve tanımlanan görsel özelliklerine göre kelime bulutu grafiğini tanımlamak için eklendi
plt.figure(figsize=(13, 7))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off') # eksen çizgilerini eklememk için eklendi
plt.title("En Çok Kullanılan Hashtagler", fontsize=16)
plt.tight_layout()
plt.show()

# --------------
# Veri Tabanı Bağlantısının Kapatılması (7. Adım)
cursor.close()
connection.close()