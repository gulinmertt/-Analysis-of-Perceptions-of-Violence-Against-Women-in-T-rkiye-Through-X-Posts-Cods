# X API ÜZERİNDEN VERİ TOPLAMA/ÇEKME (1. İŞ PAKETİ)

# Eklenmesi Gereken Kütüphanelerin Tanımlanması (1. Adım)
import os # X API'ye ulaşmak için bağlanılacak ortam değişkenine (tanımı; uygulamaların çalışırken erişebilecekleri değerler) erişimi için kullanıldı
import time # API çekerken hesaplanana bekleme süresi ve diğer zaman içeren işlemler için kullanıldı
import requests # X API'den veri çekme / çağrı yapmak için HTTP (web) istekleri için kullanıldı
import pandas as pd # Veri bilimi/analizi/ön işleme alanındaki temel kütüphane olarak kullanıldı (ayrıca DataFrame işlemlerinde de kullanıldı)
import mysql.connector # MySQL'e bağlanmak için kullanıldı
from mysql.connector import errorcode # MySQL'de var olan/olabilecek hataları görebilmek/erişebilmek için kullanıldı

# --------------
# X API Kimlik (Temel) Bilgilerini ve Çekilecek Verilerin Özelliklerini Tanımlama (2. Adım)

# Bearer token güvenlik nedeniyle environment variable üzerinden sağlanmaktadır.
# X API'ye bağlanmayı sağlayan, bir nevi API KEY göre gören token değeri tanımlandı ve değer kontrol edildi
bearer_token = os.getenv("BEARER_TOKEN")
if not bearer_token:
    raise Exception("Bearer token bulunamadı. Lütfen 'BEARER_TOKEN' ortam değişkenini ayarlayınız.")

# çekilecek verilerin nelere göre çekileceği / uygun şekilde çekilmesi için tanımlanan hashtag ve anahtar kelimler eklendi
keywords_hashtags = [
    "#Kadınayönelikşiddet",
    "#Kadınaşiddetehayır",
    "#KadınHakları",
    "#KadınCinayetleri",
    "\"Kadına şiddet\"", # anahtar kelime olduğundan tırnak işaretleri karışmaması için "\" ... \"" şeklinde eklendi
    "\"Kadın cinayetleri\"", # anahtar kelime olduğundan tırnak işaretleri karışmaması için "\" ... \"" şeklinde eklendi
    "\"Kadına Yönelik Şiddete Hayır\"" # anahtar kelime olduğundan tırnak işaretleri karışmaması için "\" ... \"" şeklinde eklendi
]
query = "OR".join(keywords_hashtags) # tanımlanan kelime ve hashtaglerden en az 1'i olunca veri çeksin diye OR olarak arama yapıldı

# X API'nin FREE versiyonuna uygun, API'nin belirlediği parametreler
params = {
    "query": query, # belirlenen hashtag ve anahtar kelimelere göre,
    "max_results": "10", # tek seferde max ne kadar önceki verinin çekilkeceği ve
    "tweet.fields": "created_at,lang,entities,text" # hangi özelliklerin çekileceği tanımlandı
}
headers = {"Authorization": f"Bearer {bearer_token}"}
url = "https://api.twitter.com/2/tweets/search/recent" # veri çekilecek yerin bağlantı linki eklendi

# --------------
# X API'den Veri Çekme ve Hata Durumunda Yeniden Veri Çekmeyi Deneme (3. Adım)
# rate limit -> herhangi bir API'ye belirli bir süre içinde yapılabilecek istek sayısını sınırlamayı amaçlayan bir tekniktir
# (bu nedenle X API'den veri çekmek için belirli sayıda istek yapılmasını sağlamak için eklenmesi gerekti)
def make_request_with_retry(url, headers, params, max_retries=3): # en fazla 3 deneme olacak şekilde, tanımlanan özelliklere uygun veri çekimini sağlayan fonksiyon tanımlandı
    for attempt in range(max_retries): # isteklerin max kaç kez tekrar edebileceğini belirleyen değişken (max_retries) ile
        response = requests.get(url, headers=headers, params=params) # http'den get isteği alır (bu sayede istenen yerden bilgi/kaynak istenebilir, bu proje için X API'DEN gönderiler oluyor)
        if response.status_code == 200: # 200 değeri/kodu -> isteğin başarılı olduğunu gösterir
            return response # httpden gelen isteği döndürür ve başarılı çıktı verir
        elif response.status_code == 429: # 429 değeri/kodu -> çok fazla http isteği yapıldığını gösterir
            reset_timestamp = response.headers.get("x-rate-limit-reset") # X API'nin limiti sıfırlayıp ne zaman kabul edeceğini belirlemek için eklendi
            if reset_timestamp:
                try:
                    reset_time = int(reset_timestamp) # istek yapılan zamanı silip
                    current_time = int(time.time()) # anlık zamanı alması için
                    wait_seconds = reset_time - current_time + 1 # kaç saniye beklemesi gerektiği hesaplanır (bu hesaba göre rate limitin kabul zamanı belirlenir mantığı var)
                    if wait_seconds < 1:
                        wait_seconds = 1
                    print(f"Rate limit aşıldı. {wait_seconds} saniye bekleniyor... (Deneme {attempt + 1}/3)") # max 3 haktan kaçıncı deneme hakkında olduğu ve kaç saniye beklendiği çıktı olarak alınır
                    time.sleep(wait_seconds)
                except ValueError:
                    print("Rate limit başlığı okunamadı, 60 saniye bekleniyor...") # x-rate-limit-reset değerinde hata olursa, wait_seconds olarak tanımlanan değer yerine 60 değeri tanımlanır
                    time.sleep(60)
            else:
                print(f"Rate limit aşıldı. 60 saniye bekleniyor... (Deneme {attempt + 1}/3)")
                time.sleep(60)
        else:
            response.raise_for_status() # 429 değeri/kodu dışında alınabilecek başka hata kodları için eklendi
    raise Exception("İstek defalarca başarısız oldu.") # max denemeye rağmen olmazsa fonksiyonu bu çıktı ile sonlandırması için eklendi

try:
    response = make_request_with_retry(url, headers, params) # tanımlanan fonksiyona uygun şekilde veri çekmek için eklendi
    data = response.json() # verileri json formatında çekebildiği için eklendi ve data değişkenine atandı
except requests.exceptions.HTTPError as e: # "requests.exceptions.HTTPError" dan hata alınırsa hata detayını yazdırması ve işlemi duruması için eklendi
    print("Hata Detayı:", e.response.text)
    raise Exception(f"Twitter API isteği başarısız oldu: {e}")

# --------------
# Çekilen Verilerin Doğru Şekilde Saklanması İçin Gereken Tablo Yapısı (DataFrame) Oluşturma (4. adım)
if "data" in data and data["data"]: # json formatında çekilip data değişkenine atanan verilerin var olup olmadığını kontrol eder (kısaca; apı'den veri öekilip çekilmediğini kontrol eder.
    tweets = data["data"]
    df_tweets = pd.DataFrame(tweets) # verileri tablo / dataframe yapısına dönüştürmek için eklendi

    df_tweets = df_tweets[["created_at", "text", "entities"]].rename(columns={
        "created_at": "Tarih",
        "text": "Tweet",
        "entities": "Entities"
    }) # veri çekimi sırasında kullanıpı gerekli olan bilgilerin adları düzenlendi

    df_tweets["Tarih"] = pd.to_datetime(df_tweets["Tarih"], format="%Y-%m-%dT%H:%M:%S.%fZ", errors='coerce')  # gönderilerin paylaşım tarih ve saatleri apı'nin formatına uygun hale dönüştürüldü
    df_tweets = df_tweets.dropna(subset=["Tarih"])  # hatalı veya geçersiz olan tarih değerleri temizlendi
    df_tweets["Tarih"] = df_tweets["Tarih"].dt.strftime("%Y-%m-%d %H:%M:%S")  # geçerli olan tarih değerleri ise mysql'e uygun hale dönüştürüldü

    def process_hashtags(entities): # gönderilerin içinde '#' değerli bir hashtag olup olmadığını kontrol etmek ve varsa ayrıca çekip ilgili sütuna yazdırmak için eklendi
        if not isinstance(entities, dict):
            return None
        hashtags = entities.get("hashtags", [])
        if not hashtags:
            return None
        tags = [f"#{ht.get('tag', '')}" for ht in hashtags if 'tag' in ht] # '#' olan değerleri arar
        return ", ".join(tags) if tags else None
    df_tweets["Hashtagler"] = df_tweets["Entities"].apply(process_hashtags) # bulduğu değerleri sütuna ekler
    df_tweets.drop(columns=["Entities"], inplace=True)

    df_tweets["Kullanıcı"] = "N/A" # KVKK kapsamında kullanıcı verilerinin kullanılmaması ve yanlışlıkla çekilmemesi için bilinmeyen değer (N/A) atandı

    df_tweets = df_tweets[["Tarih", "Kullanıcı", "Tweet", "Hashtagler"]]
else: # kontrol hatalı çıkarsa aşağıdaki print içindeki değeri yazdıır
    raise Exception("Hiç tweet bulunamadı veya veri çekilemedi, işlem sonlandırıldı")

print("Yeni veriler (df_tweets) satır sayısı:", df_tweets.shape[0]) # çekilen verilerin kaç satır / adet olduğunun sayısını yazdırmak için eklendi
# max değerlerle bir uyuşmazlık mı var, çalışırken eksik-hatalı veri çekildi mi görebilmek için eklendi

# --------------
# Mysql'E Bağlanmak için Gerekli Değişkenleri Tanımlama (5. Adım)
db_host = "localhost" # verilerin kaydedileceği mysql server adı tanımlandı
db_user = "root" # verilerin kaydedileceği mysql server kullanıcısının adı tanımlandı
db_password = "..." # verilerin kaydedileceği mysql server şifresi tanımlandı 
# Gizlilik nedeniyle şifre gizlenmiştir.
db_name = "twitter_verileri" # verilerin kaydedileceği veri tabanı adı tanımlandı
table_name = "tweets" # verilerin kaydedileceği tablo adı tanımlandı

# --------------
# Eski Verileri MySQL'den Çekme (6. Adım)
# bu adım eski verilerin üzerine kodu her çalıştırmada alınacak yeni verilerle birleştirmek için eklendi
try: # verilen mysql bilgilerine uygun şekilde mysql server'a bağlanmak için eklendi
    con = mysql.connector.connect(host=db_host, user=db_user, password=db_password, database=db_name)

    query_select = f"SELECT Tarih, Kullanıcı, Tweet, Hashtagler FROM {table_name};" # uygun sorgu yapmak için eklendi / bir nevi mysql'de bulunan sütunları seçmek için eklendi
    old_data = pd.read_sql_query(query_select, con) # her çalıştırmada eklenmiş 'önceki verilere ulaşmak için' eklendi pandas üzerinden
    con.close()
    print("Eski veriler MySQL'den yüklendi. Kayıt sayısı:", old_data.shape[0]) # eski verilerin sayısını gösteriri ve her seferinde yenilemek için [0] olarak tanımlandı

    if not old_data.empty: # çekilen verilerin tarihlerinde hata varsa formatını düzeltmek için eklendi
        old_data["Tarih"] = pd.to_datetime(old_data["Tarih"]).dt.strftime("%Y-%m-%d %H:%M:%S")
except Exception as ex: # uygun şekilde bağlanmazsa hata verir ve eski verileri çekemez
    print("Eski veriler alınamadı. Hata:", ex)
    old_data = pd.DataFrame()

# --------------
# Yeni ve Eski Verileri Birleştirme (Yinelenen Kayıtları Temizleme) (7. Adım)
# buranın kısaca amacı yeni verilerin içinde eski verilerden olanlar varsa temizlemek ve o şekilde birleştirmek için eklendi
if not old_data.empty: # eski verilerin çekildiği kümenin içinde veri olup olmadığını kontrol etmek için eklendi ve eğer boşta tekrar düzenler
    new_records = df_tweets[~df_tweets.apply(lambda x: (x["Tweet"] == old_data["Tweet"]) & (x["Tarih"] == old_data["Tarih"]), axis=1).any(axis=1)] # yeni verilerden tekrar eden verileri temizlemek için kullanıldı
    combined_data = pd.concat([old_data, new_records], ignore_index=True) # eski ve yeni verileri birleştirmek için kullanıldı
else: # eski veri yoksa direkt yeni verileri eklemek için eklendi (ilk defa çalıştıktan sonra daha çok kullanılıyor mantıken)
    combined_data = df_tweets.copy()

print("Toplam kayıt sayısı (eski + yeni):", combined_data.shape[0]) # birleştirilen toplam verilerin sayısını göstermek için eklendi

# --------------
# Birleştirilmiş Verileri CSV Dosyasına Kaydetme (8. Adım)
# mysql'e veri aktarırıken hata almamak için ayrıca csv olarak verileri de yedeklemek için eklendi
backup_file = ".venv/share/tweets_backup.csv"  # yedek olarak açılıp verilerin aktarılacağı csv dosyası tanımlandı
if os.path.exists(backup_file): # önceden açılmış dosya ise onu okuması için eklendi (ilk defa çalıştıktan sonra daha çok kullanılıyor mantıken)
    try:
        existing_csv = pd.read_csv(backup_file, encoding="utf-8") # bulunan csv dosyasını utf-8 şeklinde okumak için eklendi
        combined_data = pd.concat([existing_csv, combined_data], ignore_index=True) #  yeni ve eski verilerin birleştirilmesi için eklendi
        combined_data.drop_duplicates(subset=["Tweet", "Tarih"], inplace=True) # çekilen veriler içinde tekrar edenleri temzilemek için eklendi
    except Exception as e: # csv dosyasında hata varsa çalışan kısım
        print("Mevcut CSV okunurken hata:", e)

combined_data.to_csv(backup_file, index=False, encoding="utf-8") # birleştirilmiş verileri csv dosyasına aktarmak için eklendi
print("Veriler CSV dosyasına kaydedildi:", backup_file) # csv içine kaydedilen verilerin sayısını çıktıda göstermek için eklendi

# --------------
# Yeni Verileri MySQL'e Ekleme (9. Adım)
cursor = None # cursor: sql sorgusundan dönen veriseti üzerinde döngüyle dönerek işlem gerçekleştirmek amacıyla kullanılır
con = None # veri tabanı bağlantısı işleminde kullanılan değişken yapısıdır
try: # verilen mysql bilgilerine uygun şekilde mysql server'a bağlanmak için eklendi
    con = mysql.connector.connect(host=db_host, user=db_user, password=db_password, database=db_name)
    cursor = con.cursor()

    try: # tarih ve tweet 'benzersiz' olarak ele alıp verileri mysql'e aktarmak için eklendi (tweetlerin tekrar etmemesi için 2 farklı benzersiz değer belirtildi)
        create_index_query = f"ALTER TABLE {table_name} ADD UNIQUE INDEX unique_tweet (Tarih, Tweet(255));"
        cursor.execute(create_index_query)
        print("Unique index oluşturuldu.")
    except mysql.connector.Error as err: # benzersiz değer / değişkende hata varsa mesajını gösterir çıktı olarak
        if err.errno == errorcode.ER_DUP_KEYNAME or "Duplicate" in str(err):
            print("Unique index zaten mevcut.")
        else:
            print("Unique index eklenirken hata oluştu:", err)

    # kod her çalıştığında çekilen verilerin, mysql'e aktarımını sağlamak için eklendi
    # insert into -> sql'de veri eklemek için kullanılır
    insert_query = f"""
    INSERT IGNORE INTO {table_name} (Tarih, Kullanıcı, Tweet, Hashtagler) 
    VALUES (%s, %s, %s, %s);
    """
    records = df_tweets[["Tarih", "Kullanıcı", "Tweet", "Hashtagler"]].values.tolist() # oluşturulan dataframe'den sql'e aktarmak için eklendi
    cursor.executemany(insert_query, records)
    con.commit() # mysql'de yapılan değişiklikleri kaydetmek için eklendi
    print("Yeni veriler başarıyla MySQL'e eklendi. Eklenen kayıt sayısı:", cursor.rowcount) # en sonunda kaç veri eklendiğini kontrol etmek için çıktıya yazdırmak için eklendi
except mysql.connector.Error as err: # mysql'de bağlantı hatası olup olmadığını kontrol etmek ve çıktıda vermek için eklendi
    if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
        print("MySQL bağlantı hatası: Erişim reddedildi. Lütfen kullanıcı adınızı ve şifrenizi kontrol edin.")
    else:
        print(f"MySQL hatası: {err}")
finally: # mysql'e yapılan bağlantıyı kapatmak için eklendi
    if cursor is not None:
        try:
            cursor.close()
        except Exception as e:
            print("Cursor kapatılırken hata:", e)
    if con is not None and con.is_connected():
        try:
            con.close()
        except Exception as e:
            print("Bağlantı kapatılırken hata:", e)

# --------------
# Yapılan Adımların ve Yeni Gelen Verilerin Kaç Tane Olduğunu İnceleyebilmek için Eklenen Çıktılar (10. Adım)
print("API Yanıtı:", data) # x api üzerinden veriliern başarılı şekilde çekildiğini kontrol etmek için ham yanıtları göstermek için eklendi
print("Yeni veriler (df_tweets) satır sayısı:", df_tweets.shape[0]) # yeni çekilen verilerin kaç satır olduğunu yazdırmak için eklendi
print("Eski veriler (old_data) satır sayısı:", old_data.shape[0]) # var olan (yani bir önceki veri çekim işlemindeki toplam) çekilen verilerin kaç satır olduğunu yazdırmak için eklendi
