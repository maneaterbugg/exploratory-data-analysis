import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# CSV dosyasını okuma ve sütun başlıklarını tanımlama
file = "C:/Users/Emre/Desktop/programming/Data Science/Exploratory Data Analysis/usedcars.csv"
headers = ["symboling", "normalized-losses", "make", "fuel-type", "aspiration", "num-of-doors", "body-style",
           "drive-wheels", "engine-location", "wheel-base", "length", "width", "height", "curb-weight", "engine-type",
           "num-of-cylinders", "engine-size", "fuel-system", "bore", "stroke", "compression-ratio", "horsepower",
           "peak-rpm", "city-mpg", "highway-mpg", "price"]

# CSV dosyasını pandas DataFrame'e yükleme
df = pd.read_csv(file, names=headers, header=None)

# "?" değerlerini NaN (eksik veri) ile değiştirme
df = df.replace("?", np.nan)

# Veri setinin ilk 5 satırını görüntüleme
print(df.head())

# Eksik veri tespiti için isnull() fonksiyonu kullanma
missing_values = df.isnull()

# Eksik değerlerin olup olmadığını görmek için ilk 5 satırı yazdırma
print(missing_values.head())

# Tüm sütunlardaki eksik (True) ve eksik olmayan (False) veri sayısını yazdırma
for column in missing_values.columns.values.tolist():
    print(column)
    print(missing_values[column].value_counts())

# Fiyat sütununda eksik veri olan satırları silme
df.dropna(subset=["price"], axis=0, inplace=True)

# peak-rpm için eksik değerleri ortalama ile doldurma
avg_peak_rpm = round(df["peak-rpm"].astype(float).mean(axis=0))
print(avg_peak_rpm)
df["peak-rpm"] = df["peak-rpm"].replace(np.nan, avg_peak_rpm)

# horsepower (beygir gücü) için eksik değerleri ortalama ile doldurma
avg_horsepower = round(df["horsepower"].astype(float).mean(axis=0))
print(avg_horsepower)
df["horsepower"] = df["horsepower"].replace(np.nan, avg_horsepower)

# stroke için eksik değerleri ortalama ile doldurma
avg_stroke = round(df["stroke"].astype(float).mean(axis=0))
print(avg_stroke)
df["stroke"] = df["stroke"].replace(np.nan, avg_stroke)

# bore (silindir çapı) için eksik değerleri ortalama ile doldurma
avg_bore = round(df["bore"].astype(float).mean(axis=0))
print(avg_bore)
df["bore"] = df["bore"].replace(np.nan, avg_bore)

# num-of-doors sütununda en sık görülen kapı sayısını bulma
print(df['num-of-doors'].value_counts())
print(df['num-of-doors'].value_counts().idxmax())  # En sık görülen değeri bulup yazdırma

# normalized-losses sütunundaki eksik değerleri ortalama ile doldurma
avg_normalized_losses = round(df["normalized-losses"].astype(float).mean(axis=0))
print(avg_stroke)
df["normalized-losses"] = df["normalized-losses"].replace(np.nan, avg_normalized_losses)

# bore, stroke, compression-ratio ve horsepower sütunları arasındaki korelasyonu hesaplama
print(df[['bore', 'stroke', 'compression-ratio', 'horsepower']].corr())

# engine-size ve price sütunlarını float tipine dönüştürme
df["engine-size"] = df["engine-size"].astype(float)
df["price"] = df["price"].astype(float)

# engine-size ve price sütunları arasındaki korelasyonu hesaplama
print(df[["engine-size", "price"]].corr())

# engine-size ile price arasındaki ilişkiyi görselleştirmek için regplot çizme
sns.regplot(x="engine-size", y="price", data=df)
plt.ylim(0,)
plt.show()

# peak-rpm ile price arasındaki ilişkiyi görselleştirmek için regplot çizme
df["peak-rpm"] = df["peak-rpm"].astype(float)
sns.regplot(x="peak-rpm", y="price", data=df)
plt.ylim(0,)
plt.show()

# drive-wheels ile price arasındaki ilişkiyi görselleştirmek için boxplot çizme
sns.boxplot(x="drive-wheels", y="price", data=df)
plt.ylim(0,)
plt.show()

# 'drive-wheels' sütunundaki benzersiz (unique) değerleri yazdırıyoruz
print(df['drive-wheels'].unique())

# 'drive-wheels', 'body-style', ve 'price' sütunlarını seçiyoruz
df_group_one = df[['drive-wheels','body-style','price']]

# 'drive-wheels' değerlerine göre price değerlerinin ortalamasını hesaplıyoruz
df_grouped = df_group_one.groupby(['drive-wheels'], as_index=False).agg({'price': 'mean'})
print(df_grouped.head())

# Aynı şekilde 'drive-wheels' ve 'body-style' değerlerine göre price sütununda ortalamayı hesaplıyoruz
df_gptest = df[['drive-wheels','body-style','price']]
grouped_test1 = df_gptest.groupby(['drive-wheels', 'body-style'], as_index=False).mean()
print(grouped_test1.head())

# Pivot tablosu oluşturuyoruz: 'drive-wheels' index olarak, 'body-style' sütun olarak kullanılıyor
grouped_pivot = grouped_test1.pivot(index='drive-wheels', columns='body-style')

# NaN olan hücreleri 0 ile dolduruyoruz
grouped_pivot = grouped_pivot.fillna(0)
print(grouped_pivot.head())

# Bir heatmap oluşturmak için figür ve eksen oluşturuyoruz
fig, ax = plt.subplots()

# Pivot tablosunu bir renk haritası (heatmap) ile görselleştiriyoruz
im = ax.pcolor(grouped_pivot, cmap='RdBu')

# Etiket adlarını ayarlıyoruz
row_labels = grouped_pivot.columns.levels[1]  # Body-style sütunlarının isimleri
col_labels = grouped_pivot.index              # Drive-wheels satırlarının isimleri

# Etiketleri eksenlere ortalıyoruz
ax.set_xticks(np.arange(grouped_pivot.shape[1]) + 0.5, minor=False)
ax.set_yticks(np.arange(grouped_pivot.shape[0]) + 0.5, minor=False)

# X ve Y eksenlerine etiketleri ekliyoruz
ax.set_xticklabels(row_labels, minor=False)
ax.set_yticklabels(col_labels, minor=False)

# Etiketler çok uzun olursa 90 derece döndürüyoruz
plt.xticks(rotation=90)

# Renk haritası için bir renk çubuğu ekliyoruz
fig.colorbar(im)

# Grafik gösteriliyor
plt.show()

# Pearson korelasyon katsayısını hesaplıyoruz (length ve price arasındaki ilişki)
pearson_coef, p_value = stats.pearsonr(df['length'], df['price'])
print("The Pearson Correlation Coefficient is", pearson_coef, " with a P-value of P = ", p_value)
