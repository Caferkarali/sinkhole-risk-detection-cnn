import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, precision_score, recall_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.cluster import KMeans
from tensorflow.keras.callbacks import EarlyStopping

# Veri Yolu (Örnek Veri Seti)
data_path = "images"

# Özellik Çıkarımı için Önceden Eğitilmiş Model
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))

# Veri ve Etiketleri Saklamak için Boş Listeler
X_features = []
file_names = []

# Veri çoğaltma
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Görüntülerin Özelliklerini Çıkar
for image_name in os.listdir(data_path):
    image_path = os.path.join(data_path, image_name)
    if image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
        try:
            img = load_img(image_path, target_size=(224, 224))
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            for _ in range(5):  # Her görüntüden 5 adet artırılmış veri üret
                augmented = datagen.flow(img_array, batch_size=1)
                augmented_img = next(augmented)[0]

                features = base_model.predict(augmented_img[np.newaxis, ...]).flatten()
                X_features.append(features)
                file_names.append(image_name)
        except Exception as e:
            print(f"Error processing {image_name}: {e}")

X_features = np.array(X_features)

# KMeans ile Pseudo-Labeling
kmeans = KMeans(n_clusters=2, random_state=42)
pseudo_labels = kmeans.fit_predict(X_features)

# Obruk ve Obruk Değil Sayıları
obruk_count = np.sum(pseudo_labels == 1)
non_obruk_count = np.sum(pseudo_labels == 0)

print(f"Obruk olarak işaretlenen görüntü sayısı: {obruk_count}")
print(f"Obruk değil olarak işaretlenen görüntü sayısı: {non_obruk_count}")

# Veriyi Eğitim ve Test Olarak Ayır
X_train, X_test, y_train, y_test = train_test_split(X_features, pseudo_labels, test_size=0.2, random_state=42)

# CNN Modeli Tanımlama
def create_cnn_model(input_dim):
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_dim,)),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')  # İkili sınıflandırma
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# CNN Modeli Eğitimi
cnn_model = create_cnn_model(X_train.shape[1])
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
cnn_model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, callbacks=[early_stop], verbose=0)

# CNN Tahmin ve Skorlar
y_pred_prob_cnn = cnn_model.predict(X_test)
y_pred_cnn = (y_pred_prob_cnn > 0.5).astype(int)
f1_cnn = f1_score(y_test, y_pred_cnn)
roc_auc_cnn = roc_auc_score(y_test, y_pred_prob_cnn)
accuracy_cnn = accuracy_score(y_test, y_pred_cnn)
precision_cnn = precision_score(y_test, y_pred_cnn)
recall_cnn = recall_score(y_test, y_pred_cnn)

print("CNN Sonuçları:")
print(f"F1 Skoru: {f1_cnn:.4f}, ROC-AUC: {roc_auc_cnn:.4f}, Doğruluk: {accuracy_cnn:.4f}")
print(f"Kesinlik (Precision): {precision_cnn:.4f}, Duyarlılık (Recall): {recall_cnn:.4f}")

# Karışıklık Matrisi
cm = confusion_matrix(y_test, y_pred_cnn)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Düşük Risk", "Yüksek Risk"], yticklabels=["Düşük Risk", "Yüksek Risk"])
plt.title("Karışıklık Matrisi")
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.show()

# ROC Eğrisi
fpr, tpr, _ = roc_curve(y_test, y_pred_prob_cnn)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], 'r--')
plt.title("ROC Eğrisi")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Risk Dağılımı
risk_scores = y_pred_prob_cnn.flatten()
plt.figure(figsize=(10, 6))
plt.hist(risk_scores, bins=20, color='purple', alpha=0.7)
plt.axvline(0.5, color='red', linestyle='--', label='Risk Eşiği (0.5)')
plt.title("Risk Skoru Dağılımı")
plt.xlabel("Risk Skoru")
plt.ylabel("Frekans")
plt.legend()
plt.show()

# Sınıflandırma Raporu
print("Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred_cnn, target_names=["Düşük Risk", "Yüksek Risk"]))

# Performans Karşılaştırması
methods = ["CNN"]
accuracies = [accuracy_cnn]
plt.figure(figsize=(10, 6))
plt.bar(methods, accuracies, color='skyblue', label='Doğruluk')
plt.title("Modellerin Performans Karşılaştırması")
plt.ylabel("Skor")
plt.legend()
plt.show()

# Raporu Dosyaya Yazma
report_path = "detailed_results_report.txt"
report = f"""
### Sonuç Raporu

#### Modellerin Performansı
- CNN:
  - F1 Skoru: {f1_cnn:.4f}
  - ROC-AUC: {roc_auc_cnn:.4f}
  - Doğruluk: {accuracy_cnn:.4f}
  - Kesinlik (Precision): {precision_cnn:.4f}
  - Duyarlılık (Recall): {recall_cnn:.4f}

#### Karışıklık Matrisi
{cm}

#### ROC AUC Skoru
{roc_auc:.4f}
"""
with open(report_path, "w") as file:
    file.write(report)
