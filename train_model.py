import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import numpy as np

print("="*70)
print("🚀 FAKE NEWS DETECTOR - MODEL TRAINING")
print("="*70)

# COMPREHENSIVE DATASET - 60 samples for better accuracy
data = {
    "text": [
        # ============= REAL NEWS (30 samples) =============
        "The Prime Minister announced new economic reforms during the parliament session today focusing on infrastructure development",
        "Stock markets closed higher as investors responded positively to quarterly earnings reports from major technology companies",
        "Scientists at ISRO successfully launched a new satellite into orbit for weather monitoring and communication purposes",
        "The Reserve Bank of India maintained interest rates at current levels citing inflation concerns and economic stability",
        "Education ministry introduces new curriculum for schools nationwide with emphasis on digital literacy and skill development",
        "Supreme Court delivers verdict on landmark privacy case involving data protection and individual rights",
        "Government allocates substantial budget for infrastructure development projects across rural and urban areas",
        "World Health Organization releases new guidelines for vaccine distribution and healthcare protocol globally",
        "Technology companies report strong growth in quarterly revenue driven by cloud computing and artificial intelligence services",
        "Central bank announces comprehensive measures to control inflation rates while supporting economic growth",
        "Parliament passes bill to strengthen data protection laws and enhance cybersecurity measures nationwide",
        "Research team at premier institution discovers innovative treatment approach for diabetes management",
        "International summit addresses climate change mitigation strategies and sustainable development goals",
        "Manufacturing sector shows promising signs of recovery this quarter with increased production and employment",
        "Election commission announces dates for upcoming state elections following constitutional protocols",
        "Finance minister presents annual budget focusing on healthcare, education and agricultural sector development",
        "Transportation department inaugurates new metro line connecting major residential and commercial areas",
        "Environmental agency reports improvement in air quality index following pollution control measures",
        "Agricultural ministry launches scheme to support farmers with better irrigation facilities and crop insurance",
        "Defense forces conduct joint military exercise with allied nations to enhance strategic cooperation",
        "Judiciary announces digitization of court records to improve efficiency and transparency in legal system",
        "Space agency collaborates with international partners for deep space exploration mission",
        "Tourism sector records steady growth with increased domestic and international visitor arrivals",
        "Banking sector implements new security protocols to protect customer accounts from cyber threats",
        "Healthcare department expands vaccination coverage across remote and underserved regions",
        "Trade ministry negotiates bilateral agreement to boost export opportunities for domestic industries",
        "Labour department introduces policy reforms for worker welfare and employment generation",
        "Energy sector invests in renewable sources to reduce carbon footprint and ensure sustainability",
        "Sports authority announces hosting of international championship with upgraded infrastructure facilities",
        "Cultural ministry preserves historical monuments through conservation and restoration projects",
        
        # ============= FAKE NEWS (30 samples) =============
        "BREAKING URGENT: PM secretly meeting with aliens in underground bunker SHOCKING TRUTH REVEALED share before deleted",
        "Doctor finds MIRACLE CURE for all diseases with this one simple trick government HIDING from you EXPOSED",
        "SHOCKING EXPOSED: Celebrity caught doing unbelievable thing you absolutely won't believe what happened next VIRAL",
        "URGENT ALERT: Government planning to BAN all mobile phones from tomorrow SHARE NOW before too late",
        "BREAKING SHOCKING: Pyramids were actually built by time travelers PROOF FOUND scientists don't want you knowing",
        "MUST READ: President announces FREE money for everyone starting next week no conditions SHARE IMMEDIATELY",
        "MIRACLE DISCOVERY: Drinking this common beverage will make you live 200 years doctors HATE this trick",
        "EXPOSED TRUTH: All banks shutting down next month withdraw your entire money NOW or lose everything",
        "ALERT WARNING: Microchips being secretly implanted in vaccines to control population TRUTH REVEALED finally",
        "BREAKING MIRACLE: Ancient plant cures all cancers in just 24 hours doctors DON'T want you to know this",
        "SHOCKING PROOF: Moon landing was completely FAKE new evidence emerges WATCH VIDEO before removed",
        "URGENT BREAKING: Government planning to confiscate all gold jewelry from citizens SHARE ALERT",
        "EXPOSED TRUTH: Technology companies reading your private thoughts through phones PROOF REVEALED shocking",
        "MUST SHARE: Ancient manuscript predicts exact date of world ending very soon BREAKING NEWS",
        "MIRACLE CURE: Drinking warm water cures absolutely all diseases medical breakthrough HIDDEN by industry",
        "SHOCKING DISCOVERY: 5G towers spreading deadly virus TRUTH government hiding URGENT SHARE NOW",
        "BREAKING EXPOSED: Banks stealing money from accounts at midnight CHECK YOURS immediately ALERT",
        "URGENT WARNING: Eating this common food causes instant death SHARE to save lives government silent",
        "SHOCKING TRUTH: Weather being controlled by secret organization PROOF EXPOSED finally revealed",
        "MUST READ BREAKING: Celebrities are actually robots EVIDENCE leaked SHOCKING discovery VIRAL",
        "EXPOSED ALERT: Tap water contains mind control chemicals TRUTH hidden URGENT filter immediately",
        "BREAKING MIRACLE: Staring at sun for 10 minutes cures blindness DOCTORS hiding this truth",
        "SHOCKING URGENT: WiFi signals causing brain damage PROOF scientists don't want shared ALERT",
        "MUST SHARE NOW: Government replacing currency notes with fake ones CHECK YOURS immediately",
        "BREAKING EXPOSED: All elections are rigged by computers TRUTH finally revealed SHOCKING evidence",
        "URGENT MIRACLE: Clapping hands 100 times daily prevents all diseases HIDDEN health secret SHARE",
        "SHOCKING ALERT: Satellites are fake space doesn't exist PROOF government lying TRUTH revealed",
        "BREAKING EXPOSED: Drinking cold water immediately causes cancer DOCTORS hiding URGENT warning SHARE",
        "MUST READ URGENT: Breathing oxygen slowly killing you SHOCKING truth medical industry hiding EXPOSED",
        "ALERT BREAKING: Earth is actually flat PROOF NASA lying all along TRUTH revealed finally SHOCKING"
    ],
    "label": [
        # 30 Real News (label = 1)
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        # 30 Fake News (label = 0)
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ]
}

df = pd.DataFrame(data)

print(f"\n📊 Dataset Statistics:")
print(f"   Total samples: {len(df)}")
print(f"   ✅ Real news: {sum(df['label'] == 1)}")
print(f"   ❌ Fake news: {sum(df['label'] == 0)}")
print(f"   Balance ratio: {sum(df['label'] == 1) / len(df) * 100:.1f}% real")

# Split data with stratification to maintain class balance
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], 
    df["label"], 
    test_size=0.25,        # 75% train, 25% test
    random_state=42,
    stratify=df["label"]   # Keep same ratio in train/test
)

print(f"\n📈 Data Split:")
print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples: {len(X_test)}")

# Advanced TF-IDF Vectorization
print(f"\n🔧 Building TF-IDF Vectorizer...")
vectorizer = TfidfVectorizer(
    max_features=2000,         # Use top 2000 most important words
    ngram_range=(1, 3),        # Use 1-word, 2-word, and 3-word combinations
    min_df=2,                  # Word must appear at least 2 times
    max_df=0.8,                # Ignore words appearing in >80% of documents
    stop_words='english',      # Remove common words like 'the', 'is', 'at'
    sublinear_tf=True,         # Use logarithmic term frequency scaling
    strip_accents='unicode'    # Remove accents from characters
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"   ✅ Vocabulary size: {len(vectorizer.vocabulary_)}")
print(f"   ✅ Feature matrix shape: {X_train_vec.shape}")

# Train Logistic Regression Model
print(f"\n🤖 Training Logistic Regression Model...")
model = LogisticRegression(
    max_iter=1000,          # More iterations for convergence
    C=1.0,                  # Regularization strength
    solver='liblinear',     # Good for small datasets
    random_state=42,
    class_weight='balanced' # Handle any slight imbalance
)

model.fit(X_train_vec, y_train)
print(f"   ✅ Model training completed!")

# Evaluate on test set
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*70}")
print(f"📊 MODEL PERFORMANCE")
print(f"{'='*70}")
print(f"🎯 Overall Accuracy: {accuracy*100:.2f}%")

print(f"\n📋 Detailed Classification Report:")
print(classification_report(
    y_test, 
    y_pred, 
    target_names=['Fake News', 'Real News'],
    digits=3
))

print(f"🔢 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"   [[True Fake: {cm[0][0]}  | False Real: {cm[0][1]}]]")
print(f"   [[False Fake: {cm[1][0]} | True Real: {cm[1][1]}]]")

# Get feature importance (most indicative words)
feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]

# Top words indicating FAKE news (negative coefficients)
fake_indices = np.argsort(coefficients)[:15]
print(f"\n🚨 Top 15 words indicating FAKE news:")
for idx in fake_indices:
    print(f"   • {feature_names[idx]}: {coefficients[idx]:.3f}")

# Top words indicating REAL news (positive coefficients)
real_indices = np.argsort(coefficients)[-15:][::-1]
print(f"\n✅ Top 15 words indicating REAL news:")
for idx in real_indices:
    print(f"   • {feature_names[idx]}: {coefficients[idx]:.3f}")

# Save models
print(f"\n💾 Saving models...")
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print(f"   ✅ model.pkl saved")
print(f"   ✅ vectorizer.pkl saved")

# Test with sample predictions
print(f"\n{'='*70}")
print(f"🧪 TESTING WITH SAMPLE INPUTS")
print(f"{'='*70}")

test_samples = [
    "Government announces policy reforms for economic development",
    "SHOCKING doctors HIDING miracle cure SHARE NOW urgent"
]

for i, sample in enumerate(test_samples, 1):
    sample_vec = vectorizer.transform([sample])
    prediction = model.predict(sample_vec)[0]
    probability = model.predict_proba(sample_vec)[0]
    
    label = "Real News" if prediction == 1 else "Fake News"
    confidence = probability[prediction] * 100
    
    print(f"\nTest {i}: \"{sample[:60]}...\"")
    print(f"   Prediction: {label}")
    print(f"   Confidence: {confidence:.1f}%")

print(f"\n{'='*70}")
print(f"✅ MODEL TRAINING COMPLETE!")
print(f"{'='*70}")
print(f"Ready to use in app.py 🚀\n")