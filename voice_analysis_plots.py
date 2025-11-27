#!/usr/bin/env python3
"""
Voice Analysis Plot Generation Script
Generates all necessary plots for Parkinson's voice analysis poster
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Set style
plt.style.use('seaborn-v0_8')

def main():
    print("📊 Voice Analysis Plot Generation")
    print("=" * 50)
    
    # Load and prepare data
    print("🔄 Loading voice dataset...")
    dataset_path = "C:/Users/Tejas detroja/OneDrive/Desktop/minor project/voice_data/parkinsons.data"
    df = pd.read_csv(dataset_path)
    
    print(f"✅ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Prepare features and target
    X = df.drop(['name','status'], axis=1)
    y = df['status']
    
    print(f"🎯 Target distribution: {y.value_counts().to_dict()}")
    
    # Train model
    print("🤖 Training Random Forest model...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print(f"✅ Model trained successfully!")
    print(f"📊 Training samples: {X_train.shape[0]}")
    print(f"📊 Test samples: {X_test.shape[0]}")
    
    # Generate predictions
    predictions = model.predict(X_test)
    
    # 1. Feature Importance Plot
    print("📈 Creating Feature Importance Plot...")
    
    plt.figure(figsize=(12, 8))
    feature_importance = model.feature_importances_
    feature_names = df.drop(['name','status'], axis=1).columns
    sorted_idx = np.argsort(feature_importance)[::-1][:15]
    
    bars = plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx], 
                    color='steelblue', alpha=0.8, edgecolor='black')
    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
    plt.xlabel('Feature Importance', fontsize=12, fontweight='bold')
    plt.title('Top 15 Most Important Voice Features\n(Random Forest)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                 f'{width:.3f}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('voice_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Feature Importance plot saved as 'voice_feature_importance.png'")
    
    # 2. Dataset Distribution Pie Chart
    print("🥧 Creating Dataset Distribution Pie Chart...")
    
    plt.figure(figsize=(8, 6))
    status_counts = df['status'].value_counts()
    labels = ['Healthy', 'Parkinson\'s']
    colors = ['#2E8B57', '#DC143C']
    explode = (0.05, 0.05)
    
    wedges, texts, autotexts = plt.pie(status_counts.values, labels=labels, colors=colors, 
                                       autopct='%1.1f%%', startangle=90, explode=explode, shadow=True)
    plt.title('Voice Dataset Distribution\n(Total: 195 samples)', fontsize=14, fontweight='bold')
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(12)
    
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('voice_dataset_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Dataset Distribution plot saved as 'voice_dataset_distribution.png'")
    
    # 3. Correlation Matrix Heatmap
    print("🔥 Creating Correlation Matrix Heatmap...")
    
    plt.figure(figsize=(12, 10))
    key_features = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 
                    'MDVP:Jitter(%)', 'MDVP:Shimmer', 'HNR', 'RPDE', 'DFA']
    correlation_matrix = df[key_features].corr()
    
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0, 
                square=True, fmt='.2f', cbar_kws={'label': 'Correlation Coefficient'})
    plt.title('Voice Features Correlation Matrix\n(Key Acoustic Parameters)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('voice_correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Correlation Matrix plot saved as 'voice_correlation_matrix.png'")
    
    # 4. Confusion Matrix
    print("📊 Creating Confusion Matrix...")
    
    cm = confusion_matrix(y_test, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Healthy', 'Parkinson\'s'], 
                yticklabels=['Healthy', 'Parkinson\'s'],
                cbar_kws={'label': 'Count'})
    plt.title('Voice Analysis Classification\nConfusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('voice_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Confusion Matrix plot saved as 'voice_confusion_matrix.png'")
    
    # 5. Feature Distribution Box Plot
    print("📦 Creating Feature Distribution Box Plot...")
    
    plt.figure(figsize=(15, 8))
    key_features = ['MDVP:Fo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Shimmer', 'HNR']
    df_melted = df.melt(id_vars=['status'], value_vars=key_features, 
                        var_name='Feature', value_name='Value')
    
    sns.boxplot(data=df_melted, x='Feature', y='Value', hue='status')
    plt.title('Distribution of Key Voice Features by Status', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.legend(title='Status', labels=['Healthy', 'Parkinson\'s'])
    plt.tight_layout()
    plt.savefig('voice_feature_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Feature Distribution plot saved as 'voice_feature_distribution.png'")
    
    # 6. Model Performance Summary
    print("📈 Creating Model Performance Summary...")
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    
    # Create performance bar chart
    plt.figure(figsize=(10, 6))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    scores = [accuracy, precision, recall, f1]
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0']
    
    bars = plt.bar(metrics, scores, color=colors, alpha=0.8, edgecolor='black')
    plt.ylabel('Score', fontsize=12, fontweight='bold')
    plt.title('Voice Analysis Model Performance Metrics', fontsize=14, fontweight='bold')
    plt.ylim(0, 1)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('voice_performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Performance Metrics plot saved as 'voice_performance_metrics.png'")
    print(f"📊 Final Performance: Accuracy={accuracy:.3f}, Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
    
    # Summary
    print("\n🎉 All Voice Analysis Plots Generated Successfully!")
    print("=" * 50)
    print("📁 Generated Files:")
    print("   1. voice_feature_importance.png")
    print("   2. voice_dataset_distribution.png")
    print("   3. voice_correlation_matrix.png")
    print("   4. voice_confusion_matrix.png")
    print("   5. voice_feature_distribution.png")
    print("   6. voice_performance_metrics.png")
    print("\n✨ All plots are saved with 300 DPI for poster quality!")
    print("🎯 Ready to use in your poster presentation!")

if __name__ == "__main__":
    main()
