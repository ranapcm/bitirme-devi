import json
import sys
from pathlib import Path

# Windows console encoding fix
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Try to import matplotlib and seaborn for plotting
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT_LIBS = True
except ImportError:
    HAS_PLOT_LIBS = False

def main():
    fear_json = Path("fear_analysis_results.json")
    happy_json = Path("happy_analysis_results.json")
    
    if not fear_json.exists() or not happy_json.exists():
        print("HATA: Analiz sonuçları JSON dosyaları bulunamadı!")
        print("Lütfen önce batch_analyze_fear.py ve batch_analyze_happy.py scriptlerini çalıştırın.")
        return

    # Load Fear data
    with open(fear_json, "r", encoding="utf-8") as f:
        fear_data = json.load(f)
    
    # Load Happy data
    with open(happy_json, "r", encoding="utf-8") as f:
        happy_data = json.load(f)

    # Count predictions
    fear_counts = {"Fear": 0, "Angry": 0, "Sad": 0, "Happy": 0}
    for item in fear_data:
        pred = item.get("prediction")
        if pred in fear_counts:
            fear_counts[pred] += 1
            
    happy_counts = {"Happy": 0, "Sad": 0, "Angry": 0, "Fear": 0}
    for item in happy_data:
        pred = item.get("prediction")
        if pred in happy_counts:
            happy_counts[pred] += 1

    print("=== BATCH ANALİZ İSTATİSTİKLERİ ===")
    print(f"\n[FEAR KLASÖRÜ] (Toplam: {len(fear_data)} resim)")
    for k, v in fear_counts.items():
        pct = (v / len(fear_data)) * 100
        print(f"  * {k:6s}: {v:3d} adet (%{pct:.2f})")

    print(f"\n[HAPPY KLASÖRÜ] (Toplam: {len(happy_data)} resim)")
    for k, v in happy_counts.items():
        pct = (v / len(happy_data)) * 100
        print(f"  * {k:6s}: {v:3d} adet (%{pct:.2f})")

    if not HAS_PLOT_LIBS:
        print("\n[UYARI] Grafik çizdirmek için gerekli kütüphaneler (matplotlib, seaborn) yüklü değil.")
        print("Lütfen terminalinizde şu komutu çalıştırarak yükleyin ve bu betiği tekrar çalıştırın:")
        print("  pip install matplotlib seaborn")
        return

    # Set style
    sns.set_theme(style="whitegrid")
    
    # Color mapping for consistency
    colors_map = {
        "Happy": "#4CAF50",   # Yeşil
        "Fear": "#9C27B0",    # Mor
        "Angry": "#F44336",   # Kırmızı
        "Sad": "#2196F3"      # Mavi
    }

    # 1. Plot Fear Distribution
    plt.figure(figsize=(8, 6))
    labels = list(fear_counts.keys())
    sizes = list(fear_counts.values())
    colors = [colors_map[l] for l in labels]
    
    # Filter out zero categories for pie chart
    pie_labels = [l for l, s in zip(labels, sizes) if s > 0]
    pie_sizes = [s for s in sizes if s > 0]
    pie_colors = [colors_map[l] for l in pie_labels]

    plt.pie(
        pie_sizes, 
        labels=[f"{tr_label(l)} (%{s/sum(pie_sizes)*100:.1f})" for l, s in zip(pie_labels, pie_sizes)],
        colors=pie_colors,
        autopct='',
        startangle=140,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5, 'antialiased': True}
    )
    plt.title("Fear (Korku) Klasöründeki Model Tahmin Dağılımı\n(Gerçek Etiket: Korku)", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    fear_chart_path = "fear_prediction_distribution.png"
    plt.savefig(fear_chart_path, dpi=300)
    plt.close()
    print(f"\n[OK] Korku grafiği kaydedildi: {fear_chart_path}")

    # 2. Plot Happy Distribution
    plt.figure(figsize=(8, 6))
    labels_h = list(happy_counts.keys())
    sizes_h = list(happy_counts.values())
    
    # Filter out zero categories
    pie_labels_h = [l for l, s in zip(labels_h, sizes_h) if s > 0]
    pie_sizes_h = [s for s in sizes_h if s > 0]
    pie_colors_h = [colors_map[l] for l in pie_labels_h]

    plt.pie(
        pie_sizes_h, 
        labels=[f"{tr_label(l)} (%{s/sum(pie_sizes_h)*100:.1f})" for l, s in zip(pie_labels_h, pie_sizes_h)],
        colors=pie_colors_h,
        autopct='',
        startangle=140,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5, 'antialiased': True}
    )
    plt.title("Happy (Mutlu) Klasöründeki Model Tahmin Dağılımı\n(Gerçek Etiket: Mutlu)", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    happy_chart_path = "happy_prediction_distribution.png"
    plt.savefig(happy_chart_path, dpi=300)
    plt.close()
    print(f"[OK] Mutlu grafiği kaydedildi: {happy_chart_path}")

    print("\nGrafikler başarıyla tezinize eklenmeye hazır hale getirildi!")

def tr_label(eng):
    mapping = {"Angry": "Öfkeli (Angry)", "Fear": "Korku (Fear)", "Happy": "Mutlu (Happy)", "Sad": "Üzgün (Sad)"}
    return mapping.get(eng, eng)

if __name__ == "__main__":
    main()
