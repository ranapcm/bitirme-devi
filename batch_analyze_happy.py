import os
import json
import re
import pickle
import time
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

# Import project-specific modules
from predict_fusion import (
    FusionMLP, classes, stats_path, model_path, img_size,
    extract_yolo_features, extract_color_features, tr_emotion,
    get_best_yolo_model
)
from analyze_relationships import RelationshipAnalyzer
from analyze_colors import ColorAnalyzer

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]

class BatchAnalyzer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"BatchAnalyzer başlatılıyor... Cihaz: {self.device}")
        
        # 1. Stats Yükle
        if not Path(stats_path).exists():
            raise FileNotFoundError("HATA: İstatistik dosyası bulunamadı. Önce eğitimi çalıştırın.")
        with open(stats_path, "r") as f:
            stats = json.load(f)
        self.mean = np.array(stats["mean"], dtype=np.float32)
        self.std = np.array(stats["std"], dtype=np.float32)
        
        # 2. Modelleri Yükle
        print("Modeller belleğe yükleniyor...")
        self.yolo_model = YOLO(get_best_yolo_model())
        
        self.cnn_model = models.mobilenet_v2(weights=None)
        in_features = self.cnn_model.classifier[1].in_features
        self.cnn_model.classifier[1] = nn.Linear(in_features, len(classes))
        if Path('finetuned_cnn.pth').exists():
            self.cnn_model.load_state_dict(torch.load('finetuned_cnn.pth', map_location=self.device))
        self.cnn_model.classifier = nn.Identity()
        self.cnn_model = self.cnn_model.to(self.device)
        self.cnn_model.eval()

        self.color_analyzer = ColorAnalyzer()
        
        self.mlp_model = FusionMLP(input_dim=128, num_classes=len(classes)).to(self.device)
        self.mlp_model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.mlp_model.eval()
        
        self.relationship_analyzer = RelationshipAnalyzer(model_path=get_best_yolo_model())
        
        with open("pca_model.pkl", "rb") as f:
            self.pca = pickle.load(f)
            
        print("Tüm modeller başarıyla yüklendi!")

    def predict_single(self, image_path):
        # 1. YOLO Features
        yolo_feat = extract_yolo_features(self.yolo_model, image_path)
        
        # 2. CNN Features
        transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img = Image.open(image_path).convert('RGB')
        img_t = transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            cnn_feat = self.cnn_model(img_t)
        cnn_feat = cnn_feat.cpu().numpy().flatten()
        
        # 3. Color Features
        color_feat = extract_color_features(self.color_analyzer, image_path)
        
        # 4. Concatenate, Normalize & PCA
        combined_feat = np.concatenate([cnn_feat, yolo_feat, color_feat])
        normalized_feat = (combined_feat - self.mean) / self.std
        normalized_feat = self.pca.transform(normalized_feat.reshape(1, -1))[0]
        
        # 5. MLP Prediction
        tensor_input = torch.from_numpy(normalized_feat).float().unsqueeze(0).to(self.device)
        temperature = 2.0
        
        with torch.no_grad():
            outputs = self.mlp_model(tensor_input)
            scaled_outputs = outputs / temperature
            probs = torch.softmax(scaled_outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
            
        class_idx = predicted.item()
        class_name = classes[class_idx]
        conf_score = confidence.item() * 100
        
        # Store results
        result_data = {
            "filename": Path(image_path).name,
            "prediction": class_name,
            "confidence": conf_score,
            "probabilities": {cls: probs[0][i].item()*100 for i, cls in enumerate(classes)},
            "person_count": 0,
            "style": {},
            "movement": [],
            "details": [],
            "psychological_summary": "",
            "warnings": []
        }
        
        # 6. KFD Analysis
        report = self.relationship_analyzer.analyze_image(image_path)
        result_data["person_count"] = report.get("person_count", 0)
        result_data["style"] = report.get("style_dimensions", {})
        result_data["movement"] = report.get("movement_dimensions", [])
        result_data["details"] = report.get("details", [])
        result_data["animals"] = report.get("animals", [])
        
        if "error" in report:
            result_data["warnings"].append(report["error"])
            
        # 7. Colors
        colors = self.color_analyzer.analyze(image_path)
        result_data["colors"] = colors
        
        # Heuristics
        summary_parts = []
        summary_parts.append(f"Çizim genel olarak **{class_name}** ({tr_emotion(class_name)}) kategorisinde değerlendirilmiştir (Güven: %{conf_score:.0f}).")
        
        person_count = result_data.get("person_count", 0)
        placement = result_data["style"].get("placement", "")
        p_happy = result_data["probabilities"].get("Happy", 0)
        p_fear = result_data["probabilities"].get("Fear", 0)
        
        if person_count == 0:
            summary_parts.append("Resimde insan figürü tespit edilememiştir. Bu durum, çocuğun insan ilişkilerinden kaçınma eğilimi veya çizim tarzıyla (soyut/nesne odaklı) ilgili olabilir.")
            if class_name == "Angry" and p_fear > 15:
                 summary_parts.append("Model öfke tespiti yapsa da, figür eksikliği gizli bir endişe veya 'boşluk' hissini yansıtıyor olabilir.")
        
        if class_name == "Fear" and p_happy > 15:
            if "Üst Kısım" in placement or "Sağa Yatkın" in placement:
                warn = "Model 'Korku' tespit etti ancak çizim yerleşimi 'İyimserlik' (mutluluk) işaretleri taşıyor."
                result_data["warnings"].append(warn)
                summary_parts.append("Dikkat: Yerleşim özellikleri ile tespit edilen duygu arasında çelişki olabilir.")
                
        hier_note = result_data["style"].get("hierarchy", "")
        if person_count > 1:
            if "Belirgin Hiyerarşik Fark" in hier_note:
                summary_parts.append("Aile içinde belirgin bir güç dengesizliği veya otorite figürü vurgusu göze çarpmaktadır.")
            elif "Orta Düzey" in hier_note:
                summary_parts.append("Aile bireyleri arasında boyut farkları mevcuttur.")
                
        if colors:
            dom_color = colors[0]
            positive_colors = ["Sarı", "Turuncu", "Yeşil", "Pembe"]
            negative_colors = ["Siyah", "Gri", "Kırmızı"]
            
            emotion_type = "Positive" if class_name in ["Happy"] else "Negative"
            color_type = "Neutral"
            if dom_color["name"] in positive_colors: color_type = "Positive"
            if dom_color["name"] in negative_colors: color_type = "Negative"
            
            if emotion_type == "Negative" and color_type == "Positive":
                summary_parts.append(f"Duygu analizi negatif ({tr_emotion(class_name)}) olmasına rağmen, kullanılan canlı renkler ({dom_color['name']}) umut veya savunma mekanizmasına işaret edebilir.")
            elif emotion_type == "Positive" and color_type == "Negative":
                 summary_parts.append(f"Duygu analizi pozitif olsa da, karanlık renklerin ({dom_color['name']}) kullanımı gizli bir endişeye işaret edebilir.")
            else:
                 summary_parts.append(f"Renk kullanımı ({dom_color['name']}) tespit edilen duygu durumuyla uyumludur.")
                 
        result_data["psychological_summary"] = " ".join(summary_parts)
        return result_data

def format_report_txt(res):
    lines = []
    lines.append("="*60)
    lines.append(f"ÇOCUK RESMİ ANALİZ RAPORU - DOSYA: {res['filename']}")
    lines.append("="*60)
    lines.append(f"\n[1] DUYGU TAHMİNİ (Fusion):")
    lines.append(f"  ANA TAHMİN: {res['prediction'].upper()} (Güven: %{res['confidence']:.1f})")
    
    sorted_probs = sorted(res['probabilities'].items(), key=lambda x: x[1], reverse=True)
    for cls, scr in sorted_probs:
        bar = "█" * int(scr/5)
        lines.append(f"    - {cls:5s}: %{scr:.1f}  {bar}")
        
    if res["warnings"]:
        lines.append("\n  [!] UYARILAR:")
        for w in res["warnings"]:
            lines.append(f"    - {w}")
            
    lines.append("\n[2] PSİKOLOJİK SENARYO (ÖZET):")
    lines.append(f"  {res['psychological_summary']}")
    
    lines.append("\n[3] KOMPOZİSYON VE İLİŞKİLER (KFD):")
    style = res.get('style', {})
    lines.append(f"  * Yerleşim: {style.get('placement', 'N/A')}")
    lines.append(f"  * Hiyerarşi: {style.get('hierarchy', 'N/A')}")
    
    movement = res.get('movement', [])
    if movement:
        for m in movement:
            lines.append(f"  * {m['pair'][0]} <-> {m['pair'][1]}: {m['comment']} ({m['distance']:.2f})")
            
    colors = res.get('colors', [])
    if colors:
        lines.append(f"\n[4] RENK ANALİZİ:")
        for c in colors[:5]:
            lines.append(f"  * {c['name']} (%{c['percent']:.1f}): {c['meaning']}")
            
    animals = res.get('animals', [])
    if animals:
        lines.append(f"\n[5] HAYVAN FİGÜRLERİ:")
        for a in animals:
            lines.append(f"  * {a['type']} (Güven: %{a['confidence']*100:.1f})")
            
    lines.append("\n" + "="*60 + "\n")
    return "\n".join(lines)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        if isinstance(obj, np.int64) or isinstance(obj, np.int32):
            return int(obj)
        return super(NumpyEncoder, self).default(obj)

def main():
    happy_dir = Path("dataset_all/Happy")
    if not happy_dir.exists():
        print(f"HATA: {happy_dir} klasörü bulunamadı.")
        return
        
    image_paths = sorted(
        [p for p in happy_dir.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]],
        key=natural_sort_key
    )
    
    total_images = len(image_paths)
    if total_images == 0:
        print("Analiz edilecek resim bulunamadı.")
        return
        
    print(f"Toplam {total_images} adet resim Happy klasöründe bulundu. Analiz başlıyor...")
    
    analyzer = BatchAnalyzer()
    
    all_results = []
    text_reports = []
    
    start_time = time.time()
    
    for idx, img_path in enumerate(image_paths, 1):
        filename = img_path.name
        print(f"[{idx}/{total_images}] Analiz ediliyor: {filename} ... ", end="", flush=True)
        
        try:
            res = analyzer.predict_single(str(img_path))
            all_results.append(res)
            
            # Format text report
            txt_report = format_report_txt(res)
            text_reports.append(txt_report)
            
            print(f"Tamamlandı -> Tahmin: {res['prediction']} (Güven: %{res['confidence']:.1f})")
        except Exception as e:
            print(f"HATA OLUŞTU: {e}")
            
    # Save JSON results
    json_out = "happy_analysis_results.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        
    # Save TXT results
    txt_out = "happy_analysis_results.txt"
    with open(txt_out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(text_reports))
        
    elapsed_time = time.time() - start_time
    print(f"\nBatch analizi başarıyla tamamlandı!")
    print(f"Toplam Süre: {elapsed_time:.1f} saniye (Görsel başına ortalama: {elapsed_time/total_images:.2f} sn)")
    print(f"Detaylı raporlar şuraya kaydedildi: {txt_out}")
    print(f"Yapılandırılmış JSON verisi şuraya kaydedildi: {json_out}")

if __name__ == "__main__":
    main()
