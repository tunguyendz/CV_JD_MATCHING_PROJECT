# src/scripts/inference.py
#!/usr/bin/env python
"""
Script inference và demo cho mô hình
"""
import os
import sys
import argparse
import torch
import pandas as pd

# Thêm đường dẫn để import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.ner_model import SkillNERModel
from src.models.matching_model import CVJDMatchingModel
from src.utils.config_loader import ConfigLoader
from src.utils.logger import ProjectLogger

class CVJDMatchingSystem:
    """Hệ thống hoàn chỉnh CV-JD Matching"""
    
    def __init__(self, config_path='configs/model_config.yaml'):
        # Tải cấu hình
        config_loader = ConfigLoader()
        self.config = config_loader.load_config(config_path.replace('.yaml', '').replace('configs/', ''))
        
        # Thiết lập device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config['device'] = self.device
        
        # Tạo logger
        self.logger = ProjectLogger("inference", "logs")
        
        # Tải mô hình
        self.ner_model = None
        self.matching_model = None
        
        self.load_models()
    
    def load_models(self, ner_path=None, matching_path=None):
        """Tải các mô hình đã huấn luyện"""
        # Đường dẫn mặc định
        if ner_path is None:
            ner_path = 'models/ner/best_model.pth'
        
        if matching_path is None:
            matching_path = 'models/matching/best_model.pth'
        
        # Tải NER model nếu tồn tại
        if os.path.exists(ner_path):
            self.logger.info(f"Loading NER model from {ner_path}")
            self.ner_model = SkillNERModel(self.config)
            self.ner_model.load(ner_path)
            self.ner_model.eval()
        else:
            self.logger.warning(f"NER model not found at {ner_path}")
        
        # Tải Matching model nếu tồn tại
        if os.path.exists(matching_path):
            self.logger.info(f"Loading Matching model from {matching_path}")
            self.matching_model = CVJDMatchingModel(self.config)
            self.matching_model.load(matching_path)
            self.matching_model.eval()
        else:
            self.logger.warning(f"Matching model not found at {matching_path}")
    
    def extract_skills(self, text):
        """Trích xuất kỹ năng từ văn bản"""
        if self.ner_model is None:
            self.logger.error("NER model not loaded!")
            return []
        
        try:
            entities = self.ner_model.predict([text])[0]
            skills = [e for e in entities if e['type'] == 'SKILL']
            
            # Format kết quả
            formatted_skills = []
            for skill in skills:
                formatted_skills.append({
                    'skill': skill['text'],
                    'confidence': 0.9  # Có thể tính confidence từ logits
                })
            
            return formatted_skills
        except Exception as e:
            self.logger.error(f"Error extracting skills: {e}")
            return []
    
    def match_cv_jd(self, cv_text, jd_text, threshold=None):
        """So khớp CV và JD"""
        if self.matching_model is None:
            self.logger.error("Matching model not loaded!")
            return None
        
        try:
            results = self.matching_model.predict([cv_text], [jd_text], threshold)
            
            return {
                'match_score': float(results['scores'][0]),
                'prediction': int(results['predictions'][0]),
                'threshold': results['threshold']
            }
        except Exception as e:
            self.logger.error(f"Error matching CV-JD: {e}")
            return None
    
    def analyze_cv(self, cv_text):
        """Phân tích CV toàn diện"""
        analysis = {}
        
        # Trích xuất kỹ năng
        analysis['skills'] = self.extract_skills(cv_text)
        
        # Ước tính kinh nghiệm (đơn giản)
        experience_keywords = ['năm kinh nghiệm', 'kinh nghiệm', 'experience', 'years']
        exp_count = sum(1 for keyword in experience_keywords if keyword in cv_text.lower())
        analysis['experience_level'] = 'Senior' if exp_count > 3 else 'Mid' if exp_count > 1 else 'Junior'
        
        return analysis
    
    def get_recommendations(self, cv_text, jd_list, top_k=3):
        """Đề xuất JD phù hợp nhất cho CV"""
        recommendations = []
        
        for jd in jd_list:
            match_result = self.match_cv_jd(cv_text, jd['text'])
            
            if match_result:
                recommendations.append({
                    'jd_id': jd.get('id', 'unknown'),
                    'jd_title': jd.get('title', 'Unknown Position'),
                    'match_score': match_result['match_score'],
                    'prediction': match_result['prediction']
                })
        
        # Sắp xếp theo score giảm dần
        recommendations.sort(key=lambda x: x['match_score'], reverse=True)
        
        return recommendations[:top_k]

def main():
    """Hàm chính cho inference"""
    parser = argparse.ArgumentParser(description='CV-JD Matching Inference')
    parser.add_argument('--cv', type=str, help='CV text or file path')
    parser.add_argument('--jd', type=str, help='JD text or file path')
    parser.add_argument('--cv_file', type=str, help='Path to CV file')
    parser.add_argument('--jd_file', type=str, help='Path to JD file')
    parser.add_argument('--demo', action='store_true', help='Run demo with sample data')
    
    args = parser.parse_args()
    
    # Khởi tạo hệ thống
    print("Initializing CV-JD Matching System...")
    system = CVJDMatchingSystem()
    
    # Chạy demo nếu được yêu cầu
    if args.demo:
        run_demo(system)
        return
    
    # Đọc CV
    cv_text = ""
    if args.cv_file:
        with open(args.cv_file, 'r', encoding='utf-8') as f:
            cv_text = f.read()
    elif args.cv:
        if os.path.exists(args.cv):
            with open(args.cv, 'r', encoding='utf-8') as f:
                cv_text = f.read()
        else:
            cv_text = args.cv
    
    # Đọc JD
    jd_text = ""
    if args.jd_file:
        with open(args.jd_file, 'r', encoding='utf-8') as f:
            jd_text = f.read()
    elif args.jd:
        if os.path.exists(args.jd):
            with open(args.jd, 'r', encoding='utf-8') as f:
                jd_text = f.read()
        else:
            jd_text = args.jd
    
    if not cv_text or not jd_text:
        print("Error: Please provide both CV and JD text/files")
        parser.print_help()
        return
    
    # Phân tích CV
    print("\n📋 CV Analysis:")
    print("-" * 40)
    cv_analysis = system.analyze_cv(cv_text)
    
    print(f"Detected Skills ({len(cv_analysis['skills'])}):")
    for skill in cv_analysis['skills'][:10]:  # Hiển thị tối đa 10 skills
        print(f"  • {skill['skill']}")
    
    if len(cv_analysis['skills']) > 10:
        print(f"  ... and {len(cv_analysis['skills']) - 10} more")
    
    print(f"Estimated Experience Level: {cv_analysis['experience_level']}")
    
    # So khớp CV-JD
    print("\n🤝 CV-JD Matching:")
    print("-" * 40)
    match_result = system.match_cv_jd(cv_text, jd_text)
    
    if match_result:
        print(f"Match Score: {match_result['match_score']:.4f}")
        print(f"Threshold: {match_result['threshold']}")
        print(f"Prediction: {'✅ MATCH' if match_result['prediction'] == 1 else '❌ NO MATCH'}")
        
        # Diễn giải kết quả
        print("\n📊 Interpretation:")
        if match_result['match_score'] >= 0.8:
            print("  Excellent match! Highly recommended for interview.")
        elif match_result['match_score'] >= 0.6:
            print("  Good match. Consider for next round.")
        elif match_result['match_score'] >= 0.4:
            print("  Moderate match. May need additional screening.")
        else:
            print("  Poor match. Consider other candidates.")
    else:
        print("Error in matching!")

def run_demo(system):
    """Chạy demo với dữ liệu mẫu"""
    print("\n🎯 RUNNING DEMO")
    print("=" * 60)
    
    # Dữ liệu CV mẫu
    sample_cv = """
    Nguyễn Văn A
    Vị trí: Backend Developer
    
    Kỹ năng: Python, Django, MySQL, Docker, AWS, Git
    Kinh nghiệm: 3 năm phát triển backend với Python
    Học vấn: Cử nhân Công nghệ Thông tin
    Dự án: Hệ thống quản lý với Django và React
    """
    
    # Dữ liệu JD mẫu
    sample_jds = [
        {
            'id': 'JD_001',
            'title': 'Backend Developer (Python)',
            'text': 'Tuyển dụng Backend Developer. Yêu cầu: Python, Django, cơ sở dữ liệu. Ưu tiên có kinh nghiệm Docker.'
        },
        {
            'id': 'JD_002',
            'title': 'Frontend Developer',
            'text': 'Tuyển Frontend Developer. Yêu cầu: React, JavaScript, HTML/CSS. Không cần backend.'
        },
        {
            'id': 'JD_003',
            'title': 'Full-stack Developer',
            'text': 'Tuyển Full-stack. Yêu cầu cả frontend và backend. Công nghệ: Python, Django, React.'
        }
    ]
    
    print("📄 Sample CV:")
    print(sample_cv[:200] + "...")
    
    # Phân tích CV
    print("\n📋 CV Analysis Results:")
    analysis = system.analyze_cv(sample_cv)
    print(f"Detected Skills: {len(analysis['skills'])} skills")
    print(f"Experience Level: {analysis['experience_level']}")
    
    # Đề xuất JD
    print("\n💡 Job Recommendations:")
    recommendations = system.get_recommendations(sample_cv, sample_jds, top_k=3)
    
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['jd_title']}")
        print(f"   Match Score: {rec['match_score']:.4f}")
        print(f"   Recommendation: {'✅ STRONG MATCH' if rec['match_score'] > 0.7 else '👍 MODERATE MATCH' if rec['match_score'] > 0.5 else '🤔 WEAK MATCH'}")
    
    # So khớp với JD cụ thể
    print("\n" + "=" * 60)
    print("Detailed Matching with JD_001:")
    
    match_result = system.match_cv_jd(sample_cv, sample_jds[0]['text'])
    if match_result:
        print(f"Match Score: {match_result['match_score']:.4f}")
        print(f"Prediction: {'✅ HIRE' if match_result['prediction'] == 1 else '❌ REJECT'}")
        
        # Phân tích chi tiết
        if system.ner_model:
            cv_skills = system.extract_skills(sample_cv)
            jd_skills = system.extract_skills(sample_jds[0]['text'])
            
            print("\n🔍 Skill Analysis:")
            print("CV Skills:", [s['skill'] for s in cv_skills])
            print("JD Skills:", [s['skill'] for s in jd_skills])
    
    print("\n" + "=" * 60)
    print("✅ DEMO COMPLETED!")

if __name__ == "__main__":
    main()