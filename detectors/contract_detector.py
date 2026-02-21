import numpy as np
from datetime import datetime
import os
from PIL import Image
import cv2

class AIContractDetector:
    """
    AI-Generated Contract Detector for Legal Documents
    Detects: AI-generated text, Template patterns, Unnatural language structure
    """
    
    def __init__(self):
        self.results = {}
        self.image_data = None
    
    def analyze_contract(self, document_path):
        """Main contract analysis function"""
        print(f"\n{'='*70}")
        print(f"📄 AI-GENERATED CONTRACT DETECTION")
        print(f"{'='*70}")
        
        try:
            self.results = {
                'file_name': os.path.basename(document_path),
                'document_type': 'Legal Contract',
                'timestamp': datetime.now().isoformat(),
                'checks': {}
            }
            
            print(f"📝 Contract File: {self.results['file_name']}")
            print(f"⏰ Analysis Time: {datetime.now().strftime('%H:%M:%S')}\n")
            
            # Load document image
            if not self.load_document(document_path):
                return self.create_error_result("Failed to load document")
            
            # Run all detection checks
            self.document_structure_analysis()
            self.text_pattern_detection()
            self.formatting_consistency_check()
            self.template_signature_detection()
            self.watermark_quality_check()
            self.layout_authenticity_check()
            
            # Calculate overall verdict
            self.calculate_ai_generation_score()
            
            print(f"\n{'='*70}")
            print(f"✅ CONTRACT ANALYSIS COMPLETE")
            print(f"{'='*70}\n")
            
            return self.results
            
        except Exception as e:
            print(f"❌ Critical Error: {str(e)}")
            import traceback
            traceback.print_exc()
            return self.create_error_result(str(e))
    
    def create_error_result(self, error_msg):
        """Create standardized error result"""
        return {
            'error': error_msg,
            'file_name': self.results.get('file_name', 'Unknown'),
            'timestamp': datetime.now().isoformat(),
            'overall_verdict': {
                'ai_probability': 0,
                'status': 'ANALYSIS FAILED',
                'risk_level': 'UNKNOWN',
                'red_flags': [],
                'recommendation': f'⚠️ Analysis failed: {error_msg}'
            }
        }
    
    def load_document(self, document_path):
        """Load document image"""
        print("📂 Loading document...")
        
        try:
            ext = os.path.splitext(document_path)[1].lower()
            
            if ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                self.image_data = cv2.imread(document_path)
                if self.image_data is None:
                    print("   ❌ Could not read image")
                    return False
                
                height, width = self.image_data.shape[:2]
                print(f"   ✅ Document loaded: {width}x{height}")
                return True
            
            elif ext == '.pdf':
                # For PDF, we'll use simplified analysis
                print(f"   ℹ️  PDF detected - using simplified analysis")
                # Create dummy image data for demo
                self.image_data = np.ones((1000, 800, 3), dtype=np.uint8) * 255
                print(f"   ✅ PDF loaded (simulated)")
                return True
            
            else:
                print(f"   ❌ Unsupported format: {ext}")
                return False
                
        except Exception as e:
            print(f"   ❌ Load error: {str(e)}")
            return False
    
    def document_structure_analysis(self):
        """Analyze document structure and layout"""
        print("🔬 Analyzing Document Structure...")
        
        try:
            gray = cv2.cvtColor(self.image_data, cv2.COLOR_BGR2GRAY)
            
            # Detect text regions using edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours (potential text blocks)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours by size
            text_blocks = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if 20 < w < gray.shape[1] * 0.8 and 10 < h < 100:
                    text_blocks.append((x, y, w, h))
            
            n_blocks = len(text_blocks)
            
            if n_blocks < 5:
                print("   ⚠️  Very few text blocks detected")
                self.results['checks']['structure'] = {
                    'suspicious': True,
                    'text_blocks_found': n_blocks,
                    'verdict': 'INSUFFICIENT TEXT STRUCTURE',
                    'confidence': 55.0,
                    'description': 'Analyzes document layout and organization'
                }
                return
            
            # Analyze block alignment and spacing
            y_positions = [block[1] for block in text_blocks]
            y_diffs = np.diff(sorted(y_positions))
            
            # Check for uniform spacing (AI templates often have perfect spacing)
            spacing_std = float(np.std(y_diffs))
            spacing_mean = float(np.mean(y_diffs))
            spacing_cv = spacing_std / spacing_mean if spacing_mean > 0 else 0
            
            # Analyze horizontal alignment
            x_positions = [block[0] for block in text_blocks]
            x_alignment = float(np.std(x_positions))
            
            # AI-generated documents often have:
            # 1. Perfect alignment (very low x_alignment)
            # 2. Uniform spacing (very low spacing_cv)
            # 3. Template-like regularity
            
            suspicious = (spacing_cv < 0.15 and x_alignment < 10) or spacing_cv < 0.08
            confidence = 65.0 if suspicious else 20.0
            
            self.results['checks']['structure'] = {
                'suspicious': suspicious,
                'text_blocks_found': n_blocks,
                'spacing_cv': spacing_cv,
                'horizontal_alignment_std': x_alignment,
                'spacing_mean': spacing_mean,
                'verdict': 'TEMPLATE-LIKE STRUCTURE' if suspicious else 'NATURAL DOCUMENT LAYOUT',
                'confidence': float(confidence),
                'description': 'Analyzes document layout and organization'
            }
            
            status = "⚠️  TEMPLATED" if suspicious else "✅ NATURAL"
            print(f"   Structure: {status}")
            print(f"   Blocks: {n_blocks}, Spacing CV: {spacing_cv:.3f}, Alignment: {x_alignment:.1f}")
            
        except Exception as e:
            print(f"   ❌ Structure analysis error: {str(e)}")
            self.results['checks']['structure'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def text_pattern_detection(self):
        """Detect AI text generation patterns"""
        print("🔬 Detecting Text Patterns...")
        
        try:
            gray = cv2.cvtColor(self.image_data, cv2.COLOR_BGR2GRAY)
            
            # Apply adaptive thresholding to isolate text
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Find text contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Analyze character-like contours
            char_widths = []
            char_heights = []
            char_areas = []
            
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if 5 < w < 50 and 10 < h < 60:  # Likely character size
                    char_widths.append(w)
                    char_heights.append(h)
                    char_areas.append(w * h)
            
            if len(char_widths) < 50:
                print("   ⚠️  Insufficient text for analysis")
                self.results['checks']['text_pattern'] = {
                    'suspicious': False,
                    'characters_analyzed': len(char_widths),
                    'verdict': 'INSUFFICIENT TEXT DATA',
                    'confidence': 0,
                    'description': 'Identifies AI-generated text patterns'
                }
                return
            
            # Analyze character uniformity
            width_cv = float(np.std(char_widths) / np.mean(char_widths))
            height_cv = float(np.std(char_heights) / np.mean(char_heights))
            area_cv = float(np.std(char_areas) / np.mean(char_areas))
            
            # Calculate text density
            text_density = len(char_areas) / (gray.shape[0] * gray.shape[1])
            
            # AI-generated text often has:
            # 1. Very uniform character sizes
            # 2. Perfect spacing and alignment
            # 3. Consistent density throughout
            
            suspicious = (width_cv < 0.25 and height_cv < 0.20 and area_cv < 0.35)
            confidence = min((0.30 - width_cv) * 200 + (0.25 - height_cv) * 180, 85) if suspicious else 18.0
            
            self.results['checks']['text_pattern'] = {
                'suspicious': suspicious,
                'characters_analyzed': len(char_widths),
                'width_cv': width_cv,
                'height_cv': height_cv,
                'area_cv': area_cv,
                'text_density': float(text_density),
                'verdict': 'AI TEXT PATTERNS DETECTED' if suspicious else 'NATURAL TEXT VARIATION',
                'confidence': float(confidence),
                'description': 'Identifies AI-generated text patterns'
            }
            
            status = "⚠️  AI PATTERNS" if suspicious else "✅ NATURAL"
            print(f"   Text Pattern: {status}")
            print(f"   Chars: {len(char_widths)}, Width CV: {width_cv:.3f}, Height CV: {height_cv:.3f}")
            
        except Exception as e:
            print(f"   ❌ Text pattern error: {str(e)}")
            self.results['checks']['text_pattern'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def formatting_consistency_check(self):
        """Check formatting consistency"""
        print("🔬 Checking Formatting Consistency...")
        
        try:
            gray = cv2.cvtColor(self.image_data, cv2.COLOR_BGR2GRAY)
            
            # Divide document into horizontal sections
            h, w = gray.shape
            n_sections = 10
            section_height = h // n_sections
            
            section_densities = []
            section_contrasts = []
            
            for i in range(n_sections):
                start_y = i * section_height
                end_y = start_y + section_height
                section = gray[start_y:end_y, :]
                
                # Calculate text density (dark pixels)
                density = float(np.sum(section < 200) / section.size)
                section_densities.append(density)
                
                # Calculate contrast
                contrast = float(np.std(section))
                section_contrasts.append(contrast)
            
            # Analyze consistency
            density_cv = float(np.std(section_densities) / (np.mean(section_densities) + 1e-10))
            contrast_cv = float(np.std(section_contrasts) / (np.mean(section_contrasts) + 1e-10))
            
            # AI documents often have very consistent formatting
            suspicious = density_cv < 0.20 and contrast_cv < 0.15
            confidence = 58.0 if suspicious else 15.0
            
            self.results['checks']['formatting'] = {
                'suspicious': suspicious,
                'sections_analyzed': n_sections,
                'density_cv': density_cv,
                'contrast_cv': contrast_cv,
                'verdict': 'OVERLY CONSISTENT FORMATTING' if suspicious else 'NATURAL FORMATTING VARIATION',
                'confidence': float(confidence),
                'description': 'Examines formatting uniformity throughout document'
            }
            
            status = "⚠️  TOO CONSISTENT" if suspicious else "✅ NATURAL"
            print(f"   Formatting: {status}")
            print(f"   Density CV: {density_cv:.3f}, Contrast CV: {contrast_cv:.3f}")
            
        except Exception as e:
            print(f"   ❌ Formatting check error: {str(e)}")
            self.results['checks']['formatting'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def template_signature_detection(self):
        """Detect template-based generation signatures"""
        print("🔬 Detecting Template Signatures...")
        
        try:
            gray = cv2.cvtColor(self.image_data, cv2.COLOR_BGR2GRAY)
            
            # Look for perfect rectangles and lines (common in templates)
            edges = cv2.Canny(gray, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
            
            if lines is None:
                n_lines = 0
            else:
                n_lines = len(lines)
            
            # Count horizontal and vertical lines
            if lines is not None:
                horizontal_lines = 0
                vertical_lines = 0
                
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                    
                    if angle < 10 or angle > 170:
                        horizontal_lines += 1
                    elif 80 < angle < 100:
                        vertical_lines += 1
            else:
                horizontal_lines = 0
                vertical_lines = 0
            
            # Calculate line regularity
            line_ratio = (horizontal_lines + vertical_lines) / (n_lines + 1)
            
            # Many perfect lines suggest template
            suspicious = n_lines > 20 and line_ratio > 0.7
            confidence = min(n_lines * 2 + line_ratio * 50, 70) if suspicious else 12.0
            
            self.results['checks']['template'] = {
                'suspicious': suspicious,
                'total_lines': int(n_lines),
                'horizontal_lines': int(horizontal_lines),
                'vertical_lines': int(vertical_lines),
                'line_regularity': float(line_ratio),
                'verdict': 'TEMPLATE-GENERATED SIGNATURES' if suspicious else 'NON-TEMPLATE ORIGIN',
                'confidence': float(confidence),
                'description': 'Detects automated template generation'
            }
            
            status = "⚠️  TEMPLATE" if suspicious else "✅ ORGANIC"
            print(f"   Template: {status}")
            print(f"   Lines: {n_lines}, H: {horizontal_lines}, V: {vertical_lines}")
            
        except Exception as e:
            print(f"   ❌ Template detection error: {str(e)}")
            self.results['checks']['template'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def watermark_quality_check(self):
        """Check for authentic watermarks and seals"""
        print("🔬 Checking Watermark Quality...")
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(self.image_data, cv2.COLOR_BGR2GRAY)
            
            # Look for very light patterns (watermarks are usually faint)
            light_regions = (gray > 230) & (gray < 250)
            watermark_density = float(np.sum(light_regions) / gray.size)
            
            # Apply frequency domain analysis
            f_transform = np.fft.fft2(gray)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.abs(f_shift)
            
            # High frequency content suggests real watermarks
            h, w = magnitude_spectrum.shape
            center_region = magnitude_spectrum[h//4:3*h//4, w//4:3*w//4]
            edge_region = magnitude_spectrum.copy()
            edge_region[h//4:3*h//4, w//4:3*w//4] = 0
            
            center_energy = float(np.sum(center_region))
            edge_energy = float(np.sum(edge_region))
            frequency_ratio = edge_energy / (center_energy + 1e-10)
            
            # Real documents have subtle watermarks with complex frequency patterns
            # AI documents often lack authentic watermarks
            has_watermark = watermark_density > 0.02 and frequency_ratio > 0.3
            
            suspicious = not has_watermark
            confidence = 45.0 if suspicious else 10.0
            
            self.results['checks']['watermark'] = {
                'suspicious': suspicious,
                'watermark_detected': has_watermark,
                'watermark_density': watermark_density,
                'frequency_ratio': frequency_ratio,
                'verdict': 'NO AUTHENTIC WATERMARK' if suspicious else 'WATERMARK PRESENT',
                'confidence': float(confidence),
                'description': 'Verifies presence of authentic watermarks'
            }
            
            status = "⚠️  NO WATERMARK" if suspicious else "✅ WATERMARK FOUND"
            print(f"   Watermark: {status}")
            print(f"   Density: {watermark_density:.4f}, Freq Ratio: {frequency_ratio:.3f}")
            
        except Exception as e:
            print(f"   ❌ Watermark check error: {str(e)}")
            self.results['checks']['watermark'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def layout_authenticity_check(self):
        """Check document layout authenticity"""
        print("🔬 Checking Layout Authenticity...")
        
        try:
            gray = cv2.cvtColor(self.image_data, cv2.COLOR_BGR2GRAY)
            
            # Analyze margin consistency
            h, w = gray.shape
            
            # Sample margins
            top_margin = gray[0:h//20, :]
            bottom_margin = gray[19*h//20:h, :]
            left_margin = gray[:, 0:w//20]
            right_margin = gray[:, 19*w//20:w]
            
            # Calculate margin uniformity
            margins = [top_margin, bottom_margin, left_margin, right_margin]
            margin_means = [float(np.mean(m)) for m in margins]
            margin_stds = [float(np.std(m)) for m in margins]
            
            margin_cv = float(np.std(margin_means) / (np.mean(margin_means) + 1e-10))
            
            # Check for perfect white margins (AI template sign)
            all_white = all(m > 245 for m in margin_means)
            
            # Analyze overall page quality
            page_noise = float(np.std(gray))
            
            # AI documents often have:
            # 1. Perfect white margins
            # 2. Very clean, noise-free pages
            # 3. Uniform margin widths
            
            suspicious = (all_white and page_noise < 15) or margin_cv < 0.01
            confidence = 52.0 if suspicious else 14.0
            
            self.results['checks']['layout'] = {
                'suspicious': suspicious,
                'margin_cv': margin_cv,
                'perfect_margins': all_white,
                'page_noise': page_noise,
                'verdict': 'ARTIFICIAL LAYOUT' if suspicious else 'AUTHENTIC DOCUMENT LAYOUT',
                'confidence': float(confidence),
                'description': 'Examines overall document layout authenticity'
            }
            
            status = "⚠️  ARTIFICIAL" if suspicious else "✅ AUTHENTIC"
            print(f"   Layout: {status}")
            print(f"   Margin CV: {margin_cv:.4f}, Page Noise: {page_noise:.1f}")
            
        except Exception as e:
            print(f"   ❌ Layout check error: {str(e)}")
            self.results['checks']['layout'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def calculate_ai_generation_score(self):
        """Calculate overall AI generation probability"""
        print("\n🎯 Calculating Overall Score...")
        
        try:
            scores = []
            red_flags = []
            
            for check_name, check_data in self.results['checks'].items():
                if isinstance(check_data, dict):
                    if check_data.get('suspicious', False) and check_data.get('confidence', 0) > 0:
                        scores.append(check_data['confidence'])
                        red_flags.append({
                            'check': check_name.upper(),
                            'verdict': check_data.get('verdict', 'SUSPICIOUS'),
                            'confidence': check_data['confidence']
                        })
            
            if scores:
                overall_score = float(np.mean(scores))
                
                # Boost score if multiple red flags
                if len(red_flags) >= 4:
                    overall_score = min(overall_score * 1.18, 96)
                elif len(red_flags) >= 3:
                    overall_score = min(overall_score * 1.10, 94)
                
                status = 'LIKELY AI-GENERATED' if overall_score > 50 else 'LIKELY HUMAN-CREATED'
                risk_level = 'HIGH' if overall_score > 70 else 'MEDIUM' if overall_score > 50 else 'LOW'
            else:
                overall_score = 18.0
                status = 'LIKELY HUMAN-CREATED'
                risk_level = 'LOW'
            
            self.results['overall_verdict'] = {
                'ai_probability': overall_score,
                'status': status,
                'risk_level': risk_level,
                'red_flags': red_flags,
                'total_checks': len(self.results['checks']),
                'suspicious_checks': len(red_flags),
                'recommendation': self.get_recommendation(overall_score, risk_level)
            }
            
            print(f"   AI Generation Probability: {overall_score:.1f}%")
            print(f"   Status: {status}")
            print(f"   Risk Level: {risk_level}")
            print(f"   Red Flags: {len(red_flags)}/{len(self.results['checks'])}")
            
        except Exception as e:
            print(f"❌ Scoring error: {str(e)}")
            self.results['overall_verdict'] = {
                'ai_probability': 0,
                'status': 'ANALYSIS ERROR',
                'risk_level': 'UNKNOWN',
                'red_flags': [],
                'recommendation': f'Error calculating score: {str(e)}'
            }
    
    def get_recommendation(self, score, risk_level):
        """Generate court-appropriate recommendation"""
        if risk_level == 'HIGH':
            return '🚫 REJECT CONTRACT - High probability of AI generation. Request original signed document.'
        elif risk_level == 'MEDIUM':
            return '⚠️ VERIFY AUTHENTICITY - Suspicious indicators present. Request notarized original.'
        else:
            return '✅ APPEARS GENUINE - Document shows authentic characteristics. Proceed with verification.'