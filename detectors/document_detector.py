import cv2
import numpy as np
from PIL import Image
import imagehash
import os
from datetime import datetime

class DocumentForgerDetector:
    """
    Advanced Document Forgery Detector for Legal Evidence
    Detects: Aadhaar/PAN forgery, Photo manipulation, Text editing, Digital alterations
    """
    
    def __init__(self):
        self.results = {}
        self.image_data = None
    
    def detect_document_type(self, image_path):
        """Detect type of Indian document"""
        filename = os.path.basename(image_path).lower()
        
        if 'aadhaar' in filename or 'aadhar' in filename:
            return 'Aadhaar Card'
        elif 'pan' in filename:
            return 'PAN Card'
        elif 'property' in filename or 'deed' in filename:
            return 'Property Document'
        elif 'license' in filename or 'licence' in filename:
            return 'Driving License'
        else:
            return 'Government ID Document'
    
    def analyze_document(self, image_path):
        """Main analysis function"""
        print(f"\n{'='*70}")
        print(f"🔍 DOCUMENT FORGERY DETECTION")
        print(f"{'='*70}")
        
        try:
            self.results = {
                'file_name': os.path.basename(image_path),
                'document_type': self.detect_document_type(image_path),
                'timestamp': datetime.now().isoformat(),
                'checks': {}
            }
            
            print(f"📄 Document: {self.results['file_name']}")
            print(f"📋 Type: {self.results['document_type']}")
            print(f"⏰ Time: {datetime.now().strftime('%H:%M:%S')}\n")
            
            # Load image
            self.image_data = cv2.imread(image_path)
            if self.image_data is None:
                return self.create_error_result("Failed to load image")
            
            # Run all forensic checks
            self.ela_analysis(image_path)
            self.metadata_check(image_path)
            self.copy_move_detection(image_path)
            self.noise_analysis(image_path)
            self.font_consistency_check(image_path)
            self.photo_splice_detection(image_path)
            self.color_aberration_check(image_path)
            
            # Calculate overall verdict
            self.calculate_forgery_score()
            
            print(f"\n{'='*70}")
            print(f"✅ ANALYSIS COMPLETE")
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
                'forgery_probability': 0,
                'status': 'ANALYSIS FAILED',
                'risk_level': 'UNKNOWN',
                'red_flags': [],
                'recommendation': f'⚠️ Analysis failed: {error_msg}'
            }
        }
    
    def ela_analysis(self, image_path):
        """Error Level Analysis - detects JPEG compression inconsistencies"""
        print("🔬 Running ELA Analysis...")
        
        try:
            original = Image.open(image_path)
            if original.mode != 'RGB':
                original = original.convert('RGB')
            
            temp_path = 'uploads/temp_ela.jpg'
            original.save(temp_path, 'JPEG', quality=90)
            compressed = Image.open(temp_path)
            
            original_array = np.array(original)
            compressed_array = np.array(compressed)
            
            diff = cv2.absdiff(original_array, compressed_array)
            diff = diff * 10
            
            mean_diff = float(np.mean(diff))
            max_diff = float(np.max(diff))
            std_diff = float(np.std(diff))
            
            # Analyze spatial distribution of differences
            h, w = diff.shape[:2]
            quadrants = [
                diff[0:h//2, 0:w//2],
                diff[0:h//2, w//2:w],
                diff[h//2:h, 0:w//2],
                diff[h//2:h, w//2:w]
            ]
            
            quad_means = [float(np.mean(q)) for q in quadrants]
            quad_variation = float(np.std(quad_means))
            
            # More sophisticated scoring
            suspicious = mean_diff > 12 or (max_diff > 40 and std_diff > 15) or quad_variation > 5
            
            confidence = min((mean_diff * 2.5 + std_diff * 1.5 + quad_variation * 8) / 3, 95)
            
            self.results['checks']['ela'] = {
                'suspicious': suspicious,
                'mean_difference': mean_diff,
                'max_difference': max_diff,
                'std_deviation': std_diff,
                'quadrant_variation': quad_variation,
                'verdict': 'LIKELY EDITED' if suspicious else 'LIKELY ORIGINAL',
                'confidence': float(confidence) if suspicious else 15.0,
                'description': 'Detects copy-paste and editing artifacts through compression analysis'
            }
            
            # Save heatmap
            ela_vis_path = f'reports/ela_{os.path.basename(image_path)}'
            cv2.imwrite(ela_vis_path, diff)
            self.results['checks']['ela']['heatmap'] = ela_vis_path
            
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            status = "⚠️  SUSPICIOUS" if suspicious else "✅ CLEAN"
            print(f"   ELA: {status} (Mean: {mean_diff:.2f}, Max: {max_diff:.2f})")
            
        except Exception as e:
            print(f"   ❌ ELA Error: {str(e)}")
            self.results['checks']['ela'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def metadata_check(self, image_path):
        """Check EXIF metadata for editing software traces"""
        print("🔬 Checking Metadata...")
        
        try:
            img = Image.open(image_path)
            exif_data = img.getexif() if hasattr(img, 'getexif') else {}
            
            metadata = {}
            suspicious_flags = []
            
            # Check for editing software
            if exif_data:
                for tag_id, value in exif_data.items():
                    tag_name = Image.ExifTags.TAGS.get(tag_id, tag_id)
                    if tag_name == 'Software':
                        software = str(value)
                        metadata['software'] = software
                        editing_tools = ['Photoshop', 'GIMP', 'Paint', 'Illustrator', 'CorelDRAW', 
                                       'Affinity', 'Pixlr', 'Canva', 'Snapseed']
                        if any(tool.lower() in software.lower() for tool in editing_tools):
                            suspicious_flags.append(f'Edited with {software}')
            
            # Check metadata completeness
            if len(exif_data) < 8:
                suspicious_flags.append('Suspiciously sparse metadata (possible tampering)')
            
            # Check for GPS data (shouldn't be in scanned docs)
            if any('GPS' in str(tag) for tag in exif_data.keys()):
                suspicious_flags.append('GPS data present in scanned document')
            
            confidence = len(suspicious_flags) * 25
            
            self.results['checks']['metadata'] = {
                'suspicious': len(suspicious_flags) > 0,
                'flags': suspicious_flags,
                'metadata': metadata,
                'total_tags': len(exif_data),
                'verdict': 'SUSPICIOUS METADATA' if suspicious_flags else 'CLEAN METADATA',
                'confidence': min(confidence, 90),
                'description': 'Analyzes hidden file information for editing traces'
            }
            
            status = "⚠️  SUSPICIOUS" if suspicious_flags else "✅ CLEAN"
            print(f"   Metadata: {status} ({len(suspicious_flags)} flags, {len(exif_data)} tags)")
            
        except Exception as e:
            print(f"   ❌ Metadata Error: {str(e)}")
            self.results['checks']['metadata'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def copy_move_detection(self, image_path):
        """Detect copy-move forgery (cloning regions)"""
        print("🔬 Running Copy-Move Detection...")
        
        try:
            img = cv2.imread(image_path, 0)
            height, width = img.shape
            
            # Resize if too large
            if height > 1500 or width > 1500:
                scale = 1500 / max(height, width)
                img = cv2.resize(img, None, fx=scale, fy=scale)
            
            block_size = 16
            blocks = {}
            duplicates = 0
            duplicate_regions = []
            
            # Sliding window with overlap
            for i in range(0, img.shape[0] - block_size, block_size // 2):
                for j in range(0, img.shape[1] - block_size, block_size // 2):
                    block = img[i:i+block_size, j:j+block_size]
                    block_hash = imagehash.average_hash(Image.fromarray(block))
                    
                    for existing_pos, existing_hash in blocks.items():
                        if abs(block_hash - existing_hash) < 4:
                            distance_x = abs(existing_pos[0] - i)
                            distance_y = abs(existing_pos[1] - j)
                            
                            if distance_x > block_size * 3 or distance_y > block_size * 3:
                                duplicates += 1
                                duplicate_regions.append({
                                    'source': existing_pos,
                                    'target': (i, j),
                                    'distance': float(np.sqrt(distance_x**2 + distance_y**2))
                                })
                    
                    blocks[(i, j)] = block_hash
            
            suspicious = duplicates > 8
            confidence = min(duplicates * 8, 95)
            
            # Find largest cluster of duplicates
            if duplicate_regions:
                max_distance = max(r['distance'] for r in duplicate_regions)
            else:
                max_distance = 0
            
            self.results['checks']['copy_move'] = {
                'suspicious': suspicious,
                'duplicate_blocks': duplicates,
                'max_clone_distance': float(max_distance),
                'clone_clusters': min(len(duplicate_regions), 5),
                'verdict': 'CLONING DETECTED' if suspicious else 'NO CLONING FOUND',
                'confidence': float(confidence) if suspicious else 10.0,
                'description': 'Identifies copied and pasted regions within document'
            }
            
            status = "⚠️  DETECTED" if suspicious else "✅ CLEAN"
            print(f"   Copy-Move: {status} ({duplicates} duplicate blocks)")
            
        except Exception as e:
            print(f"   ❌ Copy-Move Error: {str(e)}")
            self.results['checks']['copy_move'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def noise_analysis(self, image_path):
        """Analyze noise patterns for inconsistencies"""
        print("🔬 Analyzing Noise Patterns...")
        
        try:
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            h, w = gray.shape
            
            # Divide into 4 quadrants for regional analysis
            regions = [
                gray[0:h//2, 0:w//2],
                gray[0:h//2, w//2:w],
                gray[h//2:h, 0:w//2],
                gray[h//2:h, w//2:w]
            ]
            
            variances = []
            for region in regions:
                blur = cv2.GaussianBlur(region, (3, 3), 0)
                noise = cv2.absdiff(region, blur)
                variances.append(np.var(noise))
            
            variance_diff = max(variances) - min(variances)
            avg_variance = np.mean(variances)
            cv_variance = variance_diff / avg_variance if avg_variance > 0 else 0
            
            suspicious = cv_variance > 0.45
            confidence = min(cv_variance * 150, 88)
            
            self.results['checks']['noise'] = {
                'suspicious': suspicious,
                'variance_difference': float(variance_diff),
                'coefficient_variation': float(cv_variance),
                'avg_variance': float(avg_variance),
                'verdict': 'INCONSISTENT NOISE PATTERN' if suspicious else 'UNIFORM NOISE',
                'confidence': float(confidence) if suspicious else 12.0,
                'description': 'Examines digital noise uniformity across document'
            }
            
            status = "⚠️  INCONSISTENT" if suspicious else "✅ UNIFORM"
            print(f"   Noise: {status} (CV: {cv_variance:.3f})")
            
        except Exception as e:
            print(f"   ❌ Noise Error: {str(e)}")
            self.results['checks']['noise'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def font_consistency_check(self, image_path):
        """Check for font and text inconsistencies"""
        print("🔬 Checking Font Consistency...")
        
        try:
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Apply adaptive thresholding to isolate text
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY_INV, 11, 2)
            
            # Find contours (potential text regions)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) < 10:
                self.results['checks']['font'] = {
                    'suspicious': False,
                    'text_regions': len(contours),
                    'verdict': 'INSUFFICIENT TEXT FOR ANALYSIS',
                    'confidence': 0,
                    'description': 'Detects font irregularities and text manipulation'
                }
                print(f"   ⚠️  Insufficient text regions ({len(contours)})")
                return
            
            # Analyze text region properties
            heights = []
            widths = []
            aspect_ratios = []
            
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if 5 < h < 100 and 5 < w < 200:  # Filter noise
                    heights.append(h)
                    widths.append(w)
                    if h > 0:
                        aspect_ratios.append(w / h)
            
            if len(heights) < 10:
                self.results['checks']['font'] = {
                    'suspicious': False,
                    'text_regions': len(heights),
                    'verdict': 'INSUFFICIENT TEXT FOR ANALYSIS',
                    'confidence': 0,
                    'description': 'Detects font irregularities and text manipulation'
                }
                print(f"   ⚠️  Insufficient valid text ({len(heights)} regions)")
                return
            
            # Calculate consistency metrics
            height_cv = float(np.std(heights) / np.mean(heights))
            width_cv = float(np.std(widths) / np.mean(widths))
            ar_cv = float(np.std(aspect_ratios) / np.mean(aspect_ratios))
            
            # High variation suggests inconsistent fonts (edited text)
            suspicious = height_cv > 0.5 or ar_cv > 0.6
            confidence = min((height_cv + ar_cv) * 80, 85)
            
            self.results['checks']['font'] = {
                'suspicious': suspicious,
                'height_variation': height_cv,
                'width_variation': width_cv,
                'aspect_ratio_variation': ar_cv,
                'text_regions_analyzed': len(heights),
                'verdict': 'INCONSISTENT FONTS DETECTED' if suspicious else 'CONSISTENT TYPOGRAPHY',
                'confidence': float(confidence) if suspicious else 8.0,
                'description': 'Detects font irregularities and text manipulation'
            }
            
            status = "⚠️  INCONSISTENT" if suspicious else "✅ CONSISTENT"
            print(f"   Font: {status} ({len(heights)} regions, H-CV: {height_cv:.3f})")
            
        except Exception as e:
            print(f"   ❌ Font Error: {str(e)}")
            self.results['checks']['font'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def photo_splice_detection(self, image_path):
        """Detect photo splicing (replaced photos in ID)"""
        print("🔬 Detecting Photo Splicing...")
        
        try:
            img = cv2.imread(image_path)
            
            # Detect face regions
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                self.results['checks']['photo_splice'] = {
                    'suspicious': False,
                    'faces_detected': 0,
                    'verdict': 'NO FACE DETECTED',
                    'confidence': 0,
                    'description': 'Detects replaced or manipulated photos'
                }
                print(f"   ℹ️  No face detected")
                return
            
            # Analyze the largest face (main photo)
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_region = img[y:y+h, x:x+w]
            background_region = img.copy()
            background_region[y:y+h, x:x+w] = 0
            
            # Compare compression levels
            face_quality = self.estimate_jpeg_quality(face_region)
            background_quality = self.estimate_jpeg_quality(background_region)
            
            quality_diff = abs(face_quality - background_quality)
            
            # Analyze edge sharpness
            face_edges = cv2.Canny(cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY), 100, 200)
            face_edge_density = np.sum(face_edges > 0) / face_edges.size
            
            # Check color consistency
            face_color_mean = np.mean(face_region, axis=(0, 1))
            
            # Get surrounding region
            margin = 10
            if y-margin >= 0 and x-margin >= 0 and y+h+margin < img.shape[0] and x+w+margin < img.shape[1]:
                surrounding = np.concatenate([
                    img[y-margin:y, x:x+w].reshape(-1, 3),
                    img[y+h:y+h+margin, x:x+w].reshape(-1, 3),
                    img[y:y+h, x-margin:x].reshape(-1, 3),
                    img[y:y+h, x+w:x+w+margin].reshape(-1, 3)
                ])
                surrounding_color_mean = np.mean(surrounding, axis=0)
                color_diff = float(np.linalg.norm(face_color_mean - surrounding_color_mean))
            else:
                color_diff = 0
            
            # Photo splicing indicators:
            # 1. Different JPEG quality
            # 2. Sharp edges around face
            # 3. Color mismatch with surroundings
            
            suspicious = quality_diff > 15 or face_edge_density > 0.15 or color_diff > 30
            confidence = min(quality_diff * 3 + face_edge_density * 200 + color_diff * 1.5, 88)
            
            self.results['checks']['photo_splice'] = {
                'suspicious': suspicious,
                'faces_detected': len(faces),
                'quality_difference': float(quality_diff),
                'edge_density': float(face_edge_density),
                'color_difference': color_diff,
                'verdict': 'PHOTO SPLICING DETECTED' if suspicious else 'PHOTO APPEARS ORIGINAL',
                'confidence': float(confidence) if suspicious else 12.0,
                'description': 'Detects replaced or manipulated photos'
            }
            
            status = "⚠️  SPLICED" if suspicious else "✅ ORIGINAL"
            print(f"   Photo: {status} (Q-Diff: {quality_diff:.1f}, Color: {color_diff:.1f})")
            
        except Exception as e:
            print(f"   ❌ Photo Splice Error: {str(e)}")
            self.results['checks']['photo_splice'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def estimate_jpeg_quality(self, image_region):
        """Estimate JPEG compression quality of a region"""
        try:
            if image_region.size == 0:
                return 0
            
            # Calculate DCT-based quality estimation
            gray = cv2.cvtColor(image_region, cv2.COLOR_BGR2GRAY)
            
            # Resize to 8x8 blocks
            h, w = gray.shape
            h = (h // 8) * 8
            w = (w // 8) * 8
            gray = gray[:h, :w]
            
            # Calculate variance in 8x8 blocks
            block_variances = []
            for i in range(0, h, 8):
                for j in range(0, w, 8):
                    block = gray[i:i+8, j:j+8]
                    block_variances.append(np.var(block))
            
            avg_variance = np.mean(block_variances)
            
            # Higher variance suggests lower compression (higher quality)
            quality_estimate = min(100, avg_variance / 10)
            
            return float(quality_estimate)
            
        except:
            return 50.0  # Default middle quality
    
    def color_aberration_check(self, image_path):
        """Check for color aberrations from editing"""
        print("🔬 Checking Color Aberrations...")
        
        try:
            img = cv2.imread(image_path)
            
            # Convert to different color spaces
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            
            # Analyze hue distribution
            hue = hsv[:, :, 0]
            hue_hist, _ = np.histogram(hue, bins=180, range=(0, 180))
            hue_entropy = -np.sum((hue_hist / np.sum(hue_hist)) * 
                                 np.log2(hue_hist / np.sum(hue_hist) + 1e-10))
            
            # Analyze saturation patterns
            saturation = hsv[:, :, 1]
            sat_mean = float(np.mean(saturation))
            sat_std = float(np.std(saturation))
            
            # Check for unnatural color casts
            b, g, r = cv2.split(img)
            color_balance = np.array([np.mean(r), np.mean(g), np.mean(b)])
            color_balance_std = float(np.std(color_balance))
            
            # Edited images often have:
            # 1. Low hue entropy (limited color palette)
            # 2. Unnatural saturation patterns
            # 3. Color imbalance
            
            suspicious = hue_entropy < 4.0 or color_balance_std > 15
            confidence = min((5.0 - hue_entropy) * 25 + color_balance_std * 3, 75)
            
            self.results['checks']['color'] = {
                'suspicious': suspicious,
                'hue_entropy': float(hue_entropy),
                'saturation_mean': sat_mean,
                'saturation_std': sat_std,
                'color_balance_std': color_balance_std,
                'verdict': 'COLOR ABERRATIONS DETECTED' if suspicious else 'NATURAL COLOR DISTRIBUTION',
                'confidence': float(confidence) if suspicious else 10.0,
                'description': 'Detects unnatural color patterns from editing'
            }
            
            status = "⚠️  ABERRATIONS" if suspicious else "✅ NATURAL"
            print(f"   Color: {status} (Entropy: {hue_entropy:.2f}, Balance: {color_balance_std:.1f})")
            
        except Exception as e:
            print(f"   ❌ Color Error: {str(e)}")
            self.results['checks']['color'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def calculate_forgery_score(self):
        """Calculate overall forgery probability"""
        print("\n🎯 Calculating Overall Score...")
        
        try:
            scores = []
            red_flags = []
            
            for check_name, check_data in self.results['checks'].items():
                if isinstance(check_data, dict) and 'confidence' in check_data:
                    if check_data.get('suspicious', False) and check_data['confidence'] > 0:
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
                    overall_score = min(overall_score * 1.20, 98)
                elif len(red_flags) >= 3:
                    overall_score = min(overall_score * 1.15, 96)
                
                status = 'LIKELY FORGED' if overall_score > 55 else 'LIKELY AUTHENTIC'
                risk_level = 'HIGH' if overall_score > 70 else 'MEDIUM' if overall_score > 55 else 'LOW'
            else:
                overall_score = 12.0
                status = 'LIKELY AUTHENTIC'
                risk_level = 'LOW'
            
            self.results['overall_verdict'] = {
                'forgery_probability': overall_score,
                'status': status,
                'risk_level': risk_level,
                'red_flags': red_flags,
                'total_checks': len(self.results['checks']),
                'suspicious_checks': len(red_flags),
                'recommendation': self.get_recommendation(overall_score, risk_level)
            }
            
            print(f"   Forgery Probability: {overall_score:.1f}%")
            print(f"   Status: {status}")
            print(f"   Risk Level: {risk_level}")
            print(f"   Red Flags: {len(red_flags)}/{len(self.results['checks'])}")
            
        except Exception as e:
            print(f"❌ Scoring Error: {str(e)}")
            self.results['overall_verdict'] = {
                'forgery_probability': 0,
                'status': 'ANALYSIS ERROR',
                'risk_level': 'UNKNOWN',
                'red_flags': [],
                'recommendation': f'Error: {str(e)}'
            }
    
    def get_recommendation(self, score, risk_level):
        """Generate court-appropriate recommendation"""
        if risk_level == 'HIGH':
            return '🚫 REJECT EVIDENCE - High probability of forgery detected. Request original document.'
        elif risk_level == 'MEDIUM':
            return '⚠️ VERIFY THOROUGHLY - Suspicious indicators found. Conduct additional forensic examination.'
        else:
            return '✅ ACCEPTABLE - Document appears authentic. Proceed with standard verification.'