import cv2
import numpy as np
from datetime import datetime
import os

class DeepfakeDetector:
    """
    Advanced Deepfake Video Detector for Legal Evidence
    Detects: Face manipulation, Lighting inconsistencies, Temporal artifacts, Blinking patterns
    """
    
    def __init__(self):
        self.results = {}
        self.frames = []
        self.video_info = {}
    
    def analyze_video(self, video_path):
        """Main video analysis function"""
        print(f"\n{'='*70}")
        print(f"🎥 DEEPFAKE VIDEO DETECTION")
        print(f"{'='*70}")
        
        try:
            self.results = {
                'file_name': os.path.basename(video_path),
                'timestamp': datetime.now().isoformat(),
                'checks': {}
            }
            
            print(f"🎬 Video File: {self.results['file_name']}")
            print(f"⏰ Analysis Time: {datetime.now().strftime('%H:%M:%S')}\n")
            
            # Extract frames from video
            if not self.extract_frames(video_path):
                return self.create_error_result("Failed to extract frames from video")
            
            if len(self.frames) < 5:
                return self.create_error_result("Insufficient frames for analysis")
            
            # Run all detection checks
            self.face_consistency_check()
            self.lighting_consistency_analysis()
            self.temporal_coherence_check()
            self.blinking_pattern_analysis()
            self.color_consistency_check()
            self.edge_artifact_detection()
            self.optical_flow_analysis()
            
            # Calculate overall verdict
            self.calculate_deepfake_score()
            
            print(f"\n{'='*70}")
            print(f"✅ VIDEO ANALYSIS COMPLETE")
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
                'deepfake_probability': 0,
                'status': 'ANALYSIS FAILED',
                'risk_level': 'UNKNOWN',
                'red_flags': [],
                'recommendation': f'⚠️ Analysis failed: {error_msg}'
            }
        }
    
    def extract_frames(self, video_path, max_frames=50):
        """Extract frames from video for analysis"""
        print("📹 Extracting video frames...")
        
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                print("   ❌ Could not open video file")
                return False
            
            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            if total_frames == 0 or fps == 0:
                print("   ❌ Invalid video properties")
                cap.release()
                return False
            
            duration = total_frames / fps
            
            # Store video info
            self.video_info = {
                'total_frames': total_frames,
                'fps': float(fps),
                'duration_seconds': float(duration),
                'resolution': f"{width}x{height}",
                'width': width,
                'height': height
            }
            
            # Sample frames evenly throughout video
            sample_indices = np.linspace(0, total_frames - 1, 
                                        min(max_frames, total_frames), 
                                        dtype=int)
            
            self.frames = []
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    self.frames.append(frame)
                else:
                    print(f"   ⚠️  Could not read frame {idx}")
            
            cap.release()
            
            self.results['video_info'] = self.video_info
            
            print(f"   ✅ Extracted {len(self.frames)} frames from {duration:.1f}s video")
            print(f"   📊 Resolution: {width}x{height} @ {fps:.1f}fps")
            
            return len(self.frames) >= 5
            
        except Exception as e:
            print(f"   ❌ Frame extraction error: {str(e)}")
            return False
    
    def face_consistency_check(self):
        """Analyze face region stability and consistency"""
        print("🔬 Analyzing Face Consistency...")
        
        try:
            # Load face detection cascade
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            
            face_data = []
            frames_with_faces = 0
            face_positions = []
            
            for idx, frame in enumerate(self.frames):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                
                if len(faces) > 0:
                    frames_with_faces += 1
                    # Get largest face (primary subject)
                    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
                    
                    face_data.append({
                        'frame': idx,
                        'size': w * h,
                        'width': w,
                        'height': h,
                        'position': (x + w//2, y + h//2),  # Center point
                        'aspect_ratio': w / h if h > 0 else 0
                    })
                    face_positions.append((x, y))
            
            # Check if we have enough face detections
            if len(face_data) < 5:
                print("   ⚠️  Insufficient face detections for analysis")
                self.results['checks']['face_consistency'] = {
                    'suspicious': False,
                    'faces_detected': len(face_data),
                    'verdict': 'INSUFFICIENT FACE DATA',
                    'confidence': 0,
                    'description': 'Tracks face region stability across frames'
                }
                return
            
            # Analyze face size consistency
            sizes = [f['size'] for f in face_data]
            size_mean = np.mean(sizes)
            size_std = np.std(sizes)
            size_cv = size_std / size_mean if size_mean > 0 else 0
            
            # Analyze position stability
            positions = np.array([f['position'] for f in face_data])
            position_diffs = np.diff(positions, axis=0)
            position_jumps = np.sqrt(np.sum(position_diffs**2, axis=1))
            max_jump = float(np.max(position_jumps))
            avg_jump = float(np.mean(position_jumps))
            
            # Analyze aspect ratio consistency
            aspect_ratios = [f['aspect_ratio'] for f in face_data]
            ar_std = np.std(aspect_ratios)
            ar_cv = ar_std / np.mean(aspect_ratios) if np.mean(aspect_ratios) > 0 else 0
            
            # Detection rate
            detection_rate = frames_with_faces / len(self.frames)
            
            # Deepfakes often have:
            # 1. Unstable face regions (high size variance)
            # 2. Sudden position jumps (poor tracking)
            # 3. Inconsistent aspect ratios (warping artifacts)
            # 4. Lower detection rate (quality issues)
            
            suspicious = (size_cv > 0.25 or 
                         max_jump > 80 or 
                         ar_cv > 0.15 or 
                         detection_rate < 0.7)
            
            confidence = min(
                size_cv * 200 + 
                max_jump * 0.5 + 
                ar_cv * 300 + 
                (1 - detection_rate) * 50,
                92
            ) if suspicious else 15.0
            
            self.results['checks']['face_consistency'] = {
                'suspicious': suspicious,
                'faces_detected': len(face_data),
                'detection_rate': float(detection_rate),
                'size_coefficient_variation': float(size_cv),
                'max_position_jump': max_jump,
                'avg_position_jump': avg_jump,
                'aspect_ratio_variation': float(ar_cv),
                'verdict': 'UNSTABLE FACE TRACKING' if suspicious else 'STABLE FACE REGIONS',
                'confidence': float(confidence),
                'description': 'Tracks face region stability across frames'
            }
            
            status = "⚠️  UNSTABLE" if suspicious else "✅ STABLE"
            print(f"   Face Tracking: {status}")
            print(f"   Detection Rate: {detection_rate:.1%}, Size CV: {size_cv:.3f}, Max Jump: {max_jump:.1f}px")
            
        except Exception as e:
            print(f"   ❌ Face consistency error: {str(e)}")
            self.results['checks']['face_consistency'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def lighting_consistency_analysis(self):
        """Analyze lighting consistency throughout video"""
        print("🔬 Analyzing Lighting Consistency...")
        
        try:
            brightness_values = []
            contrast_values = []
            
            for frame in self.frames:
                # Convert to LAB color space
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l_channel = lab[:, :, 0]
                
                # Calculate brightness and contrast
                brightness = float(np.mean(l_channel))
                contrast = float(np.std(l_channel))
                
                brightness_values.append(brightness)
                contrast_values.append(contrast)
            
            brightness_values = np.array(brightness_values)
            contrast_values = np.array(contrast_values)
            
            # Analyze temporal consistency
            brightness_diffs = np.abs(np.diff(brightness_values))
            contrast_diffs = np.abs(np.diff(contrast_values))
            
            max_brightness_jump = float(np.max(brightness_diffs))
            avg_brightness_jump = float(np.mean(brightness_diffs))
            
            brightness_cv = np.std(brightness_values) / np.mean(brightness_values)
            contrast_cv = np.std(contrast_values) / np.mean(contrast_values)
            
            # Deepfakes often have:
            # 1. Sudden brightness changes (face swapping artifacts)
            # 2. Inconsistent lighting across frames
            # 3. Unnatural contrast patterns
            
            suspicious = (max_brightness_jump > 20 or 
                         brightness_cv > 0.15 or 
                         contrast_cv > 0.25)
            
            confidence = min(
                max_brightness_jump * 2.5 + 
                brightness_cv * 200 + 
                contrast_cv * 150,
                90
            ) if suspicious else 12.0
            
            self.results['checks']['lighting'] = {
                'suspicious': suspicious,
                'max_brightness_jump': max_brightness_jump,
                'avg_brightness_jump': avg_brightness_jump,
                'brightness_cv': float(brightness_cv),
                'contrast_cv': float(contrast_cv),
                'verdict': 'INCONSISTENT LIGHTING' if suspicious else 'CONSISTENT LIGHTING',
                'confidence': float(confidence),
                'description': 'Examines lighting uniformity throughout video'
            }
            
            status = "⚠️  INCONSISTENT" if suspicious else "✅ CONSISTENT"
            print(f"   Lighting: {status}")
            print(f"   Max Jump: {max_brightness_jump:.1f}, Brightness CV: {brightness_cv:.3f}")
            
        except Exception as e:
            print(f"   ❌ Lighting analysis error: {str(e)}")
            self.results['checks']['lighting'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def temporal_coherence_check(self):
        """Check temporal coherence between consecutive frames"""
        print("🔬 Checking Temporal Coherence...")
        
        try:
            frame_differences = []
            
            for i in range(1, len(self.frames)):
                prev_frame = cv2.cvtColor(self.frames[i-1], cv2.COLOR_BGR2GRAY)
                curr_frame = cv2.cvtColor(self.frames[i], cv2.COLOR_BGR2GRAY)
                
                # Resize for faster processing
                prev_small = cv2.resize(prev_frame, (320, 240))
                curr_small = cv2.resize(curr_frame, (320, 240))
                
                # Calculate frame difference
                diff = cv2.absdiff(prev_small, curr_small)
                diff_score = float(np.mean(diff))
                
                frame_differences.append(diff_score)
            
            frame_differences = np.array(frame_differences)
            
            # Analyze difference patterns
            diff_mean = float(np.mean(frame_differences))
            diff_std = float(np.std(frame_differences))
            diff_cv = diff_std / diff_mean if diff_mean > 0 else 0
            
            # Find sudden jumps
            diff_jumps = np.abs(np.diff(frame_differences))
            max_jump = float(np.max(diff_jumps))
            n_large_jumps = int(np.sum(diff_jumps > (np.mean(diff_jumps) + 2*np.std(diff_jumps))))
            
            # Deepfakes may have:
            # 1. Sudden temporal discontinuities
            # 2. High variation in frame differences
            # 3. Irregular motion patterns
            
            suspicious = diff_cv > 1.0 or n_large_jumps > 3
            confidence = min(diff_cv * 40 + n_large_jumps * 15, 85) if suspicious else 18.0
            
            self.results['checks']['temporal'] = {
                'suspicious': suspicious,
                'avg_frame_difference': diff_mean,
                'difference_cv': float(diff_cv),
                'large_jumps_detected': n_large_jumps,
                'max_jump': max_jump,
                'verdict': 'TEMPORAL INCONSISTENCIES' if suspicious else 'SMOOTH TEMPORAL FLOW',
                'confidence': float(confidence),
                'description': 'Examines frame-to-frame motion consistency'
            }
            
            status = "⚠️  INCONSISTENT" if suspicious else "✅ SMOOTH"
            print(f"   Temporal: {status}")
            print(f"   Large Jumps: {n_large_jumps}, CV: {diff_cv:.3f}")
            
        except Exception as e:
            print(f"   ❌ Temporal coherence error: {str(e)}")
            self.results['checks']['temporal'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def blinking_pattern_analysis(self):
        """Analyze eye blinking patterns for naturalness"""
        print("🔬 Analyzing Blinking Patterns...")
        
        try:
            eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml'
            )
            
            eye_detections = []
            
            for frame in self.frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)
                eye_detections.append(len(eyes))
            
            eye_detections = np.array(eye_detections)
            
            # Check if we have enough eye detections
            if len(eye_detections) < 10:
                print("   ⚠️  Insufficient eye detections")
                self.results['checks']['blinking'] = {
                    'suspicious': False,
                    'verdict': 'INSUFFICIENT EYE DATA',
                    'confidence': 0,
                    'description': 'Analyzes natural eye blinking frequency'
                }
                return
            
            # Calculate variance in eye detections
            variance = float(np.var(eye_detections))
            mean_eyes = float(np.mean(eye_detections))
            cv = variance / mean_eyes if mean_eyes > 0 else 0
            
            # Detect blink events (drops in eye count)
            blink_events = 0
            for i in range(1, len(eye_detections)):
                if eye_detections[i] < eye_detections[i-1] - 1:
                    blink_events += 1
            
            # Calculate blink rate (blinks per second)
            duration = self.video_info['duration_seconds']
            blink_rate = blink_events / duration if duration > 0 else 0
            
            # Normal blink rate: 15-20 blinks per minute (0.25-0.33 per second)
            # Deepfakes often have unnatural blinking:
            # - Too few blinks (< 0.15/sec)
            # - Too many blinks (> 0.5/sec)
            # - Very low variance (no blinking)
            
            suspicious = (blink_rate < 0.15 or 
                         blink_rate > 0.5 or 
                         variance < 0.5)
            
            confidence = 50.0 if suspicious else 12.0
            
            self.results['checks']['blinking'] = {
                'suspicious': suspicious,
                'blink_events': int(blink_events),
                'blink_rate': float(blink_rate),
                'eye_detection_variance': variance,
                'avg_eyes_detected': mean_eyes,
                'verdict': 'UNNATURAL BLINKING PATTERN' if suspicious else 'NATURAL BLINKING',
                'confidence': float(confidence),
                'description': 'Analyzes natural eye blinking frequency'
            }
            
            status = "⚠️  UNNATURAL" if suspicious else "✅ NATURAL"
            print(f"   Blinking: {status}")
            print(f"   Blink Rate: {blink_rate:.2f}/sec, Events: {blink_events}")
            
        except Exception as e:
            print(f"   ❌ Blinking analysis error: {str(e)}")
            self.results['checks']['blinking'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def color_consistency_check(self):
        """Check color distribution consistency"""
        print("🔬 Checking Color Consistency...")
        
        try:
            color_means = []
            color_stds = []
            
            for frame in self.frames:
                # Convert to RGB
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Calculate mean and std for each channel
                mean_rgb = np.mean(rgb, axis=(0, 1))
                std_rgb = np.std(rgb, axis=(0, 1))
                
                color_means.append(mean_rgb)
                color_stds.append(std_rgb)
            
            color_means = np.array(color_means)
            color_stds = np.array(color_stds)
            
            # Analyze temporal consistency
            mean_diffs = np.abs(np.diff(color_means, axis=0))
            max_color_jump = float(np.max(mean_diffs))
            avg_color_jump = float(np.mean(mean_diffs))
            
            # Check color balance consistency
            color_cv = np.std(color_means, axis=0) / (np.mean(color_means, axis=0) + 1e-10)
            max_cv = float(np.max(color_cv))
            
            # Deepfakes may have inconsistent color grading
            suspicious = max_color_jump > 15 or max_cv > 0.15
            confidence = min(max_color_jump * 3 + max_cv * 200, 82) if suspicious else 14.0
            
            self.results['checks']['color'] = {
                'suspicious': suspicious,
                'max_color_jump': max_color_jump,
                'avg_color_jump': avg_color_jump,
                'max_color_cv': max_cv,
                'verdict': 'INCONSISTENT COLOR GRADING' if suspicious else 'CONSISTENT COLORS',
                'confidence': float(confidence),
                'description': 'Examines color distribution consistency'
            }
            
            status = "⚠️  INCONSISTENT" if suspicious else "✅ CONSISTENT"
            print(f"   Color: {status}")
            print(f"   Max Jump: {max_color_jump:.1f}, Max CV: {max_cv:.3f}")
            
        except Exception as e:
            print(f"   ❌ Color consistency error: {str(e)}")
            self.results['checks']['color'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def edge_artifact_detection(self):
        """Detect edge artifacts common in deepfakes"""
        print("🔬 Detecting Edge Artifacts...")
        
        try:
            edge_scores = []
            
            for frame in self.frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Apply Canny edge detection
                edges = cv2.Canny(gray, 100, 200)
                
                # Calculate edge density
                edge_density = float(np.sum(edges > 0) / edges.size)
                edge_scores.append(edge_density)
            
            edge_scores = np.array(edge_scores)
            
            # Analyze edge consistency
            edge_mean = float(np.mean(edge_scores))
            edge_std = float(np.std(edge_scores))
            edge_cv = edge_std / edge_mean if edge_mean > 0 else 0
            
            # Find abnormal edge densities
            edge_diffs = np.abs(np.diff(edge_scores))
            max_edge_change = float(np.max(edge_diffs))
            
            # Deepfakes may have:
            # - Inconsistent edge patterns
            # - Sudden changes in edge density
            
            suspicious = edge_cv > 0.3 or max_edge_change > 0.02
            confidence = min(edge_cv * 150 + max_edge_change * 1000, 75) if suspicious else 10.0
            
            self.results['checks']['edges'] = {
                'suspicious': suspicious,
                'avg_edge_density': edge_mean,
                'edge_cv': float(edge_cv),
                'max_edge_change': max_edge_change,
                'verdict': 'EDGE ARTIFACTS DETECTED' if suspicious else 'CLEAN EDGES',
                'confidence': float(confidence),
                'description': 'Detects unnatural edge patterns from manipulation'
            }
            
            status = "⚠️  ARTIFACTS" if suspicious else "✅ CLEAN"
            print(f"   Edges: {status}")
            print(f"   Edge CV: {edge_cv:.3f}, Max Change: {max_edge_change:.4f}")
            
        except Exception as e:
            print(f"   ❌ Edge detection error: {str(e)}")
            self.results['checks']['edges'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def optical_flow_analysis(self):
        """Analyze optical flow for motion inconsistencies"""
        print("🔬 Analyzing Optical Flow...")
        
        try:
            flow_magnitudes = []
            
            prev_gray = cv2.cvtColor(self.frames[0], cv2.COLOR_BGR2GRAY)
            prev_gray = cv2.resize(prev_gray, (320, 240))
            
            for i in range(1, min(len(self.frames), 20)):  # Analyze first 20 frames
                curr_gray = cv2.cvtColor(self.frames[i], cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.resize(curr_gray, (320, 240))
                
                # Calculate optical flow
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, curr_gray, None,
                    0.5, 3, 15, 3, 5, 1.2, 0
                )
                
                # Calculate flow magnitude
                magnitude = np.sqrt(flow[:,:,0]**2 + flow[:,:,1]**2)
                avg_magnitude = float(np.mean(magnitude))
                
                flow_magnitudes.append(avg_magnitude)
                prev_gray = curr_gray
            
            flow_magnitudes = np.array(flow_magnitudes)
            
            # Analyze flow consistency
            flow_mean = float(np.mean(flow_magnitudes))
            flow_std = float(np.std(flow_magnitudes))
            flow_cv = flow_std / flow_mean if flow_mean > 0 else 0
            
            max_flow = float(np.max(flow_magnitudes))
            
            # Deepfakes may have inconsistent motion flow
            suspicious = flow_cv > 1.2 or max_flow > 40
            confidence = min(flow_cv * 40 + max_flow * 1.5, 80) if suspicious else 16.0
            
            self.results['checks']['optical_flow'] = {
                'suspicious': suspicious,
                'avg_flow_magnitude': flow_mean,
                'flow_cv': float(flow_cv),
                'max_flow': max_flow,
                'verdict': 'INCONSISTENT MOTION FLOW' if suspicious else 'NATURAL MOTION',
                'confidence': float(confidence),
                'description': 'Examines motion consistency between frames'
            }
            
            status = "⚠️  INCONSISTENT" if suspicious else "✅ NATURAL"
            print(f"   Optical Flow: {status}")
            print(f"   Flow CV: {flow_cv:.3f}, Max: {max_flow:.1f}")
            
        except Exception as e:
            print(f"   ❌ Optical flow error: {str(e)}")
            self.results['checks']['optical_flow'] = {
                'suspicious': False,
                'verdict': 'ANALYSIS ERROR',
                'confidence': 0,
                'description': f'Error: {str(e)}'
            }
    
    def calculate_deepfake_score(self):
        """Calculate overall deepfake probability"""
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
                    overall_score = min(overall_score * 1.20, 97)
                elif len(red_flags) >= 3:
                    overall_score = min(overall_score * 1.12, 95)
                
                status = 'LIKELY DEEPFAKE' if overall_score > 50 else 'LIKELY AUTHENTIC'
                risk_level = 'HIGH' if overall_score > 70 else 'MEDIUM' if overall_score > 50 else 'LOW'
            else:
                overall_score = 15.0
                status = 'LIKELY AUTHENTIC'
                risk_level = 'LOW'
            
            self.results['overall_verdict'] = {
                'deepfake_probability': overall_score,
                'status': status,
                'risk_level': risk_level,
                'red_flags': red_flags,
                'total_checks': len(self.results['checks']),
                'suspicious_checks': len(red_flags),
                'video_duration': self.video_info.get('duration_seconds', 0),
                'frames_analyzed': len(self.frames),
                'recommendation': self.get_recommendation(overall_score, risk_level)
            }
            
            print(f"   Deepfake Probability: {overall_score:.1f}%")
            print(f"   Status: {status}")
            print(f"   Risk Level: {risk_level}")
            print(f"   Red Flags: {len(red_flags)}/{len(self.results['checks'])}")
            
        except Exception as e:
            print(f"❌ Scoring error: {str(e)}")
            self.results['overall_verdict'] = {
                'deepfake_probability': 0,
                'status': 'ANALYSIS ERROR',
                'risk_level': 'UNKNOWN',
                'red_flags': [],
                'recommendation': f'Error calculating score: {str(e)}'
            }
    
    def get_recommendation(self, score, risk_level):
        """Generate court-appropriate recommendation"""
        if risk_level == 'HIGH':
            return '🚫 REJECT VIDEO - High probability of AI manipulation. Request original footage and metadata.'
        elif risk_level == 'MEDIUM':
            return '⚠️ VERIFY SOURCE - Suspicious indicators detected. Conduct comprehensive forensic examination.'
        else:
            return '✅ APPEARS AUTHENTIC - Video shows natural characteristics. Proceed with standard verification.'
