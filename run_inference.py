import os
import time
import json
import argparse
from pathlib import Path
from ultralytics import YOLO

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}

def setup_directories(workspace_dir):
    """Ensure input and output directories exist."""
    input_dir = workspace_dir / "input"
    output_dir = workspace_dir / "output"
    
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return input_dir, output_dir

def process_image(model, img_path, output_dir):
    """Run inference on a single image and save the results."""
    print(f"\n[+] Processing: {img_path.name}")
    
    try:
        # Run inference
        results = model(str(img_path), verbose=False)
        result = results[0]  # Get prediction result for the image
        
        # Save annotated image to output folder
        out_img_path = output_dir / img_path.name
        result.save(filename=str(out_img_path))
        print(f"  -> Saved annotated image to: {out_img_path}")
        
        # Print summary of detections to the console
        if result.boxes is not None and len(result.boxes) > 0:
            print(f"  -> Detections: {len(result.boxes)}")
            for idx, box in enumerate(result.boxes, 1):
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = result.names.get(cls_id, f"class_{cls_id}")
                xyxy = box.xyxy[0].tolist()
                print(f"     {idx}. {cls_name} (Conf: {conf:.2%}) @ {[round(c, 2) for c in xyxy]}")
        else:
            print("  -> No objects detected.")
            
        return True
    except Exception as e:
        print(f"[-] Error processing {img_path.name}: {e}")
        return False

def get_image_files(input_dir):
    """Scan input directory for unique image files, avoiding duplicates on case-insensitive filesystems."""
    image_files = []
    seen = set()
    for ext in IMAGE_EXTENSIONS:
        for pattern in (f"*{ext}", f"*{ext.upper()}"):
            for p in input_dir.glob(pattern):
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    image_files.append(p)
    return image_files

def main():
    parser = argparse.ArgumentParser(description="Run YOLO Inference on images in an input folder and save to output folder.")
    parser.add_argument("--model", type=str, default="best.pt", help="Path to YOLO model checkpoint (default: best.pt)")
    parser.add_argument("--watch", action="store_true", help="Watch the input folder continuously for new images")
    parser.add_argument("--interval", type=float, default=2.0, help="Interval (seconds) to check for new images in watch mode")
    
    args = parser.parse_args()
    
    workspace_dir = Path(__file__).parent.resolve()
    input_dir, output_dir = setup_directories(workspace_dir)
    
    model_path = workspace_dir / args.model
    if not model_path.exists():
        print(f"[-] Model file not found at: {model_path}")
        print("Please place your 'best.pt' file in the workspace directory.")
        return
        
    print(f"[*] Loading model from {model_path}...")
    try:
        model = YOLO(str(model_path))
        print("[+] Model loaded successfully.")
    except Exception as e:
        print(f"[-] Failed to load model: {e}")
        return
        
    print(f"[*] Input folder:  {input_dir}")
    print(f"[*] Output folder: {output_dir}")
    
    if args.watch:
        print(f"\n[*] Starting watch mode (polling every {args.interval}s). Press Ctrl+C to stop.")
        processed_files = set()
        
        # Add files already present in the folder so we don't reprocess them unless modified
        initial_files = get_image_files(input_dir)
        for p in initial_files:
            processed_files.add(p.resolve())
                
        if processed_files:
            print(f"[*] Ignored {len(processed_files)} existing images in the input directory. Watching for new files...")
            
        try:
            while True:
                current_files = get_image_files(input_dir)
                new_files = [f for f in current_files if f.resolve() not in processed_files]
                
                for file_path in new_files:
                    success = process_image(model, file_path, output_dir)
                    if success:
                        processed_files.add(file_path.resolve())
                        
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n[*] Watch mode stopped by user.")
    else:
        # Standard one-time execution mode
        print("\n[*] Scanning input folder for images...")
        image_paths = get_image_files(input_dir)
            
        if not image_paths:
            print("[*] No images found in input folder. Please place some images in:")
            print(f"    {input_dir}")
            return
            
        print(f"[+] Found {len(image_paths)} image(s) to process.")
        success_count = 0
        
        for file_path in image_paths:
            if process_image(model, file_path, output_dir):
                success_count += 1
                
        print(f"\n[+] Completed! Successfully processed {success_count}/{len(image_paths)} images.")
        print(f"[+] Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
