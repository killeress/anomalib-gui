# Anomalib Batch Inference Module
# Core inference logic for batch anomaly detection
#
# Folder Structure: date/itemID/images.jpg
# Logic: If any image in a folder is anomalous, the entire item is marked as NG
#
# Usage:
#   from batch_inference import BatchInferencer
#   inferencer = BatchInferencer(model_path="model.pt")
#   result = inferencer.predict_item(folder_path)

import json
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class ImageResult:
    """Inference result for a single image"""
    image_path: str
    image_name: str
    anomaly_score: float
    is_anomaly: bool
    threshold: float = 0.5


@dataclass
class ItemResult:
    """Inference result for a single item (folder)"""
    item_id: str
    date: str
    folder_path: str
    total_images: int
    anomaly_count: int
    is_ng: bool
    max_score: float
    min_score: float
    avg_score: float
    image_results: list = field(default_factory=list)
    
    def to_dict(self, include_images: bool = True) -> dict:
        """Convert to dictionary format"""
        data = {
            "item_id": self.item_id,
            "date": self.date,
            "folder_path": self.folder_path,
            "total_images": self.total_images,
            "anomaly_count": self.anomaly_count,
            "is_ng": self.is_ng,
            "max_score": self.max_score,
            "min_score": self.min_score,
            "avg_score": self.avg_score,
        }
        if include_images:
            data["image_results"] = [
                {
                    "image_name": img.image_name,
                    "anomaly_score": img.anomaly_score,
                    "is_anomaly": img.is_anomaly,
                }
                for img in self.image_results
            ]
        return data


@dataclass
class BatchResult:
    """Batch inference result"""
    total_items: int
    ng_items: int
    ok_items: int
    total_images: int
    total_anomalies: int
    start_time: str
    end_time: str
    duration_seconds: float
    model_path: str
    input_path: str
    item_results: list = field(default_factory=list)
    
    def to_dict(self, include_images: bool = True) -> dict:
        """Convert to dictionary format"""
        return {
            "summary": {
                "total_items": self.total_items,
                "ng_items": self.ng_items,
                "ok_items": self.ok_items,
                "total_images": self.total_images,
                "total_anomalies": self.total_anomalies,
                "start_time": self.start_time,
                "end_time": self.end_time,
                "duration_seconds": self.duration_seconds,
                "model_path": self.model_path,
                "input_path": self.input_path,
            },
            "items": [p.to_dict(include_images) for p in self.item_results],
        }


# =============================================================================
# Batch Inferencer
# =============================================================================

class BatchInferencer:
    """Batch anomaly detection inferencer"""
    
    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        threshold: float = 0.5,
    ):
        """
        Initialize inferencer
        
        Args:
            model_path: Path to model file (.pt file)
            device: Compute device ("auto", "cpu", "cuda")
            threshold: Anomaly detection threshold
        """
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.device = self._get_device(device)
        self.inferencer = self._load_model()
    
    def _get_device(self, device: str) -> str:
        """Get compute device"""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch, 'xpu') and torch.xpu.is_available():
                return "xpu"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device
    
    def _load_model(self):
        """Load model"""
        from anomalib.deploy import TorchInferencer
        
        return TorchInferencer(
            path=str(self.model_path),
            device=self.device,
        )
    
    def predict_image(self, image_path: Path) -> ImageResult:
        """
        Perform inference on a single image
        
        Args:
            image_path: Path to image
            
        Returns:
            ImageResult: Inference result
        """
        # Run inference
        prediction = self.inferencer.predict(image=str(image_path))
        
        # Get anomaly score
        pred_score = float(prediction.pred_score)
        is_anomaly = pred_score >= self.threshold
        
        return ImageResult(
            image_path=str(image_path),
            image_name=image_path.name,
            anomaly_score=pred_score,
            is_anomaly=is_anomaly,
            threshold=self.threshold,
        )
    
    def predict_item(
        self,
        item_folder: Path,
        date: str = "",
        progress_callback=None,
    ) -> ItemResult:
        """
        Perform inference on a single item (folder)
        
        Args:
            item_folder: Path to item folder
            date: Date string (from parent folder)
            progress_callback: Progress callback function (current, total)
            
        Returns:
            ItemResult: Item inference result
        """
        item_folder = Path(item_folder)
        item_id = item_folder.name
        
        # Find all image files
        image_files = []
        for ext in self.SUPPORTED_EXTENSIONS:
            image_files.extend(item_folder.glob(f"*{ext}"))
            image_files.extend(item_folder.glob(f"*{ext.upper()}"))
        
        image_files = sorted(set(image_files))
        
        if not image_files:
            return ItemResult(
                item_id=item_id,
                date=date,
                folder_path=str(item_folder),
                total_images=0,
                anomaly_count=0,
                is_ng=False,
                max_score=0.0,
                min_score=0.0,
                avg_score=0.0,
                image_results=[],
            )
        
        # Inference on all images
        image_results = []
        scores = []
        anomaly_count = 0
        
        for i, image_path in enumerate(image_files):
            result = self.predict_image(image_path)
            image_results.append(result)
            scores.append(result.anomaly_score)
            
            if result.is_anomaly:
                anomaly_count += 1
            
            if progress_callback:
                progress_callback(i + 1, len(image_files))
        
        # Calculate statistics
        max_score = max(scores)
        min_score = min(scores)
        avg_score = sum(scores) / len(scores)
        
        # Determine if NG (any anomaly = NG)
        is_ng = anomaly_count > 0
        
        return ItemResult(
            item_id=item_id,
            date=date,
            folder_path=str(item_folder),
            total_images=len(image_files),
            anomaly_count=anomaly_count,
            is_ng=is_ng,
            max_score=max_score,
            min_score=min_score,
            avg_score=avg_score,
            image_results=image_results,
        )
    
    def predict_batch(
        self,
        root_folder: Path,
        progress_callback=None,
    ) -> BatchResult:
        """
        Batch inference on all items
        
        Expected folder structure: date/itemID/image.jpg
        
        Args:
            root_folder: Root folder path
            progress_callback: Progress callback function (item_index, total_items, item_id)
            
        Returns:
            BatchResult: Batch inference result
        """
        from datetime import datetime
        
        root_folder = Path(root_folder)
        start_time = datetime.now()
        
        # Scan all item folders
        item_folders = []
        for date_folder in sorted(root_folder.iterdir()):
            if date_folder.is_dir():
                date = date_folder.name
                for item_folder in sorted(date_folder.iterdir()):
                    if item_folder.is_dir():
                        item_folders.append((date, item_folder))
        
        # Inference
        item_results = []
        total_images = 0
        total_anomalies = 0
        
        for i, (date, item_folder) in enumerate(item_folders):
            if progress_callback:
                progress_callback(i, len(item_folders), item_folder.name)
            
            result = self.predict_item(item_folder, date=date)
            item_results.append(result)
            total_images += result.total_images
            total_anomalies += result.anomaly_count
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        # Statistics
        ng_count = sum(1 for p in item_results if p.is_ng)
        ok_count = len(item_results) - ng_count
        
        return BatchResult(
            total_items=len(item_results),
            ng_items=ng_count,
            ok_items=ok_count,
            total_images=total_images,
            total_anomalies=total_anomalies,
            start_time=start_time.isoformat(),
            end_time=end_time.isoformat(),
            duration_seconds=duration,
            model_path=str(self.model_path),
            input_path=str(root_folder),
            item_results=item_results,
        )


# =============================================================================
# Result Export
# =============================================================================

def export_to_json(result: BatchResult, output_path: Path, include_images: bool = True):
    """Export result to JSON format"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(include_images), f, indent=2, ensure_ascii=False)


def export_to_csv(result: BatchResult, output_path: Path):
    """Export result to CSV format (item level summary)"""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            "Date",
            "Item ID",
            "Status",
            "Total Images",
            "Anomaly Count",
            "Max Score",
            "Min Score",
            "Avg Score",
            "Folder Path",
        ])
        
        # Data rows
        for item in result.item_results:
            writer.writerow([
                item.date,
                item.item_id,
                "NG" if item.is_ng else "OK",
                item.total_images,
                item.anomaly_count,
                f"{item.max_score:.4f}",
                f"{item.min_score:.4f}",
                f"{item.avg_score:.4f}",
                item.folder_path,
            ])


def export_images_csv(result: BatchResult, output_path: Path):
    """Export result to CSV format (image level details)"""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            "Date",
            "Item ID",
            "Image Name",
            "Anomaly Score",
            "Is Anomaly",
            "Threshold",
        ])
        
        # Data rows
        for item in result.item_results:
            for img in item.image_results:
                writer.writerow([
                    item.date,
                    item.item_id,
                    img.image_name,
                    f"{img.anomaly_score:.4f}",
                    "Yes" if img.is_anomaly else "No",
                    f"{img.threshold:.4f}",
                ])


# =============================================================================
# Command Line Interface
# =============================================================================

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Anomalib Batch Inference Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python batch_inference.py --model model.pt --input ./data

  # With custom threshold
  python batch_inference.py --model model.pt --input ./data --threshold 0.3

  # Export to specific directory
  python batch_inference.py --model model.pt --input ./data --output ./results
        """,
    )
    
    parser.add_argument(
        "--model", "-m",
        required=True,
        help="Path to trained model file (.pt)",
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input folder path (structure: date/itemID/image.jpg)",
    )
    parser.add_argument(
        "--output", "-o",
        default="./inference_results",
        help="Output folder path (default: ./inference_results)",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Anomaly detection threshold (default: 0.5)",
    )
    parser.add_argument(
        "--device", "-d",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device (default: auto)",
    )
    parser.add_argument(
        "--format", "-f",
        choices=["all", "json", "csv"],
        default="all",
        help="Export format (default: all)",
    )
    
    args = parser.parse_args()
    
    # Validate paths
    model_path = Path(args.model)
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return 1
    
    if not input_path.exists():
        print(f"❌ Input folder not found: {input_path}")
        return 1
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("🔍 Anomalib Batch Inference Tool")
    print("=" * 60)
    print()
    print(f"📁 Model: {model_path}")
    print(f"📂 Input: {input_path}")
    print(f"📤 Output: {output_path}")
    print(f"🎯 Threshold: {args.threshold}")
    print(f"💻 Device: {args.device}")
    print()
    
    # Initialize inferencer
    print("🔄 Loading model...")
    inferencer = BatchInferencer(
        model_path=str(model_path),
        device=args.device,
        threshold=args.threshold,
    )
    print(f"✅ Model loaded (Device: {inferencer.device})")
    print()
    
    # Progress callback
    def progress_callback(current, total, item_id):
        print(f"🔍 [{current+1}/{total}] Processing: {item_id}")
    
    # Run inference
    print("🚀 Starting batch inference...")
    print()
    
    result = inferencer.predict_batch(
        root_folder=input_path,
        progress_callback=progress_callback,
    )
    
    print()
    print("=" * 60)
    print("📊 Results Summary")
    print("=" * 60)
    print(f"   Total Items: {result.total_items}")
    print(f"   NG Items: {result.ng_items} ({result.ng_items/result.total_items*100:.1f}%)" if result.total_items > 0 else "   NG Items: 0")
    print(f"   OK Items: {result.ok_items}")
    print(f"   Total Images: {result.total_images}")
    print(f"   Anomalous Images: {result.total_anomalies}")
    print(f"   Processing Time: {result.duration_seconds:.2f} seconds")
    print()
    
    # Export results
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"batch_inference_{timestamp}"
    
    exported = []
    
    if args.format in ("json", "all"):
        json_path = output_path / f"{base_name}.json"
        export_to_json(result, json_path)
        exported.append(json_path)
    
    if args.format in ("csv", "all"):
        csv_path = output_path / f"{base_name}_summary.csv"
        export_to_csv(result, csv_path)
        exported.append(csv_path)
        
        detail_path = output_path / f"{base_name}_details.csv"
        export_images_csv(result, detail_path)
        exported.append(detail_path)
    
    print("💾 Exported files:")
    for path in exported:
        print(f"   - {path}")
    print()
    print("✅ Complete!")
    
    return 0


if __name__ == "__main__":
    exit(main())
