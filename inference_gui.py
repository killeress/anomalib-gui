# Anomalib Batch Inference GUI - Gradio Version
# Visual batch inference interface for anomaly detection
#
# Usage:
#   python inference_gui.py
#
# Folder Structure: date/itemID/images.jpg
# Logic: If any image in a folder is detected as anomalous, the entire item is marked as NG

import gradio as gr
import threading
import queue
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Generator, Optional

# =============================================================================
# Import Inference Module
# =============================================================================

from batch_inference import (
    BatchInferencer,
    ItemResult,
    BatchResult,
    export_to_json,
    export_to_csv,
    export_images_csv,
)


# =============================================================================
# GPU Detection
# =============================================================================

def check_gpu_availability():
    """Check GPU availability"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return True, f"✅ CUDA GPU: {gpu_name} ({gpu_memory:.1f} GB)"
        elif hasattr(torch, 'xpu') and torch.xpu.is_available():
            return True, "✅ Intel XPU Available"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return True, "✅ Apple MPS Available"
        else:
            return False, "⚠️ CPU Only (No GPU Acceleration)"
    except Exception as e:
        return False, f"⚠️ GPU Detection Error: {e}"


# =============================================================================
# Inference Manager
# =============================================================================

class InferenceManager:
    """Class for managing the inference workflow"""
    
    def __init__(self):
        self.is_running = False
        self.should_stop = False
        self.inferencer: Optional[BatchInferencer] = None
        self.last_result: Optional[BatchResult] = None
    
    def run_inference(
        self,
        model_path: str,
        input_folder: str,
        threshold: float,
        device: str,
    ) -> Generator:
        """Execute inference workflow"""
        
        self.is_running = True
        self.should_stop = False
        all_logs = []
        
        def add_log(msg):
            timestamp = datetime.now().strftime("%H:%M:%S")
            log_entry = f"[{timestamp}] {msg}"
            all_logs.append(log_entry)
            return "\n".join(all_logs[-50:])  # Keep last 50 lines
        
        try:
            # Validate paths
            model_file = Path(model_path)
            input_dir = Path(input_folder)
            
            if not model_file.exists():
                yield add_log(f"❌ Model file does not exist: {model_path}"), "Error", None, None
                self.is_running = False
                return
            
            if not input_dir.exists():
                yield add_log(f"❌ Folder does not exist: {input_folder}"), "Error", None, None
                self.is_running = False
                return
            
            yield add_log("=" * 50), "Initializing...", None, None
            yield add_log("🔄 Loading model..."), "Loading model...", None, None
            
            # Load model
            self.inferencer = BatchInferencer(
                model_path=model_path,
                device=device,
                threshold=threshold,
            )
            
            yield add_log("✅ Model loaded"), "Scanning folders...", None, None
            
            # Scan folders
            item_folders = []
            for date_folder in sorted(input_dir.iterdir()):
                if date_folder.is_dir():
                    date = date_folder.name
                    for item_folder in sorted(date_folder.iterdir()):
                        if item_folder.is_dir():
                            item_folders.append((date, item_folder))
            
            yield add_log(f"📁 Found {len(item_folders)} item folders"), "Starting inference...", None, None
            
            if not item_folders:
                yield add_log("⚠️ No item folders found"), "Complete", None, None
                yield add_log("Please verify folder structure: date/itemID/image.jpg"), "Complete", None, None
                self.is_running = False
                return
            
            # Run inference
            start_time = datetime.now()
            item_results = []
            total_images = 0
            total_anomalies = 0
            
            for i, (date, item_folder) in enumerate(item_folders):
                if self.should_stop:
                    yield add_log("⚠️ Inference cancelled"), "Cancelled", None, None
                    self.is_running = False
                    return
                
                item_id = item_folder.name
                progress = (i + 1) / len(item_folders) * 100
                status = f"Processing... ({i+1}/{len(item_folders)}) {progress:.0f}%"
                
                yield add_log(f"🔍 Processing: [{date}] {item_id}"), status, None, None
                
                # Inference on single item
                result = self.inferencer.predict_item(item_folder, date=date)
                item_results.append(result)
                total_images += result.total_images
                total_anomalies += result.anomaly_count
                
                # Real-time result
                result_text = "✅ OK" if not result.is_ng else f"⚠️ NG ({result.anomaly_count}/{result.total_images})"
                yield add_log(f"   {result_text}"), status, None, None
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            # Build batch result
            ng_count = sum(1 for p in item_results if p.is_ng)
            ok_count = len(item_results) - ng_count
            
            self.last_result = BatchResult(
                total_items=len(item_results),
                ng_items=ng_count,
                ok_items=ok_count,
                total_images=total_images,
                total_anomalies=total_anomalies,
                start_time=start_time.isoformat(),
                end_time=end_time.isoformat(),
                duration_seconds=duration,
                model_path=str(model_file),
                input_path=str(input_dir),
                item_results=item_results,
            )
            
            # Build result table
            table_data = []
            for item in item_results:
                status_icon = "⚠️ NG" if item.is_ng else "✅ OK"
                table_data.append([
                    item.date,
                    item.item_id,
                    status_icon,
                    f"{item.anomaly_count}/{item.total_images}",
                    f"{item.max_score:.4f}",
                    f"{item.avg_score:.4f}",
                ])
            
            df = pd.DataFrame(table_data, columns=[
                "Date", "Item ID", "Status", "Anomalies/Total", "Max Score", "Avg Score"
            ])
            
            # Build summary
            ng_rate = ng_count / len(item_results) * 100 if item_results else 0
            summary = f"""
## Inference Results Summary

| Metric | Value |
|------|------|
| Total Items | {len(item_results)} |
| NG Items | {ng_count} ({ng_rate:.1f}%) |
| OK Items | {ok_count} |
| Total Images | {total_images} |
| Anomalous Images | {total_anomalies} |
| Processing Time | {duration:.2f} seconds |
"""
            
            yield add_log("=" * 50), "✅ Inference Complete!", df, summary
            yield add_log(f"✅ Inference complete! NG: {ng_count}, OK: {ok_count}"), "✅ Inference Complete!", df, summary
            
        except Exception as e:
            import traceback
            yield add_log(f"❌ Error: {str(e)}"), "Error", None, None
            yield add_log(traceback.format_exc()), "Error", None, None
        
        finally:
            self.is_running = False
    
    def stop(self):
        """Stop inference"""
        self.should_stop = True
    
    def export_results(self, output_dir: str, format_type: str) -> str:
        """Export results"""
        if self.last_result is None:
            return "❌ No results to export"
        
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = f"batch_inference_{timestamp}"
            
            exported = []
            
            if format_type in ("json", "all"):
                json_path = output_path / f"{base_name}.json"
                export_to_json(self.last_result, json_path)
                exported.append(str(json_path))
            
            if format_type in ("csv", "all"):
                csv_path = output_path / f"{base_name}_summary.csv"
                export_to_csv(self.last_result, csv_path)
                exported.append(str(csv_path))
                
                detail_path = output_path / f"{base_name}_details.csv"
                export_images_csv(self.last_result, detail_path)
                exported.append(str(detail_path))
            
            return f"✅ Exported:\n" + "\n".join(f"  - {p}" for p in exported)
            
        except Exception as e:
            return f"❌ Export error: {str(e)}"


# Global inference manager
manager = InferenceManager()


# =============================================================================
# GUI Helper Functions
# =============================================================================

def validate_paths(model_path: str, input_folder: str) -> str:
    """Validate paths"""
    status = []
    
    model_file = Path(model_path)
    if model_file.exists():
        status.append(f"✅ Model: {model_file.name}")
    else:
        status.append(f"❌ Model file does not exist")
    
    input_dir = Path(input_folder)
    if input_dir.exists():
        # Count items
        item_count = 0
        date_count = 0
        for date_folder in input_dir.iterdir():
            if date_folder.is_dir():
                date_count += 1
                for item_folder in date_folder.iterdir():
                    if item_folder.is_dir():
                        item_count += 1
        
        status.append(f"✅ Folder: {date_count} dates, {item_count} items")
    else:
        status.append(f"❌ Folder does not exist")
    
    return "\n".join(status)


def run_inference_wrapper(
    model_path: str,
    input_folder: str,
    threshold: float,
    device: str,
):
    """Wrapper for inference function"""
    for logs, status, table, summary in manager.run_inference(
        model_path=model_path,
        input_folder=input_folder,
        threshold=threshold,
        device=device,
    ):
        yield logs, status, table, summary


def stop_inference():
    """Stop inference"""
    manager.stop()
    return "⏹️ Stop signal sent..."


def export_results(output_dir: str, format_type: str):
    """Export results"""
    return manager.export_results(output_dir, format_type)


# =============================================================================
# Gradio GUI
# =============================================================================

def create_gui():
    """Create Gradio interface"""
    
    gpu_available, gpu_status = check_gpu_availability()
    
    with gr.Blocks(title="Batch Anomaly Inference Tool") as app:
        
        gr.Markdown(
            f"""
            # 🔍 Anomalib Batch Inference Tool
            
            Use trained models for batch anomaly detection on images
            
            **Folder Structure**: `date/itemID/image.jpg`  
            **Logic**: If any image in an item folder is anomalous, the item is marked as NG
            
            **Hardware Status**: {gpu_status}
            """
        )
        
        with gr.Row():
            # =========== Left Side: Settings ===========
            with gr.Column(scale=1):
                
                gr.Markdown("### ⚙️ Inference Settings")
                
                model_path = gr.Textbox(
                    label="Model Path",
                    value="",
                    placeholder="Enter model file path (.pt)",
                    lines=2,
                )
                
                input_folder = gr.Textbox(
                    label="Input Folder",
                    value="",
                    placeholder="Enter folder path (structure: date/itemID/image)",
                    lines=2,
                )
                
                threshold = gr.Slider(
                    label="Anomaly Threshold",
                    minimum=0.0,
                    maximum=1.0,
                    value=0.5,
                    step=0.01,
                    info="Scores above this threshold are classified as anomalous",
                )
                
                device = gr.Radio(
                    label="Compute Device",
                    choices=["auto", "cpu", "cuda"],
                    value="auto",
                )
                
                path_status = gr.Textbox(
                    label="Path Status",
                    interactive=False,
                    lines=2,
                )
                
                gr.Markdown("---")
                
                with gr.Row():
                    run_btn = gr.Button(
                        "🚀 Start Inference",
                        variant="primary",
                        size="lg",
                    )
                    stop_btn = gr.Button(
                        "⏹️ Stop",
                        variant="stop",
                        size="lg",
                    )
                
                inference_status = gr.Textbox(
                    label="Status",
                    value="Ready",
                    interactive=False,
                )
                
                gr.Markdown("---")
                
                # Export settings
                gr.Markdown("### 💾 Export Report")
                
                output_dir = gr.Textbox(
                    label="Export Directory",
                    value="./inference_results",
                    placeholder="Report save location",
                )
                
                export_format = gr.Radio(
                    label="Export Format",
                    choices=["all", "json", "csv"],
                    value="all",
                )
                
                export_btn = gr.Button("📥 Export Results", size="sm")
                
                export_status = gr.Textbox(
                    label="Export Status",
                    interactive=False,
                    lines=3,
                )
            
            # =========== Right Side: Results ===========
            with gr.Column(scale=2):
                
                gr.Markdown("### 📊 Inference Results")
                
                result_summary = gr.Markdown(
                    value="*No inference run yet*"
                )
                
                result_table = gr.Dataframe(
                    label="Results Table",
                    headers=["Date", "Item ID", "Status", "Anomalies/Total", "Max Score", "Avg Score"],
                    row_count=(10, "dynamic"),
                    col_count=(6, "fixed"),
                    interactive=False,
                    wrap=True,
                )
                
                gr.Markdown("---")
                
                gr.Markdown("### 📋 Inference Logs")
                
                inference_logs = gr.Textbox(
                    label="",
                    lines=12,
                    max_lines=15,
                    interactive=False,
                    autoscroll=True,
                )
        
        # =========== Event Bindings ===========
        
        # Validate paths on change
        model_path.change(
            fn=validate_paths,
            inputs=[model_path, input_folder],
            outputs=[path_status],
        )
        
        input_folder.change(
            fn=validate_paths,
            inputs=[model_path, input_folder],
            outputs=[path_status],
        )
        
        # Start inference
        run_btn.click(
            fn=run_inference_wrapper,
            inputs=[model_path, input_folder, threshold, device],
            outputs=[inference_logs, inference_status, result_table, result_summary],
        )
        
        # Stop inference
        stop_btn.click(
            fn=stop_inference,
            outputs=[inference_status],
        )
        
        # Export results
        export_btn.click(
            fn=export_results,
            inputs=[output_dir, export_format],
            outputs=[export_status],
        )
        
        # Validate paths on startup
        app.load(
            fn=validate_paths,
            inputs=[model_path, input_folder],
            outputs=[path_status],
        )
    
    return app


# =============================================================================
# Main Entry
# =============================================================================

if __name__ == "__main__":
    import os
    os.environ["TRUST_REMOTE_CODE"] = "1"
    
    print("=" * 60)
    print("🔍 Anomalib Batch Inference Tool (Gradio Version)")
    print("=" * 60)
    print()
    
    # Get Gradio version
    try:
        gradio_version = gr.__version__
        print(f"📦 Gradio Version: {gradio_version}")
    except:
        print("📦 Gradio Version: Unknown")
    
    print()
    print("Starting GUI...")
    print()
    
    # Clear proxy environment variables that may affect localhost
    for proxy_var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']:
        if proxy_var in os.environ:
            print(f"⚠️ Detected {proxy_var}, clearing to avoid connection issues")
            del os.environ[proxy_var]
    
    app = create_gui()
    
    try:
        app.launch(
            server_name="127.0.0.1",
            server_port=7861,  # Use different port than training GUI
            share=False,
            show_error=True,
        )
    except Exception as e:
        print(f"\n❌ Launch failed: {e}")
        print("\nTrying alternative port...")
        try:
            app.launch(
                server_name="127.0.0.1",
                server_port=7862,
                share=False,
                show_error=True,
            )
        except Exception as e2:
            print(f"\n❌ Still failed: {e2}")
            print("Please verify that ports 7861 and 7862 are not in use")
