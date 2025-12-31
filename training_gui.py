# Anomalib Training GUI - Gradio Version
# Visual training interface using Gradio framework
#
# Usage:
#   pip install gradio>=6.0.0
#   python training_gui.py
#
# Note: Requires Gradio 6.0 or higher

import gradio as gr
import threading
import queue
import random
import sys
import io
import re
import time
from pathlib import Path
from datetime import datetime
from typing import Generator


# =============================================================================
# Stdout/Stderr Real-time Capture - For capturing training output
# =============================================================================

class StdoutCapture:
    """Class for real-time capture of stdout/stderr during training"""
    
    def __init__(self, output_queue: queue.Queue, original_stream):
        self.output_queue = output_queue
        self.original_stream = original_stream
        self.buffer = ""
        
    def write(self, text):
        # Write to original stream
        self.original_stream.write(text)
        self.original_stream.flush()
        
        # Add text to buffer
        if text:
            self.buffer += text
            # Check for complete lines or progress updates (\r for tqdm)
            while '\n' in self.buffer or '\r' in self.buffer:
                # Handle \r first (used by tqdm progress bars)
                if '\r' in self.buffer:
                    parts = self.buffer.split('\r')
                    # Process all parts except the last
                    for part in parts[:-1]:
                        if part.strip():
                            self.output_queue.put(part.strip())
                    self.buffer = parts[-1]
                # Handle \n
                if '\n' in self.buffer:
                    parts = self.buffer.split('\n')
                    for part in parts[:-1]:
                        if part.strip():
                            self.output_queue.put(part.strip())
                    self.buffer = parts[-1]
                    break
    
    def flush(self):
        self.original_stream.flush()
        # Flush remaining content in buffer
        if self.buffer.strip():
            self.output_queue.put(self.buffer.strip())
            self.buffer = ""
    
    def isatty(self):
        return False


# =============================================================================
# Tqdm Output Capture - For displaying progress in GUI
# =============================================================================

class TqdmCapture(io.StringIO):
    """Class for capturing tqdm progress bar output"""
    
    def __init__(self, callback=None):
        super().__init__()
        self.callback = callback
        self.last_line = ""
        
    def write(self, text):
        # Filter and capture tqdm progress info
        if text.strip():
            self.last_line = text
            if self.callback and "Selecting Coreset" in text:
                # Parse progress info
                match = re.search(r'(\d+)/(\d+).*?(\d+:\d+:\d+|\d+:\d+)', text)
                if match:
                    current = int(match.group(1))
                    total = int(match.group(2))
                    time_str = match.group(3)
                    percent = (current / total) * 100 if total > 0 else 0
                    self.callback(current, total, percent, time_str)
        return super().write(text)
    
    def flush(self):
        pass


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
# Training Logic
# =============================================================================

class TrainingManager:
    """Class for managing the training workflow"""
    
    def __init__(self):
        self.is_training = False
        self.should_stop = False
        self.results = None
        self.predictions = None
        
    def train(
        self,
        dataset_path: str,
        output_dir: str,
        batch_size: int,
        image_width: int,
        image_height: int,
        enable_tiling: bool,
        tile_size: int,
        stride: int,
    ) -> Generator:
        """Execute training workflow"""
        
        self.is_training = True
        self.should_stop = False
        all_logs = []
        
        def add_log(msg):
            timestamp = datetime.now().strftime("%H:%M:%S")
            log_entry = f"[{timestamp}] {msg}"
            all_logs.append(log_entry)
            return "\n".join(all_logs)
        
        try:
            # Validate path
            dataset_root = Path(dataset_path)
            if not dataset_root.exists():
                yield add_log(f"❌ Error: Dataset path does not exist: {dataset_path}"), "Training Failed"
                self.is_training = False
                return
            
            yield add_log("=" * 50), "Initializing..."
            yield add_log("🔄 Loading Anomalib modules..."), "Loading modules..."
            
            # Lazy load anomalib
            from anomalib.data import Folder
            from anomalib.deploy import ExportType
            from anomalib.engine import Engine
            from anomalib.models import Patchcore
            
            if enable_tiling:
                from anomalib.callbacks import TilerConfigurationCallback
                from anomalib.data.utils.tiler import ImageUpscaleMode
            
            yield add_log("✅ Modules loaded successfully"), "Loading dataset..."
            
            if self.should_stop:
                yield add_log("⚠️ Training cancelled"), "Cancelled"
                self.is_training = False
                return
            
            # Load dataset
            yield add_log(f"📁 Dataset path: {dataset_root.absolute()}"), "Loading dataset..."
            yield add_log(f"📊 Batch Size: {batch_size}"), "Loading dataset..."
            yield add_log(f"📐 Image Size: {image_width} x {image_height}"), "Loading dataset..."
            
            if enable_tiling:
                yield add_log(f"🔲 Tiling enabled: {tile_size}x{tile_size}, Stride: {stride}"), "Loading dataset..."
            
            datamodule = Folder(
                name="training_dataset",
                root=dataset_root,
                normal_dir="train",
                abnormal_dir="test/anormal",
                normal_test_dir="test/normal",
                train_batch_size=batch_size,
                eval_batch_size=batch_size,
                num_workers=0,
            )
            
            # Calculate estimated embedding count
            train_dir = dataset_root / "train"
            train_files = list(train_dir.glob("*.jpg")) + list(train_dir.glob("*.png")) + list(train_dir.glob("*.bmp"))
            num_train_images = len(train_files)
            
            # Patches per image (based on Wide ResNet layer2/layer3 output size)
            patches_per_image = (image_height // 8) * (image_width // 8)
            total_embeddings = num_train_images * patches_per_image
            coreset_size = int(total_embeddings * 0.1)  # Default sampling_ratio = 0.1
            
            yield add_log(f"📷 Training images: {num_train_images}"), "Loading dataset..."
            yield add_log(f"🧩 Patches per image: {patches_per_image}"), "Loading dataset..."
            yield add_log(f"📊 Estimated total embeddings: {total_embeddings:,}"), "Loading dataset..."
            yield add_log(f"🎯 Coreset size (10%): {coreset_size:,}"), "Loading dataset..."
            yield add_log(f"⏱️ Coreset selection will iterate {coreset_size:,} times"), "Loading dataset..."
            
            # Check GPU
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                yield add_log(f"🚀 Using GPU acceleration: {gpu_name}"), "Loading dataset..."
            else:
                yield add_log("⚠️ No GPU detected, using CPU (slower)"), "Loading dataset..."
            
            yield add_log("✅ Dataset loaded successfully"), "Initializing model..."
            
            if self.should_stop:
                yield add_log("⚠️ Training cancelled"), "Cancelled"
                self.is_training = False
                return
            
            # Initialize model
            yield add_log("🧠 Initializing Patchcore model..."), "Initializing model..."
            
            model = Patchcore()
            
            # Set image size
            model.pre_processor = Patchcore.configure_pre_processor(
                image_size=(image_height, image_width),
            )
            
            yield add_log("✅ Model initialized"), "Preparing training..."
            
            # Prepare callbacks
            callbacks = []
            if enable_tiling:
                tiler_callback = TilerConfigurationCallback(
                    enable=True,
                    tile_size=tile_size,
                    stride=stride,
                    mode=ImageUpscaleMode.PADDING,
                )
                callbacks.append(tiler_callback)
                yield add_log("✅ Tiling callback configured"), "Preparing training..."
            
            # Create engine
            output_path = Path(output_dir)
            engine = Engine(
                max_epochs=1,
                default_root_dir=str(output_path),
                callbacks=callbacks if callbacks else None,
            )
            
            if self.should_stop:
                yield add_log("⚠️ Training cancelled"), "Cancelled"
                self.is_training = False
                return
            
            # Start training
            yield add_log("=" * 50), "Training..."
            yield add_log("🚀 Starting training..."), "Training..."
            yield add_log("📊 Real-time progress shown below..."), "Training..."
            
            # Use background thread for training to capture output in real-time
            output_queue = queue.Queue()
            training_error = [None]  # Use list to store error for thread modification
            training_done = threading.Event()
            
            def run_training_thread():
                """Run training in background thread"""
                # Capture stdout and stderr
                old_stdout = sys.stdout
                old_stderr = sys.stderr
                
                try:
                    sys.stdout = StdoutCapture(output_queue, old_stdout)
                    sys.stderr = StdoutCapture(output_queue, old_stderr)
                    
                    engine.fit(datamodule=datamodule, model=model)
                    
                except Exception as e:
                    training_error[0] = e
                finally:
                    # Ensure all output is flushed
                    if hasattr(sys.stdout, 'flush'):
                        sys.stdout.flush()
                    if hasattr(sys.stderr, 'flush'):
                        sys.stderr.flush()
                    
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr
                    training_done.set()
            
            # Start training thread
            training_thread = threading.Thread(target=run_training_thread, daemon=True)
            training_thread.start()
            
            # Monitor output in real-time and yield to Gradio
            last_progress_line = ""
            while not training_done.is_set() or not output_queue.empty():
                try:
                    # Check output every 100ms
                    try:
                        line = output_queue.get(timeout=0.1)
                        
                        # Parse Coreset selection progress
                        if "Selecting Coreset" in line:
                            match = re.search(r'(\d+)/(\d+)', line)
                            if match:
                                current = int(match.group(1))
                                total = int(match.group(2))
                                percent = (current / total) * 100 if total > 0 else 0
                                progress_status = f"Training... ({current:,}/{total:,} = {percent:.1f}%)"
                                last_progress_line = f"🔄 Coreset: {current:,}/{total:,} ({percent:.1f}%)"
                                yield add_log(last_progress_line), progress_status
                        elif "Epoch" in line or "train" in line.lower():
                            yield add_log(f"📈 {line}"), "Training..."
                        elif line.strip() and not line.startswith(' '):
                            # Show other important output (avoid over-refreshing)
                            yield add_log(f"   {line}"), "Training..."
                            
                    except queue.Empty:
                        pass
                    
                    # Check if should stop
                    if self.should_stop:
                        yield add_log("⚠️ Waiting for training to stop..."), "Cancelling..."
                        
                except Exception as e:
                    yield add_log(f"⚠️ Output capture error: {e}"), "Training..."
            
            # Wait for thread to complete
            training_thread.join(timeout=5)
            
            # Check for training errors
            if training_error[0]:
                raise training_error[0]
            
            yield add_log("✅ Training completed!"), "Testing..."
            
            if self.should_stop:
                yield add_log("⚠️ Cancelled after training, skipping test"), "Cancelled"
                self.is_training = False
                return
            
            # Test
            yield add_log("=" * 50), "Testing..."
            yield add_log("📊 Testing model performance..."), "Testing..."
            
            test_results = engine.test(datamodule=datamodule, model=model)
            self.results = test_results
            
            if test_results:
                yield add_log("📈 Test Results:"), "Testing..."
                for result in test_results:
                    for key, value in result.items():
                        if isinstance(value, float):
                            yield add_log(f"   {key}: {value:.4f}"), "Testing..."
                        else:
                            yield add_log(f"   {key}: {value}"), "Testing..."
            
            yield add_log("✅ Testing completed!"), "Exporting model..."
            
            # Export model
            yield add_log("=" * 50), "Exporting model..."
            yield add_log("💾 Exporting PyTorch model..."), "Exporting model..."
            
            engine.export(model=model, export_type=ExportType.TORCH)
            
            yield add_log("✅ PyTorch model exported"), "Exporting model..."
            
            # Try to export OpenVINO
            try:
                yield add_log("💾 Exporting OpenVINO model..."), "Exporting model..."
                engine.export(model=model, export_type=ExportType.OPENVINO)
                yield add_log("✅ OpenVINO model exported"), "Complete!"
            except Exception as e:
                yield add_log(f"⚠️ OpenVINO export skipped: {str(e)[:50]}..."), "Complete!"
            
            # Complete
            yield add_log("=" * 50), "Complete!"
            yield add_log("🎉 Training workflow completed!"), "✅ Training Complete!"
            yield add_log(f"📂 Model saved to: {output_path.absolute()}"), "✅ Training Complete!"
            
        except Exception as e:
            yield add_log(f"❌ Training error: {str(e)}"), "Training Failed"
            import traceback
            yield add_log(traceback.format_exc()), "Training Failed"
        
        finally:
            self.is_training = False
    
    def stop(self):
        """Stop training"""
        self.should_stop = True


# Global training manager
trainer = TrainingManager()


# =============================================================================
# Helper Functions
# =============================================================================

def get_dataset_preview(dataset_path: str) -> list:
    """Get dataset preview images"""
    dataset_root = Path(dataset_path)
    images = []
    
    # Search for training images
    train_dir = dataset_root / "train"
    if train_dir.exists():
        image_files = list(train_dir.glob("*.jpg")) + \
                      list(train_dir.glob("*.png")) + \
                      list(train_dir.glob("*.bmp"))
        
        # Randomly select up to 6 images
        if image_files:
            sample_files = random.sample(image_files, min(6, len(image_files)))
            images = [str(f) for f in sample_files]
    
    return images if images else None


def validate_dataset(dataset_path: str) -> str:
    """Validate dataset structure"""
    dataset_root = Path(dataset_path)
    
    if not dataset_root.exists():
        return "❌ Path does not exist"
    
    train_dir = dataset_root / "train"
    test_abnormal = dataset_root / "test" / "anormal"
    test_normal = dataset_root / "test" / "normal"
    
    status = []
    
    if train_dir.exists():
        train_count = len(list(train_dir.glob("*.*")))
        status.append(f"✅ train/: {train_count} files")
    else:
        status.append("❌ train/ directory not found")
    
    if test_abnormal.exists():
        abnormal_count = len(list(test_abnormal.glob("*.*")))
        status.append(f"✅ test/anormal/: {abnormal_count} files")
    else:
        status.append("⚠️ test/anormal/ directory not found")
    
    if test_normal.exists():
        normal_count = len(list(test_normal.glob("*.*")))
        status.append(f"✅ test/normal/: {normal_count} files")
    else:
        status.append("⚠️ test/normal/ directory not found")
    
    return "\n".join(status)


def run_training(
    dataset_path: str,
    output_dir: str,
    batch_size: int,
    image_width: int,
    image_height: int,
    enable_tiling: bool,
    tile_size: int,
    stride: int,
):
    """Wrapper function for Gradio training"""
    for logs, status in trainer.train(
        dataset_path=dataset_path,
        output_dir=output_dir,
        batch_size=int(batch_size),
        image_width=int(image_width),
        image_height=int(image_height),
        enable_tiling=enable_tiling,
        tile_size=int(tile_size),
        stride=int(stride),
    ):
        yield logs, status


def stop_training():
    """Stop training"""
    trainer.stop()
    return "⏹️ Stop signal sent..."


def refresh_preview(dataset_path: str):
    """Refresh dataset preview"""
    return get_dataset_preview(dataset_path), validate_dataset(dataset_path)


def toggle_tiling(enable: bool):
    """Toggle tiling settings visibility"""
    return gr.update(visible=enable), gr.update(visible=enable)


# =============================================================================
# GUI Interface - Gradio 6.x Compatible
# =============================================================================

def create_gui():
    """Create Gradio interface (Gradio 6.x compatible)"""
    
    # Check GPU
    gpu_available, gpu_status = check_gpu_availability()
    
    with gr.Blocks() as app:
        
        gr.Markdown(
            f"""
            # 🔬 Anomalib Training Tool
            
            Visual anomaly detection model training interface
            
            **Hardware Status**: {gpu_status}
            """
        )
        
        with gr.Row():
            # =========== Left Side: Settings ===========
            with gr.Column(scale=1):
                
                # Dataset settings
                gr.Markdown("### 📁 Dataset Settings")
                
                dataset_path = gr.Textbox(
                    label="Dataset Path",
                    value="./my_dataset",
                    placeholder="Enter dataset root directory path",
                )
                
                output_dir = gr.Textbox(
                    label="Output Directory",
                    value="./results",
                    placeholder="Model save location",
                )
                
                dataset_status = gr.Textbox(
                    label="Dataset Status",
                    interactive=False,
                    lines=3,
                )
                
                refresh_btn = gr.Button("🔄 Refresh Preview", size="sm")
                
                gr.Markdown("---")
                
                # Training parameters
                gr.Markdown("### ⚙️ Training Parameters")
                
                batch_size = gr.Slider(
                    label="Batch Size",
                    minimum=1,
                    maximum=32,
                    value=8,
                    step=1,
                )
                
                with gr.Row():
                    image_width = gr.Number(
                        label="Image Width",
                        value=256,
                        minimum=64,
                        maximum=1024,
                    )
                    image_height = gr.Number(
                        label="Image Height",
                        value=256,
                        minimum=64,
                        maximum=1024,
                    )
                
                gr.Markdown("---")
                
                # Tiling settings
                enable_tiling = gr.Checkbox(
                    label="🔲 Enable Tiling (Large Image Processing)",
                    value=False,
                )
                
                tile_size = gr.Slider(
                    label="Tile Size",
                    minimum=64,
                    maximum=512,
                    value=256,
                    step=32,
                    visible=False,
                )
                
                stride = gr.Slider(
                    label="Stride",
                    minimum=32,
                    maximum=256,
                    value=128,
                    step=32,
                    visible=False,
                )
                
                # Tiling toggle event
                enable_tiling.change(
                    fn=toggle_tiling,
                    inputs=[enable_tiling],
                    outputs=[tile_size, stride],
                )
            
            # =========== Right Side: Monitoring ===========
            with gr.Column(scale=2):
                
                # Training control
                gr.Markdown("### 🎮 Training Control")
                
                with gr.Row():
                    train_btn = gr.Button(
                        "🚀 Start Training",
                        variant="primary",
                        size="lg",
                    )
                    stop_btn = gr.Button(
                        "⏹️ Stop",
                        variant="stop",
                        size="lg",
                    )
                
                training_status = gr.Textbox(
                    label="Status",
                    value="Ready",
                    interactive=False,
                )
                
                # Progress info area
                gr.Markdown("### 📊 Training Progress")
                
                progress_info = gr.Textbox(
                    label="Coreset Selection Progress",
                    value="Not started",
                    interactive=False,
                    lines=2,
                )
                
                gr.Markdown("""
                💡 **Note**: Coreset selection is the most time-consuming step in PatchCore algorithm.
                The progress numbers show `selected/total`, and estimated time is based on current processing speed.
                """)
                
                gr.Markdown("---")
                
                # Training logs
                gr.Markdown("### 📋 Training Logs")
                
                training_logs = gr.Textbox(
                    label="",
                    lines=15,
                    max_lines=20,
                    interactive=False,
                    autoscroll=True,
                )
                
                gr.Markdown("---")
                
                # Dataset preview
                gr.Markdown("### 🖼️ Dataset Preview")
                
                preview_gallery = gr.Gallery(
                    label="Training Image Samples",
                    columns=6,
                    rows=1,
                    height=150,
                    object_fit="contain",
                )
        
        # =========== Event Bindings ===========
        
        # Refresh preview
        refresh_btn.click(
            fn=refresh_preview,
            inputs=[dataset_path],
            outputs=[preview_gallery, dataset_status],
        )
        
        # Auto-validate on path change
        dataset_path.change(
            fn=validate_dataset,
            inputs=[dataset_path],
            outputs=[dataset_status],
        )
        
        # Start training
        train_btn.click(
            fn=run_training,
            inputs=[
                dataset_path,
                output_dir,
                batch_size,
                image_width,
                image_height,
                enable_tiling,
                tile_size,
                stride,
            ],
            outputs=[training_logs, training_status],
        )
        
        # Stop training
        stop_btn.click(
            fn=stop_training,
            outputs=[training_status],
        )
        
        # Validate dataset on startup
        app.load(
            fn=lambda p: (validate_dataset(p), get_dataset_preview(p)),
            inputs=[dataset_path],
            outputs=[dataset_status, preview_gallery],
        )
    
    return app


# =============================================================================
# Main Entry
# =============================================================================

if __name__ == "__main__":
    import os
    
    print("=" * 60)
    print("🔬 Anomalib Training Tool (Gradio Version)")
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
            server_port=7860,
            share=False,
            show_error=True,
        )
    except Exception as e:
        print(f"\n❌ Launch failed: {e}")
        print("\nPossible solutions:")
        print("  1. Check if firewall is blocking Python")
        print("  2. Check if proxy settings are blocking localhost")
        print("  3. Try using a different port: modify server_port=8080")
        print()
