# 🔬 Anomalib GUI - 中文說明

Anomalib 視覺化訓練與推論介面

## ✨ 功能特色

- **訓練介面** - 視覺化訓練 PatchCore 異常檢測模型
- **推論介面** - 批次推論工具，適用於面板/產品檢測
- **即時日誌** - 監控訓練進度與即時輸出
- **GPU 支援** - 自動偵測 CUDA、Intel XPU、Apple MPS
- **Tiling 支援** - 處理大圖的分塊功能
- **匯出選項** - 將推論結果匯出為 JSON 或 CSV

## 🚀 快速開始

### 前置需求

- Python 3.8 或更高版本
- 已安裝 [Anomalib](https://github.com/openvinotoolkit/anomalib)

### 安裝

```bash
# 複製專案
git clone https://github.com/YOUR_USERNAME/anomalib-gui.git
cd anomalib-gui

# 安裝依賴
pip install -r requirements.txt
```

### 使用方式

#### 訓練介面

```bash
python training_gui.py
```

開啟網頁介面 `http://localhost:7860`：
- 設定資料集路徑與輸出目錄
- 調整 batch size 與圖片尺寸
- 啟用 Tiling 處理大圖
- 即時監控訓練進度

#### 推論介面

```bash
python inference_gui.py
```

開啟網頁介面 `http://localhost:7861`：
- 載入訓練好的模型 (.pt 檔案)
- 批次處理圖片資料夾
- 設定異常閾值
- 匯出結果為 JSON/CSV

## 📁 資料集結構

請準備以下資料夾結構：

```
my_dataset/
├── train/              # 正常訓練圖片
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
└── test/
    ├── anormal/        # 異常測試圖片
    │   ├── defect001.jpg
    │   └── ...
    └── normal/         # 正常測試圖片
        ├── normal001.jpg
        └── ...
```

## ⚙️ 可配置參數

### 訓練參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| 資料集路徑 | 訓練資料根目錄 | `./my_dataset` |
| 輸出目錄 | 模型儲存位置 | `./results` |
| Batch Size | 訓練批次大小 | 8 |
| 圖片寬度 | 輸入圖片寬度 | 256 |
| 圖片高度 | 輸入圖片高度 | 256 |
| 啟用 Tiling | 大圖處理模式 | 關閉 |
| Tile Size | 分塊大小 (Tiling) | 256 |
| Stride | 步幅 (Tiling) | 128 |

### 推論參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| 模型路徑 | 訓練好的模型檔案 (.pt) | - |
| 資料夾路徑 | 待推論的圖片資料夾 | - |
| 異常閾值 | 判定異常的閾值 (0.0-1.0) | 0.5 |
| 運算裝置 | 使用的裝置 (auto/cpu/cuda) | auto |

## 📋 推論資料夾結構

批次推論時，請按以下結構整理圖片：

```
input_folder/
├── 2024-01-01/           # 日期資料夾
│   ├── Item_001/        # 項目 ID
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── Item_002/
│       └── ...
└── 2024-01-02/
    └── ...
```

**判斷邏輯**: 只要項目資料夾中有任一張圖片被判定為異常，該項目即標記為 NG。

## 📝 注意事項

- 訓練時請確保有足夠的 GPU 記憶體（記憶體不足請降低 Batch Size）
- 啟用 Tiling 模式會增加記憶體使用量，建議降低 Batch Size
- 首次執行可能需要下載預訓練模型

## 📄 授權

本專案採用 Apache License 2.0 授權 - 詳見 [LICENSE](LICENSE) 檔案。

## 🙏 致謝

- [Anomalib](https://github.com/openvinotoolkit/anomalib) - 核心異常檢測函式庫
- [Gradio](https://gradio.app/) - 網頁介面框架
- [PatchCore](https://arxiv.org/abs/2106.08265) - 異常檢測演算法
