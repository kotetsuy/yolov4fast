# YOLOv4-tiny 416×416 の Ryzen AI NPU 評価

## Darknet 重みから FP32 TorchScript と FP32 ONNX を生成する

Darknet 公式の COCO 80クラス学習済み重みを FP32 の TorchScript `models/yolov4-tiny-fp32.pt` に保存し、そのファイルを読み込んで Opset 17 の `models/yolov4-tiny-fp32.onnx` に変換した。ONNX Checker を通過し、3種類の入力で PyTorch と ONNX Runtime CPU の出力を比較した最大絶対誤差は `3.53×10⁻⁵` だった。 [Darknet 公式重み](https://github.com/AlexeyAB/darknet/releases/tag/darknet_yolo_v4_pre)

リポジトリのルートで実行する。PyTorch、NumPy、ONNX、CPU 版 ONNX Runtime を導入した Python 3.12 環境を使う。変換と検証は CPU で行う。 [FP32 変換スクリプト](scripts/export.py)

```bash
darknet_dir="$PWD/outputs/yolov4-darknet"
mkdir -p "$darknet_dir"

curl -fL https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg \
  -o "$darknet_dir/yolov4-tiny.cfg"
curl -fL https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights \
  -o "$darknet_dir/yolov4-tiny.weights"

python scripts/export.py \
  --cfg "$darknet_dir/yolov4-tiny.cfg" \
  --weights "$darknet_dir/yolov4-tiny.weights" \
  --output-dir models
```

`export.py` は `.cfg` に沿って PyTorch モデルを構成し、`.weights` のパラメーターを読み込む。TorchScript の `.pt` を保存してから `torch.jit.load` で再読込し、そのモデルを FP32 ONNX に変換する。既存の `.pt` または ONNX がある場合は、新しい `--output-dir` を指定する。

### 入出力

入力 `images` は FP32 NCHW `[1, 3, 416, 416]` 固定で、画像を416×416にリサイズし、RGB、値域0–1に変換する。出力は FP32 の検出ヘッド `head_stride32`（`[1, 255, 13, 13]`）と `head_stride16`（`[1, 255, 26, 26]`）。CPU 側で Darknet のアンカーを使って座標を復元し、各アンカーの最高スコアのクラスを選んでクラス別 NMS を適用する。

## NPU の評価環境と実測結果

2026年12月10日に、Ryzen AI MAX+ 395 の Strix Halo NPU で YOLOv4-tiny の BF16、A8W8、A16W8 を評価した。Ryzen AI Software 1.9.0、ONNX Runtime Vitis AI 1.30.0、XRT 2.26.89、Python 3.12.13 を使用した。量子化には AMD Quark 0.11.2 を使用した。

### 精度と性能

| モデル | COCO AP@[.50:.95] | AP の FP32 比 | AP50 | AP50 の FP32 比 | 前後処理込み FPS | 推論単体 FPS | NPU サブグラフ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 CPU 基準 | 21.28% | 100.00% | 39.39% | 100.00% | — | — | — |
| BF16 NPU | 21.18% | 99.50% | 39.30% | 99.76% | 129.80 | 155.11 | 1 |
| A8W8 NPU、畳み込み分割版 | 17.56% | 82.53% | 35.91% | 91.16% | 183.15 | 206.14 | 2 |
| A16W8 NPU、改善前の畳み込み分割版 | 5.61% | 26.36% | 12.89% | 32.72% | 169.04 | 184.13 | 2 |
| A16W8 NPU、量子化境界を保持 | 19.18% | **90.13%** | 37.88% | 96.16% | 29.10 | 29.71 | 20 |

精度は COCO val2017 全5,000枚で測定した。FP32 比は丸め前の各 AP を対応する FP32 CPU の AP で割った値である。性能測定では `~/yolotest/calib2/c000.jpg` をメモリに読み込み、batch=1、ウォームアップ100回、計測1,000回で同期推論した。前後処理込み FPS にはリサイズ、色変換、正規化、推論、座標デコード、NMS を含む。精度評価の信頼度しきい値は0.01、速度測定は0.25、NMS の IoU しきい値は共に0.65とした。

SDK のコンパイルログと XRT の完了カウンターで各モデルの NPU 実行を確認した。ORT プロファイルでは、改善版 A16W8 の19個の LeakyReLU が CPU EP に配置された。改善版の FPS には、この CPU 処理と NPU サブグラフ間の実行時間が含まれる。 [全モデルの測定結果](results/ryzenai-1.9.0/summary.json) · [A16W8 の改善前後](results/ryzenai-1.9.0/a16w8-improvement.json)

## NPU モデルの生成

校正には `~/yolotest/calib_images` と `~/yolotest/calib2` の画像を SHA-256 で重複排除した82枚を使った。BF16 は元の FP32 ONNX を SDK で直接コンパイルした。A8W8 は第18層の畳み込みを出力チャネル方向に2分割してから Quark の A8W8 プリセットを適用した。分割前後の FP32 出力は3種類の入力で一致した。

改善版 A16W8 では、Quark の A16W8 プリセットで畳み込みと LeakyReLU の間の QDQ（QuantizeLinear と DequantizeLinear）を保持した。ONNX グラフの全21畳み込みについて、活性化が INT16、重みが INT8 であることを確認した。改善版は元の FP32 ONNX から生成した。 [変換スクリプト](benchmarks/build_yolov4_npu.py)

### `build_yolov4_npu.py` のサブコマンド

| サブコマンド | 入力 | 処理と出力 |
| --- | --- | --- |
| `split-conv18` | `export.py` が作成した FP32 ONNX | 第18層の畳み込みを128出力チャネルずつの2本に分け、出力を元の順序で連結した FP32 ONNX を保存する。今回の A8W8 評価ではこの ONNX を量子化した。 |
| `quantize` | FP32 ONNX と校正マニフェスト | AMD Quark の `--precision a8w8` または `--precision a16w8` で校正し、QDQ ONNX を保存する。改善版 A16W8 を生成するには `--keep-conv-leaky-qdq` を指定する。 |
| `compile` | FP32 または QDQ ONNX と試験画像 | Ryzen AI SDK の Vitis AI EP でコンパイルし、試験画像を1枚推論して、EP コンテキストを埋め込んだ ONNX を保存する。BF16 は FP32 ONNX を渡す。A8W8 と A16W8 は `quantize` の出力を渡す。 |

各サブコマンドに `--model` と `--output` を指定する。`quantize` には `yolov4_tiny.py calibration` が生成する `manifest.json` を `--calibration` で渡す。`compile` には初回推論に使う画像を `--image` で渡す。

下表のファイルは `models/ryzenai-1.9.0/` にある。`*-ctx.onnx` は環境に合わせて生成した埋め込み EP コンテキストである。

| 形式 | 量子化済み ONNX | NPU 実行用 ONNX |
| --- | --- | --- |
| BF16 | 入力は `models/yolov4-tiny-fp32.onnx` | `yolov4-tiny-bf16-ctx.onnx` |
| A8W8 | `yolov4-tiny-split18-a8w8.onnx` | `yolov4-tiny-split18-a8w8-ctx.onnx` |
| A16W8 | `yolov4-tiny-a16w8-preserve-qdq.onnx` | `yolov4-tiny-a16w8-preserve-qdq-ctx.onnx` |

### 改善版 A16W8 の再生成と測定

リポジトリのルートで実行する。Quark 環境で校正テンソルと量子化済み ONNX を生成する。既存の出力と衝突しないよう、以下の例では `outputs/yolov4-repeat/` を使う。

```bash
quant_py="$HOME/yolotest/.venv-quant/bin/python"
work_dir="$PWD/outputs/yolov4-repeat"
"$quant_py" benchmarks/yolov4_tiny.py calibration \
  --images "$HOME/yolotest/calib_images" "$HOME/yolotest/calib2" \
  --output "$work_dir/calibration"
"$quant_py" benchmarks/build_yolov4_npu.py quantize \
  --model models/yolov4-tiny-fp32.onnx --precision a16w8 --keep-conv-leaky-qdq \
  --calibration "$work_dir/calibration/manifest.json" \
  --output "$work_dir/yolov4-tiny-a16w8-preserve-qdq.onnx"
```

Ryzen AI Software 1.9.0 の環境でコンパイルと測定を行う。COCO 評価には `pycocotools` が必要で、今回の環境では作業フォルダの `.deps-coco` に配置した。

```bash
source /opt/xilinx/xrt/setup.sh
source "$HOME/ryzenai_1_9/venv/bin/activate"
python_lib="$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
export LD_LIBRARY_PATH="$python_lib:/opt/xilinx/xrt/lib:/lib/x86_64-linux-gnu:$RYZEN_AI_INSTALLATION_PATH/onnxruntime/lib:$RYZEN_AI_INSTALLATION_PATH/lib/python3.12/site-packages/lnx64.o/tools/peano/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD/.deps-coco${PYTHONPATH:+:$PYTHONPATH}"

image="$HOME/yolotest/calib2/c000.jpg"
coco_dir="$HOME/yolofast/datasets/coco"
context="$work_dir/yolov4-tiny-a16w8-preserve-qdq-ctx.onnx"

python benchmarks/build_yolov4_npu.py compile \
  --model "$work_dir/yolov4-tiny-a16w8-preserve-qdq.onnx" \
  --image "$image" --output "$context"

python benchmarks/yolov4_tiny.py evaluate --backend npu --model "$context" \
  --images "$coco_dir/val2017" \
  --annotations "$coco_dir/annotations/instances_val2017.json" \
  --output "$work_dir/a16w8-coco.json"

python benchmarks/yolov4_tiny.py benchmark --backend npu --model "$context" \
  --image "$image" --warmup 100 --runs 1000 \
  --output "$work_dir/a16w8-benchmark.json"
```

## Ryzen AI Software 1.8.0 を使う場合

本ページの YOLOv4-tiny の実測は SDK 1.9.0 で行った。SDK 1.8.0 でのコンパイル、NPU への演算配置、精度、速度は未検証である。

### Python 環境と NPU ドライバー

1.8.0 用の Python 3.12 環境で、SDK 同梱の Vitis AI 対応 ONNX Runtime 1.27.0 を使う。AMD の 1.8.0 Linux 手順には Ubuntu 24.04 向けの XRT 2.25.37 と amdxdna プラグイン 2.25.260102.56 が記載されている。Ubuntu 26.04 で使う場合は、対象カーネルとドライバーの組み合わせで `xrt-smi examine` と SDK 同梱の `quicktest.py` を実行し、NPU の認識と推論を確認する。1.8.0 の Python 環境を有効化した後、`python -c 'import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())'` でバージョンと `VitisAIExecutionProvider` の有無を確認する。 [AMD の 1.8.0 Linux 導入手順](https://ryzenai.docs.amd.com/en/1.8/linux.html)

### 1.8.0 での再コンパイル

1.8.0 の Vitis AI EP で各モデルを再コンパイルし、出力先を `models/ryzenai-1.8.0/` に指定する。`build_yolov4_npu.py compile` は出力先の親ディレクトリに `cache/` を作るため、この指定で EP コンテキストとキャッシュを 1.8.0 専用にできる。実行時には 1.8.0 で生成した `*-ctx.onnx` を使う。 [AMD の 1.8.0 コンパイル・デプロイ手順](https://ryzenai.docs.amd.com/en/1.8/modelrun.html)

| 精度 | 1.8.0 で `compile --model` に渡すファイル |
| --- | --- |
| BF16 | `models/yolov4-tiny-fp32.onnx` |
| A8W8 | `models/ryzenai-1.9.0/yolov4-tiny-split18-a8w8.onnx` |
| A16W8 | `models/ryzenai-1.9.0/yolov4-tiny-a16w8-preserve-qdq.onnx` |

整数モデルはまず表の QDQ ONNX を使い、1.8.0 の既定バックエンド X2 でコンパイルする。量子化済み ONNX を作り直す場合、A16W8 では `quantize --precision a16w8 --keep-conv-leaky-qdq` を指定し、畳み込みと LeakyReLU の間の QDQ を保持する。この設定で達成した FP32 比90.13%は 1.9.0 での測定値である。 [AMD の 1.8.0 整数モデル設定](https://ryzenai.docs.amd.com/en/1.8/modelrun.html#using-int8-models)

1.8.0 で初回推論が通ったら、コンパイルログの NPU サブグラフ数と ORT プロファイルの CPU 配置を確認する。続いて、同じ COCO val2017 全5,000枚と速度測定条件で評価し、結果は `results/ryzenai-1.8.0/` に保存する。
