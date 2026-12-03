# ECE1512 Project B: JPEG Restoration and Learned Compression

## Layout

| Path | Contents |
|---|---|
| `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb` | Part 1: CNN that removes JPEG artifacts |
| `dnn_compression_notebook/DNN_Compression_Student.ipynb` | Part 2: learned image codec |
| `data_1um_bicubic/{train,val,test}/` | Shared dataset (12,616 / 1,576 / 1,576) |
| `requirements.txt` | Dependencies for both notebooks |

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open each notebook from its own folder and run all cells in order. A GPU is recommended. Outputs go to `<notebook folder>/runs/`.

## Part 1: JPEG Restoration

- **Implemented:** L1 loss, PSNR, Gaussian SSIM, and the training step (zero grad, forward, loss).
- **Trains** three residual CNNs (3 epochs each) on JPEG qualities Q10–50, Q10/30/50, and Q10–30.
- **Evaluates** on the test set at Q10–50: PSNR/SSIM vs. raw JPEG, plus visual comparisons.
- **Settings:** `TRAIN_MODELS = False` reuses the checkpoints in `runs/`.

## Part 2: Learned Compression

- **Implemented:** soft vector quantization (distances via matmul, softmax over codewords, weighted codebook), PSNR, and SSIM.
- **Trains** an encoder/codebook/decoder (`MODE = 'larger'`, 40 epochs, 256 codewords, straight-through), starting from a warm-start codebook.
- **Tunes** the rate weight on validation (0, 0.001, 0.01) and plots PSNR against estimated BPP.
- **Evaluates** test PSNR/SSIM/BPP, writes real compressed files (zlib or arithmetic coding with fitted context tables), and compares them with JPEG.
- **Settings:** `REUSE_CHECKPOINT = '<path>/best.pt'` skips training; `RUN_SWEEP = False` skips the sweep.
